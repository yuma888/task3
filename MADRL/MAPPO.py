import torch
import torch.nn as nn
import torch.nn.functional as F
from Parameters import Args
from MADRL.PPO.BSAgent import BSActor
from MADRL.PPO.RISAgent import RISActor
from MADRL.PPO.PowerAgents import PowerActor
from MADRL.PPO.CentredCritic import ValueCritic
from MADRL.tools import gaussian_logprob, tanh_logdet


class MAPPO:
    def __init__(self, args: Args):
        self.args = args
        self.device = torch.device(args.device)

        self.K = args.K
        self.N_t = args.N_t
        self.M = args.M

        self.act_dim = args.act_dim
        self.bs_dim = self.K * self.N_t

        # slices (raw u layout)
        self.bs_slice = slice(0, self.bs_dim)
        self.ris_slice = slice(self.bs_dim, self.bs_dim + self.M)
        self.p_slice = slice(self.act_dim - self.K, self.act_dim)

        # actors
        self.bs = BSActor(args.state_dim, args.N_t, args.K).to(self.device)
        self.ris = RISActor(args.state_dim, args.M).to(self.device)
        self.power = nn.ModuleList(
            [PowerActor(args.obs_dim, args.Pmax).to(self.device) for _ in range(args.K)]
        )

        # critic
        self.v = ValueCritic(args.state_dim).to(self.device)

        self.opt_actor = torch.optim.Adam(
            list(self.bs.parameters()) +
            list(self.ris.parameters()) +
            list(self.power.parameters()),
            lr=args.lr_actor
        )
        self.opt_critic = torch.optim.Adam(self.v.parameters(), lr=args.lr_critic)

    @torch.no_grad()
    def value(self, s_t: torch.Tensor):
        """s_t: (B,state_dim) -> (B,)"""
        return self.v(s_t)

    # --------------------------------------------------------
    # Action (for rollout)
    # --------------------------------------------------------
    @torch.no_grad()
    def act(self, s, o):
        # (1, state_dim), (1,K,obs_dim)
        s_t = torch.tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
        o_t = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)

        # bs / ris: (1,dim)
        u_bs, a_bs, logp_bs = self.bs.sample(s_t)     # u_bs,a_bs: (1,bs_dim), logp_bs:(1,)
        u_ris, a_ris, logp_ris = self.ris.sample(s_t) # u_ris,a_ris:(1,M),     logp_ris:(1,)

        # power per user: uk,ak: (1,1)  logp:(1,)
        u_p_list, a_p_list = [], []
        logp_p = torch.zeros((1,), device=self.device)
        for k in range(self.K):
            uk, ak, lp = self.power[k].sample(o_t[:, k, :])  # (1,1),(1,1),(1,)
            u_p_list.append(uk)
            a_p_list.append(ak)
            logp_p += lp

        # -> (1,K)
        u_p = torch.cat(u_p_list, dim=-1)
        a_p = torch.cat(a_p_list, dim=-1)

        # joint: (1, act_dim)
        u_joint = torch.cat([u_bs, u_ris, u_p], dim=-1)
        a_exec = torch.cat([a_bs, a_ris, a_p], dim=-1)

        logp = (logp_bs + logp_ris + logp_p).item()
        v_s = self.v(s_t).item()
        avg_power = a_p.mean().item()

        return (
            u_joint.squeeze(0).cpu().numpy(),  # (act_dim,)
            a_exec.squeeze(0).cpu().numpy(),   # (act_dim,)
            logp,
            v_s,
            avg_power,
        )

    # --------------------------------------------------------
    # PPO Update
    # --------------------------------------------------------
    def update(self, data):
        s, o = data["s"], data["o"]          # s:(B,sd) o:(B,K,od)
        u, adv, ret = data["u"], data["adv"], data["ret"]  # u:(B,act_dim)
        logp_old = data["logp"]              # (B,)

        for _ in range(self.args.ppo_iters):
            logp_new, ent = self._eval_logp_entropy(s, o, u)  # (B,), (B,)
            ratio = torch.exp(logp_new - logp_old)            # (B,)

            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.args.clip_eps, 1 + self.args.clip_eps) * adv

            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(self.v(s), ret)

            loss = pi_loss + self.args.vf_coef * v_loss - self.args.ent_coef * ent.mean()

            self.opt_actor.zero_grad()
            self.opt_critic.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(self.bs.parameters()) +
                list(self.ris.parameters()) +
                list(self.power.parameters()) +
                list(self.v.parameters()),
                self.args.grad_clip
            )
            self.opt_actor.step()
            self.opt_critic.step()

        return {"pi_loss": pi_loss.item(), "v_loss": v_loss.item(), "entropy": ent.mean().item()}

    def _eval_logp_entropy(self, s, o, u):
        # BS part
        u_bs = u[:, self.bs_slice]
        mu_bs, std_bs = self.bs(s)
        logp_bs = gaussian_logprob(u_bs, mu_bs, std_bs)  # (B,)
        ent_bs = torch.distributions.Normal(mu_bs, std_bs).entropy().sum(-1)  # (B,)

        # RIS part
        u_r = u[:, self.ris_slice]
        mu_r, std_r = self.ris(s)
        logp_r = gaussian_logprob(u_r, mu_r, std_r) - tanh_logdet(u_r)  # (B,)
        ent_r = torch.distributions.Normal(mu_r, std_r).entropy().sum(-1)  # (B,)

        # Power part (sum over K agents)
        u_p = u[:, self.p_slice]  # (B,K)
        logp_p = torch.zeros_like(logp_bs)
        ent_p = torch.zeros_like(ent_bs)

        for k in range(self.K):
            mu_k, std_k = self.power[k](o[:, k, :])  # (B,1)
            uk = u_p[:, k:k+1]                       # (B,1)
            logp_k = gaussian_logprob(uk, mu_k, std_k) - tanh_logdet(uk)  # (B,)
            ent_k = torch.distributions.Normal(mu_k, std_k).entropy().sum(-1)  # (B,)
            logp_p += logp_k
            ent_p += ent_k

        return logp_bs + logp_r + logp_p, ent_bs + ent_r + ent_p
