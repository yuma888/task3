import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from MADRL.MASCA.BSAgent import BSActor
from MADRL.MASCA.RISAgent import RISActor
from MADRL.MASCA.CentredCritic import QCritic
from MADRL.MASCA.PowerAgents import PowerActor
from MADRL.MASCA.ReplayBuffer import ReplayBuffer


class MASAC:
    def __init__(
        self,
        state_dim, obs_dim, N_t, M, K, Pmax,
        device="cpu",
        gamma=0.99, tau=0.01,
        lr_actor=3e-4, lr_critic=3e-4,
        alpha=0.05, alpha_decay=0.9995, alpha_min=0.001,
        grad_clip=10.0,
        log_power_every_update=1,   # ⭐ 新增：每多少次update打印一次平均功率
    ):
        self.device = torch.device(device)
        self.state_dim = int(state_dim)
        self.obs_dim = int(obs_dim)
        self.N_t = int(N_t)
        self.M = int(M)
        self.K = int(K)
        self.Pmax = float(Pmax)

        # joint action = [bs (K*N_t), ris (M), power (K)]
        self.act_dim = self.K * self.N_t + self.M + self.K
        self._power_slice = slice(self.act_dim - self.K, self.act_dim)

        self.gamma = float(gamma)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.alpha_decay = float(alpha_decay)
        self.alpha_min = float(alpha_min)
        self.grad_clip = float(grad_clip)

        self.log_power_every_update = int(log_power_every_update)
        self._update_counter = 0

        # actors
        self.bs = BSActor(self.state_dim, self.N_t, self.K).to(self.device)
        self.ris = RISActor(self.state_dim, self.M).to(self.device)
        self.power = nn.ModuleList(
            [PowerActor(self.obs_dim, self.Pmax).to(self.device) for _ in range(self.K)]
        )

        # critics + targets
        self.q1 = QCritic(self.state_dim, self.act_dim).to(self.device)
        self.q2 = QCritic(self.state_dim, self.act_dim).to(self.device)
        self.q1_t = QCritic(self.state_dim, self.act_dim).to(self.device)
        self.q2_t = QCritic(self.state_dim, self.act_dim).to(self.device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        for p in self.q1_t.parameters():
            p.requires_grad_(False)
        for p in self.q2_t.parameters():
            p.requires_grad_(False)

        self.opt_actor = torch.optim.Adam(
            list(self.bs.parameters()) + list(self.ris.parameters()) + list(self.power.parameters()),
            lr=lr_actor, eps=1e-5
        )
        self.opt_critic = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=lr_critic, eps=1e-5
        )

    @torch.no_grad()
    def act(self, s_np, o_np, deterministic=False):
        """
        s_np: (state_dim,)
        o_np: (K, obs_dim)
        returns dict:
          bs: (K*N_t,)
          ris: (M,)
          power: (K,)
          avg_power: float   ⭐新增：本次动作平均功率
        """
        s = torch.tensor(s_np, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,D]

        _, a_bs, _ = self.bs.sample(s, deterministic=deterministic)    # [1,K*N_t]
        _, a_ris, _ = self.ris.sample(s, deterministic=deterministic)  # [1,M]

        a_p_list = []
        for k in range(self.K):
            ok = torch.tensor(o_np[k], dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,obs]
            _, a_k, _ = self.power[k].sample(ok, deterministic=deterministic)  # [1] or [1,1]
            a_p_list.append(a_k.view(1))  # ensure [1]

        a_p = torch.cat(a_p_list, dim=0)  # [K]
        avg_power = float(a_p.mean().item())

        return {
            "bs": a_bs.squeeze(0).cpu().numpy().astype(np.float32),
            "ris": a_ris.squeeze(0).cpu().numpy().astype(np.float32),
            "power": a_p.cpu().numpy().astype(np.float32),
            "avg_power": avg_power,
        }

    def _sample_joint_action_and_logp(self, s, o, deterministic=False):
        """
        s: [B, state_dim]
        o: [B, K, obs_dim]
        returns:
          a_joint: [B, act_dim]
          logp:    [B]
        """
        _, a_bs, logp_bs = self.bs.sample(s, deterministic=deterministic)    # a_bs [B,K*N_t], logp_bs [B]
        _, a_ris, logp_ris = self.ris.sample(s, deterministic=deterministic) # a_ris [B,M],   logp_ris [B]

        logp_p_sum = 0.0
        a_p_list = []
        for k in range(self.K):
            ok = o[:, k, :]  # [B, obs]
            _, a_k, logp_k = self.power[k].sample(ok, deterministic=deterministic)  # a_k [B] or [B,1]
            a_k = a_k.view(-1, 1)  # [B,1]
            a_p_list.append(a_k)
            logp_p_sum = logp_p_sum + logp_k

        a_p = torch.cat(a_p_list, dim=-1)              # [B,K]
        a_joint = torch.cat([a_bs, a_ris, a_p], dim=-1)  # [B, act_dim]
        logp = logp_bs + logp_ris + logp_p_sum         # [B]
        return a_joint, logp

    def _soft_update(self, net, net_t):
        tau = self.tau
        with torch.no_grad():
            for p, pt in zip(net.parameters(), net_t.parameters()):
                pt.data.mul_(1.0 - tau).add_(tau * p.data)

    def _extract_avg_power_from_joint(self, a_joint: torch.Tensor) -> float:
        """
        a_joint: [B, act_dim]
        returns average power over (batch, users)
        """
        p = a_joint[:, self._power_slice]  # [B, K]
        return float(p.mean().item())

    def update(self, replay: ReplayBuffer, batch_size=256):
        if replay.size < batch_size:
            return {}

        self._update_counter += 1

        s, o, a, r, d, s2, o2 = replay.sample(batch_size)

        s = torch.tensor(s, dtype=torch.float32, device=self.device)          # [B,D]
        o = torch.tensor(o, dtype=torch.float32, device=self.device)          # [B,K,obs]
        a = torch.tensor(a, dtype=torch.float32, device=self.device)          # [B,act]
        r = torch.tensor(r, dtype=torch.float32, device=self.device).squeeze(-1)  # [B]
        d = torch.tensor(d, dtype=torch.float32, device=self.device).squeeze(-1)  # [B]
        s2 = torch.tensor(s2, dtype=torch.float32, device=self.device)
        o2 = torch.tensor(o2, dtype=torch.float32, device=self.device)

        # ===================== critic =====================
        with torch.no_grad():
            a2, logp2 = self._sample_joint_action_and_logp(s2, o2, deterministic=False)
            q1_t = self.q1_t(s2, a2)
            q2_t = self.q2_t(s2, a2)
            q_t = torch.min(q1_t, q2_t) - self.alpha * logp2
            y = r + self.gamma * (1.0 - d) * q_t  # [B]

        q1 = self.q1(s, a)
        q2 = self.q2(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.grad_clip)
        self.opt_critic.step()

        # ===================== actor =====================
        a_pi, logp_pi = self._sample_joint_action_and_logp(s, o, deterministic=False)
        q1_pi = self.q1(s, a_pi)
        q2_pi = self.q2(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * logp_pi - q_pi).mean()

        self.opt_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.bs.parameters()) + list(self.ris.parameters()) + list(self.power.parameters()),
            self.grad_clip
        )
        self.opt_actor.step()

        # ===================== target update =====================
        self._soft_update(self.q1, self.q1_t)
        self._soft_update(self.q2, self.q2_t)

        # ===================== std clamp =====================
        self.bs.clamp_std()
        self.ris.clamp_std()
        for k in range(self.K):
            self.power[k].clamp_std()

        # ===================== alpha anneal =====================
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

        # ===================== avg power logging =====================
        with torch.no_grad():
            avg_power_pi = self._extract_avg_power_from_joint(a_pi)   # 当前策略(用于actor更新)的平均功率
            avg_power_buf = self._extract_avg_power_from_joint(a)     # replay里动作的平均功率(可选对照)

        # # 每次 update 打印一次（或者你设置成每 N 次）
        # if self.log_power_every_update > 0 and (self._update_counter % self.log_power_every_update == 0):
        #     print(
        #         f"[update {self._update_counter:6d}] "
        #         f"avg_power_pi={avg_power_pi:.4f} | avg_power_buf={avg_power_buf:.4f} | "
        #         f"alpha={self.alpha:.4f}"
        #     )

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha),
            "q_pi_mean": float(q_pi.mean().item()),
            "logp_mean": float(logp_pi.mean().item()),
            "avg_power_pi": float(avg_power_pi),     # ⭐ 当前策略平均功率
            "avg_power_buf": float(avg_power_buf),   # ⭐ replay平均功率（对照用）
            "update_cnt": int(self._update_counter),
        }
