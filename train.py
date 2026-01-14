import torch
import numpy as np

from MADRL.MAPPO import MAPPO
from MADRL.PPO.onPolicyBuffer import OnPolicyBuffer
from Parameters import Args
from MADRL.MASAC import MASAC
from Env.environment import Env
from MADRL.MASCA.ReplayBuffer import ReplayBuffer

def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def bs_to_w(bs, N_t, K):
    """
    bs: (K*N_t,) real
    return: w (N_t, K) complex, column-normalized
    """
    w = bs.reshape(K, N_t).T
    w = w / (np.linalg.norm(w, axis=0, keepdims=True) + 1e-8)
    return w.astype(np.complex64)


def MASACTrain():
    set_seed(0)

    args = Args()
    env = Env(args)

    print("Device:", args.device)

    # ---- algorithm ----
    algo = MASAC(
        state_dim=args.state_dim,
        obs_dim=args.obs_dim,
        N_t=args.N_t,
        M=args.M,
        K=args.K,
        Pmax=args.Pmax,
        device=args.device,
        log_power_every_update=1,
    )

    replay = ReplayBuffer(args.state_dim, args.obs_dim, args.K, args.act_dim)

    batch_size = args.batch_size
    warmup_steps = args.warmup_steps
    max_episodes = args.total_episodes

    global_step = 0

    # ===================== episode loop =====================
    for ep in range(1, max_episodes + 1):

        # ---- reset environment ----
        state, local_state, H_d, G, H_r = env.reset()
        s = state.squeeze(0)
        o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)

        ep_ret = 0.0
        ep_len = 0
        running_avg_power = 0.0
        running_updates = 0

        # ===================== step loop =====================
        while True:
            global_step += 1

            # -------- action --------
            if global_step <= warmup_steps:
                a = {
                    "bs": np.random.randn(args.K * args.N_t).astype(np.float32),
                    "ris": np.random.uniform(-np.pi, np.pi, args.M).astype(np.float32),
                    "power": np.random.uniform(0.0, args.Pmax, args.K).astype(np.float32),
                }
            else:
                a = algo.act(s, o, deterministic=False)

            # -------- env adapt --------
            theta = a["ris"]
            w = bs_to_w(a["bs"], args.N_t, args.K)
            power = a["power"]

            # -------- env step --------
            next_state, next_local_state, H_d, G, H_r, r, done, info = \
                env.step(theta, w, power, H_d, G, H_r)

            s2 = next_state.squeeze(0)
            o2 = np.stack(
                [next_local_state[k].squeeze(0) for k in range(args.K)],
                axis=0
            )

            # -------- replay --------
            a_joint = np.concatenate([a["bs"], a["ris"], a["power"]], axis=0)
            replay.add(s, o, a_joint, r, done, s2, o2)

            s, o = s2, o2
            ep_ret += r
            ep_len += 1

            # -------- update --------
            if replay.size >= batch_size:
                info_update = algo.update(replay, batch_size)
                if info_update:
                    running_avg_power += info_update["avg_power_pi"]
                    running_updates += 1

            # -------- episode end --------
            if done:
                avg_power_ep = (
                    running_avg_power / max(running_updates, 1)
                    if running_updates > 0 else 0.0
                )

                print(
                    f"[Episode {ep:4d}] "
                    f"len={ep_len:4d} "
                    f"return={ep_ret:10.2f} "
                    f"avg_power={avg_power_ep:.4f}"
                )
                break   # 🔴 结束当前 episode

    print("Training finished.")


def MAPPOTrain():
    set_seed(0)

    args = Args()
    env = Env(args)

    print("Device:", args.device)

    # ---- algorithm ----
    algo = MAPPO(args)

    buffer = OnPolicyBuffer(
        state_dim=args.state_dim,
        obs_dim=args.obs_dim,
        K=args.K,
        act_dim=args.act_dim,
        size=args.rollout_len,
        device=args.device
    )

    # ---- reset env ----
    state, local_state, H_d, G, H_r = env.reset()
    s = state.squeeze(0)
    o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)

    ep_ret = 0.0
    ep_len = 0
    running_avg_power = 0.0
    running_updates = 0

    # ===================== step loop =====================
    for step in range(1, args.total_steps + 1):

        # -------- act --------
        # u: raw joint action (for buffer)
        # a_exec: executed joint action
        # logp: log pi(u|s)
        # v_s: V(s)
        # avg_p: avg power under current policy
        u, a_exec, logp, v_s, avg_p = algo.act(s, o)

        # -------- unpack action --------
        bs_dim = args.K * args.N_t
        ris_dim = args.M

        bs = a_exec[:bs_dim]
        theta = a_exec[bs_dim:bs_dim + ris_dim]
        power = a_exec[-args.K:]

        w = bs_to_w(bs, args.N_t, args.K)

        # -------- env step --------
        next_state, next_local_state, H_d, G, H_r, r, done, info = \
            env.step(theta, w, power, H_d, G, H_r)

        s2 = next_state.squeeze(0)
        o2 = np.stack(
            [next_local_state[k].squeeze(0) for k in range(args.K)],
            axis=0
        )

        # -------- store rollout --------
        buffer.add(s, o, u, r, done, logp, v_s)


        s, o = s2, o2
        ep_ret += r
        ep_len += 1

        # -------- update --------
        if buffer.size == args.rollout_len:
            with torch.no_grad():
                last_v = algo.value(
                    torch.tensor(s, dtype=torch.float32, device=algo.device).unsqueeze(0)
                ).item()

            buffer.compute_gae(last_v, args.gamma, args.lam)

            info_update = algo.update(buffer.get())
            buffer.reset()

            running_avg_power += avg_p
            running_updates += 1

        # -------- episode end --------
        if done:
            avg_power_ep = (
                running_avg_power / max(running_updates, 1)
                if running_updates > 0 else 0.0
            )

            print(
                f"[step {step:6d}] "
                f"len={ep_len:4d} "
                f"return={ep_ret:10.2f} "
                f"avg_power={avg_power_ep:.4f}"
            )

            # reset
            state, local_state, H_d, G, H_r = env.reset()
            s = state.squeeze(0)
            o = np.stack(
                [local_state[k].squeeze(0) for k in range(args.K)],
                axis=0
            )

            ep_ret = 0.0
            ep_len = 0
            running_avg_power = 0.0
            running_updates = 0

    print("MAPPO Training Finished.")