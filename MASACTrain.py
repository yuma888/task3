import torch
import numpy as np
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

    # ---- infer dims ----
    state, local_state, H_d, G, H_r = env.reset()
    # state_dim = state.shape[1]
    # obs_dim = local_state[0].shape[1]
    state_dim = args.state_dim
    obs_dim = args.obs_dim

    print("state_dim =", state_dim)
    print("obs_dim   =", obs_dim)

    # ---- algorithm ----
    algo = MASAC(
        state_dim=state_dim,
        obs_dim=obs_dim,
        N_t=args.N_t,
        M=args.M,
        K=args.K,
        Pmax=args.Pmax,
        device=args.device,
        log_power_every_update=1,   # ⭐ 每次 update 都打印功率
    )

    act_dim = args.act_dim
    replay = ReplayBuffer(state_dim, obs_dim, args.K, act_dim)

    total_steps = args.total_steps
    warmup_steps = args.warmup_steps
    batch_size = args.batch_size

    # ---- init state ----
    s = state.squeeze(0)
    o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)

    ep_ret = 0.0
    ep_len = 0

    # 用于统计（可选）
    running_avg_power = 0.0
    running_updates = 0

    for t in range(1, total_steps + 1):

        # ================== action ==================
        if t <= warmup_steps:
            a = {
                "bs": np.random.randn(args.K * args.N_t).astype(np.float32),
                "ris": np.random.uniform(-np.pi, np.pi, args.M).astype(np.float32),
                "power": np.random.uniform(0.0, args.Pmax, args.K).astype(np.float32),
            }
        else:
            a = algo.act(s, o, deterministic=False)

        # ================== env adapt ==================
        theta = a["ris"]
        w = bs_to_w(a["bs"], args.N_t, args.K)
        power = a["power"]

        # ================== env step ==================
        next_state, next_local_state, H_d, G, H_r, r, done, info = \
            env.step(theta, w, power, H_d, G, H_r)

        s2 = next_state.squeeze(0)
        o2 = np.stack([next_local_state[k].squeeze(0) for k in range(args.K)], axis=0)

        # ================== replay ==================
        a_joint = np.concatenate([a["bs"], a["ris"], a["power"]], axis=0)
        replay.add(s, o, a_joint, r, done, s2, o2)

        s, o = s2, o2
        ep_ret += r
        ep_len += 1

        # ================== update ==================
        if replay.size >= batch_size:
            info_update = algo.update(replay, batch_size)

            if info_update:
                avg_p = info_update["avg_power_pi"]
                running_avg_power += avg_p
                running_updates += 1


        # ================== episode end ==================
        if done:
            avg_power_ep = (
                running_avg_power / max(running_updates, 1)
                if running_updates > 0 else 0.0
            )

            print(
                f"[step {t:6d}] "
                f"ep_ret={ep_ret:10.2f} "
                f"ep_len={ep_len:4d} "
                f"avg_power(ep)={avg_power_ep:.4f}"
            )

            state, local_state, H_d, G, H_r = env.reset()
            s = state.squeeze(0)
            o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)

            ep_ret = 0.0
            ep_len = 0
            running_avg_power = 0.0
            running_updates = 0

    print("Training finished.")
