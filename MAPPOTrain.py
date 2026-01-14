import torch
import numpy as np
from Parameters import Args
from MADRL.MAPPO import MAPPO
from Env.environment import Env
from MADRL.PPO.onPolicyBuffer import OnPolicyBuffer


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bs_to_w(bs, N_t, K):
    w = bs.reshape(K, N_t).T
    w = w / (np.linalg.norm(w, axis=0, keepdims=True) + 1e-8)
    return w.astype(np.complex64)


def MAPPOTrain():
    set_seed(0)

    args = Args()
    env = Env(args)
    print("Device:", args.device)

    algo = MAPPO(args)

    buffer = OnPolicyBuffer(
        state_dim=args.state_dim,
        obs_dim=args.obs_dim,
        K=args.K,
        act_dim=args.act_dim,
        size=args.rollout_len,
        device=args.device
    )

    # reset
    state, local_state, H_d, G, H_r = env.reset()
    s = state.squeeze(0)
    o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)

    ep_ret, ep_len = 0.0, 0
    running_avg_power, updates = 0.0, 0

    for step in range(1, args.total_steps + 1):

        # act
        u, a_exec, logp, v_s, avg_p = algo.act(s, o)

        # unpack executed action
        bs_dim = args.K * args.N_t
        theta = a_exec[bs_dim:bs_dim + args.M]        # (M,)
        bs = a_exec[:bs_dim]                          # (K*N_t,)
        power = a_exec[-args.K:]                      # (K,)

        w = bs_to_w(bs, args.N_t, args.K)

        # env step
        next_state, next_local_state, H_d, G, H_r, r, done, info = \
            env.step(theta, w, power, H_d, G, H_r)

        s2 = next_state.squeeze(0)
        o2 = np.stack([next_local_state[k].squeeze(0) for k in range(args.K)], axis=0)

        # store (on-policy)
        buffer.add(s, o, u, r, done, logp, v_s)

        s, o = s2, o2
        ep_ret += r
        ep_len += 1

        # update when rollout full
        if buffer.full:
            with torch.no_grad():
                last_v = algo.value(
                    torch.tensor(s, dtype=torch.float32, device=algo.device).unsqueeze(0)
                ).item()

            buffer.compute_gae(last_v, args.gamma, args.lam)
            info_update = algo.update(buffer.get())
            buffer.reset()

            running_avg_power += avg_p
            updates += 1

        # episode end
        if done:
            print(
                f"[step {step:6d}] "
                f"len={ep_len:4d} "
                f"return={ep_ret:10.2f} "
                f"avg_power={running_avg_power/max(updates,1):.4f}"
            )

            state, local_state, H_d, G, H_r = env.reset()
            s = state.squeeze(0)
            o = np.stack([local_state[k].squeeze(0) for k in range(args.K)], axis=0)
            ep_ret, ep_len = 0.0, 0

    print("MAPPO Training Finished.")
