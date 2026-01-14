import numpy as np
from TraditionalMethod.AO import AOBaselineSolver
from TraditionalMethod.tools import dbm_to_watt, watt_to_dbm


def run_traditional_baseline(env, outer_max_iters=20, verbose_every=10):
    solver = AOBaselineSolver(env, outer_max_iters=outer_max_iters)
    state, local_state, H_d, G, H_r = env.reset()
    K = env.K
    T = env.maxStep

    # -------- 功率 --------
    p_users_W_trace = np.zeros((T, K))
    p_user_avg_W_trace = np.zeros(T)

    # -------- 队列 --------
    Q_users_trace = np.zeros((T, K))
    Q_user_avg_trace = np.zeros(T)

    ep_ret = 0.0

    for t in range(T):
        Q = np.asarray(env.buffer.length(), dtype=np.float64)

        Q_users_trace[t] = Q
        Q_user_avg_trace[t] = np.mean(Q)


        (
            theta, w, p_dBm,
            ao_trace,
            theta_wr_trace,
            theta_J_trace,
            p_per_outer_dBm,
            p_avg_per_outer_dBm
        ) = solver.solve_slot(Q, H_d, G, H_r)

        next_state, next_local_state, H_d, G, H_r, r, done, info = env.step(
            theta, w, p_dBm, H_d, G, H_r
        )

        ep_ret += float(r)

        if "power_W" in info:
            pW = np.asarray(info["power_W"])
        else:
            pW = dbm_to_watt(p_dBm)

        p_users_W_trace[t] = pW
        p_user_avg_W_trace[t] = np.mean(pW)

        if (t + 1) % verbose_every == 0 or t == 0:
            print(
                f"[{t + 1:4d}/{T}] "
                f"平均功率={watt_to_dbm(np.mean(p_user_avg_W_trace[:t + 1])):.2f} dBm | "
                f"平均队列={np.mean(Q_user_avg_trace[:t + 1]):.2f}"
            )

        if done:
            T_eff = t + 1
            p_users_W_trace = p_users_W_trace[:T_eff]
            p_user_avg_W_trace = p_user_avg_W_trace[:T_eff]
            Q_users_trace = Q_users_trace[:T_eff]
            Q_user_avg_trace = Q_user_avg_trace[:T_eff]
            break

    # -------- 统计量（修复 KeyError 的关键）--------
    avg_user_power_dBm = watt_to_dbm(np.mean(p_user_avg_W_trace))
    avg_each_user_power_dBm = watt_to_dbm(np.mean(p_users_W_trace, axis=0))

    return {
        "ep_ret": ep_ret,

        # power
        "p_users_W_trace": p_users_W_trace,
        "p_user_avg_dBm_trace": watt_to_dbm(p_user_avg_W_trace),
        "avg_user_power_dBm": avg_user_power_dBm,
        "avg_each_user_power_dBm": avg_each_user_power_dBm,

        # queue
        "Q_users_trace": Q_users_trace,
        "Q_user_avg_trace": Q_user_avg_trace,

        # optional (避免 main 报错)
        "last_slot_ao_obj_trace": None,
        "last_slot_theta_wr_trace": None,
        "last_slot_theta_J_trace": None,
        "last_slot_p_per_outer_dBm": None,
        "last_slot_p_avg_per_outer_dBm": None,
    }