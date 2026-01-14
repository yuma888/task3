import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 0) Helpers
# ============================================================
def dbm_to_watt(p_dbm):
    p_dbm = np.asarray(p_dbm, dtype=np.float64)
    return 10 ** ((p_dbm - 30.0) / 10.0)


def watt_to_dbm(p_w):
    p_w = np.maximum(np.asarray(p_w, dtype=np.float64), 1e-12)
    return 10.0 * np.log10(p_w) + 30.0


def unit_modulus(z):
    return z / (np.abs(z) + 1e-12)


def angle_project(theta_complex):
    # keep unit-modulus
    return np.exp(1j * np.angle(theta_complex))


def mix_phase(theta_old, theta_new, alpha):
    """
    Damped phase interpolation:
      theta_old, theta_new : unit-modulus vectors
      alpha in (0,1]
    We'll move along phase difference:
      theta = exp(j( angle(old) + alpha*(angle(new)-angle(old)) ))
    """
    ang_old = np.angle(theta_old)
    ang_new = np.angle(theta_new)
    # wrap to shortest direction
    d = np.angle(np.exp(1j * (ang_new - ang_old)))
    ang = ang_old + alpha * d
    return np.exp(1j * ang)


# ============================================================
# 1) Traditional AO Baseline (per-slot solver)
#   - w: MMSE
#   - theta: STRICT BCD-WMMSE + 1-step MM + accept/reject
#   - p: FP + accept/reject damping
# ============================================================
class AOBaselineSolver:
    def __init__(
        self,
        env,
        outer_max_iters=100,
        outer_tol=1e-5,

        # theta BCD-WMMSE
        theta_max_iters=100,
        theta_tol=1e-4,
        theta_mm_eps_eig=1e-9,
        theta_backtrack_steps=10,

        # power FP
        p_max_iters=500,
        p_tol=1e-10,
        p_backtrack_steps=10,

        eps=1e-12
    ):
        self.env = env
        self.args = env.args

        self.K = env.K
        self.M = env.M
        self.N_t = env.N_t
        self.noise_W = env.noise_W
        self.tau = env.tau
        self.B = env.bandwidth

        self.outer_max_iters = int(outer_max_iters)
        self.outer_tol = float(outer_tol)

        self.theta_max_iters = int(theta_max_iters)
        self.theta_tol = float(theta_tol)
        self.theta_mm_eps_eig = float(theta_mm_eps_eig)
        self.theta_backtrack_steps = int(theta_backtrack_steps)

        self.p_max_iters = int(p_max_iters)
        self.p_tol = float(p_tol)
        self.p_backtrack_steps = int(p_backtrack_steps)

        self.eps = float(eps)

        self.Pmax_W = env.Pmax_W
        self.V = float(self.args.V)

    # ============================================================
    # (A) build a,b : a_{k,j}=w_k^H h_d,j ; b_{k,j}^H = w_k^H G diag(h_r,j)
    # IMPORTANT: store B[k,j,:] = b_{k,j}^H (row), so:
    #   u_{k,j} = a_{k,j} + b_{k,j}^H theta = A + dot(B_row, theta)
    # ============================================================
    def _build_ab(self, w, H_d, G, H_r):
        K, M = self.K, self.M
        A = np.zeros((K, K), dtype=np.complex128)
        B = np.zeros((K, K, M), dtype=np.complex128)

        # w^H G : (K,M)
        wH_G = w.conj().T @ G
        for k in range(K):
            wk = w[:, k]
            for j in range(K):
                A[k, j] = np.vdot(wk, H_d[:, j])
                # b^H elements
                B[k, j, :] = wH_G[k, :] * H_r[:, j]
        return A, B

    # ============================================================
    # (B) effective channel
    # ============================================================
    def _heff(self, theta_c, H_d, G, H_r):
        Theta_diag = theta_c.reshape(-1, 1)  # (M,1)
        return H_d + G @ (Theta_diag * H_r)  # (N_t,K)

    # ============================================================
    # (C) SINR
    # ============================================================
    def _calculate_sinr(self, heff, w, p_W):
        SINR = np.zeros(self.K, dtype=np.float64)
        for k in range(self.K):
            wk = w[:, k]
            sig = p_W[k] * np.abs(np.vdot(wk, heff[:, k])) ** 2
            interf = 0.0
            for j in range(self.K):
                if j != k:
                    interf += p_W[j] * np.abs(np.vdot(wk, heff[:, j])) ** 2
            noise = self.noise_W * (np.linalg.norm(wk) ** 2)
            SINR[k] = sig / (interf + noise + self.eps)
        return SINR

    # ============================================================
    # (D) per-slot objective (drift-penalty)
    # minimize: V sum p - sum Q*tau*B log2(1+sinr)
    # ============================================================
    def _objective_drift_penalty(self, Q_prev_bit, theta_c, w, p_W, H_d, G, H_r):
        heff = self._heff(theta_c, H_d, G, H_r)
        sinr = self._calculate_sinr(heff, w, p_W)
        rates = self.B * np.log2(1.0 + sinr)  # bps
        return float(self.V * np.sum(p_W) - np.sum(Q_prev_bit * self.tau * rates))

    # also return weighted-rate for monitoring
    def _weighted_rate(self, Q_prev_bit, theta_c, w, p_W, H_d, G, H_r):
        heff = self._heff(theta_c, H_d, G, H_r)
        sinr = self._calculate_sinr(heff, w, p_W)
        return float(np.sum(Q_prev_bit * self.tau * self.B * np.log2(1.0 + sinr)))

    # ============================================================
    # (E) w update: MMSE
    # ============================================================
    def _update_w_mmse(self, theta_c, p_W, H_d, G, H_r):
        heff = self._heff(theta_c, H_d, G, H_r)
        w = np.zeros((self.N_t, self.K), dtype=np.complex128)

        heff_heffH = np.zeros((self.K, self.N_t, self.N_t), dtype=np.complex128)
        for k in range(self.K):
            hk = heff[:, k:k + 1]
            heff_heffH[k] = hk @ hk.conj().T

        I = np.eye(self.N_t, dtype=np.complex128)

        for k in range(self.K):
            Rk = self.noise_W * I.copy()
            for j in range(self.K):
                if j != k:
                    Rk += p_W[j] * heff_heffH[j]

            hk = heff[:, k]
            try:
                wk = np.linalg.solve(Rk + self.eps * I, hk)
            except np.linalg.LinAlgError:
                wk = np.linalg.pinv(Rk + self.eps * I) @ hk

            wk = wk / (np.linalg.norm(wk) + self.eps)
            w[:, k] = wk

        return w

    # ============================================================
    # (F) power FP update (your structure) + accept/reject damping wrapper
    # ============================================================
    def _power_fp_raw(self, theta_c, w, Q_prev_bit, H_d, G, H_r, p_W_init=None):
        if p_W_init is None:
            p = np.ones(self.K, dtype=np.float64) * (0.1 * self.Pmax_W)
        else:
            p = np.clip(np.asarray(p_W_init, dtype=np.float64), 0.0, self.Pmax_W)

        heff = self._heff(theta_c, H_d, G, H_r)
        g = np.zeros((self.K, self.K), dtype=np.float64)
        for k in range(self.K):
            wk = w[:, k]
            for j in range(self.K):
                g[k, j] = np.abs(np.vdot(wk, heff[:, j])) ** 2

        alpha = (np.asarray(Q_prev_bit, dtype=np.float64) * self.tau * self.B) / np.log(2.0)

        p_prev = p.copy()
        for _ in range(self.p_max_iters):
            gamma = np.zeros(self.K, dtype=np.float64)
            for k in range(self.K):
                interf = self.noise_W
                for j in range(self.K):
                    if j != k:
                        interf += p[j] * g[k, j]
                gamma[k] = (p[k] * g[k, k]) / (interf + self.eps)

            beta = gamma.copy()

            eta = np.zeros(self.K, dtype=np.float64)
            for k in range(self.K):
                denom = self.noise_W
                for j in range(self.K):
                    denom += p[j] * g[k, j]
                eta[k] = np.sqrt(p[k] * g[k, k] + self.eps) / (denom + self.eps)

            for k in range(self.K):
                numerator = alpha[k] * (1.0 + beta[k]) * eta[k] * np.sqrt(g[k, k] + self.eps)

                denominator = self.V
                for i in range(self.K):
                    denominator += alpha[i] * (1.0 + beta[i]) * (eta[i] ** 2) * g[i, k]

                p_new = (numerator / (denominator + self.eps)) ** 2
                p[k] = np.clip(p_new, 0.0, self.Pmax_W)

            p_change = np.max(np.abs(p - p_prev)) / (np.mean(p_prev) + self.eps)
            if p_change < self.p_tol:
                break
            p_prev = p.copy()

        return p

    def _power_update_with_safeguard(self, theta_c, w, Q_prev_bit, H_d, G, H_r, p_old):
        J_old = self._objective_drift_penalty(Q_prev_bit, theta_c, w, p_old, H_d, G, H_r)
        p_try = self._power_fp_raw(theta_c, w, Q_prev_bit, H_d, G, H_r, p_W_init=p_old)

        J_try = self._objective_drift_penalty(Q_prev_bit, theta_c, w, p_try, H_d, G, H_r)
        if J_try <= J_old:
            return p_try

        # backtracking damping
        alpha = 0.5
        for _ in range(self.p_backtrack_steps):
            p_mix = (1.0 - alpha) * p_old + alpha * p_try
            p_mix = np.clip(p_mix, 0.0, self.Pmax_W)
            J_mix = self._objective_drift_penalty(Q_prev_bit, theta_c, w, p_mix, H_d, G, H_r)
            if J_mix <= J_old:
                return p_mix
            alpha *= 0.5

        # fallback: keep old
        return p_old

    # ============================================================
    # (G) theta update: STRICT BCD-WMMSE + 1-step MM + accept/reject
    # ============================================================
    def _theta_bcd_wmmse_safe(self, theta_init, w, p_W, Q_prev_bit, H_d, G, H_r):
        K, M = self.K, self.M
        theta = unit_modulus(theta_init.copy())

        # weights rho_k = Q_k * tau * B (bps*bit -> consistent)
        rho = (np.asarray(Q_prev_bit, dtype=np.float64) * self.tau * self.B) / np.log(2.0)

        A, B = self._build_ab(w, H_d, G, H_r)
        w_norm2 = np.array([np.linalg.norm(w[:, k]) ** 2 for k in range(K)], dtype=np.float64)

        wr_trace = []
        J_trace = []

        # objective baseline (true objective)
        J_prev = self._objective_drift_penalty(Q_prev_bit, theta, w, p_W, H_d, G, H_r)

        for it in range(self.theta_max_iters):
            # ----- compute u_{k,j} = a_{k,j} + b_{k,j}^H theta
            u_kj = np.zeros((K, K), dtype=np.complex128)
            for k in range(K):
                for j in range(K):
                    u_kj[k, j] = A[k, j] + np.dot(B[k, j, :], theta)

            # ----- denom_k, sinr, weighted rate (monitor)
            denom_k = np.zeros(K, dtype=np.float64)
            sinr = np.zeros(K, dtype=np.float64)
            for k in range(K):
                denom = self.noise_W * w_norm2[k]
                for j in range(K):
                    denom += p_W[j] * (np.abs(u_kj[k, j]) ** 2)
                denom_k[k] = denom

                sig = p_W[k] * (np.abs(u_kj[k, k]) ** 2)
                sinr[k] = sig / (denom - sig + self.eps)

            wr = float(np.sum((np.asarray(Q_prev_bit) * self.tau * self.B) * np.log2(1.0 + sinr)))
            wr_trace.append(wr)

            # ----- WMMSE aux updates from CURRENT theta
            eq_u = np.zeros(K, dtype=np.complex128)
            mse_e = np.zeros(K, dtype=np.float64)
            wgt_v = np.zeros(K, dtype=np.float64)

            for k in range(K):
                eq_u[k] = (np.sqrt(p_W[k]) * u_kj[k, k]) / (denom_k[k] + self.eps)
                mse = (np.abs(eq_u[k]) ** 2) * denom_k[k] - 2.0 * np.real(np.conj(eq_u[k]) * np.sqrt(p_W[k]) * u_kj[k, k]) + 1.0
                mse = float(max(mse, self.eps))
                mse_e[k] = mse
                wgt_v[k] = 1.0 / mse

            # ----- build QCQP: min theta^H C theta + 2 Re(d^H theta)
            C = np.zeros((M, M), dtype=np.complex128)
            d = np.zeros(M, dtype=np.complex128)

            for k in range(K):
                ck_base = rho[k] * wgt_v[k] * (np.abs(eq_u[k]) ** 2)

                # sum_j p_j |a_kj + b_kj^H theta|^2
                for j in range(K):
                    ckj = ck_base * p_W[j]
                    if ckj <= 0:
                        continue

                    a = A[k, j]
                    bH_row = B[k, j, :]           # b^H
                    b = np.conj(bH_row)           # b

                    C += ckj * np.outer(b, np.conj(b))   # b b^H
                    d += ckj * (a * b)                   # linear: 2Re( a* b^H theta ) => d = a b

                # -2Re( u_k* sqrt(p_k) (a_kk + b_kk^H theta) )
                # IMPORTANT: coefficient is -rho v * conj(eq_u[k]) * sqrt(p_k)
                coef = - rho[k] * wgt_v[k] * (np.conj(eq_u[k]) * np.sqrt(p_W[k]))
                d += coef * np.conj(B[k, k, :])          # b = conj(b^H row)

            C = 0.5 * (C + C.conj().T)

            # ----- MM one-step projection
            try:
                lam_max = float(np.max(np.linalg.eigvalsh(C)))
            except np.linalg.LinAlgError:
                lam_max = float(np.max(np.real(np.linalg.eigvals(C))))
            lam_max = max(lam_max, self.theta_mm_eps_eig)

            z = (lam_max * np.eye(M, dtype=np.complex128) - C) @ theta - d
            theta_prop = angle_project(z)

            # ----- accept/reject on TRUE objective (drift-penalty)
            J_prop = self._objective_drift_penalty(Q_prev_bit, theta_prop, w, p_W, H_d, G, H_r)

            if J_prop <= J_prev:
                theta_new = theta_prop
                J_new = J_prop
            else:
                # backtrack on phase step
                alpha = 0.5
                theta_new = theta
                J_new = J_prev
                for _ in range(self.theta_backtrack_steps):
                    theta_bt = mix_phase(theta, theta_prop, alpha)
                    J_bt = self._objective_drift_penalty(Q_prev_bit, theta_bt, w, p_W, H_d, G, H_r)
                    if J_bt <= J_prev:
                        theta_new = theta_bt
                        J_new = J_bt
                        break
                    alpha *= 0.5

            J_trace.append(J_new)

            # stop
            rel = np.linalg.norm(theta_new - theta) / (np.linalg.norm(theta) + self.eps)
            theta = theta_new
            if abs(J_prev - J_new) / (abs(J_prev) + 1.0) < self.theta_tol and rel < self.theta_tol:
                J_prev = J_new
                break
            J_prev = J_new

        return theta, wr_trace, J_trace

    # ============================================================
    # (H) AO main per-slot solve (with outer accept/reject)
    # ============================================================
    def solve_slot(self, Q_prev_kbit, H_d, G, H_r):
        Q_prev_bit = np.asarray(Q_prev_kbit, dtype=np.float64).reshape(-1) * 1000.0
        K = self.K

        # ---- init theta
        theta = np.exp(1j * np.random.uniform(-np.pi, np.pi, self.M))
        theta = unit_modulus(theta)

        # ---- init power (scaled by queue)
        p_scale = np.clip(Q_prev_bit / (np.mean(Q_prev_bit) + self.eps), 0.1, 2.0)
        p = np.ones(K, dtype=np.float64) * (0.3 * self.Pmax_W) * p_scale
        p = np.clip(p, 0.0, self.Pmax_W)

        # ---- init w
        w = self._update_w_mmse(theta, p, H_d, G, H_r)

        ao_outer_trace = []
        theta_wr_trace_last = None
        theta_J_trace_last = None

        p_per_outer_dBm = []
        p_avg_per_outer_dBm = []

        # initial objective
        J_best = self._objective_drift_penalty(Q_prev_bit, theta, w, p, H_d, G, H_r)

        for outer_iter in range(self.outer_max_iters):
            # record power at start
            p_dbm_curr = watt_to_dbm(p)
            p_per_outer_dBm.append(p_dbm_curr.copy())
            p_avg_per_outer_dBm.append(float(np.mean(p_dbm_curr)))

            # snapshot (for accept/reject outer)
            theta_old = theta.copy()
            w_old = w.copy()
            p_old = p.copy()
            J_old = J_best

            # (1) update w
            w_new = self._update_w_mmse(theta, p, H_d, G, H_r)

            # (2) update theta with safeguards
            theta_new, wr_trace, J_trace = self._theta_bcd_wmmse_safe(
                theta_init=theta, w=w_new, p_W=p, Q_prev_bit=Q_prev_bit, H_d=H_d, G=G, H_r=H_r
            )
            theta_wr_trace_last = wr_trace
            theta_J_trace_last = J_trace

            # (3) update p with safeguard
            p_new = self._power_update_with_safeguard(theta_new, w_new, Q_prev_bit, H_d, G, H_r, p_old=p)

            # compute objective
            J_new = self._objective_drift_penalty(Q_prev_bit, theta_new, w_new, p_new, H_d, G, H_r)
            ao_outer_trace.append(J_new)

            # outer accept/reject
            if J_new <= J_old:
                theta, w, p = theta_new, w_new, p_new
                J_best = J_new
            else:
                # revert
                theta, w, p = theta_old, w_old, p_old
                J_best = J_old

            # convergence check
            if outer_iter > 0:
                obj_change = abs(ao_outer_trace[-1] - ao_outer_trace[-2]) / (abs(ao_outer_trace[-2]) + 1.0)
                if obj_change < self.outer_tol:
                    break

        theta_angle = np.angle(theta).astype(np.float64)
        power_dBm = np.clip(watt_to_dbm(p), 0.0, self.env.Pmax_dBm)

        return (
            theta_angle, w, power_dBm,
            ao_outer_trace,
            theta_wr_trace_last, theta_J_trace_last,
            np.array(p_per_outer_dBm), np.array(p_avg_per_outer_dBm)
        )


# ============================================================
# 2) Baseline运行循环（已修复返回值）
# ============================================================
def run_traditional_baseline(env, outer_max_iters=10, verbose_every=10):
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
                f"[{t+1:4d}/{T}] "
                f"平均功率={watt_to_dbm(np.mean(p_user_avg_W_trace[:t+1])):.2f} dBm | "
                f"平均队列={np.mean(Q_user_avg_trace[:t+1]):.2f}"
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

def sweep_V_experiment(
    V_list,
    ArgsClass,
    EnvClass,
    outer_max_iters=15,
    verbose_every=50,
):
    """
    Sweep V to observe Power–Queue tradeoff under DPP.

    Returns:
        results_list: list of dict
            {
                'V': V,
                'avg_power_dBm': time-average user-average power,
                'avg_queue': time-average queue length
            }
    """
    results_list = []

    for V in V_list:
        print("\n" + "=" * 70)
        print(f"Running DPP-AO baseline with V = {V:.2e}")
        print("=" * 70)

        # ---------- build env with this V ----------
        args = ArgsClass()
        args.V = V
        env = EnvClass(args)

        # ---------- run baseline ----------
        results = run_traditional_baseline(
            env,
            outer_max_iters=outer_max_iters,
            verbose_every=verbose_every,
        )

        # ---------- statistics ----------
        avg_power_dBm = results["avg_user_power_dBm"]
        avg_queue = float(np.mean(results["Q_user_avg_trace"]))

        print(
            f"[V={V:.2e}] "
            f"Avg Power = {avg_power_dBm:.2f} dBm | "
            f"Avg Queue = {avg_queue:.2f}"
        )

        results_list.append({
            "V": V,
            "avg_power_dBm": avg_power_dBm,
            "avg_queue": avg_queue,
        })

    return results_list


def main():
    import matplotlib.pyplot as plt
    from Parameters import Args
    from Env.environment import Env

    # ============================================================
    # 1) Sweep V
    # ============================================================
    V_list = [
        1e8,
        1e9,
        1e10,
        1e11,
    ]

    sweep_results = sweep_V_experiment(
        V_list=V_list,
        ArgsClass=Args,
        EnvClass=Env,
        outer_max_iters=15,
        verbose_every=50,
    )

    # ============================================================
    # 2) Extract results
    # ============================================================
    V_vals = np.array([r["V"] for r in sweep_results])
    avg_powers = np.array([r["avg_power_dBm"] for r in sweep_results])
    avg_queues = np.array([r["avg_queue"] for r in sweep_results])

    # ============================================================
    # 3) Plot Power–Queue tradeoff (核心图)
    # ============================================================
    plt.figure(figsize=(7, 5))
    plt.plot(avg_queues, avg_powers, marker="o", linewidth=2)

    for i, V in enumerate(V_vals):
        plt.text(
            avg_queues[i],
            avg_powers[i],
            f"V={V:.0e}",
            fontsize=9,
            ha="left",
            va="bottom",
        )

    plt.xlabel("Average Queue Length", fontsize=12)
    plt.ylabel("Average Transmit Power (dBm)", fontsize=12)
    plt.title("Power–Queue Tradeoff via V (DPP-AO)", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ============================================================
    # 4) Optional: separate curves vs V (log-scale)
    # ============================================================
    plt.figure(figsize=(7, 5))
    plt.semilogx(V_vals, avg_powers, marker="s", linewidth=2)
    plt.xlabel("V (log scale)", fontsize=12)
    plt.ylabel("Average Transmit Power (dBm)", fontsize=12)
    plt.title("Average Power vs V", fontsize=14)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.semilogx(V_vals, avg_queues, marker="o", linewidth=2)
    plt.xlabel("V (log scale)", fontsize=12)
    plt.ylabel("Average Queue Length", fontsize=12)
    plt.title("Average Queue Length vs V", fontsize=14)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    main()