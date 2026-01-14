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
    return np.exp(1j * np.angle(theta_complex))


def mix_phase(theta_old, theta_new, alpha):
    ang_old = np.angle(theta_old)
    ang_new = np.angle(theta_new)
    d = np.angle(np.exp(1j * (ang_new - ang_old)))
    ang = ang_old + alpha * d
    return np.exp(1j * ang)


# ============================================================
# 1) Traditional AO Baseline (per-slot solver)
# ============================================================
class AOBaselineSolver:
    def __init__(
        self,
        env,
        outer_max_iters=20,
        outer_tol=1e-5,
        theta_max_iters=30,
        theta_tol=1e-4,
        theta_mm_eps_eig=1e-9,
        theta_backtrack_steps=10,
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
        self.V = float(self.args.V)  # V由外部传入（不同V值对比）

    def _build_ab(self, w, H_d, G, H_r):
        K, M = self.K, self.M
        A = np.zeros((K, K), dtype=np.complex128)
        B = np.zeros((K, K, M), dtype=np.complex128)
        wH_G = w.conj().T @ G
        for k in range(K):
            wk = w[:, k]
            for j in range(K):
                A[k, j] = np.vdot(wk, H_d[:, j])
                B[k, j, :] = wH_G[k, :] * H_r[:, j]
        return A, B

    def _heff(self, theta_c, H_d, G, H_r):
        Theta_diag = theta_c.reshape(-1, 1)
        return H_d + G @ (Theta_diag * H_r)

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

    def _objective_drift_penalty(self, Q_prev_bit, theta_c, w, p_W, H_d, G, H_r):
        heff = self._heff(theta_c, H_d, G, H_r)
        sinr = self._calculate_sinr(heff, w, p_W)
        rates = self.B * np.log2(1.0 + sinr)
        return float(self.V * np.sum(p_W) - np.sum(Q_prev_bit * self.tau * rates))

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
        alpha = 0.5
        for _ in range(self.p_backtrack_steps):
            p_mix = (1.0 - alpha) * p_old + alpha * p_try
            p_mix = np.clip(p_mix, 0.0, self.Pmax_W)
            J_mix = self._objective_drift_penalty(Q_prev_bit, theta_c, w, p_mix, H_d, G, H_r)
            if J_mix <= J_old:
                return p_mix
            alpha *= 0.5
        return p_old

    def _theta_bcd_wmmse_safe(self, theta_init, w, p_W, Q_prev_bit, H_d, G, H_r):
        K, M = self.K, self.M
        theta = unit_modulus(theta_init.copy())
        rho = (np.asarray(Q_prev_bit, dtype=np.float64) * self.tau * self.B) / np.log(2.0)
        A, B = self._build_ab(w, H_d, G, H_r)
        w_norm2 = np.array([np.linalg.norm(w[:, k]) ** 2 for k in range(K)], dtype=np.float64)
        J_prev = self._objective_drift_penalty(Q_prev_bit, theta, w, p_W, H_d, G, H_r)

        for it in range(self.theta_max_iters):
            u_kj = np.zeros((K, K), dtype=np.complex128)
            for k in range(K):
                for j in range(K):
                    u_kj[k, j] = A[k, j] + np.dot(B[k, j, :], theta)
            denom_k = np.zeros(K, dtype=np.float64)
            for k in range(K):
                denom = self.noise_W * w_norm2[k]
                for j in range(K):
                    denom += p_W[j] * (np.abs(u_kj[k, j]) ** 2)
                denom_k[k] = denom
            eq_u = np.zeros(K, dtype=np.complex128)
            mse_e = np.zeros(K, dtype=np.float64)
            wgt_v = np.zeros(K, dtype=np.float64)
            for k in range(K):
                eq_u[k] = (np.sqrt(p_W[k]) * u_kj[k, k]) / (denom_k[k] + self.eps)
                mse = (np.abs(eq_u[k]) ** 2) * denom_k[k] - 2.0 * np.real(np.conj(eq_u[k]) * np.sqrt(p_W[k]) * u_kj[k, k]) + 1.0
                mse = float(max(mse, self.eps))
                mse_e[k] = mse
                wgt_v[k] = 1.0 / mse
            C = np.zeros((M, M), dtype=np.complex128)
            d = np.zeros(M, dtype=np.complex128)
            for k in range(K):
                ck_base = rho[k] * wgt_v[k] * (np.abs(eq_u[k]) ** 2)
                for j in range(K):
                    ckj = ck_base * p_W[j]
                    if ckj <= 0:
                        continue
                    a = A[k, j]
                    bH_row = B[k, j, :]
                    b = np.conj(bH_row)
                    C += ckj * np.outer(b, np.conj(b))
                    d += ckj * (a * b)
                coef = - rho[k] * wgt_v[k] * (np.conj(eq_u[k]) * np.sqrt(p_W[k]))
                d += coef * np.conj(B[k, k, :])
            C = 0.5 * (C + C.conj().T)
            try:
                lam_max = float(np.max(np.linalg.eigvalsh(C)))
            except np.linalg.LinAlgError:
                lam_max = float(np.max(np.real(np.linalg.eigvals(C))))
            lam_max = max(lam_max, self.theta_mm_eps_eig)
            z = (lam_max * np.eye(M, dtype=np.complex128) - C) @ theta - d
            theta_prop = angle_project(z)
            J_prop = self._objective_drift_penalty(Q_prev_bit, theta_prop, w, p_W, H_d, G, H_r)

            if J_prop <= J_prev:
                theta_new = theta_prop
                J_new = J_prop
            else:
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
            rel = np.linalg.norm(theta_new - theta) / (np.linalg.norm(theta) + self.eps)
            theta = theta_new
            if abs(J_prev - J_new) / (abs(J_prev) + 1.0) < self.theta_tol and rel < self.theta_tol:
                break
            J_prev = J_new
        return theta

    def solve_slot(self, Q_prev_kbit, H_d, G, H_r):
        Q_prev_bit = np.asarray(Q_prev_kbit, dtype=np.float64).reshape(-1) * 1000.0
        K = self.K
        theta = np.exp(1j * np.random.uniform(-np.pi, np.pi, self.M))
        theta = unit_modulus(theta)
        p_scale = np.clip(Q_prev_bit / (np.mean(Q_prev_bit) + self.eps), 0.1, 2.0)
        p = np.ones(K, dtype=np.float64) * (0.3 * self.Pmax_W) * p_scale
        p = np.clip(p, 0.0, self.Pmax_W)
        w = self._update_w_mmse(theta, p, H_d, G, H_r)
        J_best = self._objective_drift_penalty(Q_prev_bit, theta, w, p, H_d, G, H_r)

        for outer_iter in range(self.outer_max_iters):
            theta_old = theta.copy()
            w_old = w.copy()
            p_old = p.copy()
            J_old = J_best
            w_new = self._update_w_mmse(theta, p, H_d, G, H_r)
            theta_new = self._theta_bcd_wmmse_safe(
                theta_init=theta, w=w_new, p_W=p, Q_prev_bit=Q_prev_bit, H_d=H_d, G=G, H_r=H_r
            )
            p_new = self._power_update_with_safeguard(theta_new, w_new, Q_prev_bit, H_d, G, H_r, p_old=p)
            J_new = self._objective_drift_penalty(Q_prev_bit, theta_new, w_new, p_new, H_d, G, H_r)

            if J_new <= J_old:
                theta, w, p = theta_new, w_new, p_new
                J_best = J_new
            else:
                theta, w, p = theta_old, w_old, p_old
                J_best = J_old

            if outer_iter > 0:
                obj_change = abs(J_new - J_old) / (abs(J_old) + 1.0)
                if obj_change < self.outer_tol:
                    break

        theta_angle = np.angle(theta).astype(np.float64)
        power_dBm = np.clip(watt_to_dbm(p), 0.0, self.env.Pmax_dBm)
        return theta_angle, w, power_dBm


# ============================================================
# 2) 核心函数：运行不同V值的仿真，记录每个时隙的平均功率和队列
# ============================================================
def run_v_comparison(env, V_list=[1e3, 1e5, 1e7, 1e9], outer_max_iters=15, verbose_every=20):
    """
    对比不同V值下的性能：
    - V_list: 待对比的V值列表（权衡功率和队列稳定性）
    - 返回：字典，key为V值，value为包含"p_avg_dbm_per_slot"和"q_avg_per_slot"的字典
    """
    results = {}  # 存储所有V值的结果

    for V in V_list:
        print(f"\n===== 开始仿真 V = {V} =====")
        # 更新环境的V值（每次切换V都重新初始化环境）
        env.args.V = V
        state, local_state, H_d, G, H_r = env.reset()

        K = env.K
        T = env.maxStep

        # 记录每个时隙的平均功率（dBm）和平均队列长度
        p_avg_dbm_per_slot = np.zeros(T, dtype=np.float64)  # 每个时隙的用户平均功率
        q_avg_per_slot = np.zeros(T, dtype=np.float64)       # 每个时隙的用户平均队列

        solver = AOBaselineSolver(env, outer_max_iters=outer_max_iters)
        ep_ret = 0.0

        for t in range(T):
            Q = np.asarray(env.buffer.length(), dtype=np.float64)
            q_avg_per_slot[t] = np.mean(Q)  # 记录当前时隙的平均队列

            # 求解当前时隙的资源分配
            theta, w, p_dBm = solver.solve_slot(Q, H_d, G, H_r)

            # 环境步进
            next_state, next_local_state, H_d, G, H_r, r, done, info = env.step(
                theta, w, p_dBm, H_d, G, H_r
            )
            ep_ret += float(r)

            # 计算当前时隙的平均功率（dBm）
            if "power_W" in info:
                pW = np.asarray(info["power_W"])
            else:
                pW = dbm_to_watt(p_dBm)
            p_avg_dbm_per_slot[t] = watt_to_dbm(np.mean(pW))  # 每个时隙的平均功率

            # 打印进度
            if (t + 1) % verbose_every == 0 or t == 0 or done:
                print(
                    f"V={V} | [{t+1:4d}/{T}] "
                    f"平均功率={np.mean(p_avg_dbm_per_slot[:t+1]):.2f} dBm | "
                    f"平均队列={np.mean(q_avg_per_slot[:t+1]):.2f}"
                )

            if done:
                # 截断实际运行的时隙数
                p_avg_dbm_per_slot = p_avg_dbm_per_slot[:t+1]
                q_avg_per_slot = q_avg_per_slot[:t+1]
                break

        # 存储当前V值的结果
        results[V] = {
            "p_avg_dbm_per_slot": p_avg_dbm_per_slot,
            "q_avg_per_slot": q_avg_per_slot,
            "ep_ret": ep_ret
        }
        print(f"===== V = {V} 仿真结束 =====")

    return results


# ============================================================
# 3) 绘图函数：绘制不同V值下的平均功率和队列对比图
# ============================================================
def plot_v_comparison(results, V_list):
    """
    绘制两个子图：
    - 上子图：不同V值的每个时隙平均功率（dBm）对比
    - 下子图：不同V值的每个时隙平均队列长度对比
    """
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文
    plt.rcParams['axes.unicode_minus'] = False    # 支持负号
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # 颜色和标记配置（区分不同V值）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', '<']
    line_styles = ['-', '--', '-.', ':', '-', '--']

    # 上子图：平均功率对比（dBm）
    for idx, V in enumerate(V_list):
        data = results[V]
        slots = range(1, len(data["p_avg_dbm_per_slot"]) + 1)
        ax1.plot(
            slots, data["p_avg_dbm_per_slot"],
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            markersize=3,
            linestyle=line_styles[idx % len(line_styles)],
            linewidth=1.5,
            label=f'V={V}'
        )
    ax1.set_ylabel('每个时隙平均发射功率 (dBm)', fontsize=12)
    ax1.set_title('不同V值下的平均功率对比', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=10)
    # 添加14dBm参考线（如需）
    ax1.axhline(y=14, color='red', linewidth=1.2, linestyle='-.', label='14 dBm 参考线')
    ax1.legend(loc='upper right', fontsize=10)

    # 下子图：平均队列对比
    for idx, V in enumerate(V_list):
        data = results[V]
        slots = range(1, len(data["q_avg_per_slot"]) + 1)
        ax2.plot(
            slots, data["q_avg_per_slot"],
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            markersize=3,
            linestyle=line_styles[idx % len(line_styles)],
            linewidth=1.5,
            label=f'V={V}'
        )
    ax2.set_xlabel('时隙 (Time Slot)', fontsize=12)
    ax2.set_ylabel('每个时隙平均队列长度', fontsize=12)
    ax2.set_title('不同V值下的平均队列对比', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=10)

    # 调整布局
    plt.tight_layout()
    plt.show()

    # 额外：绘制V值与最终性能的关系（总结图）
    fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 5))
    V_log = np.log10(V_list)  # 对数坐标更易观察
    final_p_avg = [np.mean(results[V]["p_avg_dbm_per_slot"][-50:]) for V in V_list]  # 最后50时隙平均功率
    final_q_avg = [np.mean(results[V]["q_avg_per_slot"][-50:]) for V in V_list]     # 最后50时隙平均队列

    ax3.plot(V_log, final_p_avg, 'o-', linewidth=2, color='#ff7f0e')
    ax3.set_xlabel('log10(V)', fontsize=12)
    ax3.set_ylabel('最终平均功率 (dBm)', fontsize=12)
    ax3.set_title('V值对最终平均功率的影响', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    ax4.plot(V_log, final_q_avg, 's-', linewidth=2, color='#2ca02c')
    ax4.set_xlabel('log10(V)', fontsize=12)
    ax4.set_ylabel('最终平均队列长度', fontsize=12)
    ax4.set_title('V值对最终平均队列的影响', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ============================================================
# 4) Main：主函数入口
# ============================================================
def main():
    try:
        from Parameters import Args
        from Env.environment import Env
    except ImportError:
        print("警告：无法导入 Parameters 或 Env.environment，程序无法运行完整仿真")
        return

    # 配置仿真参数
    args = Args()
    env = Env(args)

    # 定义待对比的V值（可根据需求调整，覆盖不同量级）
    V_list = [1e8, 1e9, 1e10, 1e11]  # 从小到大，观察功率-队列权衡

    # 运行不同V值的对比仿真
    results = run_v_comparison(env, V_list=V_list, outer_max_iters=15, verbose_every=50)

    # 绘制对比图
    plot_v_comparison(results, V_list=V_list)

    # 打印最终统计结果
    print("\n========== 不同V值最终性能统计 ==========")
    for V in V_list:
        data = results[V]
        final_p = np.mean(data["p_avg_dbm_per_slot"][-50:])  # 最后50时隙平均功率
        final_q = np.mean(data["q_avg_per_slot"][-50:])     # 最后50时隙平均队列
        print(f"V={V}: 最终平均功率={final_p:.2f} dBm | 最终平均队列={final_q:.2f}")


if __name__ == "__main__":
    main()