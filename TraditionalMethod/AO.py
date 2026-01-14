import numpy as np
from typing import Dict, Tuple, List


# ====================== 工具函数 ======================
def dbm_to_watt(p_dbm: np.ndarray) -> np.ndarray:
    """dBm 转 瓦（W）
    公式：P(W) = 10^((P(dBm) - 30)/10) / 1000
    """
    p_dbm = np.asarray(p_dbm, dtype=np.float64)
    return 10 ** ((p_dbm - 30) / 10) / 1000


def watt_to_dbm(p_watt: np.ndarray) -> np.ndarray:
    """瓦（W）转 dBm
    公式：P(dBm) = 10*log10(P(W)*1000) + 30
    """
    p_watt = np.asarray(p_watt, dtype=np.float64)
    p_watt = np.clip(p_watt, 1e-12, None)  # 防止log10(0)报错
    return 10 * np.log10(p_watt * 1000) + 30


def unit_modulus(theta: np.ndarray) -> np.ndarray:
    """将复数相位向量归一化到单位模长"""
    return theta / (np.abs(theta) + 1e-12)


def angle_project(z: np.ndarray) -> np.ndarray:
    """将复数向量投影到单位圆上（仅保留相位）"""
    return unit_modulus(z)


def mix_phase(theta1: np.ndarray, theta2: np.ndarray, alpha: float) -> np.ndarray:
    """相位插值：theta = (1-alpha)*theta1 + alpha*theta2（保持单位模）"""
    mixed = (1 - alpha) * theta1 + alpha * theta2
    return unit_modulus(mixed)


# ====================== RIS环境类 ======================
class RISEnv:
    def __init__(
            self,
            K: int = 2,  # 用户数
            M: int = 32,  # RIS反射单元数
            N_t: int = 4,  # 基站发射天线数
            bandwidth: float = 1e6,  # 带宽（Hz）
            tau: float = 0.01,  # 时隙长度（s）
            Pmax_dBm: float = 30,  # 最大发射功率（dBm）
            noise_power_dBm: float = -90,  # 噪声功率（dBm）
            V: float = 1000.0  # 功率惩罚系数（适配W单位）
    ):
        # 系统参数
        self.K = K
        self.M = M
        self.N_t = N_t
        self.B = bandwidth
        self.B_kHz = self.B / 1000  # 带宽（kHz），适配kbps
        self.tau = tau

        # 功率参数
        self.Pmax_dBm = Pmax_dBm
        self.Pmax_W = dbm_to_watt(Pmax_dBm)  # 最大发射功率（W）
        self.noise_dBm = noise_power_dBm
        self.noise_W = dbm_to_watt(noise_power_dBm)  # 噪声功率（W）

        # 惩罚系数
        self.V = V

        # 初始化状态
        self.Q_prev_kbit = np.random.uniform(10, 50, K)  # 队列长度（kbit）
        self.H_d = None  # 基站-用户直接信道 (N_t, K)
        self.G = None  # 基站-RIS信道 (N_t, M)
        self.H_r = None  # RIS-用户信道 (M, K)
        self.reset_channel()  # 初始化信道

    def reset_channel(self) -> None:
        """生成瑞利衰落信道（复高斯分布）"""
        # 基站-用户直接信道
        self.H_d = (np.random.randn(self.N_t, self.K) + 1j * np.random.randn(self.N_t, self.K)) / np.sqrt(2)
        # 基站-RIS信道
        self.G = (np.random.randn(self.N_t, self.M) + 1j * np.random.randn(self.N_t, self.M)) / np.sqrt(2)
        # RIS-用户信道
        self.H_r = (np.random.randn(self.M, self.K) + 1j * np.random.randn(self.M, self.K)) / np.sqrt(2)

    def calculate_effective_channel(self, theta: np.ndarray) -> np.ndarray:
        """计算有效信道：H_eff = H_d + G @ diag(theta) @ H_r
        Args:
            theta: RIS相位向量 (M,) 复数
        Returns:
            H_eff: 有效信道 (N_t, K)
        """
        theta_diag = np.diag(theta)  # (M, M)
        H_eff = self.H_d + self.G @ theta_diag @ self.H_r
        return H_eff

    def calculate_sinr(self, w: np.ndarray, p_W: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """计算各用户SINR
        Args:
            w: 基站波束成形向量 (N_t, K)
            p_W: 发射功率 (K,) W
            theta: RIS相位向量 (M,) 复数
        Returns:
            sinr: 各用户SINR (K,)
        """
        H_eff = self.calculate_effective_channel(theta)  # (N_t, K)
        sinr = np.zeros(self.K)

        for k in range(self.K):
            # 期望信号功率
            h_k = H_eff[:, k:k + 1]  # (N_t, 1)
            w_k = w[:, k:k + 1]  # (N_t, 1)
            sig_power = p_W[k] * np.abs(h_k.conj().T @ w_k) ** 2  # (1,1)

            # 干扰功率
            interf_power = 0.0
            for j in range(self.K):
                if j == k:
                    continue
                h_j = H_eff[:, j:j + 1]
                w_j = w[:, j:j + 1]
                interf_power += p_W[j] * np.abs(h_j.conj().T @ w_j) ** 2

            # 噪声功率（w已归一化，||w||=1）
            noise_power = self.noise_W

            # 计算SINR
            sinr[k] = sig_power / (interf_power + noise_power + 1e-12)

        return sinr

    def step(self, theta: np.ndarray, w: np.ndarray, power_dBm: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """单时隙仿真
        Args:
            theta: RIS相位向量 (M,) 复数
            w: 基站波束成形向量 (N_t, K)
            power_dBm: 发射功率 (K,) dBm
        Returns:
            reward: 即时奖励
            Q_new_kbit: 新队列长度 (K,)
            rates_kbps: 各用户速率 (K,)
        """
        # 功率转换（dBm -> W）
        p_W = dbm_to_watt(power_dBm)
        p_W = np.clip(p_W, 0, self.Pmax_W)  # 功率限幅

        # 计算SINR和速率（kbps）
        sinr = self.calculate_sinr(w, p_W, theta)
        rates_kbps = self.B_kHz * np.log2(1.0 + sinr)

        # 计算时隙服务量（kbit）
        service_kbit = rates_kbps * self.tau

        # 更新队列（假设每个时隙有1kbit新到达）
        arrival_kbit = np.ones(self.K)  # 新到达流量
        Q_new_kbit = np.maximum(self.Q_prev_kbit + arrival_kbit - service_kbit, 0)

        # 计算奖励（kbit² - V×W）
        queue_reward = float(np.sum(self.Q_prev_kbit * service_kbit))
        power_penalty = self.V * float(np.sum(p_W))
        reward = queue_reward - power_penalty

        # 更新状态
        self.Q_prev_kbit = Q_new_kbit

        return reward, Q_new_kbit, rates_kbps


# ====================== AO基线求解器 ======================
class AOBaselineSolver:
    def __init__(
            self,
            env: RISEnv,
            outer_max_iters: int = 20,
            outer_tol: float = 1e-5,
            theta_max_iters: int = 30,
            theta_tol: float = 1e-4,
            theta_mm_eps_eig: float = 1e-9,
            theta_backtrack_steps: int = 10,
            p_max_iters: int = 500,
            p_tol: float = 1e-10,
            p_backtrack_steps: int = 10,
            eps: float = 1e-12
    ):
        self.env = env
        self.K = env.K
        self.M = env.M
        self.N_t = env.N_t

        # 系统参数（复用Env的参数，保证一致性）
        self.noise_W = env.noise_W
        self.tau = env.tau
        self.B = env.B
        self.B_kHz = env.B_kHz
        self.Pmax_W = env.Pmax_W
        self.V = env.V

        # 迭代参数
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

    def _build_ab(self, w: np.ndarray, H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray]:
        """构建a,b矩阵：a_{k,j}=w_k^H h_d,j ; b_{k,j}^H = w_k^H G diag(h_r,j)"""
        K, M = self.K, self.M
        A = np.zeros((K, K), dtype=np.complex128)
        B = np.zeros((K, K, M), dtype=np.complex128)

        wH_G = w.conj().T @ G  # (K,M)
        for k in range(K):
            wk = w[:, k]
            for j in range(K):
                A[k, j] = np.vdot(wk, H_d[:, j])
                B[k, j, :] = wH_G[k, :] * H_r[:, j]
        return A, B

    def _heff(self, theta_c: np.ndarray, H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray) -> np.ndarray:
        """计算有效信道：H_eff = H_d + G @ diag(theta) @ H_r"""
        Theta_diag = np.diag(theta_c)  # (M,1) -> (M,M)
        return H_d + G @ Theta_diag @ H_r  # (N_t,K)

    def _calculate_sinr(self, heff: np.ndarray, w: np.ndarray, p_W: np.ndarray) -> np.ndarray:
        """计算SINR（功率用W，噪声用W）"""
        SINR = np.zeros(self.K, dtype=np.float64)
        p_W = np.clip(p_W, self.eps, None)

        for k in range(self.K):
            wk = w[:, k]
            # 信号功率：W × |h_eff^H w_k|²
            sig = p_W[k] * np.abs(np.vdot(wk, heff[:, k])) ** 2

            # 干扰功率：sum_{j≠k} p_j(W) × |h_eff_j^H w_k|²
            interf = 0.0
            for j in range(self.K):
                if j != k:
                    interf += p_W[j] * np.abs(np.vdot(wk, heff[:, j])) ** 2

            # 噪声功率：W × ||w_k||²（w已归一化，||w_k||=1）
            noise = self.noise_W * (np.linalg.norm(wk) ** 2)

            SINR[k] = sig / (interf + noise + self.eps)
        return SINR

    def _objective_drift_penalty(self, Q_prev_kbit: np.ndarray, theta_c: np.ndarray,
                                 w: np.ndarray, p_W: np.ndarray, H_d: np.ndarray,
                                 G: np.ndarray, H_r: np.ndarray) -> float:
        """时隙目标函数：min V*sum(p_W) - sum(Q_kbit * tau * B_kHz * log2(1+sinr))"""
        heff = self._heff(theta_c, H_d, G, H_r)
        sinr = self._calculate_sinr(heff, w, p_W)

        # 速率：kHz × log2(1+sinr) = kbps
        rates_kbps = self.B_kHz * np.log2(1.0 + sinr)
        # 队列收益：kbit × s × kbps = kbit²
        queue_reward = np.sum(Q_prev_kbit * self.tau * rates_kbps)
        print(Q_prev_kbit)
        # 功率惩罚：V × W
        power_penalty = self.V * np.sum(p_W)

        return float(power_penalty - queue_reward)

    def _update_w_mmse(self, theta_c: np.ndarray, p_W: np.ndarray,
                       H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray) -> np.ndarray:
        """MMSE更新波束成形向量w"""
        heff = self._heff(theta_c, H_d, G, H_r)
        w = np.zeros((self.N_t, self.K), dtype=np.complex128)

        # 预计算h_eff h_eff^H
        heff_heffH = np.zeros((self.K, self.N_t, self.N_t), dtype=np.complex128)
        for k in range(self.K):
            hk = heff[:, k:k + 1]
            heff_heffH[k] = hk @ hk.conj().T

        I = np.eye(self.N_t, dtype=np.complex128)

        for k in range(self.K):
            # 协方差矩阵：噪声(W) + 干扰(W)
            Rk = self.noise_W * I.copy()
            for j in range(self.K):
                if j != k:
                    Rk += p_W[j] * heff_heffH[j]

            # 求解MMSE接收向量
            hk = heff[:, k]
            try:
                wk = np.linalg.solve(Rk + self.eps * I, hk)
            except np.linalg.LinAlgError:
                wk = np.linalg.pinv(Rk + self.eps * I) @ hk

            # 归一化（确保||w||=1）
            wk = wk / (np.linalg.norm(wk) + self.eps)
            w[:, k] = wk

        return w

    def _power_fp_raw(self, theta_c: np.ndarray, w: np.ndarray, Q_prev_kbit: np.ndarray,
                      H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray, p_W_init: np.ndarray = None) -> np.ndarray:
        """功率FP更新（功率用W）"""
        # 初始化功率（W）
        if p_W_init is None:
            p_W = np.ones(self.K, dtype=np.float64) * (0.1 * self.Pmax_W)
        else:
            p_W = np.clip(np.asarray(p_W_init, dtype=np.float64), 0.0, self.Pmax_W)

        # 预计算g矩阵：g[k,j] = |w_k^H h_eff_j|²
        heff = self._heff(theta_c, H_d, G, H_r)
        g = np.zeros((self.K, self.K), dtype=np.float64)
        for k in range(self.K):
            wk = w[:, k]
            for j in range(self.K):
                g[k, j] = np.abs(np.vdot(wk, heff[:, j])) ** 2

        # alpha系数：适配kbit/kbps
        alpha = (np.asarray(Q_prev_kbit, dtype=np.float64) * self.tau * self.B_kHz) / np.log(2.0)

        p_prev = p_W.copy()
        for _ in range(self.p_max_iters):
            # 计算gamma (SINR)
            gamma = np.zeros(self.K, dtype=np.float64)
            for k in range(self.K):
                interf = self.noise_W  # w已归一化，噪声项简化
                for j in range(self.K):
                    if j != k:
                        interf += p_W[j] * g[k, j]
                gamma[k] = (p_W[k] * g[k, k]) / (interf + self.eps)

            beta = gamma.copy()

            # 计算eta
            eta = np.zeros(self.K, dtype=np.float64)
            for k in range(self.K):
                denom = self.noise_W
                for j in range(self.K):
                    denom += p_W[j] * g[k, j]
                eta[k] = np.sqrt(p_W[k] * g[k, k] + self.eps) / (denom + self.eps)

            # 更新功率（W）
            for k in range(self.K):
                numerator = alpha[k] * (1.0 + beta[k]) * eta[k] * np.sqrt(g[k, k] + self.eps)
                denominator = self.V  # V取1e3
                for i in range(self.K):
                    denominator += alpha[i] * (1.0 + beta[i]) * (eta[i] ** 2) * g[i, k]
                p_new = (numerator / (denominator + self.eps)) ** 2
                p_W[k] = np.clip(p_new, 0.0, self.Pmax_W)

            # 收敛判断
            p_change = np.max(np.abs(p_W - p_prev)) / (np.mean(p_prev) + self.eps)
            if p_change < self.p_tol:
                break
            p_prev = p_W.copy()

        return p_W

    def _power_update_with_safeguard(self, theta_c: np.ndarray, w: np.ndarray, Q_prev_kbit: np.ndarray,
                                     H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray,
                                     p_old_W: np.ndarray) -> np.ndarray:
        """功率更新（带回溯保护）"""
        # 计算更新前的目标函数值
        J_old = self._objective_drift_penalty(Q_prev_kbit, theta_c, w, p_old_W, H_d, G, H_r)
        # 尝试更新功率
        p_try_W = self._power_fp_raw(theta_c, w, Q_prev_kbit, H_d, G, H_r, p_W_init=p_old_W)
        J_try = self._objective_drift_penalty(Q_prev_kbit, theta_c, w, p_try_W, H_d, G, H_r)

        # 接受更新（目标函数更小）
        if J_try <= J_old:
            return p_try_W

        # 回溯阻尼
        alpha = 0.5
        for _ in range(self.p_backtrack_steps):
            p_mix_W = (1.0 - alpha) * p_old_W + alpha * p_try_W
            p_mix_W = np.clip(p_mix_W, 0.0, self.Pmax_W)
            J_mix = self._objective_drift_penalty(Q_prev_kbit, theta_c, w, p_mix_W, H_d, G, H_r)
            if J_mix <= J_old:
                return p_mix_W
            alpha *= 0.5

        # 回溯失败，保留原功率
        return p_old_W

    def _theta_bcd_wmmse_safe(self, theta_init: np.ndarray, w: np.ndarray, p_W: np.ndarray,
                              Q_prev_kbit: np.ndarray, H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray) -> Tuple[
        np.ndarray, List[float], List[float]]:
        """Theta更新（BCD-WMMSE + 回溯保护）"""
        K, M = self.K, self.M
        theta = unit_modulus(theta_init.copy())

        # rho系数：适配kbit/kbps
        rho = (np.asarray(Q_prev_kbit, dtype=np.float64) * self.tau * self.B_kHz) / np.log(2.0)
        A, B = self._build_ab(w, H_d, G, H_r)
        w_norm2 = np.array([np.linalg.norm(w[:, k]) ** 2 for k in range(K)], dtype=np.float64)

        wr_trace = []  # 加权速率轨迹
        J_trace = []  # 目标函数轨迹

        # 初始目标函数值
        J_prev = self._objective_drift_penalty(Q_prev_kbit, theta, w, p_W, H_d, G, H_r)

        for it in range(self.theta_max_iters):
            # 计算u_{k,j} = a_{k,j} + b_{k,j}^H theta
            u_kj = np.zeros((K, K), dtype=np.complex128)
            for k in range(K):
                for j in range(K):
                    u_kj[k, j] = A[k, j] + np.dot(B[k, j, :], theta)

            # 计算denom_k和SINR
            denom_k = np.zeros(K, dtype=np.float64)
            sinr = np.zeros(K, dtype=np.float64)
            for k in range(K):
                denom = self.noise_W * w_norm2[k]
                for j in range(K):
                    denom += p_W[j] * (np.abs(u_kj[k, j]) ** 2)
                denom_k[k] = denom
                sig = p_W[k] * (np.abs(u_kj[k, k]) ** 2)
                sinr[k] = sig / (denom - sig + self.eps)

            # 记录加权速率（kbit²）
            wr = float(np.sum(Q_prev_kbit * self.tau * self.B_kHz * np.log2(1.0 + sinr)))
            wr_trace.append(wr)

            # WMMSE辅助变量更新
            eq_u = np.zeros(K, dtype=np.complex128)
            mse_e = np.zeros(K, dtype=np.float64)
            wgt_v = np.zeros(K, dtype=np.float64)
            for k in range(K):
                eq_u[k] = (np.sqrt(p_W[k]) * u_kj[k, k]) / (denom_k[k] + self.eps)
                mse = (np.abs(eq_u[k]) ** 2) * denom_k[k] - 2.0 * np.real(
                    np.conj(eq_u[k]) * np.sqrt(p_W[k]) * u_kj[k, k]) + 1.0
                mse = float(max(mse, self.eps))
                mse_e[k] = mse
                wgt_v[k] = 1.0 / mse

            # 构建QCQP问题：min theta^H C theta + 2 Re(d^H theta)
            C = np.zeros((M, M), dtype=np.complex128)
            d = np.zeros(M, dtype=np.complex128)
            for k in range(K):
                ck_base = rho[k] * wgt_v[k] * (np.abs(eq_u[k]) ** 2)
                # 二次项
                for j in range(K):
                    ckj = ck_base * p_W[j]
                    if ckj <= 0:
                        continue
                    a = A[k, j]
                    bH_row = B[k, j, :]
                    b = np.conj(bH_row)
                    C += ckj * np.outer(b, np.conj(b))
                    d += ckj * (a * b)
                # 线性项
                coef = - rho[k] * wgt_v[k] * (np.conj(eq_u[k]) * np.sqrt(p_W[k]))
                d += coef * np.conj(B[k, k, :])

            C = 0.5 * (C + C.conj().T)  # 对称化

            # MM一步投影
            try:
                lam_max = float(np.max(np.linalg.eigvalsh(C)))
            except np.linalg.LinAlgError:
                lam_max = float(np.max(np.real(np.linalg.eigvals(C))))
            lam_max = max(lam_max, self.theta_mm_eps_eig)
            z = (lam_max * np.eye(M, dtype=np.complex128) - C) @ theta - d
            theta_prop = angle_project(z)

            # 接受/拒绝更新
            J_prop = self._objective_drift_penalty(Q_prev_kbit, theta_prop, w, p_W, H_d, G, H_r)
            if J_prop <= J_prev:
                theta_new = theta_prop
                J_new = J_prop
            else:
                # 回溯
                theta_new = theta
                J_new = J_prev
                alpha = 0.5
                for _ in range(self.theta_backtrack_steps):
                    theta_bt = mix_phase(theta, theta_prop, alpha)
                    J_bt = self._objective_drift_penalty(Q_prev_kbit, theta_bt, w, p_W, H_d, G, H_r)
                    if J_bt <= J_prev:
                        theta_new = theta_bt
                        J_new = J_bt
                        break
                    alpha *= 0.5

            # 记录轨迹
            J_trace.append(J_new)

            # 收敛判断
            rel = np.linalg.norm(theta_new - theta) / (np.linalg.norm(theta) + self.eps)
            theta = theta_new
            if abs(J_prev - J_new) / (abs(J_prev) + 1.0) < self.theta_tol and rel < self.theta_tol:
                break
            J_prev = J_new

        return theta, wr_trace, J_trace

    def solve_slot(self, Q_prev_kbit: np.ndarray, H_d: np.ndarray, G: np.ndarray, H_r: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, List[float]]:
        """主求解函数：单时隙优化theta/w/power"""
        # 队列值格式校验（kbit）
        Q_prev_kbit = np.asarray(Q_prev_kbit, dtype=np.float64).reshape(-1)
        assert Q_prev_kbit.shape == (self.K,), f"队列维度错误，应为({self.K},)，实际为{Q_prev_kbit.shape}"

        # 1. 初始化theta（随机相位）
        theta = np.exp(1j * np.random.uniform(-np.pi, np.pi, self.M))
        theta = unit_modulus(theta)

        # 2. 初始化功率（W）
        p_scale = np.clip(Q_prev_kbit / (np.mean(Q_prev_kbit) + self.eps), 0.1, 2.0)
        p_W = np.ones(self.K, dtype=np.float64) * (0.3 * self.Pmax_W) * p_scale
        p_W = np.clip(p_W, 0.0, self.Pmax_W)

        # 3. 初始化w（MMSE）
        w = self._update_w_mmse(theta, p_W, H_d, G, H_r)

        # 轨迹记录
        ao_outer_trace = []
        theta_wr_trace_last = None
        theta_J_trace_last = None
        p_per_outer_dBm = []
        p_avg_per_outer_dBm = []

        # 初始目标函数值
        J_best = self._objective_drift_penalty(Q_prev_kbit, theta, w, p_W, H_d, G, H_r)

        # 外层迭代（交替优化w/theta/p）
        for outer_iter in range(self.outer_max_iters):
            # 记录当前功率（W -> dBm）
            p_dbm_curr = watt_to_dbm(p_W)
            p_per_outer_dBm.append(p_dbm_curr.copy())
            p_avg_per_outer_dBm.append(float(np.mean(p_dbm_curr)))

            # 保存当前状态
            theta_old = theta.copy()
            w_old = w.copy()
            p_old_W = p_W.copy()
            J_old = J_best

            # 步骤1：更新w
            w_new = self._update_w_mmse(theta, p_W, H_d, G, H_r)

            # 步骤2：更新theta
            theta_new, wr_trace, J_trace = self._theta_bcd_wmmse_safe(
                theta_init=theta, w=w_new, p_W=p_W, Q_prev_kbit=Q_prev_kbit,
                H_d=H_d, G=G, H_r=H_r
            )
            theta_wr_trace_last = wr_trace
            theta_J_trace_last = J_trace

            # 步骤3：更新功率
            p_new_W = self._power_update_with_safeguard(
                theta_new, w_new, Q_prev_kbit, H_d, G, H_r, p_old=p_old_W
            )

            # 计算新目标函数值
            J_new = self._objective_drift_penalty(Q_prev_kbit, theta_new, w_new, p_new_W, H_d, G, H_r)
            ao_outer_trace.append(J_new)

            # 接受/拒绝更新
            if J_new <= J_old:
                theta, w, p_W = theta_new, w_new, p_new_W
                J_best = J_new
            else:
                theta, w, p_W = theta_old, w_old, p_old_W
                J_best = J_old

            # 外层收敛判断
            if outer_iter > 0:
                obj_change = abs(ao_outer_trace[-1] - ao_outer_trace[-2]) / (abs(ao_outer_trace[-2]) + 1.0)
                if obj_change < self.outer_tol:
                    break

        # 输出结果整理
        theta_angle = np.angle(theta).astype(np.float64)  # 相位角度（rad）
        power_dBm = watt_to_dbm(p_W)  # 功率转dBm

        return (
            theta_angle, w, power_dBm,
            ao_outer_trace
        )


# ====================== 测试主函数 ======================
def main():
    # 1. 初始化环境
    env = RISEnv(
        K=2,
        M=32,
        N_t=4,
        bandwidth=1e6,
        tau=0.01,
        Pmax_dBm=30,
        noise_power_dBm=-90,
        V=1000.0  # 适配W单位的惩罚系数
    )

    # 2. 初始化AO求解器
    solver = AOBaselineSolver(env)

    # 3. 多时隙仿真
    num_slots = 100
    rewards = []
    queue_lengths = []
    rates = []

    for slot in range(num_slots):
        # 重置信道（每时隙随机生成新信道）
        env.reset_channel()

        # AO求解器优化theta/w/power
        theta_angle, w, power_dBm, _ = solver.solve_slot(
            Q_prev_kbit=env.Q_prev_kbit,
            H_d=env.H_d,
            G=env.G,
            H_r=env.H_r
        )

        # 将相位角度转回复数
        theta = np.exp(1j * theta_angle)

        # 环境步进，计算奖励和新状态
        reward, Q_new, rate_kbps = env.step(theta, w, power_dBm)

        # 记录结果
        rewards.append(reward)
        queue_lengths.append(Q_new)
        rates.append(rate_kbps)

        # 打印进度
        if (slot + 1) % 10 == 0:
            avg_queue = np.mean(Q_new)
            avg_rate = np.mean(rate_kbps)
            avg_reward = np.mean(rewards[-10:])
            print(f"时隙 {slot + 1:3d} | 平均队列 {avg_queue:.2f} kbit | 平均速率 {avg_rate:.2f} kbps | 平均奖励 {avg_reward:.2f}")

    # 4. 打印最终统计
    print("\n===== 仿真结果统计 =====")
    print(f"平均奖励：{np.mean(rewards):.2f}")
    print(f"平均队列长度：{np.mean(queue_lengths):.2f} kbit")
    print(f"平均速率：{np.mean(rates):.2f} kbps")


if __name__ == "__main__":
    main()