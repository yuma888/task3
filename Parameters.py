import torch
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Args:
    # ================= 系统设置 =================
    K: int = 3              # 用户数目
    N_t: int = 4            # 基站天线数目
    M_x: int = 8            # RIS 纵向单元
    M_y: int = 8            # RIS 横向单元
    M: int = 64             # RIS 反射单元数（= M_x * M_y）

    W: float = 10e6         # 带宽 10 MHz
    noise_dBmHz: float = -174  # 噪声功率谱密度 (dBm/Hz)
    slot_tau: float = 1e-3  # 时隙长度 1 ms

    arrival_rate: np.ndarray = field(
        default_factory=lambda: np.array([4.0, 4.0, 4.0], dtype=float)
    )
    packet_size: float = 1024.0
    Pmax: float = 30.0
    maxStep: int = 200
    seed: int = 1
    V: float = 200           # Lyapunov 因子  # 正常10

    # ================= MASAC 超参数 =================
    gamma: float = 0.99
    soft_tau: float = 0.01
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    alpha: float = 0.05
    alpha_decay: float = 0.9995
    alpha_min: float = 0.001
    grad_clip: float = 10.0
    batch_size: int = 256
    total_steps: int = 50000    # 总训练步数
    warmup_steps: int = 5000    # 预热阶段
    ReplayBufferCapacity: int = 100000
    total_episodes: int = 200




    # ===== PPO / MAPPO =====
    ppo_iters = 10  # 每个 rollout 更新多少次
    clip_eps: float = 0.2  # PPO clip epsilon
    ent_coef: float = 0.01  # entropy 正则系数
    vf_coef: float = 0.5  # value loss 权重


    # ================= 训练设置 =================
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    state_dim = (N_t * M + N_t * K + K * M) * 2 +  K * 2
    obs_dim = (N_t * M + N_t + M) * 2 + 2
    act_dim = K * N_t + M + K

