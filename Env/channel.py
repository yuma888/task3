import numpy as np
from Parameters import Args


class Channel:
    def __init__(self, args: Args):
        self.M = args.M            # RIS反射单元数目
        self.M_x = args.M_x        # RIS横列反射单元数目
        self.M_y = args.M_y        # RIS纵列反射单元数目
        assert self.M == self.M_x * self.M_y, "Error: M must equal M_x * M_y"

        self.K = args.K            # 用户数目
        self.N_t = args.N_t        # 基站天线数目
        # Geometry
        self.userCenter = np.array([100, 100, 0], dtype=float)   # 用户中心位置
        self.userDiameter = 10.0                                 # 用户半径
        self.bsLocation = np.array([100, 0, 5], dtype=float)     # 基站位置
        self.risLocation = np.array([0, 100, 5], dtype=float)    # RIS位置

        # Array normals
        self.vectorBS = np.array([0, 1, 0], dtype=float)         # 基站归一化向量
        self.vectorRIS = np.array([1, 0, 0], dtype=float)        # RIS归一化向量

        self.userLocation = np.zeros((self.K, 3), dtype=float)   # 用户位置

    def user_location(self):
        theta = 2 * np.pi * np.random.random(self.K)
        rr = self.userDiameter * np.sqrt(np.random.random(self.K))  # random()生成[0,1)的均匀数，开平方后映射到半径，保证面积均匀
        x = self.userCenter[0] + rr * np.sin(theta)
        y = self.userCenter[1] + rr * np.cos(theta)
        z = self.userCenter[2] + np.zeros_like(theta)
        self.userLocation = np.column_stack((x, y, z))  # 拼接坐标矩阵

    @staticmethod
    def distance(location1, location2):  # 计算距离
        location1 = np.asarray(location1, dtype=float)
        location2 = np.asarray(location2, dtype=float)
        if location1.ndim == 1 and location2.ndim == 1:
            return np.linalg.norm(location1 - location2)
        else:
            return np.linalg.norm(location1 - location2, axis=1)

    def ULA(self, position1, position2):  # 信号从position2指向position1
        direction = np.asarray(position1) - np.asarray(position2)
        denom = (np.linalg.norm(direction) * np.linalg.norm(self.vectorBS))
        denom = max(denom, 1e-12)
        theta = np.arccos(np.clip(np.dot(direction, self.vectorBS) / denom, -1.0, 1.0))  # 计算夹角
        return np.exp(1j * np.sin(theta) * np.pi * np.arange(self.N_t))

    def UPA(self, position1, position2):  # 信号从position2指向position1
        direction = np.asarray(position1) - np.asarray(position2)
        norm = max(np.linalg.norm(direction), 1e-12)
        theta = np.arctan2(direction[1], direction[0])   # azimuth
        phi = np.arccos(np.clip(direction[2] / norm, -1.0, 1.0))  # elevation

        x_response = np.exp(1j * np.sin(phi) * np.cos(theta) * np.pi * np.arange(self.M_x))
        y_response = np.exp(1j * np.sin(phi) * np.sin(theta) * np.pi * np.arange(self.M_y))
        return np.kron(x_response, y_response)

    def h_d_channel(self, flag: bool):  # 直射信道
        # Rayleigh
        pl_dB = -30              # 参考距离处增益 dB
        pl = 10 ** (pl_dB / 10)  # 参考距离处增益 倍数
        ple = 3.8                #
        if flag:     # 用户位置在这里生成
            self.user_location()
        dis = self.distance(self.userLocation, self.bsLocation)  # (K,)
        p_loss = np.sqrt(pl * (dis ** (-ple)))
        H_d = (1 / np.sqrt(2)) * (np.random.randn(self.N_t, self.K) + 1j * np.random.randn(self.N_t, self.K))
        for k in range(self.K):
            H_d[:, k] *= p_loss[k]
        return H_d

    def G_channel(self):
        """
        RIS -> BS channel
        Output:
            G : (N_t, M) complex channel matrix
                received at BS from RIS
        """
        pl_dB = -30  # reference pathloss (dB)
        pl = 10 ** (pl_dB / 10)  # 1) Large-scale path loss
        ple = 2.2  # path-loss exponent (LoS-dominant)

        dis = self.distance(self.risLocation, self.bsLocation)  # scalar
        p_loss = np.sqrt(pl * (dis ** (-ple)))
        K_dB = 4
        K = 10 ** (K_dB / 10)  # 2) Rician K-factor
        a_bs = self.ULA(self.bsLocation, self.risLocation).reshape(-1, 1)    # BS ULA response (N_t x 1)
        a_ris = self.UPA(self.bsLocation, self.risLocation).reshape(-1, 1)   # RIS UPA response (M x 1)
        G_los = np.sqrt(K / (K + 1)) * (a_bs @ a_ris.conj().T)   # RIS -> BS LoS channel: (N_t x M)
        G_nlos = np.sqrt(1 / (K + 1)) * (1 / np.sqrt(2)) * (
                np.random.randn(self.N_t, self.M) +
                1j * np.random.randn(self.N_t, self.M)
        )     # NLoS component (Rayleigh)
        G = p_loss * (G_los + G_nlos)  # Full channel
        return G   # (N_t, M)

    def H_ur_channel(self):
        """
        UE -> RIS channel
        Return:
            H_ur : (M, K) complex channel matrix
                   column k is the channel from UE k to RIS
                   y_RIS = H_ur x_UE
        """
        pl_dB = -30
        pl = 10 ** (pl_dB / 10)  # 大尺度
        ple = 2.4
        dis = self.distance(self.userLocation, self.risLocation)  # (K,)
        p_loss = np.sqrt(pl * (dis ** (-ple)))
        K_dB = 5
        Kfac = 10 ** (K_dB / 10)  # Rician K-factor

        los = np.zeros((self.M, self.K), dtype=complex)
        for k in range(self.K):
            a_ris = self.UPA(self.risLocation, self.userLocation[k])  # (M,)
            los[:, k] = np.sqrt(Kfac / (Kfac + 1)) * a_ris   # LOS

        nlos = np.sqrt(1 / (Kfac + 1)) * (1 / np.sqrt(2)) * (
                np.random.randn(self.M, self.K) +
                1j * np.random.randn(self.M, self.K)
        )  # NLoS component

        H_ur = np.zeros((self.M, self.K), dtype=complex)
        for k in range(self.K):
            H_ur[:, k] = p_loss[k] * (los[:, k] + nlos[:, k])   # Full channel
        return H_ur  # (M, K) complex channel matrix

    def generate(self, flag: bool):
        H_d = self.h_d_channel(flag)   # flag为True换位置
        G = self.G_channel()
        H_r = self.H_ur_channel()
        return H_d, G, H_r