import numpy as np
from Env.buffer import Buffer
from Parameters import Args
from Env.channel import Channel


class Env:
    def __init__(self, args: Args):
        self.args = args
        self.M = int(args.M)
        self.K = int(args.K)
        self.N_t = int(args.N_t)
        self.bandwidth = float(args.W)      # Hz
        self.tau = float(args.slot_tau)          # s

        # ---- IMPORTANT: internal queue unit = kbit ----
        # args.packet_size is still provided in bits/packet
        self.packet_size_kbit = float(args.packet_size) / 1e3  # kbit/packet

        # arrivals: packets/slot
        if args.arrival_rate is None:
            self.arrival_rate = np.array([3.0] * self.K, dtype=float)
        else:
            self.arrival_rate = np.asarray(args.arrival_rate, dtype=float).reshape(-1)
        assert self.arrival_rate.shape == (self.K,), "arrival_rate 维度必须等于 (K,)"
        print("arrival rate", self.arrival_rate)
        # noise power (W): sigma^2 = W * N0(W/Hz)
        # N0(W/Hz) = 10^(N0_dBmHz/10) * 1e-3
        self.noise_W = self.bandwidth * (10 ** (args.noise_dBmHz / 10)) * 1e-3

        self.Pmax_dBm = float(args.Pmax)
        self.Pmax_W = 10 ** ((self.Pmax_dBm - 30) / 10)

        self.buffer = Buffer(args)      # kbit buffer
        self.channel = Channel(args)

        self.time = 0
        self.maxStep = int(args.maxStep)
        np.random.seed(args.seed)

    # ---------- utils ----------
    @staticmethod
    def dbm_to_watt(p_dbm):
        p_dbm = np.asarray(p_dbm, dtype=float)
        return 10 ** ((p_dbm - 30) / 10)

    # ---------- core PHY ----------
    def calculateSINR(self, theta_mat, w, power_W, H_d, G, H_r):
        """
        Standard SINR:
          hk_eff = h_d,k + G Theta h_r,k
          SINR_k = p_k |hk_eff^H w_k|^2 / ( noise + sum_{j!=k} p_j |hj_eff^H w_k|^2 )
        Units:
          power_W: W
          noise_W: W
        """
        power_W = np.asarray(power_W, dtype=float).reshape(-1)
        assert power_W.shape == (self.K,), "power_W 必须是 (K,)"

        SINR = np.zeros(self.K, dtype=float)

        for k in range(self.K):
            hk_eff = H_d[:, k] + G @ theta_mat @ H_r[:, k]  # (N_t,)
            wk = w[:, k]
            signal = power_W[k] * np.abs(hk_eff.conj().T @ wk) ** 2

            interf = self.noise_W
            for j in range(self.K):
                if j == k:
                    continue
                hj_eff = H_d[:, j] + G @ theta_mat @ H_r[:, j]
                interf += power_W[j] * np.abs(hj_eff.conj().T @ wk) ** 2

            SINR[k] = signal / max(interf, 1e-12)

        return SINR  # (K,)

    def calculateRate_bps(self, theta_mat, w, power_W, H_d, G, H_r):
        SINR = self.calculateSINR(theta_mat, w, power_W, H_d, G, H_r)
        rate_bps = self.bandwidth * np.log2(1.0 + SINR)  # bit/s
        return rate_bps  # (K,)

    def generateChannel(self, flag):
        return self.channel.generate(flag)

    # ---------- state packing (NN feature scaling; uses kbit for buffers) ----------
    def _pack_global_state(self, H_d, G, H_r, Q_kbit, A_kbit):
        scale = np.sqrt(self.noise_W)
        H_dStatus = H_d / scale
        GStatus = G / scale
        H_rStatus = H_r / scale

        channel = np.concatenate(
            (H_dStatus.reshape(1, -1), GStatus.reshape(1, -1), H_rStatus.reshape(1, -1)),
            axis=1
        )
        channelStatus = np.concatenate((np.real(channel), np.imag(channel)), axis=1)

        Q_kbit = np.asarray(Q_kbit, dtype=float).reshape(-1)
        A_kbit = np.asarray(A_kbit, dtype=float).reshape(-1)
        bufferStatus = np.concatenate((Q_kbit, A_kbit), axis=0).reshape(1, -1)

        status = np.concatenate((channelStatus, bufferStatus), axis=1)
        return status  # (1, dim)

    def locaState(self, H_d, G, H_r, Q_kbit, A_kbit):
        Q_kbit = np.asarray(Q_kbit, dtype=float).reshape(-1)
        A_kbit = np.asarray(A_kbit, dtype=float).reshape(-1)

        scale = np.sqrt(self.noise_W)
        H_dStatus = H_d / scale
        GStatus = G / scale
        H_rStatus = H_r / scale

        next_local_state = {}
        for k in range(self.K):
            ch_k = np.concatenate(
                (
                    H_dStatus[:, k].reshape(1, -1),
                    GStatus.reshape(1, -1),
                    H_rStatus[:, k].reshape(1, -1)
                ),
                axis=1
            )
            ch_k = np.concatenate((np.real(ch_k), np.imag(ch_k)), axis=1)

            buf_k = np.array([Q_kbit[k], A_kbit[k]], dtype=float).reshape(1, -1)
            next_local_state[k] = np.concatenate((ch_k, buf_k), axis=1)

        return next_local_state

    # ---------- gym-like API ----------
    def reset(self):
        self.time = 0
        self.buffer.clear()

        H_d, G, H_r = self.generateChannel(True)

        # arrivals: packets/slot -> kbit/slot
        A_packets = np.random.poisson(lam=self.arrival_rate, size=self.K).astype(float)
        A_kbit = (A_packets * self.packet_size_kbit).reshape(-1)

        # update with zero departure (kbit)
        self.buffer.update(A_kbit, np.zeros(self.K, dtype=float))
        Q_kbit = self.buffer.length()

        state = self._pack_global_state(H_d, G, H_r, Q_kbit, A_kbit)
        local_state = self.locaState(H_d, G, H_r, Q_kbit, A_kbit)

        return state, local_state, H_d, G, H_r

    def step(self, theta, w, power_dBm, H_d, G, H_r):
        # Theta
        theta = np.asarray(theta).reshape(-1)
        if theta.shape[0] != self.M:
            raise ValueError(f"theta 必须是长度 M={self.M} 的向量")

        theta_diag = np.exp(1j * theta) if np.isrealobj(theta) else theta
        Theta = np.diag(theta_diag)

        # Power: dBm -> W (clip in dBm domain)
        power_dBm = np.clip(np.asarray(power_dBm, dtype=float).reshape(-1), 0.0, self.Pmax_dBm)
        if power_dBm.shape[0] != self.K:
            raise ValueError(f"power_dBm 必须是长度 {self.K} 的向量")
        power_W = self.dbm_to_watt(power_dBm)

        # PHY rate (bit/s)
        rate_bps = self.calculateRate_bps(Theta, w, power_W, H_d, G, H_r)
        rate_bps = np.asarray(rate_bps, dtype=float).reshape(-1)
        if rate_bps.shape[0] != self.K:
            raise ValueError(f"rate_bps 必须是长度 {self.K} 的向量")

        # service (kbit/slot)
        service_kbit = (self.tau * rate_bps) / 1e3

        # queue (kbit)
        Q_prev_kbit = np.asarray(self.buffer.length(), dtype=float).reshape(-1)
        if Q_prev_kbit.shape[0] != self.K:
            raise ValueError(f"buffer.length() 必须返回长度 {self.K} 的向量")

        departure_kbit = np.minimum(Q_prev_kbit, service_kbit).reshape(-1)
        if departure_kbit.shape[0] != self.K:
            raise ValueError(f"departure_kbit 必须是长度 {self.K} 的向量")

        # time
        self.time += 1
        done = self.time >= self.maxStep

        # new channel
        H_d2, G2, H_r2 = self.generateChannel(True)

        # arrivals (kbit/slot)
        A_packets = np.random.poisson(lam=self.arrival_rate, size=self.K).astype(float)
        A_kbit = (A_packets * self.packet_size_kbit).reshape(-1)

        # queue update (kbit)
        self.buffer.update(A_kbit, departure_kbit)
        Q_kbit = self.buffer.length()

        # reward: queue (kbit) + V * power (W)
        V = float(self.args.V)
        reward = float(np.sum(Q_prev_kbit * service_kbit)) - V * float(np.sum(power_W))
        next_state = self._pack_global_state(H_d2, G2, H_r2, Q_kbit, A_kbit)
        next_local_state = self.locaState(H_d2, G2, H_r2, Q_kbit, A_kbit)

        info = {
            "Q_prev_kbit": Q_prev_kbit,
            "Q_kbit": Q_kbit,
            "A_kbit": A_kbit,
            "departure_kbit": departure_kbit,
            "service_kbit": service_kbit,
            "rate_bps": rate_bps,
            "power_dBm": power_dBm,
            "power_W": power_W,
        }

        return next_state, next_local_state, H_d2, G2, H_r2, reward, done, info
