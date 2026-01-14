import numpy as np
from Parameters import Args


class Buffer:
    """
    Buffer internal unit: kbit
    - update(arrival_kbit, departure_kbit): both must be shape (K,)
    - length(): returns Q_kbit, shape (K,)
    """
    def __init__(self, args: Args):
        self.K = int(args.K)
        self.Q_kbit = np.zeros(self.K, dtype=float)

    def clear(self):
        self.Q_kbit[:] = 0.0

    def length(self):
        # ALWAYS return (K,)
        return np.asarray(self.Q_kbit, dtype=float).reshape(-1)

    def update(self, arrival_kbit, departure_kbit):
        arrival_kbit = np.asarray(arrival_kbit, dtype=float).reshape(-1)
        departure_kbit = np.asarray(departure_kbit, dtype=float).reshape(-1)

        if arrival_kbit.shape != (self.K,) or departure_kbit.shape != (self.K,):
            raise ValueError(f"arrival/departure 需为长度 {self.K} 的向量")

        # departure cannot be negative; cannot exceed current queue
        departure_kbit = np.clip(departure_kbit, 0.0, None)
        departure_kbit = np.minimum(departure_kbit, self.Q_kbit)

        # arrival cannot be negative
        arrival_kbit = np.clip(arrival_kbit, 0.0, None)

        # Q[t+1] = max(Q[t] - dep, 0) + arr
        self.Q_kbit = np.maximum(self.Q_kbit - departure_kbit, 0.0) + arrival_kbit
