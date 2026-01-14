import numpy as np
from Parameters import Args

args = Args()


class ReplayBuffer:
    def __init__(self, state_dim, obs_dim, K, act_dim, capacity=args.ReplayBufferCapacity):
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.o = np.zeros((capacity, K, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.d = np.zeros((capacity, 1), dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.o2 = np.zeros((capacity, K, obs_dim), dtype=np.float32)

    def add(self, s, o, a, r, d, s2, o2):
        self.s[self.ptr] = s
        self.o[self.ptr] = o
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.d[self.ptr] = d
        self.s2[self.ptr] = s2
        self.o2[self.ptr] = o2

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.s[idx],
            self.o[idx],
            self.a[idx],
            self.r[idx],
            self.d[idx],
            self.s2[idx],
            self.o2[idx],
        )