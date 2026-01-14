import torch
import numpy as np
from Parameters import Args


class OnPolicyBuffer:
    def __init__(self, state_dim, obs_dim, K, act_dim, size, device):
        self.device = torch.device(device)
        self.max_size = size
        self.ptr = 0
        self.full = False

        self.s = np.zeros((size, state_dim), np.float32)
        self.o = np.zeros((size, K, obs_dim), np.float32)
        self.u = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros(size, np.float32)
        self.d = np.zeros(size, np.float32)
        self.logp = np.zeros(size, np.float32)
        self.v = np.zeros(size, np.float32)

        self.adv = np.zeros(size, np.float32)
        self.ret = np.zeros(size, np.float32)

    def add(self, s, o, u, r, d, logp, v):
        self.s[self.ptr] = s
        self.o[self.ptr] = o
        self.u[self.ptr] = u
        self.r[self.ptr] = r
        self.d[self.ptr] = d
        self.logp[self.ptr] = logp
        self.v[self.ptr] = v

        self.ptr += 1
        if self.ptr >= self.max_size:
            self.full = True
            self.ptr = 0

    @property
    def size(self):
        return self.max_size if self.full else self.ptr

    def compute_gae(self, last_v, gamma=0.99, lam=0.95):
        n = self.size
        gae = 0.0
        for t in reversed(range(n)):
            nonterminal = 1.0 - self.d[t]
            v_next = last_v if t == n - 1 else self.v[t + 1]
            delta = self.r[t] + gamma * nonterminal * v_next - self.v[t]
            gae = delta + gamma * lam * nonterminal * gae
            self.adv[t] = gae
        self.ret[:n] = self.adv[:n] + self.v[:n]
        self.adv[:n] = (self.adv[:n] - self.adv[:n].mean()) / (self.adv[:n].std() + 1e-8)

    def get(self):
        n = self.size
        return dict(
            s=torch.tensor(self.s[:n], device=self.device),
            o=torch.tensor(self.o[:n], device=self.device),
            u=torch.tensor(self.u[:n], device=self.device),
            logp=torch.tensor(self.logp[:n], device=self.device),
            adv=torch.tensor(self.adv[:n], device=self.device),
            ret=torch.tensor(self.ret[:n], device=self.device),
        )

    def reset(self):
        self.ptr = 0
        self.full = False