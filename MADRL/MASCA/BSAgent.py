import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from MADRL.tools import orthogonal_init, gaussian_logprob


class BSActor(nn.Module):
    """
    Raw Gaussian u in R^{K*N_t}
    Executed beam w: reshape (B,K,N_t) then normalize per user -> flatten back.
    Logprob: gaussian logprob on u (normalization Jacobian omitted).
    """
    def __init__(self, state_dim, N_t, K, hidden=512, log_std_init=-0.5):
        super().__init__()
        self.N_t = int(N_t)
        self.K = int(K)
        self.dim = self.K * self.N_t

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LeakyReLU(),
            nn.Linear(hidden, hidden), nn.LeakyReLU(),
            nn.Linear(hidden, 256), nn.LeakyReLU(),
        )
        self.mu = nn.Linear(256, self.dim)
        self.log_std = nn.Parameter(torch.ones(self.dim) * log_std_init)

        self.apply(lambda m: orthogonal_init(m, gain=np.sqrt(2)))
        orthogonal_init(self.mu, gain=0.01)

    def forward(self, s):
        h = self.net(s)
        mu = self.mu(h)
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std

    def sample(self, s, deterministic=False):
        mu, std = self(s)
        u = mu if deterministic else (mu + std * torch.randn_like(mu))
        logp = gaussian_logprob(u, mu, std)

        w = u.view(-1, self.K, self.N_t)
        w = F.normalize(w, p=2, dim=-1)  # per-user normalize
        a = w.view(-1, self.dim)
        return u, a, logp

    def clamp_std(self, min_log_std=-6.0, max_log_std=1.0):
        with torch.no_grad():
            self.log_std.data.clamp_(min_log_std, max_log_std)