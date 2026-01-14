import torch
import numpy as np
import torch.nn as nn
from MADRL.tools import orthogonal_init, gaussian_logprob, tanh_logdet


class RISActor(nn.Module):
    """
    Squashed Gaussian:
      u -> a = tanh(u) * pi  in [-pi,pi]^M
    Logprob includes tanh Jacobian.
    """
    def __init__(self, state_dim, M, hidden=512, log_std_init=-0.5):
        super().__init__()
        self.M = int(M)

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LeakyReLU(),
            nn.Linear(hidden, hidden), nn.LeakyReLU(),
            nn.Linear(hidden, 256), nn.LeakyReLU(),
        )
        self.mu = nn.Linear(256, self.M)
        self.log_std = nn.Parameter(torch.ones(self.M) * log_std_init)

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
        a = torch.tanh(u) * np.pi
        logp = gaussian_logprob(u, mu, std) - tanh_logdet(u)
        return u, a, logp

    def clamp_std(self, min_log_std=-6.0, max_log_std=1.0):
        with torch.no_grad():
            self.log_std.data.clamp_(min_log_std, max_log_std)