import torch
import numpy as np
import torch.nn as nn
from MADRL.tools import orthogonal_init, gaussian_logprob, tanh_logdet


class PowerActor(nn.Module):
    """
    Squashed Gaussian:
      u -> z=tanh(u) in [-1,1] -> a=(z+1)/2 * Pmax  in [0,Pmax]
    Logprob includes tanh Jacobian.
    """
    def __init__(self, obs_dim, Pmax, hidden=128, log_std_init=-0.5):
        super().__init__()
        self.Pmax = float(Pmax)

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LeakyReLU(),
            nn.Linear(hidden, hidden), nn.LeakyReLU(),
        )
        self.mu = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.tensor([log_std_init], dtype=torch.float32))

        self.apply(lambda m: orthogonal_init(m, gain=np.sqrt(2)))
        orthogonal_init(self.mu, gain=0.01)

    def forward(self, o):
        h = self.net(o)
        mu = self.mu(h)
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std

    def sample(self, o, deterministic=False):
        mu, std = self(o)  # (B,1)
        u = mu if deterministic else (mu + std * torch.randn_like(mu))  # (B,1)
        z = torch.tanh(u)  # (B,1)
        a = (z + 1.0) * 0.5 * self.Pmax  # (B,1)
        logp = gaussian_logprob(u, mu, std) - tanh_logdet(u)  # (B,)
        return u, a, logp

    def clamp_std(self, min_log_std=-6.0, max_log_std=1.0):
        with torch.no_grad():
            self.log_std.data.clamp_(min_log_std, max_log_std)