import numpy as np
import torch.nn as nn
from MADRL.tools import gaussian_logprob, tanh_logdet, orthogonal_init


class ValueCritic(nn.Module):
    def __init__(self, state_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.apply(lambda m: orthogonal_init(m, gain=np.sqrt(2)))

    def forward(self, s):
        return self.net(s).squeeze(-1)