import torch
import numpy as np
import torch.nn as nn
from MADRL.tools import orthogonal_init


class QCritic(nn.Module):
    def __init__(self, state_dim, act_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.apply(lambda m: orthogonal_init(m, gain=np.sqrt(2)))

    def forward(self, s, a):
        x = torch.cat([s, a], dim=-1)
        return self.net(x).squeeze(-1)