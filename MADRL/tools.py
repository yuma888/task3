import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def orthogonal_init(m, gain=1.0):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


LOG_2 = float(np.log(2.0))


def gaussian_logprob(u, mu, std):
    # sum over last dim
    return Normal(mu, std).log_prob(u).sum(dim=-1)


def tanh_logdet(u):
    # sum over last dim
    return (2.0 * (LOG_2 - u - F.softplus(-2.0 * u))).sum(dim=-1)