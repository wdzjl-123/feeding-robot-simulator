from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class BcMlp(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        hidden_sizes: tuple[int, ...] = (256, 256),
        act_limit: float = 1.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = int(obs_dim)
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, int(h)))
            layers.append(nn.ReLU())
            in_dim = int(h)
        layers.append(nn.Linear(in_dim, int(act_dim)))
        self.net = nn.Sequential(*layers)
        self.act_limit = float(act_limit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:  # noqa: D401
        """Return bounded actions in [-act_limit, act_limit]."""
        x = self.net(obs)
        return torch.tanh(x) * self.act_limit


@dataclass
class ObsNorm:
    mean: torch.Tensor  # (obs_dim,)
    std: torch.Tensor  # (obs_dim,)

    def to(self, device: torch.device | str) -> "ObsNorm":
        return ObsNorm(mean=self.mean.to(device), std=self.std.to(device))

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        # Be robust to caller moving `obs` across devices (CPU/GPU).
        mean = self.mean if self.mean.device == obs.device else self.mean.to(device=obs.device)
        std = self.std if self.std.device == obs.device else self.std.to(device=obs.device)
        return (obs - mean) / std


def compute_obs_norm(obs: torch.Tensor, eps: float = 1.0e-6) -> ObsNorm:
    mean = obs.mean(dim=0)
    std = obs.std(dim=0, unbiased=False)
    std = torch.clamp(std, min=float(eps))
    return ObsNorm(mean=mean, std=std)
