"""Actor and centralised critic for MAPPO."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(sizes: list[int], activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Decentralised policy: π(a | o)."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.net = _mlp([obs_dim, hidden, hidden, action_dim])

    def forward(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.net(obs)
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(obs)
        action = dist.sample()
        return action, dist.log_prob(action)


class CentralCritic(nn.Module):
    """Centralised value function V(s)."""

    def __init__(self, state_dim: int, hidden: int = 64):
        super().__init__()
        self.net = _mlp([state_dim, hidden, hidden, 1])

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
