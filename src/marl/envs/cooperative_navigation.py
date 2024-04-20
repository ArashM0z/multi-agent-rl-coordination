"""Cooperative navigation environment (MPE-inspired, no dependencies).

N agents, N landmarks. Each step every agent picks a discrete action from
{stay, left, right, down, up}. The shared team reward is the negative sum
of pairwise distances from each landmark to its nearest agent, plus a
small collision penalty.

Observation per agent: its own (x, y), each other agent's relative (x, y),
and each landmark's relative (x, y). The global state used by the critic
is the concatenation of all agents' absolute positions and all landmark
absolute positions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_ACTIONS = np.array(
    [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)],
    dtype=np.float32,
)


@dataclass
class StepResult:
    obs: np.ndarray  # (n_agents, obs_dim)
    state: np.ndarray  # (state_dim,) global state for the critic
    reward: float
    done: bool
    info: dict


class CooperativeNavigation:
    def __init__(self, n_agents: int = 3, world_size: float = 2.0,
                 max_steps: int = 25, step_size: float = 0.1,
                 collision_radius: float = 0.15,
                 collision_penalty: float = 0.5, seed: int = 0):
        self.n_agents = n_agents
        self.world_size = world_size
        self.max_steps = max_steps
        self.step_size = step_size
        self.collision_radius = collision_radius
        self.collision_penalty = collision_penalty
        self.action_dim = len(_ACTIONS)
        self.obs_dim = 2 + 2 * (n_agents - 1) + 2 * n_agents
        self.state_dim = 2 * n_agents + 2 * n_agents
        self.rng = np.random.default_rng(seed)
        self._step = 0
        self.agent_pos: np.ndarray | None = None
        self.landmark_pos: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> StepResult:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.agent_pos = self.rng.uniform(
            -self.world_size, self.world_size, size=(self.n_agents, 2)
        ).astype(np.float32)
        self.landmark_pos = self.rng.uniform(
            -self.world_size, self.world_size, size=(self.n_agents, 2)
        ).astype(np.float32)
        self._step = 0
        return StepResult(self._obs(), self._state(), 0.0, False, {})

    def _obs(self) -> np.ndarray:
        obs = np.empty((self.n_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.n_agents):
            row = [self.agent_pos[i]]
            for j in range(self.n_agents):
                if j != i:
                    row.append(self.agent_pos[j] - self.agent_pos[i])
            for lm in self.landmark_pos:
                row.append(lm - self.agent_pos[i])
            obs[i] = np.concatenate(row)
        return obs

    def _state(self) -> np.ndarray:
        return np.concatenate([
            self.agent_pos.ravel(),
            self.landmark_pos.ravel(),
        ]).astype(np.float32)

    def step(self, actions: np.ndarray) -> StepResult:
        if actions.shape != (self.n_agents,):
            raise ValueError(f"expected actions of shape ({self.n_agents},)")
        deltas = _ACTIONS[actions] * self.step_size
        self.agent_pos = np.clip(self.agent_pos + deltas,
                                 -self.world_size, self.world_size)

        nearest = np.linalg.norm(
            self.landmark_pos[:, None] - self.agent_pos[None, :], axis=-1,
        ).min(axis=-1)
        reward = -float(nearest.sum())

        # collision penalty
        pairwise = np.linalg.norm(
            self.agent_pos[:, None] - self.agent_pos[None, :], axis=-1,
        )
        np.fill_diagonal(pairwise, np.inf)
        n_collisions = int(((pairwise < self.collision_radius)).sum() // 2)
        reward -= n_collisions * self.collision_penalty

        self._step += 1
        done = self._step >= self.max_steps
        return StepResult(self._obs(), self._state(), reward, done,
                          {"collisions": n_collisions})
