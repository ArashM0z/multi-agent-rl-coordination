# Multi-Agent RL Coordination — MAPPO with CTDE

Centralised-training, decentralised-execution PPO (MAPPO, [Yu et al. 2022](https://arxiv.org/abs/2103.01955))
on a self-contained cooperative-navigation environment. Parameter-shared
actor; the centralised critic conditions on the global state.

## What's in the box

- **`CooperativeNavigation`**: N agents, N landmarks on a bounded 2-D world,
  discrete 5-action space (stay/L/R/D/U), team reward = −Σ min-distance(landmark,
  agent) − collision_penalty × n_collisions. Zero external dependencies
  (pure NumPy, no PettingZoo / MPE).
- **Networks**: tanh-MLP `Actor` returning a `Categorical`, tanh-MLP
  `CentralCritic` over the global state.
- **Trainer**: rollout buffer with GAE, clipped surrogate objective with
  entropy bonus, gradient-norm clipping, MLflow + W&B logging, checkpoint
  persistence.

## Quickstart

```bash
pip install -e ".[dev]"
WANDB_MODE=disabled make test
mappo-train --config configs/default.yaml
```

The training run logs `actor_loss`, `critic_loss`, `entropy`,
`episode_return_mean`, `rollout_reward_sum` to MLflow / W&B, and writes a
final `checkpoints/final.pt` containing both actor and critic state dicts.

## Layout

```
src/marl/
├── envs/cooperative_navigation.py  # NumPy-only N-agent navigation env
├── networks.py                     # Actor + CentralCritic MLPs
├── mappo.py                        # MAPPOConfig + trainer + GAE
└── cli.py                          # mappo-train entrypoint
configs/                            # default.yaml
tests/                              # env behaviour, network shapes,
                                    # GAE numerics, end-to-end smoke train
```

## Why parameter sharing?

Cooperative coordination tasks benefit from a *single* policy that
generalises across agents (Yu 2022 §4.1) — it both halves the parameter
count vs. per-agent actors and improves credit assignment by amortising
learning across roles. The critic still sees the global state so it can
evaluate the joint action.
