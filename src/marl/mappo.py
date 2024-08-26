"""MAPPO trainer (Yu et al., 2022).

Centralised training with decentralised execution: each agent shares the
same actor parameters (parameter sharing variant), but the critic takes
the global state.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from marl.envs.cooperative_navigation import CooperativeNavigation
from marl.networks import Actor, CentralCritic

log = logging.getLogger(__name__)

try:
    import wandb
    _WANDB = True
except ImportError:  # pragma: no cover
    _WANDB = False


@dataclass
class MAPPOConfig:
    n_agents: int = 3
    rollout_length: int = 128
    epochs: int = 4
    minibatches: int = 4
    clip_ratio: float = 0.2
    gamma: float = 0.95
    gae_lambda: float = 0.95
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_updates: int = 50
    seed: int = 20260514
    device: str = "cpu"
    hidden: int = 64
    log_every: int = 10
    checkpoint_dir: str = "checkpoints"
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "mappo-coop-nav"
    wandb_project: str = "mappo-coop-nav"
    env_kwargs: dict = field(default_factory=dict)


def _compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                 gamma: float, lam: float, bootstrap: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    next_v = bootstrap
    for t in range(T - 1, -1, -1):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * mask - values[t]
        last_gae = delta + gamma * lam * mask * last_gae
        adv[t] = last_gae
        next_v = values[t]
    returns = adv + values
    return adv, returns


class MAPPO:
    def __init__(self, env: CooperativeNavigation, cfg: MAPPOConfig):
        self.env = env
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.device = torch.device(cfg.device)
        self.actor = Actor(env.obs_dim, env.action_dim, cfg.hidden).to(self.device)
        self.critic = CentralCritic(env.state_dim, cfg.hidden).to(self.device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

    @torch.no_grad()
    def rollout(self) -> dict[str, np.ndarray]:
        cfg = self.cfg
        T = cfg.rollout_length
        N = cfg.n_agents

        obs_buf = np.zeros((T, N, self.env.obs_dim), dtype=np.float32)
        state_buf = np.zeros((T, self.env.state_dim), dtype=np.float32)
        act_buf = np.zeros((T, N), dtype=np.int64)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        rew_buf = np.zeros((T,), dtype=np.float32)
        done_buf = np.zeros((T,), dtype=np.float32)
        val_buf = np.zeros((T,), dtype=np.float32)

        result = self.env.reset()
        ep_returns: list[float] = []
        ep_return = 0.0

        for t in range(T):
            obs_t = torch.from_numpy(result.obs).to(self.device)
            state_t = torch.from_numpy(result.state).to(self.device)
            actions, logp = self.actor.act(obs_t)
            value = self.critic(state_t.unsqueeze(0)).item()

            obs_buf[t] = result.obs
            state_buf[t] = result.state
            act_buf[t] = actions.cpu().numpy()
            logp_buf[t] = logp.cpu().numpy()
            val_buf[t] = value

            result = self.env.step(actions.cpu().numpy())
            rew_buf[t] = result.reward
            done_buf[t] = float(result.done)
            ep_return += result.reward
            if result.done:
                ep_returns.append(ep_return)
                ep_return = 0.0
                result = self.env.reset()

        bootstrap = self.critic(
            torch.from_numpy(result.state).to(self.device).unsqueeze(0)
        ).item()
        adv, returns = _compute_gae(rew_buf, val_buf, done_buf,
                                    self.cfg.gamma, self.cfg.gae_lambda,
                                    bootstrap)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {
            "obs": obs_buf, "state": state_buf, "act": act_buf,
            "logp": logp_buf, "rew": rew_buf, "val": val_buf,
            "adv": adv, "ret": returns,
            "ep_returns": np.array(ep_returns, dtype=np.float32),
        }

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        cfg = self.cfg
        T = cfg.rollout_length

        obs = torch.from_numpy(batch["obs"]).to(self.device).reshape(T * cfg.n_agents, -1)
        state = torch.from_numpy(batch["state"]).to(self.device)
        act = torch.from_numpy(batch["act"]).to(self.device).reshape(T * cfg.n_agents)
        logp_old = torch.from_numpy(batch["logp"]).to(self.device).reshape(T * cfg.n_agents)
        adv = torch.from_numpy(batch["adv"]).to(self.device).repeat_interleave(cfg.n_agents)
        ret = torch.from_numpy(batch["ret"]).to(self.device)

        idx_all = np.arange(T * cfg.n_agents)
        mb_size = max(1, (T * cfg.n_agents) // cfg.minibatches)

        sum_actor = sum_critic = sum_ent = 0.0
        n_actor_steps = 0
        for _ in range(cfg.epochs):
            np.random.shuffle(idx_all)
            for s in range(0, len(idx_all), mb_size):
                mb = idx_all[s: s + mb_size]
                mb_t = torch.from_numpy(mb).to(self.device)
                dist = self.actor(obs[mb_t])
                logp = dist.log_prob(act[mb_t])
                ratio = (logp - logp_old[mb_t]).exp()
                surr1 = ratio * adv[mb_t]
                surr2 = torch.clamp(ratio, 1 - cfg.clip_ratio,
                                    1 + cfg.clip_ratio) * adv[mb_t]
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = dist.entropy().mean()

                self.opt_actor.zero_grad()
                (actor_loss - cfg.entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.opt_actor.step()
                sum_actor += float(actor_loss.detach().cpu())
                sum_ent += float(entropy.detach().cpu())
                n_actor_steps += 1

            v_pred = self.critic(state)
            critic_loss = F.mse_loss(v_pred, ret)
            self.opt_critic.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
            self.opt_critic.step()
            sum_critic += float(critic_loss.detach().cpu())

        return {
            "actor_loss": sum_actor / max(n_actor_steps, 1),
            "critic_loss": sum_critic / cfg.epochs,
            "entropy": sum_ent / max(n_actor_steps, 1),
        }

    def train(self) -> dict[str, float]:
        cfg = self.cfg
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        mlflow.set_experiment(cfg.mlflow_experiment)
        run_name = f"mappo-{int(time.time())}"
        wb = None
        if _WANDB and os.environ.get("WANDB_MODE") != "disabled":
            wb = wandb.init(project=cfg.wandb_project, name=run_name,
                            config=cfg.__dict__, reinit=True)
        Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        last_return = float("-inf")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: v for k, v in cfg.__dict__.items()
                               if not isinstance(v, dict)})
            for u in range(cfg.n_updates):
                batch = self.rollout()
                stats = self.update(batch)
                ep_mean = (float(batch["ep_returns"].mean())
                           if len(batch["ep_returns"]) else 0.0)
                row = {**stats, "episode_return_mean": ep_mean,
                       "rollout_reward_sum": float(batch["rew"].sum())}
                mlflow.log_metrics(row, step=u)
                if wb is not None:
                    wb.log(row, step=u)
                if u % cfg.log_every == 0:
                    log.info("u=%03d ep_return=%.2f actor=%.4f critic=%.4f",
                             u, ep_mean, stats["actor_loss"], stats["critic_loss"])
                last_return = ep_mean

            torch.save({"actor": self.actor.state_dict(),
                        "critic": self.critic.state_dict()},
                       Path(cfg.checkpoint_dir) / "final.pt")
            mlflow.log_artifact(str(Path(cfg.checkpoint_dir) / "final.pt"))

        if wb is not None:
            wb.finish()
        return {"final_episode_return_mean": float(last_return)}
