import os
from pathlib import Path

import numpy as np

os.environ["WANDB_MODE"] = "disabled"

from marl.envs.cooperative_navigation import CooperativeNavigation
from marl.mappo import MAPPO, MAPPOConfig, _compute_gae


def test_gae_returns_match_when_lambda_one_no_dones():
    rewards = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    values = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dones = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    adv, ret = _compute_gae(rewards, values, dones, gamma=1.0, lam=1.0,
                            bootstrap=0.0)
    assert np.allclose(adv, [3.0, 2.0, 1.0])
    assert np.allclose(ret, [3.0, 2.0, 1.0])


def test_rollout_buffers_have_correct_shapes():
    env = CooperativeNavigation(n_agents=2, max_steps=8, seed=0)
    cfg = MAPPOConfig(n_agents=2, rollout_length=16, n_updates=0,
                      epochs=1, minibatches=2, hidden=16)
    trainer = MAPPO(env, cfg)
    batch = trainer.rollout()
    assert batch["obs"].shape == (16, 2, env.obs_dim)
    assert batch["act"].shape == (16, 2)
    assert batch["rew"].shape == (16,)


def test_train_smoke_runs_two_updates(tmp_path: Path):
    env = CooperativeNavigation(n_agents=2, max_steps=8, seed=0)
    cfg = MAPPOConfig(
        n_agents=2, rollout_length=32, n_updates=2, epochs=2, minibatches=2,
        hidden=16, log_every=1,
        checkpoint_dir=str(tmp_path / "ckpt"),
        mlflow_tracking_uri=f"file:{tmp_path / 'mlruns'}",
    )
    out = MAPPO(env, cfg).train()
    assert isinstance(out["final_episode_return_mean"], float)
    assert (tmp_path / "ckpt" / "final.pt").exists()
