import numpy as np
import pytest

from marl.envs.cooperative_navigation import CooperativeNavigation


def test_reset_returns_correct_obs_and_state_shapes():
    env = CooperativeNavigation(n_agents=3, seed=0)
    res = env.reset()
    assert res.obs.shape == (3, env.obs_dim)
    assert res.state.shape == (env.state_dim,)


def test_step_advances_and_terminates_at_max_steps():
    env = CooperativeNavigation(n_agents=2, max_steps=5, seed=0)
    env.reset()
    for i in range(4):
        res = env.step(np.zeros(2, dtype=np.int64))
        assert not res.done, f"unexpectedly done at step {i}"
    res = env.step(np.zeros(2, dtype=np.int64))
    assert res.done


def test_reward_is_negative_distance():
    env = CooperativeNavigation(n_agents=1, max_steps=5, seed=42)
    env.reset()
    res = env.step(np.zeros(1, dtype=np.int64))
    assert res.reward <= 0  # negative or zero (negative distance + penalty)


def test_invalid_action_shape_raises():
    env = CooperativeNavigation(n_agents=3)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.zeros(2, dtype=np.int64))


def test_step_does_not_leave_world_bounds():
    env = CooperativeNavigation(n_agents=2, world_size=1.0, step_size=10.0)
    env.reset()
    for _ in range(5):
        env.step(np.array([1, 2], dtype=np.int64))  # move left/right hard
    assert (np.abs(env.agent_pos) <= 1.0 + 1e-5).all()
