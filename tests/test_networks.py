import torch

from marl.networks import Actor, CentralCritic


def test_actor_returns_categorical_distribution_with_correct_logits():
    actor = Actor(obs_dim=6, action_dim=5, hidden=16)
    obs = torch.randn(4, 6)
    dist = actor(obs)
    assert dist.logits.shape == (4, 5)


def test_actor_act_returns_action_and_logprob():
    actor = Actor(obs_dim=6, action_dim=5, hidden=16)
    obs = torch.randn(4, 6)
    a, lp = actor.act(obs)
    assert a.shape == (4,)
    assert lp.shape == (4,)
    assert torch.isfinite(lp).all()


def test_critic_returns_per_state_scalar():
    critic = CentralCritic(state_dim=8, hidden=16)
    s = torch.randn(7, 8)
    v = critic(s)
    assert v.shape == (7,)
