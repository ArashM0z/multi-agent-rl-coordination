"""Multi-agent PPO with Centralised Training, Decentralised Execution.

References:
- Lowe et al. (2017), "Multi-Agent Actor-Critic for Mixed Cooperative-
  Competitive Environments" (MADDPG / CTDE formulation).
- Yu, Velu, Vinitsky, Gao, Wang, Bayen, Wu (2022), "The Surprising
  Effectiveness of PPO in Cooperative Multi-Agent Games" (MAPPO).
"""

from marl.envs.cooperative_navigation import CooperativeNavigation
from marl.mappo import MAPPO
from marl.networks import Actor, CentralCritic

__all__ = ["CooperativeNavigation", "MAPPO", "Actor", "CentralCritic"]
__version__ = "0.3.0"
