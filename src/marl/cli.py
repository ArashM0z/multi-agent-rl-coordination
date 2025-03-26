"""CLI."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from marl.envs.cooperative_navigation import CooperativeNavigation
from marl.mappo import MAPPO, MAPPOConfig


def train_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raw = yaml.safe_load(args.config.read_text()) or {}
    cfg = MAPPOConfig(**raw)
    env = CooperativeNavigation(n_agents=cfg.n_agents, **cfg.env_kwargs)
    out = MAPPO(env, cfg).train()
    for k, v in out.items():
        print(f"{k}={v:.4f}")
    return 0
