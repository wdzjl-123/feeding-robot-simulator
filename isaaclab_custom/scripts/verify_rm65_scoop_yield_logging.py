#!/usr/bin/env python
"""Quick sanity check: ensure training-time logs include scoop_yield_max/end."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def main() -> None:
    task = "Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0"

    app = AppLauncher(headless=True, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    env_cfg.episode_length_s = 0.5
    env = gym.make(task, cfg=env_cfg)

    obs, info = env.reset()
    device = env.unwrapped.device
    action_dim = env.action_space.shape[1]

    for _ in range(64):
        actions = torch.zeros((env.unwrapped.num_envs, action_dim), device=device)
        obs, rew, terminated, truncated, info = env.step(actions)
        dones = terminated | truncated
        if torch.any(dones):
            log = info.get("log", {})
            keys = [k for k in log.keys() if "scoop_yield" in k or "spill_rate" in k]
            if keys:
                print("[OK] Found yield metrics in episode log:", flush=True)
                for k in sorted(keys):
                    print(f"  {k} = {log[k]}", flush=True)
                break
    else:
        raise RuntimeError("Did not see an episode reset with yield metrics logged.")

    env.close()
    app.close()


if __name__ == "__main__":
    main()

