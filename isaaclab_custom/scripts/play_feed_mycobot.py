#!/usr/bin/env python
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Play a trained MyCobot feed policy (RSL-RL) with rendering.

Example:
ISAACSIM_PYTHON_ARGS="--/app/window/width=1280 --/app/window/height=720 --/renderer/multiGpu/enabled=False" \
./_isaac_sim/python.sh scripts/play_feed_mycobot.py \
    --checkpoint logs/rsl_rl/mycobot_feed/20251210_124522/model_2999.pt \
    --num-envs 8 \
    --render-interval 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make local packages importable
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play MyCobot feed policy with rendering.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt) or its directory.")
    parser.add_argument("--num-envs", type=int, default=8, help="Number of parallel envs.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--real-time", action="store_true", help="Attempt real-time playback.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-MyCobot-Waypoint-v0", help="Gym task to play.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # launch app
    simulation_app = AppLauncher(
        headless=args.headless,
        enable_cameras=False,
    ).app

    # Omniverse/Isaac imports must occur after SimulationApp instantiation
    import isaaclab_tasks  # noqa: F401
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_tasks.manager_based.manipulation.feed.config.mycobot.agents.rsl_rl_ppo_cfg import (
        MyCobotReachPPORunnerCfg,
    )
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    task = args.task
    env_cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.robot.spawn.usd_path = str(
        ROOT / "source/isaaclab_assets/data/robots/mycobot_280_pi/configuration/mycobot_280_pi_physics_with_spoon.usd"
    )
    # 保证渲染频率不高于物理 decimation，避免“render interval < decimation”警告
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)

    env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg))

    runner_cfg = MyCobotReachPPORunnerCfg()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(Path(args.checkpoint).parent))

    def _resolve_checkpoint(path: Path) -> Path:
        """Return a valid checkpoint file. Accepts a direct file path or a directory containing model_*.pt files."""
        if path.is_file():
            return path
        if path.is_dir():
            ckpts = sorted(path.glob("model_*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"No model_*.pt found under directory: {path}")
            return ckpts[-1]
        # Fallback: maybe the user passed a file name that lives in a directory
        parent = path.parent
        if parent.exists():
            candidate = parent / path.name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    runner.load(str(ckpt_path))
    print(f"[INFO] Loaded checkpoint file: {ckpt_path}")

    policy = runner.get_inference_policy(device=args.device)

    # reset env
    obs, _ = env.reset()
    dt = env.unwrapped.step_dt

    try:
        # Keep running until user closes window or hits Ctrl+C. Log any unexpected exception.
        step_idx = 0
        while True:
            simulation_app.update()
            start = time.time()
            with torch.inference_mode():
                actions = policy(obs)
                # RslRlVecEnvWrapper returns 4 elements: obs, rew, done, info
                obs, _, _, _ = env.step(actions)
            step_idx += 1
            if args.real_time:
                sleep_t = dt - (time.time() - start)
                if sleep_t > 0:
                    time.sleep(sleep_t)
    except KeyboardInterrupt:
        print("[INFO] Stopped by user (KeyboardInterrupt).")
    except Exception as e:
        import traceback
        print(f"[ERROR] Playback loop crashed: {e}")
        traceback.print_exc()
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
