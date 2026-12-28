#!/usr/bin/env python
"""
Play a trained RM65 feed policy (RSL-RL) with rendering.

Example:
./isaaclab.sh -p scripts/play_feed_rm65.py \
  --checkpoint logs/rsl_rl/rm65_feed/<run>/model_1499.pt \
  --num-envs 1 --render-interval 1
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play RM65 feed policy with rendering.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt) or its directory.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel envs.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--real-time", action="store_true", help="Attempt real-time playback.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-v0",
        help="Gym task to play (defaults to RM65 waypoint feed).",
    )
    parser.add_argument("--disable-recording", action="store_true", help="Disable any recording hooks if present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Make local packages importable
    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_DIR = ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = SOURCE_DIR / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(
        headless=args.headless,
        enable_cameras=False,
    ).app

    # Omniverse/Isaac imports must occur after SimulationApp instantiation
    import isaaclab_tasks  # noqa: F401
    import gymnasium as gym
    import torch
    from isaaclab.utils import math as math_utils
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.agents.rsl_rl_ppo_cfg import (
        RM65ReachPPORunnerCfg,
    )
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    task = args.task
    env_cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)

    # 保证渲染频率不高于物理 decimation，避免警告
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)

    env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg))

    runner_cfg = RM65ReachPPORunnerCfg()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(Path(args.checkpoint).parent))

    def _resolve_checkpoint(path: Path) -> Path:
        def _step_from_name(p: Path) -> int:
            match = re.search(r"model_(\d+)\.pt$", p.name)
            return int(match.group(1)) if match else -1

        if path.is_file():
            return path
        if path.is_dir():
            ckpts = list(path.glob("model_*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"No model_*.pt found under directory: {path}")
            ckpts.sort(key=lambda p: (_step_from_name(p), p.stat().st_mtime))
            return ckpts[-1]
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

    DBG_EVERY = 30  # env step debug interval (decimation=2 -> ~30Hz env step, so 30 ~= 1s)
    _dbg_k = 0
    POS_THR = 0.08
    ORI_THR = 0.5

    try:
        step_idx = 0
        while True:
            simulation_app.update()
            start = time.time()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
            step_idx += 1

            _dbg_k += 1
            if _dbg_k % DBG_EVERY == 0:
                try:
                    unwrapped = env.unwrapped
                    robot = unwrapped.scene["robot"]

                    wp = int(unwrapped._phase[0].item()) if hasattr(unwrapped, "_phase") else -1

                    # desired pose command for ee_pose
                    cmd = unwrapped.command_manager.get_term("ee_pose")
                    if hasattr(cmd, "pose_command_w"):
                        des_pos_w = cmd.pose_command_w[0, :3]
                        des_quat_w = cmd.pose_command_w[0, 3:7]
                    else:
                        # pose_command_b: root frame -> world
                        des_pos_b = cmd.pose_command_b[0, :3]
                        des_quat_b = cmd.pose_command_b[0, 3:7]
                        root_pos_w = robot.data.root_pos_w[0]
                        root_quat_w = robot.data.root_quat_w[0]
                        des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, des_pos_b)
                        des_quat_w = math_utils.quat_mul(root_quat_w, des_quat_b)

                    # current end-effector pose in world
                    ee_body_id = None
                    for ee_body_name in ("spoon_tip", "spoon", "Link6", "joint6_flange", "tool0", "flange"):
                        try:
                            ee_body_id = robot.find_bodies(ee_body_name)[0][0]
                            break
                        except Exception:
                            continue
                    if ee_body_id is None:
                        raise RuntimeError(
                            "Could not find end-effector body. Tried: spoon_tip, spoon, Link6, joint6_flange, tool0, flange."
                        )

                    ee_pos_w = robot.data.body_pos_w[0, ee_body_id]
                    ee_quat_w = robot.data.body_quat_w[0, ee_body_id]

                    pos_err = (ee_pos_w - des_pos_w).norm().item()
                    ori_err = math_utils.quat_error_magnitude(
                        ee_quat_w.view(1, 4),
                        des_quat_w.view(1, 4),
                    ).item()
                    success = int((pos_err < POS_THR) and (ori_err < ORI_THR))

                    print(
                        f"[DBG] wp={wp} pos_err={pos_err:.4f}m ori_err={ori_err:.3f}rad "
                        f"success={success} cmd_pos_w={des_pos_w.tolist()}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[DBG] (skip) {type(e).__name__}: {e}", flush=True)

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
