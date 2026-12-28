#!/usr/bin/env python
"""Sanity-check that RM65 waypoint env actions actually move the robot.

Usage:
  ./isaaclab.sh -p tools/debug_rm65_waypoint_sanity.py

Optional (GUI):
  ./isaaclab.sh -p tools/debug_rm65_waypoint_sanity.py --no-headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RM65 waypoint sanity-check (actions -> motion)")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-v0",
        help="Gym task id (defaults to RM65 waypoint feed).",
    )
    parser.add_argument("--num-steps", type=int, default=200, help="Number of env steps to run.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used for env reset.")
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run without viewer (default: true). Use --no-headless for GUI.",
    )
    parser.add_argument(
        "--fixed-action",
        type=float,
        default=0.5,
        help="Constant action value for all dims (set to 0 for zero-action; ignored when --random-actions).",
    )
    parser.add_argument(
        "--random-actions",
        action="store_true",
        help="Use random actions U(-1,1) instead of fixed actions.",
    )
    parser.add_argument(
        "--sweep-joint1",
        action="store_true",
        help="Drive only joint1: +fixed_action for 50 steps then -fixed_action for 50 steps (repeats). Other joints = 0.",
    )
    parser.add_argument("--print-every", type=int, default=1, help="Print every N env steps.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Ensure local source packages are importable when running via kit python.
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    # Omniverse/Isaac imports must occur after SimulationApp instantiation
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401  # ensure task registration
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.sim.render_interval = env_cfg.decimation if args.headless else max(1, env_cfg.decimation)

    env = gym.make(args.task, cfg=env_cfg)
    obs, _ = env.reset(seed=args.seed)

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]

    action_dim = unwrapped.action_manager.total_action_dim

    ee_body_name = getattr(unwrapped.cfg.commands.ee_pose, "body_name", "Link6")
    ee_body_id = None
    for name in (ee_body_name, "Link6", "joint6_flange", "tool0", "flange"):
        try:
            ee_body_id = robot.find_bodies(name)[0][0]
            ee_body_name = name
            break
        except Exception:
            continue
    if ee_body_id is None:
        raise RuntimeError(
            "Could not resolve end-effector body id. Tried: cfg.commands.ee_pose.body_name, Link6, joint6_flange, tool0, flange."
        )

    prev_joint_pos = robot.data.joint_pos.clone()

    print(f"[SANITY] task={args.task} headless={args.headless} device={args.device}", flush=True)
    print(f"[SANITY] action_dim={action_dim} ee_body={ee_body_name} ee_body_id={ee_body_id}", flush=True)

    try:
        for step_i in range(1, args.num_steps + 1):
            if args.random_actions:
                actions = torch.empty((unwrapped.num_envs, action_dim), device=unwrapped.device).uniform_(-1.0, 1.0)
            elif args.sweep_joint1:
                actions = torch.zeros((unwrapped.num_envs, action_dim), device=unwrapped.device)
                phase = (step_i // 50) % 2  # 0 -> +, 1 -> -
                sign = 1.0 if phase == 0 else -1.0
                actions[:, 0] = sign * float(args.fixed_action)
            else:
                actions = torch.full(
                    (unwrapped.num_envs, action_dim),
                    float(args.fixed_action),
                    device=unwrapped.device,
                )

            action_norm = torch.norm(actions, dim=-1)[0].item()

            obs, reward, terminated, truncated, info = env.step(actions)

            joint_pos = robot.data.joint_pos
            joint_vel = robot.data.joint_vel
            joint_pos_delta_norm = torch.norm(joint_pos - prev_joint_pos, dim=-1)[0].item()
            joint_vel_norm = torch.norm(joint_vel, dim=-1)[0].item()
            prev_joint_pos = joint_pos.clone()

            cmd_term = unwrapped.command_manager.get_term("ee_pose")
            wp_idx = None
            if hasattr(cmd_term, "waypoint_idx"):
                try:
                    wp_idx = int(cmd_term.waypoint_idx[0].item())
                except Exception:
                    wp_idx = None
            pos_err = None
            ori_err = None
            if hasattr(cmd_term, "metrics") and isinstance(getattr(cmd_term, "metrics", None), dict):
                if "position_error" in cmd_term.metrics:
                    pos_err = cmd_term.metrics["position_error"][0].item()
                if "orientation_error" in cmd_term.metrics:
                    ori_err = cmd_term.metrics["orientation_error"][0].item()

            des_pos_w = None
            if hasattr(cmd_term, "pose_command_w"):
                try:
                    des_pos_w = cmd_term.pose_command_w[0, :3]
                except Exception:
                    des_pos_w = None

            ee_pos_w = robot.data.body_pos_w[0, ee_body_id]
            joint1_pos = robot.data.joint_pos[0, 0].item()

            if step_i % max(int(args.print_every), 1) == 0:
                print(
                    f"[SANITY] step={step_i:03d} wp={wp_idx if wp_idx is not None else -1} action_norm={action_norm:.3f} "
                    f"joint_pos_delta_norm={joint_pos_delta_norm:.6f} joint_vel_norm={joint_vel_norm:.6f} "
                    f"pos_err={pos_err if pos_err is not None else float('nan'):.4f} "
                    f"ori_err={ori_err if ori_err is not None else float('nan'):.3f} "
                    f"ee_pos_w={ee_pos_w.tolist()} "
                    f"des_pos_w={des_pos_w.tolist() if des_pos_w is not None else None} "
                    f"joint1_pos={joint1_pos:.4f}",
                    flush=True,
                )

            # stop early if the env ends (shouldn't for time_out=360, but keeps script robust)
            term0 = bool(terminated[0].item()) if torch.is_tensor(terminated) else bool(terminated[0])
            trunc0 = bool(truncated[0].item()) if torch.is_tensor(truncated) else bool(truncated[0])
            if term0 or trunc0:
                print(f"[SANITY] episode ended at step={step_i} terminated={term0} truncated={trunc0}", flush=True)
                obs, _ = env.reset()
                prev_joint_pos = robot.data.joint_pos.clone()
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
