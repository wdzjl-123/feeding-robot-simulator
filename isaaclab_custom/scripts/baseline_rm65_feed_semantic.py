#!/usr/bin/env python
"""
Baseline script for RM65 feeding: approach bowl -> semantic scoop -> deliver to mouth.

This script uses differential IK to track the built-in waypoint pose command and
switches to the mouth waypoint once particle ratio passes a threshold.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RM65 semantic scoop baseline (no RL).")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to run.",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel envs (use 1 for baseline).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--real-time", action="store_true", help="Attempt real-time playback.")
    parser.add_argument("--particle-threshold", type=float, default=0.03, help="Particle ratio to switch to mouth.")
    parser.add_argument("--mouth-hold-steps", type=int, default=30, help="Steps to hold at mouth before exit.")
    parser.add_argument("--carry-tilt-deg", type=float, default=8.0, help="Tilt at mouth (deg) to reduce spill.")
    parser.add_argument("--max-steps", type=int, default=3000, help="Max env steps before exit.")
    parser.add_argument("--approach-pos-thr", type=float, default=0.10, help="Position threshold to enter scoop.")
    parser.add_argument("--approach-max-steps", type=int, default=200, help="Force scoop after this many steps.")
    parser.add_argument("--scoop-min-steps", type=int, default=60, help="Minimum scoop steps before checking particles.")
    parser.add_argument(
        "--debug-rewards",
        action="store_true",
        help="Print per-step reward terms (food_particle_scoop/spill) for debugging gating.",
    )
    parser.add_argument(
        "--debug-rewards-every",
        type=int,
        default=30,
        help="Print reward debug every N env steps (only when --debug-rewards is set).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_envs != 1:
        print("[WARN] Baseline script is designed for num-envs=1. Continuing anyway.")

    os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
    os.environ.setdefault("RM65_LOCK_WAYPOINT_IDX", "")
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

    # Make local packages importable
    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_DIR = ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = SOURCE_DIR / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab.utils import math as math_utils
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.food_particles import (
        food_particle_in_spoon_ratio,
    )

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.sim.render_interval = max(args.render_interval, env_cfg.decimation)

    env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        body_name="spoon_tip",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
    )

    env = gym.make(args.task, cfg=env_cfg)
    obs, _ = env.reset()

    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("ee_pose")

    # Force initial waypoint to "above bowl"
    cmd._lock_waypoint_idx = 0
    cmd.waypoint_idx[:] = 0
    cmd._set_pose_command_from_waypoints()

    phase = "approach"
    approach_steps = 0
    scoop_steps = 0
    mouth_hold = 0
    carry_tilt = float(args.carry_tilt_deg)
    max_ratio = 0.0

    cfg = uenv.cfg
    food_enable = bool(getattr(cfg, "_food_enable", False))
    particle_count = int(getattr(cfg, "_food_particle_count", 0))
    spoon_box = getattr(cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(cfg, "_scoop_bowl_radius", 0.06))
    reward_every = int(getattr(cfg, "_food_reward_every", 1))
    reward_norm = int(getattr(cfg, "_food_reward_norm_count", 200))

    if particle_count <= 0 and food_enable:
        cache = getattr(uenv, "_food_particles_cache", None)
        if cache is not None:
            cached = int(cache["particle_counts"].max().item())
            if cached > 0:
                particle_count = cached
    if not food_enable:
        print("[WARN] Food particles not enabled; scoop threshold may never trigger.")
    elif particle_count <= 0:
        print("[WARN] Food particle count is zero; scoop threshold may never trigger.")

    pos_thr = 0.08
    ori_thr = 0.5

    try:
        step_idx = 0
        while step_idx < int(args.max_steps):
            simulation_app.update()
            start = time.time()

            if phase == "approach":
                approach_steps += 1
                # Check position error to the current command (WP0).
                robot = uenv.scene["robot"]
                ee_body_id = robot.find_bodies("spoon_tip")[0][0]
                ee_pos_w = robot.data.body_pos_w[0, ee_body_id]
                root_pos_w = robot.data.root_pos_w[0]
                root_quat_w = robot.data.root_quat_w[0]
                des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, cmd.pose_command_b[0, :3])
                pos_err = torch.norm(ee_pos_w - des_pos_w).item()
                if pos_err < float(args.approach_pos_thr) or approach_steps >= int(args.approach_max_steps):
                    cmd._lock_waypoint_idx = 1
                    cmd.waypoint_idx[:] = 1
                    cmd._scoop_progress[:] = 0.0
                    cmd._scoop_progress_delta[:] = 0.0
                    cmd._scoop_path_dist[:] = 0.0
                    cmd._set_pose_command_from_waypoints()
                    phase = "scoop"
                    scoop_steps = 0

            if phase == "scoop":
                scoop_steps += 1
                if scoop_steps >= int(args.scoop_min_steps):
                    ratio = food_particle_in_spoon_ratio(
                        env=uenv,
                        bowl_name="bowl",
                        tool_body_name="spoon_tip",
                        particle_count=particle_count,
                        spoon_box=spoon_box,
                        bowl_radius=bowl_radius,
                        reward_every=reward_every,
                        reward_norm_count=reward_norm,
                    )
                    ratio_val = float(ratio[0].item())
                    max_ratio = max(max_ratio, ratio_val)
                    if scoop_steps % 30 == 0:
                        print(
                            f"[Baseline] scoop_steps={scoop_steps} ratio={ratio_val:.4f} max_ratio={max_ratio:.4f}",
                            flush=True,
                        )
                    if ratio_val >= float(args.particle_threshold):
                        print(
                            f"[Baseline] particle threshold reached: ratio={ratio_val:.4f} >= {float(args.particle_threshold):.4f}",
                            flush=True,
                        )
                        cmd._lock_waypoint_idx = 2
                        cmd.waypoint_idx[:] = 2
                        cmd._set_pose_command_from_waypoints()
                        phase = "deliver"

            # Refresh command using current state before generating action.
            cmd._set_pose_command_from_waypoints()
            action = cmd.pose_command_b.clone()
            if phase == "deliver" and carry_tilt != 0.0:
                angle = torch.tensor(math.radians(carry_tilt) * 0.5, device=uenv.device)
                q_tilt = torch.stack(
                    [torch.cos(angle), torch.zeros_like(angle), torch.sin(angle), torch.zeros_like(angle)]
                )
                action[:, 3:7] = math_utils.quat_mul(action[:, 3:7], q_tilt)

            obs, _, terminated, truncated, _ = env.step(action)
            step_idx += 1

            if args.debug_rewards and (step_idx % int(args.debug_rewards_every) == 0):
                try:
                    wp_idx = int(getattr(cmd, "waypoint_idx", torch.tensor([[-1]])).view(-1)[0].item())
                    terms = uenv.reward_manager.get_active_iterable_terms(env_idx=0)
                    term_map = {name: float(values[0]) for name, values in terms}
                    print(
                        f"[RewardDBG] step={step_idx} wp={wp_idx} "
                        f"food_particle_scoop={term_map.get('food_particle_scoop', 0.0):.6f} "
                        f"food_particle_spill={term_map.get('food_particle_spill', 0.0):.6f}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[RewardDBG] step={step_idx} failed: {type(exc).__name__}: {exc}", flush=True)

            if phase == "deliver":
                robot = uenv.scene["robot"]
                ee_body_id = robot.find_bodies("spoon_tip")[0][0]
                ee_pos_w = robot.data.body_pos_w[0, ee_body_id]
                ee_quat_w = robot.data.body_quat_w[0, ee_body_id]
                root_pos_w = robot.data.root_pos_w[0]
                root_quat_w = robot.data.root_quat_w[0]
                des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, action[0, :3])
                des_quat_w = math_utils.quat_mul(root_quat_w, action[0, 3:7])
                pos_err = torch.norm(ee_pos_w - des_pos_w).item()
                ori_err = math_utils.quat_error_magnitude(
                    ee_quat_w.view(1, 4), des_quat_w.view(1, 4)
                ).item()
                if pos_err < pos_thr and ori_err < ori_thr:
                    mouth_hold += 1
                else:
                    mouth_hold = 0
                if mouth_hold >= int(args.mouth_hold_steps):
                    print("[INFO] Mouth hold reached. Exiting baseline run.")
                    break

            if args.real_time:
                dt = uenv.step_dt
                sleep_t = dt - (time.time() - start)
                if sleep_t > 0:
                    time.sleep(sleep_t)

            if terminated.any() or truncated.any():
                print("[INFO] Episode ended; resetting baseline state.")
                obs, _ = env.reset()
                cmd._lock_waypoint_idx = 0
                cmd.waypoint_idx[:] = 0
                cmd._set_pose_command_from_waypoints()
                phase = "approach"
                approach_steps = 0
                scoop_steps = 0
                mouth_hold = 0
                max_ratio = 0.0

    except KeyboardInterrupt:
        print("[INFO] Stopped by user.")
    finally:
        if args.debug_rewards:
            try:
                extras = uenv.reward_manager.reset(env_ids=[0])
                for k in ("Episode_Reward/food_particle_scoop", "Episode_Reward/food_particle_spill"):
                    if k in extras:
                        print(f"[RewardDBG] {k}={float(extras[k].item()):.6f}", flush=True)
            except Exception as exc:
                print(f"[RewardDBG] episode reset failed: {type(exc).__name__}: {exc}", flush=True)
        print(f"[Baseline] finished phase={phase} max_ratio={max_ratio:.4f}", flush=True)
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
