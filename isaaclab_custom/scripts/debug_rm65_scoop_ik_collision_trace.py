#!/usr/bin/env python
"""Trace IK-frame alignment and bowl contacts during RM65 scooping.

This script is for root-cause debugging when the spoon appears to "hover" above the bowl or fails to
advance scoop phases. It runs a single environment and drives an IK tracker to follow the current
WaypointPoseCommand pose, while printing:
  - desired vs actual tool pose errors (dx/dy/dz)
  - ee_z - des_z and rim_depth
  - scoop_phase / insert/sweep/lift progress
  - bowl contact force magnitude (ContactSensor)
  - Link6->spoon_tip frame consistency (pred vs actual)

Example:
  ./isaaclab.sh -p scripts/debug_rm65_scoop_ik_collision_trace.py --headless --steps 360 --print-every 10
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trace RM65 scoop IK/collision signals.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0",
        help="Gym task to run (should include spoon_tip bowl ContactSensor).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="none",
        choices=("none", "scoop_particles"),
        help=(
            "Optional env-var preset to make 'zero-action' scooping work out of the box.\n"
            "- 'scoop_particles' disables ori-relax/z-hold and applies a conservative semantic entry + tilt that "
            "has been validated to produce non-zero particle capture ('in_spoon' > 0) in this repo."
        ),
    )
    parser.add_argument(
        "--action-mode",
        type=str,
        default="residual_zero",
        choices=("residual_zero", "ik_pose_abs", "ik_spoon_tip_abs"),
        help=(
            "How to drive the robot each step. "
            "'residual_zero' uses the task's native residual IK action and feeds zero residuals "
            "(keeps ori_relax/z_hold behavior); "
            "'ik_pose_abs' overrides the env action with absolute pose IK (Link6 + offset) and feeds pose_command_b; "
            "'ik_spoon_tip_abs' overrides the env action with absolute pose IK on spoon_tip and feeds pose_command_b."
        ),
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of envs (use 1 for trace).")
    parser.add_argument("--headless", action="store_true", help="Run headless.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional env seed for deterministic traces (default: None).",
    )
    parser.add_argument("--steps", type=int, default=360, help="Total sim steps to run.")
    parser.add_argument("--print-every", type=int, default=10, help="Print every N steps.")
    parser.add_argument(
        "--lock-waypoint-idx",
        type=int,
        default=1,
        help="Force WaypointPoseCommand to stay on this waypoint (-1 disables forcing).",
    )
    parser.add_argument(
        "--enable-robot-contact",
        action="store_true",
        help="Also enable an unfiltered robot-wide ContactSensor to identify which link collides.",
    )
    return parser.parse_args()


def _get_rim_height(uenv) -> float:
    rim_height = 0.085
    try:
        rew_cfg = getattr(uenv.cfg, "rewards", None)
        depth_term = getattr(rew_cfg, "scoop_depth", None) if rew_cfg is not None else None
        if depth_term is not None and isinstance(getattr(depth_term, "params", None), dict):
            rim_height = float(depth_term.params.get("rim_height", rim_height))
    except Exception:
        pass
    return float(rim_height)


def _fmt(x: float, nd: int = 4) -> str:
    try:
        return f"{float(x):+.{nd}f}"
    except Exception:
        return str(x)


def _metric_env0(metrics: dict, key: str) -> float:
    val = metrics.get(key, None)
    if torch.is_tensor(val):
        if val.numel() == 0:
            return float("nan")
        return float(val.flatten()[0].item())
    try:
        return float(val)
    except Exception:
        return float("nan")


def _get_world_pos_w(entity, device, dtype) -> torch.Tensor | None:
    pos_w = None
    try:
        if hasattr(entity, "data") and hasattr(entity.data, "root_pos_w"):
            pos_w = entity.data.root_pos_w
        elif hasattr(entity, "get_world_poses"):
            pos_w, _ = entity.get_world_poses()
        elif hasattr(entity, "get_world_pose"):
            pos_w, _ = entity.get_world_pose()
    except Exception:
        pos_w = None
    if pos_w is None:
        return None
    if not torch.is_tensor(pos_w):
        pos_w = torch.as_tensor(pos_w, device=device, dtype=dtype)
    if pos_w.ndim == 1:
        pos_w = pos_w.unsqueeze(0)
    return pos_w


def main() -> None:
    args = parse_args()

    if args.preset == "scoop_particles":
        # Full pose-IK is critical here. Position-only IK (ori relax / z-hold) can drift orientation and swing the
        # wrist/tool into the bowl rim, stalling insertion and resulting in `in_spoon=0`.
        os.environ.setdefault("RM65_IK_ORI_RELAX_ENABLE", "0")
        os.environ.setdefault("RM65_IK_Z_HOLD_ENABLE", "0")
        # Deterministic semantic path (avoid auto-calib moving targets during debugging).
        os.environ.setdefault("RM65_SCOOP_AUTO_CALIBRATE", "0")
        # Entry + tilt profile that tends to insert without Link6-rim blocking and yields particle capture.
        os.environ.setdefault("RM65_SCOOP_SEM_ENTRY_HEIGHT_M", "0.15")
        os.environ.setdefault("RM65_SCOOP_SEM_ENTRY_BACK_M", "0.025")
        os.environ.setdefault("RM65_SCOOP_SEM_INSERT_DEPTH_M", "0.04")
        os.environ.setdefault("RM65_SCOOP_ENTRY_HOVER_M", "0.10")
        os.environ.setdefault("RM65_SCOOP_CLEARANCE_RIM_M", "0.02")
        os.environ.setdefault("RM65_SCOOP_TILT_ENTRY_DEG", "0")
        os.environ.setdefault("RM65_SCOOP_TILT_INSERT_DEG", "-35")
        os.environ.setdefault("RM65_SCOOP_TILT_SWEEP_DEG", "-35")
        os.environ.setdefault("RM65_SCOOP_TILT_LIFT_DEG", "0")

    if args.enable_robot_contact:
        os.environ.setdefault("RM65_SCOOP_CONTACT_ENABLE_ROBOT_SENSOR", "1")

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import isaaclab.utils.math as math_utils
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    # Build env cfg.
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        try:
            seed = int(args.seed)
        except Exception:
            seed = None
        if seed is not None:
            env_cfg.seed = seed
            try:
                import random

                random.seed(seed)
            except Exception:
                pass
            try:
                import numpy as np

                np.random.seed(seed)
            except Exception:
                pass
            try:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except Exception:
                pass

    # Link6 -> spoon_tip fixed transform (measured from live sim).
    spoon_tip_offset_pos = (0.31000000, -0.07000000, -0.05500000)
    spoon_tip_offset_quat_wxyz = (1.0, 0.0, 0.0, 0.0)

    # Optionally override actions to absolute pose IK following the command.
    ik_dls_lambda = float(os.getenv("RM65_IK_DLS_LAMBDA", "0.001"))
    if args.action_mode == "ik_pose_abs":
        env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            body_name="Link6",
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                pos=spoon_tip_offset_pos,
                rot=spoon_tip_offset_quat_wxyz,
            ),
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": ik_dls_lambda},
            ),
            scale=1.0,
        )
    elif args.action_mode == "ik_spoon_tip_abs":
        env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            body_name="spoon_tip",
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": ik_dls_lambda},
            ),
            scale=1.0,
        )

    env = gym.make(args.task, cfg=env_cfg)
    env.reset()
    uenv = env.unwrapped
    device = uenv.device

    robot = uenv.scene["robot"]
    bowl = uenv.scene["bowl"]
    cmd = uenv.command_manager.get_term("ee_pose")
    rim_height = _get_rim_height(uenv)

    arm_term = None
    try:
        arm_term = uenv.action_manager.get_term("arm_action")
    except Exception:
        arm_term = None

    tool_id = robot.find_bodies("spoon_tip")[0][0]
    link6_id = robot.find_bodies("Link6")[0][0]
    joint_ids, joint_names = robot.find_joints(
        ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"], preserve_order=True
    )

    bowl_contact_tip = uenv.scene["spoon_tip_bowl_contact"] if "spoon_tip_bowl_contact" in uenv.scene.keys() else None
    if bowl_contact_tip is None:
        print(
            "[Trace] WARN: Scene is missing 'spoon_tip_bowl_contact' (bowl contact forces will be NaN). "
            "Use task 'Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0' to enable it.",
            flush=True,
        )
    bowl_contact_link6 = uenv.scene["link6_bowl_contact"] if "link6_bowl_contact" in uenv.scene.keys() else None
    robot_contact = uenv.scene["robot_contact"] if "robot_contact" in uenv.scene.keys() else None

    # Optional: force the command to stay on a given waypoint index for deterministic traces.
    if int(args.lock_waypoint_idx) >= 0:
        try:
            cmd._lock_waypoint_idx = int(args.lock_waypoint_idx)  # noqa: SLF001
            cmd.waypoint_idx[:] = int(args.lock_waypoint_idx)
            cmd._set_pose_command_from_waypoints()  # noqa: SLF001
        except Exception as exc:
            print(f"[Trace] Failed to lock waypoint_idx={args.lock_waypoint_idx}: {type(exc).__name__}: {exc}")

    offset_pos = torch.tensor(spoon_tip_offset_pos, device=device, dtype=torch.float32)
    offset_quat = torch.tensor(spoon_tip_offset_quat_wxyz, device=device, dtype=torch.float32)

    # Particle metrics (best-effort; used to verify actual scooping vs just "moving toward the bowl").
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    particle_count_cfg = int(getattr(uenv.cfg, "_food_particle_count", 0))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    reward_norm_count = int(getattr(uenv.cfg, "_food_reward_norm_count", 0))
    particle_count = particle_count_cfg
    try:
        cache = getattr(uenv, "_food_particles_cache", None)
        if cache is None:
            cache = food_particles._ensure_cache(uenv)  # type: ignore[attr-defined]
        if particle_count <= 0 and isinstance(cache, dict) and "particle_counts" in cache:
            pc = cache["particle_counts"]
            if torch.is_tensor(pc) and pc.numel() > 0:
                particle_count = int(pc.max().item())
    except Exception:
        particle_count = particle_count_cfg
    if reward_norm_count <= 0:
        reward_norm_count = particle_count
    norm_denom = float(reward_norm_count if reward_norm_count > 0 else max(particle_count, 1))

    print(
        f"[Trace] task={args.task} steps={args.steps} print_every={args.print_every} "
        f"action_mode={args.action_mode} rim_height={rim_height:.4f} ik_lambda={ik_dls_lambda:g}",
        flush=True,
    )
    print(f"[Trace] joints={joint_names}", flush=True)
    if arm_term is not None:
        try:
            cfg = getattr(arm_term, "cfg", None)
            ori_relax_enable = getattr(cfg, "ori_relax_enable", None) if cfg is not None else None
            z_hold_enable = getattr(cfg, "z_hold_enable", None) if cfg is not None else None
            print(
                f"[Trace] arm_action={type(arm_term).__name__} ori_relax_enable={ori_relax_enable} z_hold_enable={z_hold_enable}",
                flush=True,
            )
        except Exception:
            pass

    # Pre-build a zero residual action for the native residual-IK action term.
    zero_action = None
    if args.action_mode == "residual_zero":
        shape = getattr(env.action_space, "shape", None)
        act_dim = int(shape[-1]) if shape is not None else 6
        zero_action = torch.zeros((int(args.num_envs), act_dim), device=device, dtype=torch.float32)

    max_in_spoon0 = -1.0
    max_ratio0 = -1.0
    last_in_spoon0 = float("nan")
    last_ratio0 = float("nan")

    for step in range(int(args.steps)):
        # Keep command fresh (semantic path updates are time-varying).
        try:
            cmd._set_pose_command_from_waypoints()  # noqa: SLF001
        except Exception:
            pass

        # Drive the env.
        if args.action_mode in ("ik_pose_abs", "ik_spoon_tip_abs"):
            # IK action is a 7D pose in the robot root frame (b). Use the command directly.
            action = cmd.pose_command_b.clone()
        else:
            # Use native residual IK action with zero residuals (keeps ori_relax/z_hold behavior).
            action = zero_action
        _, _, terminated, truncated, _ = env.step(action)

        if args.print_every > 0 and step % int(args.print_every) == 0:
            metrics = getattr(cmd, "metrics", None)
            wp_idx = int(cmd.waypoint_idx[0].item()) if torch.is_tensor(cmd.waypoint_idx) else int(args.lock_waypoint_idx)

            # Desired/current tool positions from command metrics (world).
            dx = dy = dz = float("nan")
            pos_err = float("nan")
            ori_err = float("nan")
            phase = ins = sweep = lift = float("nan")
            cmd_t = d_fixed = float("nan")
            if isinstance(metrics, dict):
                dx = _metric_env0(metrics, "pos_err_vec_x")
                dy = _metric_env0(metrics, "pos_err_vec_y")
                dz = _metric_env0(metrics, "pos_err_vec_z")
                pos_err = _metric_env0(metrics, "position_error")
                ori_err = _metric_env0(metrics, "orientation_error")
                phase = _metric_env0(metrics, "scoop_phase")
                ins = _metric_env0(metrics, "scoop_insert_prog")
                sweep = _metric_env0(metrics, "scoop_sweep_prog")
                lift = _metric_env0(metrics, "scoop_lift_prog")
                cmd_t = _metric_env0(metrics, "scoop_cmd_t")
                d_fixed = _metric_env0(metrics, "scoop_fixed_goal_dist")

            tool_pos_w = robot.data.body_pos_w[0, tool_id]
            tool_quat_w = robot.data.body_quat_w[0, tool_id]
            des_pos_w = cmd.pose_command_w[0, :3]
            ee_z_minus_des_z = float((tool_pos_w[2] - des_pos_w[2]).item())

            bowl_pos_all = _get_world_pos_w(bowl, device=device, dtype=tool_pos_w.dtype)
            if bowl_pos_all is None:
                raise RuntimeError("Unable to read bowl world position.")
            bowl_pos_w = bowl_pos_all[0]
            rim_z = float((bowl_pos_w[2] + rim_height).item())
            rim_depth = float((rim_z - tool_pos_w[2]).item())
            bowl_rad = float(torch.linalg.norm(tool_pos_w[:2] - bowl_pos_w[:2]).item())
            bowl_rad_des = float(torch.linalg.norm(des_pos_w[:2] - bowl_pos_w[:2]).item())
            rim_z_minus_des_z = float((rim_z - des_pos_w[2]).item())
            tool_rel_w = tool_pos_w - bowl_pos_w
            des_rel_w = des_pos_w - bowl_pos_w

            # Particle Z stats (bowl-local z; best-effort). Useful to sanity-check whether the trajectory ever
            # intersects the particle layer.
            z_mean0 = float("nan")
            try:
                z_stats = food_particles.food_particle_z_stats(uenv, bowl_name=bowl_name, stats_every=1)  # type: ignore[attr-defined]
                if torch.is_tensor(z_stats) and z_stats.numel() >= 3:
                    z_mean0 = float(z_stats.flatten()[1].item())
            except Exception:
                pass

            # Filtered bowl contact force (N).
            def _sensor_force_mag(sensor) -> float:
                if sensor is None:
                    return float("nan")
                fm = getattr(getattr(sensor, "data", None), "force_matrix_w", None)
                if fm is None or not torch.is_tensor(fm) or fm.ndim != 4:
                    return float("nan")
                if fm.shape[0] < 1 or fm.shape[1] < 1 or fm.shape[2] < 1:
                    return float("nan")
                return float(torch.linalg.vector_norm(fm[0, 0, 0, :]).item())

            f_bowl_tip = _sensor_force_mag(bowl_contact_tip)
            f_bowl_link6 = _sensor_force_mag(bowl_contact_link6)

            # Food particle counts (in spoon / outside bowl) for env0.
            in_spoon0 = outside0 = ratio0 = float("nan")
            try:
                in_spoon, outside = food_particles._compute_particle_counts(  # type: ignore[attr-defined]
                    env=uenv,
                    bowl_name=bowl_name,
                    tool_body_name=tool_body_name,
                    spoon_box=spoon_box,
                    bowl_radius=bowl_radius,
                    reward_every=reward_every,
                )
                if torch.is_tensor(in_spoon) and in_spoon.numel() > 0:
                    in_spoon0 = float(in_spoon.flatten()[0].item())
                if torch.is_tensor(outside) and outside.numel() > 0:
                    outside0 = float(outside.flatten()[0].item())
                ratio0 = float(min(max(in_spoon0 / norm_denom, 0.0), 1.0))
            except Exception:
                pass

            # Track simple scooping success metrics to make the trace actionable.
            last_in_spoon0 = in_spoon0
            last_ratio0 = ratio0
            if in_spoon0 == in_spoon0:  # not NaN
                max_in_spoon0 = max(max_in_spoon0, in_spoon0)
            if ratio0 == ratio0:  # not NaN
                max_ratio0 = max(max_ratio0, ratio0)

            use_pos_ik = float("nan")
            z_hold_active = float("nan")
            try:
                if arm_term is not None and hasattr(arm_term, "_use_position_ik"):
                    upi = getattr(arm_term, "_use_position_ik")
                    if torch.is_tensor(upi) and upi.numel() > 0:
                        use_pos_ik = float(bool(upi.flatten()[0].item()))
                if arm_term is not None and hasattr(arm_term, "_z_hold_active"):
                    zha = getattr(arm_term, "_z_hold_active")
                    if torch.is_tensor(zha) and zha.numel() > 0:
                        z_hold_active = float(bool(zha.flatten()[0].item()))
            except Exception:
                pass

            # Link6->spoon_tip frame consistency (pred from offset vs actual spoon_tip).
            link6_pos_w = robot.data.body_pos_w[0, link6_id]
            link6_quat_w = robot.data.body_quat_w[0, link6_id]
            pred_tip_pos_w = link6_pos_w + math_utils.quat_apply(link6_quat_w.view(1, 4), offset_pos.view(1, 3)).view(3)
            pred_tip_quat_w = math_utils.quat_mul(link6_quat_w, offset_quat)
            frame_pos_mis = float(torch.linalg.norm(pred_tip_pos_w - tool_pos_w).item())
            frame_ori_mis = float(math_utils.quat_error_magnitude(tool_quat_w.view(1, 4), pred_tip_quat_w.view(1, 4))[0].item())
            link6_z_minus_tip_z = float((link6_pos_w[2] - tool_pos_w[2]).item())
            link6_rad = float(torch.linalg.norm(link6_pos_w[:2] - bowl_pos_w[:2]).item())

            # Joint tracking quality (target vs actual).
            joint_err_max = float("nan")
            j2 = float("nan")
            j3 = float("nan")
            try:
                jp = robot.data.joint_pos[0, joint_ids]
                jt = robot.data.joint_pos_target[0, joint_ids]
                joint_err_max = float(torch.max(torch.abs(jt - jp)).item())
                if torch.is_tensor(jp) and jp.numel() >= 3:
                    j2 = float(jp[1].item())
                    j3 = float(jp[2].item())
            except Exception:
                joint_err_max = float("nan")
                j2 = float("nan")
                j3 = float("nan")

            msg = (
                f"[Trace] step={step:04d} wp={wp_idx} phase={phase:.0f} ins/sweep/lift={ins:.3f}/{sweep:.3f}/{lift:.3f} "
                f"err_xyz=({_fmt(dx,3)},{_fmt(dy,3)},{_fmt(dz,3)}) |pos|={pos_err:.3f} ori={ori_err:.3f} "
                f"ee_z-des_z={_fmt(ee_z_minus_des_z,4)} rim_depth={_fmt(rim_depth,4)} rim_z-des_z={_fmt(rim_z_minus_des_z,4)} "
                f"r_xy={bowl_rad:.4f} r_xy_des={bowl_rad_des:.4f} "
                f"rel_xyz=({_fmt(tool_rel_w[0].item(),3)},{_fmt(tool_rel_w[1].item(),3)},{_fmt(tool_rel_w[2].item(),3)}) "
                f"des_rel_xyz=({_fmt(des_rel_w[0].item(),3)},{_fmt(des_rel_w[1].item(),3)},{_fmt(des_rel_w[2].item(),3)}) "
                f"z_mean={z_mean0:.4f} "
                f"cmd_t={cmd_t:.3f} d_fixed={d_fixed:.3f} use_pos_ik={use_pos_ik:.0f} z_hold={z_hold_active:.0f} "
                f"F_bowl_tip={f_bowl_tip:.2f}N F_bowl_link6={f_bowl_link6:.2f}N joint_err_max={joint_err_max:.3f} "
                f"j2={j2:.3f} j3={j3:.3f} "
                f"in_spoon={in_spoon0:.0f}/{particle_count:d} ratio={ratio0:.3f} outside={outside0:.0f} "
                f"frame_mis(pos,ori)=({_fmt(frame_pos_mis,5)},{_fmt(frame_ori_mis,5)}) "
                f"link6_z-tip_z={_fmt(link6_z_minus_tip_z,4)} r_xy_link6={link6_rad:.4f}"
            )

            # Optional: identify max-contact link (unfiltered).
            if robot_contact is not None:
                try:
                    net = robot_contact.data.net_forces_w  # (num_envs, num_bodies, 3)
                    if net is not None and net.ndim == 3 and net.shape[0] >= 1:
                        norms = torch.linalg.vector_norm(net[0, :, :], dim=-1)
                        idx = int(torch.argmax(norms).item())
                        max_f = float(norms[idx].item())
                        name = robot_contact.body_names[idx] if idx < len(robot_contact.body_names) else str(idx)
                        msg += f" max_link={name} F={max_f:.2f}N"
                except Exception:
                    pass

            print(msg, flush=True)

        if bool(terminated[0]) or bool(truncated[0]):
            print(f"[Trace] episode ended at step={step}", flush=True)
            break

    if max_in_spoon0 >= 0.0 or max_ratio0 >= 0.0:
        print(
            f"[Trace] summary in_spoon(last/max)={last_in_spoon0:.0f}/{max_in_spoon0:.0f} "
            f"ratio(last/max)={last_ratio0:.3f}/{max_ratio0:.3f}",
            flush=True,
        )

    env.close()
    app.close()


if __name__ == "__main__":
    main()
