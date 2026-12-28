#!/usr/bin/env python
"""
Automated reachability + joint margin check for RM65 feed scene.

Evaluates the 3 waypoint targets (above bowl, scoop bottom, mouth) using IK,
and reports pose errors and joint margin (esp. joint4) to flag "too close" layouts.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path


# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RM65 waypoint reachability & joint margin check.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-v0", help="Gym task to load.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of environments.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--steps", type=int, default=200, help="IK iterations per target.")
    parser.add_argument("--pos-threshold", type=float, default=None, help="Override position threshold (m).")
    parser.add_argument("--ori-threshold", type=float, default=None, help="Override orientation threshold (rad).")
    parser.add_argument("--margin-min", type=float, default=0.05, help="Min joint margin (rad) for OK verdict.")
    parser.add_argument("--num-restarts", type=int, default=1, help="Number of IK restarts per target.")
    parser.add_argument(
        "--init-joint-noise",
        type=float,
        default=0.0,
        help="Uniform noise (rad) added to initial arm joints for each restart.",
    )
    parser.add_argument(
        "--init-joint-random",
        action="store_true",
        help="Sample initial arm joints uniformly within joint limits (overrides init-joint-pos/noise).",
    )
    parser.add_argument(
        "--init-joint-pos",
        type=float,
        nargs=6,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        default=None,
        help="Override initial arm joints (rad).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for restart sampling.")
    parser.add_argument("--check-collisions", action="store_true", help="Enable contact sensor collision checks.")
    parser.add_argument(
        "--collision-force-threshold",
        type=float,
        default=1.0,
        help="Contact force threshold (N) to flag collision.",
    )
    parser.add_argument(
        "--collision-filter",
        type=str,
        nargs="+",
        default=None,
        help="Optional prim path expressions to filter collisions (single tool body only).",
    )
    parser.add_argument("--check-dynamics", action="store_true", help="Check joint velocity/effort limits during IK.")
    parser.add_argument(
        "--vel-limit-scale",
        type=float,
        default=1.0,
        help="Scale joint velocity limits (>=1.0 looser).",
    )
    parser.add_argument(
        "--effort-limit-scale",
        type=float,
        default=1.0,
        help="Scale joint effort limits (>=1.0 looser).",
    )
    parser.add_argument("--print-tool-frame", action="store_true", help="Print tool frame offsets for calibration.")
    parser.add_argument(
        "--joint5-limit-expand",
        type=float,
        default=None,
        help=(
            "Expand joint5 position limits by this amount (rad) on both sides. "
            "When omitted, uses RM65_J5_LIMIT_EXPAND_RAD (default: 0.12) to match the task startup event."
        ),
    )
    parser.add_argument(
        "--reset-per-target",
        action="store_true",
        help="Reset joints to default before each target (otherwise evaluate sequentially).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.utils.math import (
        euler_xyz_from_quat,
        matrix_from_quat,
        quat_conjugate,
        quat_inv,
        quat_mul,
        quat_error_magnitude,
        subtract_frame_transforms,
    )
    from isaaclab.utils.math import quat_apply
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    # Build scene from env config (robot + bowl + face + mouth)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    if args.check_collisions:
        env_cfg.scene.robot.spawn.activate_contact_sensors = True

    cmd_cfg = env_cfg.commands.ee_pose
    pos_thr = cmd_cfg.pos_threshold_end if cmd_cfg.pos_threshold_end is not None else cmd_cfg.pos_threshold
    ori_thr = cmd_cfg.ori_threshold_end if cmd_cfg.ori_threshold_end is not None else cmd_cfg.ori_threshold
    if args.pos_threshold is not None:
        pos_thr = args.pos_threshold
    if args.ori_threshold is not None:
        ori_thr = args.ori_threshold

    sim = sim_utils.SimulationContext(env_cfg.sim)
    scene = InteractiveScene(env_cfg.scene)

    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    robot = scene["robot"]
    joint_names = robot.joint_names
    arm_joint_ids = robot.find_joints(["joint[1-6]"])[0]
    joint4_id = robot.find_joints(["joint4"])[0][0]
    joint5_id = robot.find_joints(["joint5"])[0][0]
    link6_id = robot.find_bodies("Link6")[0][0]

    # Match the RM65 task's startup joint limit expansion (applies to simulation limits, not just "soft" limits).
    j5_expand = args.joint5_limit_expand
    if j5_expand is None:
        try:
            j5_expand = float(os.getenv("RM65_J5_LIMIT_EXPAND_RAD", "0.12"))
        except Exception:
            j5_expand = 0.12
    if j5_expand is not None and float(j5_expand) > 0.0:
        j5_limits = robot.data.joint_pos_limits[:, joint5_id, :].clone()
        before = j5_limits[0].tolist()
        j5_limits[:, 0] = j5_limits[:, 0] - float(j5_expand)
        j5_limits[:, 1] = j5_limits[:, 1] + float(j5_expand)
        robot.write_joint_position_limit_to_sim(j5_limits.unsqueeze(1), joint_ids=[joint5_id], env_ids=None, warn_limit_violation=False)
        after = robot.data.joint_pos_limits[0, joint5_id, :].tolist()
        print(f"[Reach] joint5_limit_expand_rad={float(j5_expand):.4f} joint5_limits_before={before} joint5_limits_after={after}", flush=True)
    try:
        tool_body_id = robot.find_bodies("spoon_tip")[0][0]
        tool_body_name = "spoon_tip"
    except Exception:
        tool_body_id = link6_id
        tool_body_name = "Link6"
    # Always use Link6 for IK jacobians (spoon_tip is a fixed body with no Jacobian row).
    ee_body_id = link6_id
    ee_jacobi_idx = ee_body_id - 1

    contact_sensor = None
    collision_filter = []
    if args.check_collisions:
        robot_prim_path = env_cfg.scene.robot.prim_path
        if args.collision_filter:
            collision_filter = list(args.collision_filter)
            sensor_prim_path = f"{robot_prim_path}/{tool_body_name}"
        else:
            sensor_prim_path = f"{robot_prim_path}/.*"
        contact_sensor_cfg = ContactSensorCfg(
            prim_path=sensor_prim_path,
            filter_prim_paths_expr=collision_filter if collision_filter else [],
            update_period=sim_dt,
            debug_vis=False,
        )
        contact_sensor = ContactSensor(cfg=contact_sensor_cfg)
        if not contact_sensor.is_initialized:
            try:
                contact_sensor._initialize_impl()
                contact_sensor._is_initialized = True
            except Exception as exc:
                print(f"[Reach] collision sensor init failed: {exc}", flush=True)
                contact_sensor = None
    collisions_enabled = args.check_collisions and contact_sensor is not None

    rng = torch.Generator(device=sim.device)
    if args.seed is not None:
        rng.manual_seed(args.seed)

    joint_vel = torch.zeros_like(robot.data.default_joint_pos)
    base_joint_targets = robot.data.default_joint_pos.clone()
    if args.init_joint_pos is not None:
        init_pos = torch.tensor(args.init_joint_pos, device=sim.device, dtype=base_joint_targets.dtype).view(1, -1)
        base_joint_targets[:, arm_joint_ids] = init_pos.expand(args.num_envs, -1)

    # IK controller (absolute pose commands)
    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik = DifferentialIKController(diff_ik_cfg, num_envs=args.num_envs, device=sim.device)

    # Waypoint definitions (match WaypointPoseCommandCfg defaults/overrides)
    bowl_pos_w = torch.tensor(env_cfg.scene.bowl.init_state.pos, device=sim.device).view(1, 3)
    mouth_pos_w = torch.tensor(env_cfg.scene.mouth.init_state.pos, device=sim.device).view(1, 3)
    mouth_prim_path = str(getattr(env_cfg.scene.mouth, "prim_path", ""))
    if "/Face/" in mouth_prim_path:
        face_pos_w = torch.tensor(env_cfg.scene.face.init_state.pos, device=sim.device).view(1, 3)
        face_rot_w = torch.tensor(env_cfg.scene.face.init_state.rot, device=sim.device).view(1, 4)
        face_scale_cfg = getattr(env_cfg.scene.face.spawn, "scale", None)
        if face_scale_cfg is None:
            face_scale = torch.ones((1, 3), device=sim.device)
        else:
            face_scale = torch.tensor(face_scale_cfg, device=sim.device).view(1, 3)
        mouth_pos_w = face_pos_w + quat_apply(face_rot_w, mouth_pos_w * face_scale)
    wp_offset_above = getattr(cmd_cfg, "wp_offset_above", None)
    if wp_offset_above is None:
        wp_offset_above = (0.0, 0.0, 0.15)
    wp_offset_bottom = getattr(cmd_cfg, "wp_offset_bottom", None)
    if wp_offset_bottom is None:
        wp_offset_bottom = (0.0, 0.0, 0.03)
    wp_above = bowl_pos_w + torch.tensor(wp_offset_above, device=sim.device).view(1, 3)
    wp_bottom = bowl_pos_w + torch.tensor(wp_offset_bottom, device=sim.device).view(1, 3)
    wp_mouth = mouth_pos_w

    # Tool orientation targets (match command cfg)
    tool_yaw_deg = float(getattr(cmd_cfg, "tool_yaw_deg", 0.0))
    scoop_tilt_deg = float(getattr(cmd_cfg, "scoop_tilt_deg", 10.0))
    yaw_half = torch.tensor([math.radians(tool_yaw_deg) / 2.0], device=sim.device)
    tilt_half = torch.tensor([math.radians(scoop_tilt_deg) / 2.0], device=sim.device)
    sin_yaw = torch.sin(yaw_half)
    cos_yaw = torch.cos(yaw_half)
    sin_tilt = torch.sin(tilt_half)
    cos_tilt = torch.cos(tilt_half)
    q_tool_yaw = torch.stack([cos_yaw, torch.zeros_like(sin_yaw), torch.zeros_like(sin_yaw), sin_yaw], dim=-1)
    q_tilt_y = torch.stack([cos_tilt, torch.zeros_like(sin_tilt), sin_tilt, torch.zeros_like(sin_tilt)], dim=-1)

    target_defs = [
        ("above", wp_above, False),
        ("scoop", wp_bottom, True),
        ("mouth", wp_mouth, False),
    ]

    # Spoon offset (tool -> flange) measured from sim when tool body exists.
    if tool_body_id != link6_id:
        link6_pos_w = robot.data.body_pos_w[:, link6_id]
        link6_quat_w = robot.data.body_quat_w[:, link6_id]
        tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
        tool_quat_w_curr = robot.data.body_quat_w[:, tool_body_id]
        spoon_offset_pos = quat_apply(quat_conjugate(link6_quat_w), tool_pos_w - link6_pos_w)
        spoon_offset_quat = quat_mul(quat_conjugate(link6_quat_w), tool_quat_w_curr)
    else:
        spoon_offset_pos = torch.tensor([0.0, 0.0, 0.15], device=sim.device).view(1, 3)
        spoon_offset_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], device=sim.device).view(1, 4)

    if args.print_tool_frame:
        offset_rpy = euler_xyz_from_quat(spoon_offset_quat)
        offset_rpy_deg = [math.degrees(v.item()) for v in offset_rpy]
        offset_pos = spoon_offset_pos.squeeze(0).tolist()
        print(
            "[Reach] tool_frame "
            f"tool={tool_body_name} offset_pos={offset_pos} offset_rpy_deg={offset_rpy_deg}",
            flush=True,
        )

    pos_limits = robot.data.soft_joint_pos_limits
    if pos_limits is None or not torch.any(pos_limits > 0):
        pos_limits = robot.data.joint_pos_limits

    def clamp_targets(targets):
        if pos_limits is None:
            return
        targets[:, arm_joint_ids] = torch.clamp(
            targets[:, arm_joint_ids], pos_limits[:, arm_joint_ids, 0], pos_limits[:, arm_joint_ids, 1]
        )

    def joint_margins():
        limits = robot.data.soft_joint_pos_limits
        if limits is None or not torch.any(limits > 0):
            limits = robot.data.joint_pos_limits
        q = robot.data.joint_pos
        low = limits[..., 0]
        high = limits[..., 1]
        margin = torch.minimum(q - low, high - q)
        margin_env = margin[0]
        min_margin = float(margin_env.min().item())
        min_idx = int(margin_env.argmin().item())
        min_joint = joint_names[min_idx]
        k = min(3, margin_env.numel())
        topk_idx = torch.argsort(margin_env)[:k].tolist()
        topk = [(joint_names[i], float(margin_env[i].item())) for i in topk_idx]
        j4_margin = float(margin_env[joint4_id].item())
        return min_margin, j4_margin, min_joint, topk

    def sample_init_joint_targets():
        targets = base_joint_targets.clone()
        if args.init_joint_random:
            if pos_limits is None:
                return targets
            low = pos_limits[:, arm_joint_ids, 0]
            high = pos_limits[:, arm_joint_ids, 1]
            rand = torch.rand(low.shape, device=sim.device, generator=rng)
            targets[:, arm_joint_ids] = low + (high - low) * rand
        elif args.init_joint_noise > 0.0:
            noise = torch.rand(targets[:, arm_joint_ids].shape, device=sim.device, generator=rng) * 2.0 - 1.0
            targets[:, arm_joint_ids] = targets[:, arm_joint_ids] + noise * args.init_joint_noise
        clamp_targets(targets)
        return targets

    def reset_joint_state(targets):
        robot.write_joint_state_to_sim(targets, joint_vel)
        robot.set_joint_position_target(targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        if contact_sensor is not None:
            contact_sensor.reset()
            contact_sensor.update(sim_dt, force_recompute=True)

    def compute_tool_quat(home_quat_w, apply_tilt):
        quat = quat_mul(home_quat_w, q_tool_yaw)
        if apply_tilt:
            quat = quat_mul(quat, q_tilt_y)
        return quat

    def get_collision_force():
        if contact_sensor is None:
            return 0.0
        if collision_filter:
            forces = contact_sensor.data.force_matrix_w
        else:
            forces = contact_sensor.data.net_forces_w
        if forces is None:
            return 0.0
        return float(forces.norm(dim=-1).max().item())

    def update_limit_ratio(values, limits, scale, current_max):
        if limits is None:
            return current_max, False
        limits_sel = limits[:, arm_joint_ids]
        valid = limits_sel > 1.0e-6
        if not torch.any(valid):
            return current_max, False
        ratio = torch.zeros_like(limits_sel)
        ratio[valid] = values.abs()[valid] / (limits_sel[valid] * scale)
        return max(current_max, float(ratio.max().item())), True

    vel_limits = robot.data.soft_joint_vel_limits
    if vel_limits is None or not torch.any(vel_limits > 0):
        vel_limits = robot.data.joint_vel_limits
    if vel_limits is not None and not torch.any(vel_limits > 0):
        vel_limits = None
    effort_limits = robot.data.joint_effort_limits
    if effort_limits is not None and not torch.any(effort_limits > 0):
        effort_limits = None

    def run_ik(tool_pos_w, tool_quat_w, joint_targets):
        # Convert tool target -> flange target (world frame) for IK on Link6.
        inv_offset_quat = quat_conjugate(spoon_offset_quat)
        flange_quat_w = quat_mul(tool_quat_w, inv_offset_quat)
        offset_pos_w = quat_apply(flange_quat_w, spoon_offset_pos)
        flange_pos_w = tool_pos_w - offset_pos_w

        # Convert target to root frame
        root_pose_w = robot.data.root_pose_w
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], flange_pos_w, flange_quat_w
        )
        target_pose_b = torch.cat([target_pos_b, target_quat_b], dim=1)

        min_margin = 1e9
        min_j4_margin = 1e9
        min_joint = "n/a"
        min_topk = None
        pos_err = 1e9
        ori_err = 1e9
        max_collision_force = 0.0
        max_vel_ratio = 0.0
        max_effort_ratio = 0.0
        has_vel_ratio = False
        has_effort_ratio = False

        for _ in range(args.steps):
            # current EE pose in root frame
            ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            # jacobian in root frame
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
            base_rot = root_pose_w[:, 3:7]
            base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
            jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
            jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])

            joint_pos = robot.data.joint_pos[:, arm_joint_ids]
            diff_ik.set_command(target_pose_b)
            joint_pos_des = diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
            joint_targets[:, arm_joint_ids] = joint_pos_des
            clamp_targets(joint_targets)

            robot.set_joint_position_target(joint_targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

            if contact_sensor is not None:
                contact_sensor.update(sim_dt, force_recompute=True)
                max_collision_force = max(max_collision_force, get_collision_force())

            # pose errors at the tool body (spoon_tip if available)
            curr_tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
            curr_tool_quat_w = robot.data.body_quat_w[:, tool_body_id]
            pos_err = float(torch.linalg.norm(curr_tool_pos_w - tool_pos_w, dim=-1).item())
            ori_err = float(quat_error_magnitude(curr_tool_quat_w, tool_quat_w).item())

            # margins
            curr_min, curr_j4, curr_joint, curr_topk = joint_margins()
            if curr_min < min_margin:
                min_margin = curr_min
                min_joint = curr_joint
                min_topk = curr_topk
            min_j4_margin = min(min_j4_margin, curr_j4)

            if args.check_dynamics:
                if robot.data.joint_vel is not None:
                    max_vel_ratio, has_vel_ratio = update_limit_ratio(
                        robot.data.joint_vel[:, arm_joint_ids], vel_limits, args.vel_limit_scale, max_vel_ratio
                    )
                if robot.data.applied_torque is not None:
                    max_effort_ratio, has_effort_ratio = update_limit_ratio(
                        robot.data.applied_torque[:, arm_joint_ids],
                        effort_limits,
                        args.effort_limit_scale,
                        max_effort_ratio,
                    )

            if pos_err <= pos_thr and ori_err <= ori_thr:
                break

        reached = (pos_err <= pos_thr) and (ori_err <= ori_thr)
        margin_ok = (min_margin >= args.margin_min) and (min_j4_margin >= args.margin_min)
        collision_ok = True
        if contact_sensor is not None:
            collision_ok = max_collision_force <= args.collision_force_threshold

        vel_ok = True
        effort_ok = True
        if args.check_dynamics:
            if has_vel_ratio and max_vel_ratio > 1.0:
                vel_ok = False
            if has_effort_ratio and max_effort_ratio > 1.0:
                effort_ok = False
        dyn_ok = vel_ok and effort_ok

        return {
            "pos_err": pos_err,
            "ori_err": ori_err,
            "min_margin": min_margin,
            "min_joint": min_joint,
            "min_topk": min_topk,
            "min_j4_margin": min_j4_margin,
            "reached": reached,
            "margin_ok": margin_ok,
            "collision_max": max_collision_force,
            "collision_ok": collision_ok,
            "max_vel_ratio": max_vel_ratio,
            "max_effort_ratio": max_effort_ratio,
            "has_vel_ratio": has_vel_ratio,
            "has_effort_ratio": has_effort_ratio,
            "dyn_ok": dyn_ok,
        }

    num_restarts = max(1, args.num_restarts)
    per_target_reset = args.reset_per_target or num_restarts > 1
    print(
        f"[Reach] pos_threshold={pos_thr:.3f} ori_threshold={ori_thr:.3f} margin_min={args.margin_min:.3f} "
        f"restarts={num_restarts} reset_per_target={per_target_reset} "
        f"collision={'on' if collisions_enabled else 'off'} "
        f"dynamics={'on' if args.check_dynamics else 'off'}",
        flush=True,
    )

    verdict_ok = True
    reasons = []

    joint_targets = None
    home_tool_quat_base = None
    if not per_target_reset:
        joint_targets = sample_init_joint_targets()
        reset_joint_state(joint_targets)
        # Match WaypointPoseCommand: define tool yaw relative to the tool body (spoon_tip) "home" orientation.
        home_tool_quat_base = robot.data.body_quat_w[:, tool_body_id].clone()

    for name, tool_pos_w, apply_tilt in target_defs:
        best = None
        if per_target_reset:
            for restart_idx in range(num_restarts):
                joint_targets = sample_init_joint_targets()
                reset_joint_state(joint_targets)
                # Match WaypointPoseCommand: define tool yaw relative to the tool body (spoon_tip) "home" orientation.
                home_tool_quat_w = robot.data.body_quat_w[:, tool_body_id].clone()
                tool_quat_w = compute_tool_quat(home_tool_quat_w, apply_tilt)
                result = run_ik(tool_pos_w, tool_quat_w, joint_targets)
                result["restart_idx"] = restart_idx
                result["err_score"] = result["pos_err"] + result["ori_err"]
                result["ok"] = (
                    result["reached"]
                    and result["margin_ok"]
                    and result["collision_ok"]
                    and result["dyn_ok"]
                )
                if best is None:
                    best = result
                else:
                    if result["ok"] and not best["ok"]:
                        best = result
                    elif result["ok"] == best["ok"]:
                        if result["err_score"] < best["err_score"] - 1.0e-6:
                            best = result
                        elif abs(result["err_score"] - best["err_score"]) <= 1.0e-6:
                            if result["min_margin"] > best["min_margin"]:
                                best = result
        else:
            tool_quat_w = compute_tool_quat(home_tool_quat_base, apply_tilt)
            result = run_ik(tool_pos_w, tool_quat_w, joint_targets)
            result["restart_idx"] = 0
            result["err_score"] = result["pos_err"] + result["ori_err"]
            result["ok"] = (
                result["reached"]
                and result["margin_ok"]
                and result["collision_ok"]
                and result["dyn_ok"]
            )
            best = result

        topk_str = "n/a"
        if best["min_topk"]:
            topk_str = ", ".join([f"{n}:{v:.3f}" for n, v in best["min_topk"]])
        extra_fields = []
        if collisions_enabled:
            extra_fields.append(f"coll={best['collision_max']:.3f} coll_ok={best['collision_ok']}")
        if args.check_dynamics:
            vel_ratio = f"{best['max_vel_ratio']:.2f}" if best["has_vel_ratio"] else "n/a"
            effort_ratio = f"{best['max_effort_ratio']:.2f}" if best["has_effort_ratio"] else "n/a"
            extra_fields.append(f"vel_ratio={vel_ratio} effort_ratio={effort_ratio} dyn_ok={best['dyn_ok']}")
        if num_restarts > 1:
            extra_fields.append(f"best_restart={best['restart_idx'] + 1}/{num_restarts}")
        extra_str = ""
        if extra_fields:
            extra_str = " " + " ".join(extra_fields)

        print(
            f"[Reach] target={name:5s} pos_err={best['pos_err']:.4f} ori_err={best['ori_err']:.4f} "
            f"min_margin={best['min_margin']:.3f}({best['min_joint']}) topk=[{topk_str}] "
            f"j4_margin={best['min_j4_margin']:.3f} reached={best['reached']} "
            f"margin_ok={best['margin_ok']} tool={tool_body_name}{extra_str}",
            flush=True,
        )

        if not best["reached"]:
            verdict_ok = False
            reasons.append(f"{name}:not_reached")
        if not best["margin_ok"]:
            verdict_ok = False
            reasons.append(f"{name}:margin_low")
        if collisions_enabled and not best["collision_ok"]:
            verdict_ok = False
            reasons.append(f"{name}:collision")
        if args.check_dynamics:
            if best["has_vel_ratio"] and best["max_vel_ratio"] > 1.0:
                verdict_ok = False
                reasons.append(f"{name}:vel_limit")
            if best["has_effort_ratio"] and best["max_effort_ratio"] > 1.0:
                verdict_ok = False
                reasons.append(f"{name}:effort_limit")

    verdict = "OK" if verdict_ok else "TOO_CLOSE"
    print(f"[Reach] verdict={verdict}", flush=True)
    if reasons:
        print(f"[Reach] reasons={','.join(reasons)}", flush=True)

    # Isaac Sim shutdown sometimes hangs in headless CI-like runs.
    # Close asynchronously and force-exit so this script is usable in automated sweeps.
    import os
    import sys
    import threading

    def _close_app():
        try:
            simulation_app.close()
        except Exception:
            pass

    t = threading.Thread(target=_close_app, daemon=True)
    t.start()
    t.join(timeout=2.0)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
