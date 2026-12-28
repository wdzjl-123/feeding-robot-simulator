#!/usr/bin/env python
"""
Interactive RM65 scene tuner: drag Bowl/Face in the viewport and auto-check reachability.

Usage (GUI):
  ./isaaclab.sh -p tools/interactive_rm65_scene_tuner.py \\
    --task Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0

Optionally save the current layout (written after each auto-check):
  ./isaaclab.sh -p tools/interactive_rm65_scene_tuner.py --save-path /tmp/scene_cfg_live.json

Notes:
  - This tool watches the world poses of Bowl/Face/Mouth and runs an IK-based reachability
    check against the same waypoint definitions used by the task (above bowl, scoop bottom, mouth).
  - Set `RM65_SCENE_CFG=...` before launching to start from a specific scene JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import sys


# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive RM65 scene tuner (drag + reachability check).")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0",
        help="Gym task to load.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of environments.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer (no dragging).")
    parser.add_argument("--once", action="store_true", help="Run a single check and exit.")
    parser.add_argument(
        "--unlock-bowl",
        action="store_true",
        default=True,
        help=(
            "Disable bowl rigid-body at runtime so it can be moved with the viewport gizmo "
            "while simulation is running. "
            "This does NOT change the saved JSON (only affects the live stage)."
        ),
    )
    parser.add_argument(
        "--no-unlock-bowl",
        dest="unlock_bowl",
        action="store_false",
        help="Do not modify bowl rigid-body settings.",
    )

    parser.add_argument("--steps", type=int, default=200, help="IK iterations per target.")
    parser.add_argument("--pos-threshold", type=float, default=None, help="Override position threshold (m).")
    parser.add_argument("--ori-threshold", type=float, default=None, help="Override orientation threshold (rad).")
    parser.add_argument("--margin-min", type=float, default=0.05, help="Min joint margin (rad).")
    parser.add_argument(
        "--print-poses",
        action="store_true",
        default=True,
        help="Print Bowl/Face/Mouth poses whenever a reachability check runs.",
    )
    parser.add_argument(
        "--no-print-poses",
        dest="print_poses",
        action="store_false",
        help="Disable pose printing.",
    )

    parser.add_argument(
        "--check-period-s",
        type=float,
        default=0.5,
        help="Minimum seconds between checks while dragging.",
    )
    parser.add_argument(
        "--debounce-s",
        type=float,
        default=0.15,
        help="Wait this long after the last detected movement before re-checking.",
    )
    parser.add_argument(
        "--print-on-move",
        action="store_true",
        default=True,
        help="Print Bowl/Face/Mouth poses once after each drag (even if IK check is rate-limited).",
    )
    parser.add_argument(
        "--no-print-on-move",
        dest="print_on_move",
        action="store_false",
        help="Disable printing poses after each drag.",
    )
    parser.add_argument(
        "--pose-print-period-s",
        type=float,
        default=0.0,
        help="Minimum seconds between pose prints while dragging (0=print once per drag).",
    )
    parser.add_argument("--pos-eps", type=float, default=0.001, help="Movement epsilon (m) to trigger re-check.")
    parser.add_argument(
        "--rot-eps-deg",
        type=float,
        default=0.5,
        help="Rotation epsilon (deg) to trigger re-check.",
    )
    parser.add_argument(
        "--watch-mouth",
        action="store_true",
        default=False,
        help=(
            "Also watch Mouth world pose for changes. Disabled by default because the Mouth sphere is a rigid-body and "
            "may jitter slightly under PhysX, which can prevent the debounce-based trigger from firing."
        ),
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Optional scene cfg JSON output path (overwritten after each check).",
    )
    return parser.parse_args()


def _as_list(x) -> list[float]:
    return [float(v) for v in x]


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.scene import InteractiveScene
    from isaacsim.core.utils.xforms import get_world_pose as usd_get_world_pose
    import omni.usd
    from isaaclab.utils.math import (
        euler_xyz_from_quat,
        matrix_from_quat,
        quat_apply,
        quat_conjugate,
        quat_error_magnitude,
        quat_inv,
        quat_mul,
        subtract_frame_transforms,
    )
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    if args.num_envs != 1 and not args.headless:
        print(
            f"[Tune] Warning: num_envs={args.num_envs} with GUI is supported, but dragging affects env_0 only.",
            flush=True,
        )

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device

    # For interactive tuning, make the bowl *non-physics* so viewport dragging persists while sim is running.
    # Otherwise PhysX will keep overwriting the USD xform (you drag it and it snaps back).
    if (not args.headless) and args.unlock_bowl:
        try:
            bowl_cfg = getattr(env_cfg.scene, "bowl", None)
            bowl_spawn = getattr(bowl_cfg, "spawn", None) if bowl_cfg is not None else None
            if bowl_spawn is not None:
                if hasattr(bowl_spawn, "rigid_props"):
                    bowl_spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
                        rigid_body_enabled=False,
                        kinematic_enabled=False,
                    )
                if hasattr(bowl_spawn, "collision_props"):
                    bowl_spawn.collision_props = sim_utils.CollisionPropertiesCfg(collision_enabled=False)
                print("[Tune] bowl physics disabled for interactive dragging (spawn cfg).", flush=True)
        except Exception as exc:
            print(f"[Tune] bowl spawn cfg patch failed: {exc}", flush=True)

    cmd_cfg = env_cfg.commands.ee_pose
    pos_thr = cmd_cfg.pos_threshold_end if cmd_cfg.pos_threshold_end is not None else cmd_cfg.pos_threshold
    ori_thr = cmd_cfg.ori_threshold_end if cmd_cfg.ori_threshold_end is not None else cmd_cfg.ori_threshold
    if args.pos_threshold is not None:
        pos_thr = float(args.pos_threshold)
    if args.ori_threshold is not None:
        ori_thr = float(args.ori_threshold)

    sim = sim_utils.SimulationContext(env_cfg.sim)
    if not args.headless:
        sim.set_camera_view(eye=[1.2, -1.0, 0.8], target=[0.3, 0.0, 0.2])
    scene = InteractiveScene(env_cfg.scene)

    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    robot = scene["robot"]
    bowl_cfg = getattr(env_cfg.scene, "bowl", None)
    face_cfg = getattr(env_cfg.scene, "face", None)
    mouth_cfg = getattr(env_cfg.scene, "mouth", None)

    bowl_prim_paths = sim_utils.find_matching_prim_paths(getattr(bowl_cfg, "prim_path", ""))
    face_prim_paths = sim_utils.find_matching_prim_paths(getattr(face_cfg, "prim_path", ""))
    mouth_prim_paths = sim_utils.find_matching_prim_paths(getattr(mouth_cfg, "prim_path", ""))

    bowl_prim_path = bowl_prim_paths[0] if bowl_prim_paths else "/World/envs/env_0/Bowl"
    face_prim_path = face_prim_paths[0] if face_prim_paths else "/World/envs/env_0/Face"
    mouth_prim_path = mouth_prim_paths[0] if mouth_prim_paths else "/World/envs/env_0/Face/Mouth"

    # Make bowl interactively draggable even if it was spawned as a rigid-body:
    # the viewport gizmo edits USD xforms, but PhysX overwrites them every step.
    if (not args.headless) and args.unlock_bowl:
        try:
            ok_rb = sim_utils.modify_rigid_body_properties(
                bowl_prim_path,
                sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False, kinematic_enabled=False),
            )
            ok_col = sim_utils.modify_collision_properties(
                bowl_prim_path, sim_utils.CollisionPropertiesCfg(collision_enabled=False)
            )
            print(f"[Tune] bowl runtime unlock: rigid_body={bool(ok_rb)} collision={bool(ok_col)}", flush=True)
        except Exception as exc:
            print(f"[Tune] bowl runtime unlock failed: {exc}", flush=True)

    bowl = None
    face = None
    mouth = None
    try:
        bowl = scene["bowl"]
    except Exception:
        pass
    try:
        face = scene["face"]
    except Exception:
        pass
    try:
        mouth = scene["mouth"]
    except Exception:
        pass

    joint_names = robot.joint_names
    arm_joint_ids = robot.find_joints(["joint[1-6]"])[0]
    joint4_id = robot.find_joints(["joint4"])[0][0]
    joint5_id = robot.find_joints(["joint5"])[0][0]
    link6_id = robot.find_bodies("Link6")[0][0]
    tool_body_id = link6_id
    tool_body_name = "Link6"
    try:
        tool_body_id = robot.find_bodies("spoon_tip")[0][0]
        tool_body_name = "spoon_tip"
    except Exception:
        pass
    ee_body_id = link6_id
    ee_jacobi_idx = ee_body_id - 1

    # Expand joint5 limits to match the task startup event (same behavior as tools/check_rm65_reachability.py).
    try:
        j5_expand_rad = float(os.getenv("RM65_J5_LIMIT_EXPAND_RAD", "0.12"))
    except Exception:
        j5_expand_rad = 0.12
    if j5_expand_rad > 0.0:
        j5_limits = robot.data.joint_pos_limits[:, joint5_id, :].clone()
        j5_limits[:, 0] = j5_limits[:, 0] - j5_expand_rad
        j5_limits[:, 1] = j5_limits[:, 1] + j5_expand_rad
        robot.write_joint_position_limit_to_sim(
            j5_limits.unsqueeze(1),
            joint_ids=[joint5_id],
            env_ids=None,
            warn_limit_violation=False,
        )

    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik = DifferentialIKController(diff_ik_cfg, num_envs=args.num_envs, device=sim.device)

    joint_targets = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(joint_targets)

    def read_pose_usd(prim_path: str) -> tuple[torch.Tensor, torch.Tensor]:
        pos_np, quat_np = usd_get_world_pose(prim_path, fabric=False)
        pos_t = torch.tensor(pos_np, device=sim.device, dtype=torch.float32).view(1, 3)
        quat_t = torch.tensor(quat_np, device=sim.device, dtype=torch.float32).view(1, 4)
        return pos_t, quat_t

    def clamp_targets() -> None:
        limits = robot.data.soft_joint_pos_limits
        if limits is None or not torch.any(limits > 0):
            limits = robot.data.joint_pos_limits
        joint_targets[:, arm_joint_ids] = torch.clamp(
            joint_targets[:, arm_joint_ids], limits[:, arm_joint_ids, 0], limits[:, arm_joint_ids, 1]
        )

    def reset_robot() -> None:
        joint_targets[:] = robot.data.default_joint_pos
        clamp_targets()
        robot.write_joint_state_to_sim(joint_targets, joint_vel)
        robot.set_joint_position_target(joint_targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

    def joint_margins() -> tuple[float, float, str, list[tuple[str, float]]]:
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

    def read_pose(asset) -> tuple[torch.Tensor, torch.Tensor]:
        if asset is None:
            raise RuntimeError("Asset is None.")
        if hasattr(asset, "data") and hasattr(asset.data, "root_pos_w"):
            pos = asset.data.root_pos_w
            quat = getattr(asset.data, "root_quat_w", None)
            if quat is None:
                root_pose = getattr(asset.data, "root_pose_w", None)
                if root_pose is not None:
                    quat = root_pose[:, 3:7]
            if quat is None:
                raise RuntimeError(f"Unable to read quaternion from asset type={type(asset)}")
            return pos, quat
        if hasattr(asset, "get_world_poses"):
            pos, quat = asset.get_world_poses()
            pos_t = pos if torch.is_tensor(pos) else torch.as_tensor(pos, device=sim.device, dtype=torch.float32)
            quat_t = quat if torch.is_tensor(quat) else torch.as_tensor(quat, device=sim.device, dtype=torch.float32)
            return pos_t.view(-1, 3), quat_t.view(-1, 4)
        if hasattr(asset, "get_world_pose"):
            pos, quat = asset.get_world_pose()
            pos_t = pos if torch.is_tensor(pos) else torch.as_tensor(pos, device=sim.device, dtype=torch.float32)
            quat_t = quat if torch.is_tensor(quat) else torch.as_tensor(quat, device=sim.device, dtype=torch.float32)
            return pos_t.view(1, 3), quat_t.view(1, 4)
        raise RuntimeError(f"Unsupported asset type for read_pose: {type(asset)}")

    def snapshot_pose(pose: tuple[torch.Tensor, torch.Tensor] | None):
        if pose is None:
            return None
        pos, quat = pose
        return pos.clone(), quat.clone()

    reset_robot()

    # Spoon offset (tool -> flange) measured from sim when tool body exists.
    if tool_body_id != link6_id:
        link6_pos_w = robot.data.body_pos_w[:, link6_id]
        link6_quat_w = robot.data.body_quat_w[:, link6_id]
        tool_pos_w0 = robot.data.body_pos_w[:, tool_body_id]
        tool_quat_w0 = robot.data.body_quat_w[:, tool_body_id]
        spoon_offset_pos = quat_apply(quat_conjugate(link6_quat_w), tool_pos_w0 - link6_pos_w)
        spoon_offset_quat = quat_mul(quat_conjugate(link6_quat_w), tool_quat_w0)
    else:
        spoon_offset_pos = torch.tensor([0.0, 0.0, 0.15], device=sim.device).view(1, 3)
        spoon_offset_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], device=sim.device).view(1, 4)

    offset_rpy = euler_xyz_from_quat(spoon_offset_quat)
    offset_rpy_deg = [math.degrees(v.item()) for v in offset_rpy]
    print(
        "[Tune] tool_frame "
        f"tool={tool_body_name} offset_pos={_as_list(spoon_offset_pos.squeeze(0))} offset_rpy_deg={offset_rpy_deg}",
        flush=True,
    )

    wp_offset_above = getattr(cmd_cfg, "wp_offset_above", None) or (0.0, 0.0, 0.15)
    wp_offset_bottom = getattr(cmd_cfg, "wp_offset_bottom", None) or (0.0, 0.0, 0.03)
    wp_offset_above_t = torch.tensor(wp_offset_above, device=sim.device).view(1, 3)
    wp_offset_bottom_t = torch.tensor(wp_offset_bottom, device=sim.device).view(1, 3)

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

    def compute_tool_quat(home_quat_w: torch.Tensor, apply_tilt: bool) -> torch.Tensor:
        quat = quat_mul(home_quat_w, q_tool_yaw)
        if apply_tilt:
            quat = quat_mul(quat, q_tilt_y)
        return quat

    def run_ik(tool_pos_w: torch.Tensor, tool_quat_w: torch.Tensor) -> dict[str, Any]:
        # Reset so each target is evaluated independently.
        reset_robot()
        home_tool_quat_w = robot.data.body_quat_w[:, tool_body_id].clone()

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
        min_topk = []
        pos_err = 1e9
        ori_err = 1e9

        for _ in range(args.steps):
            ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )

            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
            base_rot = root_pose_w[:, 3:7]
            base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
            jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
            jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])

            joint_pos = robot.data.joint_pos[:, arm_joint_ids]
            diff_ik.set_command(target_pose_b)
            joint_pos_des = diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
            joint_targets[:, arm_joint_ids] = joint_pos_des
            clamp_targets()

            robot.set_joint_position_target(joint_targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

            curr_tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
            curr_tool_quat_w = robot.data.body_quat_w[:, tool_body_id]
            pos_err = float(torch.linalg.norm(curr_tool_pos_w - tool_pos_w, dim=-1).item())
            ori_err = float(quat_error_magnitude(curr_tool_quat_w, tool_quat_w).item())

            curr_min, curr_j4, curr_joint, curr_topk = joint_margins()
            if curr_min < min_margin:
                min_margin = curr_min
                min_joint = curr_joint
                min_topk = curr_topk
            min_j4_margin = min(min_j4_margin, curr_j4)

            if pos_err <= pos_thr and ori_err <= ori_thr:
                break

        reached = (pos_err <= pos_thr) and (ori_err <= ori_thr)
        margin_ok = (min_margin >= args.margin_min) and (min_j4_margin >= args.margin_min)

        return {
            "reached": reached,
            "pos_err": pos_err,
            "ori_err": ori_err,
            "min_margin": float(min_margin),
            "min_j4_margin": float(min_j4_margin),
            "min_joint": min_joint,
            "min_topk": min_topk,
            "home_tool_quat_w": home_tool_quat_w,
            "margin_ok": margin_ok,
        }

    def compute_targets() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        bowl_pos_w, _ = read_pose_usd(bowl_prim_path)
        try:
            mouth_pos_w, _ = read_pose_usd(mouth_prim_path)
        except Exception:
            mouth_pos_w = torch.tensor(env_cfg.scene.mouth.init_state.pos, device=sim.device).view(1, 3)

        wp_above = bowl_pos_w + wp_offset_above_t
        wp_bottom = bowl_pos_w + wp_offset_bottom_t
        wp_mouth = mouth_pos_w

        reset_robot()
        home_tool_quat = robot.data.body_quat_w[:, tool_body_id].clone()
        return {
            "above": (wp_above, compute_tool_quat(home_tool_quat, apply_tilt=False)),
            "scoop": (wp_bottom, compute_tool_quat(home_tool_quat, apply_tilt=True)),
            "mouth": (wp_mouth, compute_tool_quat(home_tool_quat, apply_tilt=False)),
        }

    def save_scene_cfg(path: str) -> None:
        try:
            bowl_pos_w, bowl_quat_w = read_pose_usd(bowl_prim_path)
            face_pos_w, face_quat_w = read_pose_usd(face_prim_path)
        except Exception as exc:
            print(f"[Tune] save_scene_cfg skipped (pose read failed): {exc}", flush=True)
            return
        mouth_pos_w = None
        mouth_quat_w = None
        try:
            mouth_pos_w, mouth_quat_w = read_pose_usd(mouth_prim_path)
        except Exception:
            pass

        face_scale_cfg = getattr(env_cfg.scene.face.spawn, "scale", None)
        if face_scale_cfg is None:
            face_scale = 0.003
            face_scale_vec = torch.ones((3,), device=sim.device)
        else:
            if isinstance(face_scale_cfg, (list, tuple)) and len(face_scale_cfg) == 3:
                face_scale_vec = torch.tensor([float(v) for v in face_scale_cfg], device=sim.device)
                if abs(float(face_scale_cfg[0]) - float(face_scale_cfg[1])) < 1e-9 and abs(
                    float(face_scale_cfg[0]) - float(face_scale_cfg[2])
                ) < 1e-9:
                    face_scale = float(face_scale_cfg[0])
                else:
                    face_scale = [float(v) for v in face_scale_cfg]
            else:
                face_scale = float(face_scale_cfg)
                face_scale_vec = torch.tensor([float(face_scale_cfg)] * 3, device=sim.device)

        mouth_local_pos = None
        mouth_local_quat = None
        if mouth_pos_w is not None and mouth_quat_w is not None:
            d = (mouth_pos_w[0] - face_pos_w[0]) / face_scale_vec
            # local = inv(face) * world
            mouth_local_pos = quat_apply(quat_inv(face_quat_w[0:1]), d.view(1, 3))[0]
            mouth_local_quat = quat_mul(quat_conjugate(face_quat_w[0:1]), mouth_quat_w[0:1])[0]

        out: dict[str, Any] = {
            "scene_yaw_deg": 0.0,
            "scene": {
                "bowl": {"pos": _as_list(bowl_pos_w[0]), "rot": _as_list(bowl_quat_w[0])},
                "face": {"pos": _as_list(face_pos_w[0]), "rot": _as_list(face_quat_w[0]), "scale": face_scale},
                "mouth": {
                    "local_pos": _as_list(mouth_local_pos) if mouth_local_pos is not None else [0.0, 0.0, 0.0],
                    "local_rot": _as_list(mouth_local_quat) if mouth_local_quat is not None else [1.0, 0.0, 0.0, 0.0],
                },
            },
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[Tune] wrote scene cfg: {path}", flush=True)
        print(f"[Tune] run with: RM65_SCENE_CFG={path}", flush=True)

    def do_check(reason: str) -> None:
        if args.print_poses:
            try:
                pose_fields = []
                bowl_pos_w, bowl_quat_w = read_pose_usd(bowl_prim_path)
                pose_fields.append(f"bowl.pos={_as_list(bowl_pos_w[0])}")
                pose_fields.append(f"bowl.rot={_as_list(bowl_quat_w[0])}")
                face_pos_w, face_quat_w = read_pose_usd(face_prim_path)
                pose_fields.append(f"face.pos={_as_list(face_pos_w[0])}")
                pose_fields.append(f"face.rot={_as_list(face_quat_w[0])}")
                try:
                    mouth_pos_w, mouth_quat_w = read_pose_usd(mouth_prim_path)
                    pose_fields.append(f"mouth.world_pos={_as_list(mouth_pos_w[0])}")
                    pose_fields.append(f"mouth.world_rot={_as_list(mouth_quat_w[0])}")
                except Exception:
                    mouth_pos_w = None
                    mouth_quat_w = None

                if mouth_pos_w is not None and mouth_quat_w is not None:
                        face_scale_cfg = getattr(env_cfg.scene.face.spawn, "scale", None)
                        if face_scale_cfg is None:
                            face_scale_vec = torch.ones((3,), device=sim.device)
                        else:
                            if isinstance(face_scale_cfg, (list, tuple)) and len(face_scale_cfg) == 3:
                                face_scale_vec = torch.tensor([float(v) for v in face_scale_cfg], device=sim.device)
                            else:
                                face_scale_vec = torch.tensor([float(face_scale_cfg)] * 3, device=sim.device)
                        d = (mouth_pos_w[0] - face_pos_w[0]) / face_scale_vec
                        mouth_local_pos = quat_apply(quat_inv(face_quat_w[0:1]), d.view(1, 3))[0]
                        mouth_local_quat = quat_mul(quat_conjugate(face_quat_w[0:1]), mouth_quat_w[0:1])[0]
                        pose_fields.append(f"mouth.local_pos={_as_list(mouth_local_pos)}")
                        pose_fields.append(f"mouth.local_rot={_as_list(mouth_local_quat)}")
                if pose_fields:
                    print(f"[Tune] poses ({reason}): " + " ".join(pose_fields), flush=True)
            except Exception as exc:
                print(f"[Tune] pose print failed: {exc}", flush=True)

        # Ensure physics can step even if the user keeps the timeline paused.
        # Temporarily play the timeline for the IK reachability check, then restore it.
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        was_playing = bool(timeline.is_playing())
        if not was_playing:
            try:
                timeline.play()
                for _ in range(3):
                    sim.render()
            except Exception as exc:
                print(f"[Tune] timeline.play() failed: {exc}", flush=True)

        targets = compute_targets()
        verdict_ok = True
        print(
            f"[Tune] check reason={reason} "
            f"pos_thr={pos_thr:.4f} ori_thr={ori_thr:.4f} "
            f"margin_min={args.margin_min:.3f}",
            flush=True,
        )
        if pos_thr > 0.05:
            print(
                f"[Tune] note: pos_thr={pos_thr:.3f}m is loose; verdict=OK does NOT imply spoon touches geometry "
                "(contact is not checked).",
                flush=True,
            )
        for name, (pos_w, quat_w) in targets.items():
            result = run_ik(pos_w, quat_w)
            topk_str = ", ".join([f"{n}:{v:.3f}" for n, v in result["min_topk"]]) if result["min_topk"] else "n/a"
            ok = bool(result["reached"]) and bool(result["margin_ok"])
            verdict_ok = verdict_ok and ok
            print(
                f"[Tune] target={name:5s} ok={ok} reached={result['reached']} "
                f"pos_err={result['pos_err']:.4f} ori_err={result['ori_err']:.4f} "
                f"min_margin={result['min_margin']:.3f}({result['min_joint']}) "
                f"j4_margin={result['min_j4_margin']:.3f} topk=[{topk_str}]",
                flush=True,
            )
        print(f"[Tune] verdict={'OK' if verdict_ok else 'FAIL'}", flush=True)
        if args.save_path:
            save_scene_cfg(args.save_path)
        if not was_playing:
            try:
                timeline.pause()
            except Exception:
                pass

    def get_snapshots():
        return {
            "bowl": snapshot_pose(read_pose_usd(bowl_prim_path)),
            "face": snapshot_pose(read_pose_usd(face_prim_path)),
            "mouth": snapshot_pose(read_pose_usd(mouth_prim_path)) if args.watch_mouth else None,
        }

    # Baseline poses for movement detection (env_0 only).
    baseline = get_snapshots()

    def moved(baseline, current) -> bool:
        if baseline is None or current is None:
            return False
        bpos, brot = baseline
        cpos, crot = current
        dp = float(torch.linalg.norm(cpos[0] - bpos[0]).item())
        drot = float(quat_error_magnitude(crot[0:1], brot[0:1]).item())
        return (dp > args.pos_eps) or (drot > math.radians(args.rot_eps_deg))

    last_check_t = 0.0
    last_change_t = 0.0
    pose_dirty = True
    check_dirty = True
    last_pose_print_t = 0.0

    def shutdown(force: bool) -> None:
        if not force:
            simulation_app.close()
            return
        # Isaac Sim shutdown can hang in headless runs; close asynchronously then force-exit.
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
        os._exit(0)  # noqa: SLF001

    if args.once:
        do_check(reason="once")
        shutdown(force=args.headless)
        return

    print(
        "[Tune] Ready. Drag Bowl/Face in the viewport (Translate/Rotate) and watch console for re-check results.",
        flush=True,
    )
    print(
        f"[Tune] watching: bowl={bowl_prim_path} face={face_prim_path} "
        f"mouth={mouth_prim_path if args.watch_mouth else 'OFF'} "
        f"eps: pos={args.pos_eps:.6f}m rot={args.rot_eps_deg:.3f}deg "
        f"debounce={args.debounce_s:.3f}s period={args.check_period_s:.3f}s",
        flush=True,
    )
    if args.save_path:
        print(f"[Tune] Auto-saving scene cfg to: {args.save_path}", flush=True)

    # Always run once at startup so you see the current poses immediately.
    do_check(reason="startup")
    last_check_t = time.time()
    last_change_t = last_check_t
    pose_dirty = False
    check_dirty = False
    last_pose_print_t = last_check_t
    prev = get_snapshots()
    # Also track the currently selected prim (often users drag a child mesh prim instead of the root).
    usd_ctx = omni.usd.get_context()
    selection = usd_ctx.get_selection()
    selected_path = None
    selected_prev = None
    selected_dirty = False
    selected_last_change_t = last_check_t

    while simulation_app.is_running():
        # Do not call sim.step() here: it blocks when timeline is paused and prevents reacting to viewport edits.
        # We only need UI updates + USD xforms to detect dragging.
        sim.render()

        now = time.time()
        curr = get_snapshots()

        changed = moved(prev.get("bowl"), curr.get("bowl")) or moved(prev.get("face"), curr.get("face")) or moved(
            prev.get("mouth"), curr.get("mouth")
        )
        prev = curr

        if changed:
            pose_dirty = True
            check_dirty = True
            last_change_t = now

        settled = (now - last_change_t) >= args.debounce_s

        # Print updated poses once per drag (or at a limited rate if configured).
        if args.print_on_move and pose_dirty and settled:
            if args.pose_print_period_s <= 0.0 or (now - last_pose_print_t) >= args.pose_print_period_s:
                if args.print_poses:
                    # Reuse do_check's pose printer without running IK.
                    try:
                        bowl_pos_w, bowl_quat_w = read_pose_usd(bowl_prim_path)
                        face_pos_w, face_quat_w = read_pose_usd(face_prim_path)
                        msg = (
                            f"[Tune] poses (moved): "
                            f"bowl.pos={_as_list(bowl_pos_w[0])} bowl.rot={_as_list(bowl_quat_w[0])} "
                            f"face.pos={_as_list(face_pos_w[0])} face.rot={_as_list(face_quat_w[0])}"
                        )
                        try:
                            mouth_pos_w, mouth_quat_w = read_pose_usd(mouth_prim_path)
                            msg += (
                                f" mouth.world_pos={_as_list(mouth_pos_w[0])} "
                                f"mouth.world_rot={_as_list(mouth_quat_w[0])}"
                            )
                        except Exception:
                            pass
                        print(msg, flush=True)
                    except Exception as exc:
                        print(f"[Tune] pose print failed: {exc}", flush=True)
                last_pose_print_t = now
                pose_dirty = False

        # Rate-limited IK reachability re-check.
        if check_dirty and settled and (now - last_check_t) >= args.check_period_s:
            do_check(reason="pose_changed")
            last_check_t = now
            check_dirty = False

        # Selected prim pose print (helps when user drags a child mesh under Bowl/Face).
        try:
            sel_paths = selection.get_selected_prim_paths()
        except Exception:
            sel_paths = []
        sel_candidate = None
        for p in sel_paths:
            if (
                p == bowl_prim_path
                or p.startswith(bowl_prim_path + "/")
                or p == face_prim_path
                or p.startswith(face_prim_path + "/")
            ):
                sel_candidate = p
                break

        if sel_candidate != selected_path:
            selected_path = sel_candidate
            selected_prev = snapshot_pose(read_pose_usd(selected_path)) if selected_path else None
            selected_dirty = False
            selected_last_change_t = now
            if selected_path:
                print(f"[Tune] selected={selected_path}", flush=True)

        if selected_path and selected_prev is not None:
            sel_curr = snapshot_pose(read_pose_usd(selected_path))
            sel_changed = moved(selected_prev, sel_curr)
            selected_prev = sel_curr
            if sel_changed:
                selected_dirty = True
                selected_last_change_t = now
            if selected_dirty and (now - selected_last_change_t) >= args.debounce_s:
                pos_w, quat_w = read_pose_usd(selected_path)
                root_hint = None
                if selected_path.startswith(bowl_prim_path + "/"):
                    root_hint = bowl_prim_path
                elif selected_path.startswith(face_prim_path + "/"):
                    root_hint = face_prim_path
                if root_hint:
                    print(
                        f"[Tune] selected_pose path={selected_path} pos={_as_list(pos_w[0])} rot={_as_list(quat_w[0])} "
                        f"(note: this is a child prim; move root {root_hint} to affect RM65_SCENE_CFG)",
                        flush=True,
                    )
                else:
                    print(
                        f"[Tune] selected_pose path={selected_path} pos={_as_list(pos_w[0])} rot={_as_list(quat_w[0])}",
                        flush=True,
                    )
                selected_dirty = False

    shutdown(force=args.headless)


if __name__ == "__main__":
    main()
