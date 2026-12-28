#!/usr/bin/env python
"""
Random search for RM65 feed scene coordinates.

Searches bowl and face/mouth positions (independent translation) plus a yaw
rotation of face/mouth around the bowl, and ranks candidates by reachability,
joint margin, and pose error.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
    parser = argparse.ArgumentParser(description="Search RM65 scene coordinates for reachability.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-v0", help="Gym task to load.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of environments.")
    parser.add_argument("--samples", type=int, default=200, help="Random samples to evaluate.")
    parser.add_argument("--steps", type=int, default=200, help="IK iterations per target.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--topk", type=int, default=5, help="Number of best candidates to print.")
    parser.add_argument(
        "--report-every",
        type=int,
        default=0,
        help="Report progress every N samples (0 = auto).",
    )
    parser.add_argument("--headless", action="store_true", default=True, help="Run headless (default).")
    parser.add_argument("--no-headless", dest="headless", action="store_false", help="Enable viewer.")

    # bowl translation range (meters)
    parser.add_argument("--bowl-dx", type=float, default=0.10, help="Bowl X range (+/- meters).")
    parser.add_argument("--bowl-dy", type=float, default=0.05, help="Bowl Y range (+/- meters).")
    parser.add_argument("--bowl-dz", type=float, default=0.05, help="Bowl Z range (+/- meters).")
    # face/mouth translation range (meters)
    parser.add_argument("--face-dx", type=float, default=0.10, help="Face X range (+/- meters).")
    parser.add_argument("--face-dy", type=float, default=0.05, help="Face Y range (+/- meters).")
    parser.add_argument("--face-dz", type=float, default=0.05, help="Face Z range (+/- meters).")
    parser.add_argument("--mouth-dx", type=float, default=None, help="Mouth X range (+/- meters).")
    parser.add_argument("--mouth-dy", type=float, default=None, help="Mouth Y range (+/- meters).")
    parser.add_argument("--mouth-dz", type=float, default=None, help="Mouth Z range (+/- meters).")
    # yaw rotation range (degrees)
    parser.add_argument("--yaw-range", type=float, default=20.0, help="Yaw rotation range (+/- degrees).")
    parser.add_argument(
        "--tool-yaw-range",
        type=float,
        default=0.0,
        help="Tool yaw range (+/- degrees) applied to tool orientation.",
    )
    parser.add_argument("--scoop-tilt-deg", type=float, default=10.0, help="Base scoop tilt about +Y (deg).")
    parser.add_argument("--scoop-tilt-range", type=float, default=0.0, help="Scoop tilt variation (+/- deg).")

    # evaluation thresholds
    parser.add_argument("--pos-threshold", type=float, default=0.20, help="Position threshold (m).")
    parser.add_argument("--ori-threshold", type=float, default=0.50, help="Orientation threshold (rad).")
    parser.add_argument("--margin-min", type=float, default=0.05, help="Min joint margin (rad).")
    parser.add_argument("--reset-per-target", action="store_true", help="Reset joints per target.")
    parser.add_argument(
        "--require-valid",
        action="store_true",
        help="Only keep candidates that reach all targets and satisfy joint margin.",
    )
    parser.add_argument("--out", type=str, default=None, help="Write top-k results to JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.utils.math import (
        compute_pose_error,
        matrix_from_quat,
        quat_conjugate,
        quat_inv,
        quat_mul,
        subtract_frame_transforms,
    )
    from isaaclab.utils.math import quat_apply
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    rng = random.Random(args.seed)

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device

    sim = sim_utils.SimulationContext(env_cfg.sim)
    scene = InteractiveScene(env_cfg.scene)

    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    robot = scene["robot"]
    try:
        bowl = scene["bowl"]
    except Exception:
        bowl = None
    try:
        face = scene["face"]
    except Exception:
        face = None
    try:
        mouth = scene["mouth"]
    except Exception:
        mouth = None

    joint_names = robot.joint_names
    arm_joint_ids = robot.find_joints(["joint[1-6]"])[0]
    joint4_id = robot.find_joints(["joint4"])[0][0]
    ee_body_id = robot.find_bodies("Link6")[0][0]
    ee_jacobi_idx = ee_body_id - 1

    # Base positions from config
    base_bowl = torch.tensor(env_cfg.scene.bowl.init_state.pos, device=sim.device)
    base_face = torch.tensor(env_cfg.scene.face.init_state.pos, device=sim.device)
    base_mouth = torch.tensor(env_cfg.scene.mouth.init_state.pos, device=sim.device)
    base_face_rot = torch.tensor(env_cfg.scene.face.init_state.rot, device=sim.device)
    base_bowl_rot = torch.tensor(env_cfg.scene.bowl.init_state.rot, device=sim.device)
    base_mouth_rot = torch.tensor(env_cfg.scene.mouth.init_state.rot, device=sim.device)

    # IK controller (absolute pose commands)
    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik = DifferentialIKController(diff_ik_cfg, num_envs=args.num_envs, device=sim.device)

    # Waypoint offsets (match WaypointPoseCommand)
    wp_offset_above = torch.tensor([0.0, 0.0, 0.15], device=sim.device)
    wp_offset_bottom = torch.tensor([0.0, 0.0, -0.005], device=sim.device)

    # Tool orientation targets
    q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device=sim.device).view(1, 4)

    spoon_offset_pos = torch.tensor([0.0, 0.0, 0.15], device=sim.device).view(1, 3)
    spoon_offset_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], device=sim.device).view(1, 4)

    joint_targets = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(joint_targets)

    def reset_robot() -> None:
        joint_targets[:] = robot.data.default_joint_pos
        robot.write_joint_state_to_sim(joint_targets, joint_vel)
        robot.set_joint_position_target(joint_targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

    def clamp_targets() -> None:
        limits = robot.data.soft_joint_pos_limits
        joint_targets[:, arm_joint_ids] = torch.clamp(
            joint_targets[:, arm_joint_ids], limits[:, arm_joint_ids, 0], limits[:, arm_joint_ids, 1]
        )

    def joint_margins() -> tuple[float, float, str, list[tuple[str, float]]]:
        limits = robot.data.soft_joint_pos_limits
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

    def quat_from_yaw(yaw_rad: float) -> torch.Tensor:
        half = 0.5 * yaw_rad
        return torch.tensor([math.cos(half), 0.0, 0.0, math.sin(half)], device=sim.device)

    def rotate_z(vec: torch.Tensor, yaw_rad: float) -> torch.Tensor:
        c = math.cos(yaw_rad)
        s = math.sin(yaw_rad)
        x = c * vec[0] - s * vec[1]
        y = s * vec[0] + c * vec[1]
        return torch.tensor([x, y, vec[2].item()], device=sim.device)

    def set_pose(asset, pos: torch.Tensor, quat: torch.Tensor) -> None:
        if asset is None:
            return
        root_pose = torch.cat([pos, quat], dim=-1).view(1, 7).repeat(args.num_envs, 1)
        if hasattr(asset, "write_root_pose_to_sim"):
            asset.write_root_pose_to_sim(root_pose)
            return
        if hasattr(asset, "set_world_poses"):
            asset.set_world_poses(positions=root_pose[:, :3], orientations=root_pose[:, 3:])
            return
        if hasattr(asset, "set_world_pose"):
            asset.set_world_pose(position=root_pose[0, :3], orientation=root_pose[0, 3:])
            return
        raise AttributeError(f"Unsupported asset type for set_pose: {type(asset)}")

    def eval_target(tool_pos_w: torch.Tensor, tool_quat_w: torch.Tensor, name: str) -> dict:
        if args.reset_per_target:
            reset_robot()
        # Convert tool target -> flange target (world frame)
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

        pos_err = 1e9
        ori_err = 1e9
        min_margin = 1e9
        min_joint = "n/a"
        topk = []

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
            # Relax wrist orientation for mouth.
            if name == "mouth":
                target_quat_b = ee_quat_b.clone()
                target_pose_b = torch.cat([target_pos_b, target_quat_b], dim=1)

            diff_ik.set_command(target_pose_b)
            joint_pos_des = diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
            joint_targets[:, arm_joint_ids] = joint_pos_des
            clamp_targets()

            robot.set_joint_position_target(joint_targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

        pos_err_vec, ori_err_vec = compute_pose_error(
            ee_pos_b, ee_quat_b, target_pos_b, target_quat_b, rot_error_type="axis_angle"
        )
        pos_err = float(torch.linalg.norm(pos_err_vec, dim=-1).item())
        ori_err = float(torch.linalg.norm(ori_err_vec, dim=-1).item())
        min_margin, j4_margin, min_joint, topk = joint_margins()

        reached = (pos_err <= args.pos_threshold) and (ori_err <= args.ori_threshold)
        margin_ok = min_margin >= args.margin_min
        return {
            "pos_err": pos_err,
            "ori_err": ori_err,
            "min_margin": min_margin,
            "min_joint": min_joint,
            "topk": topk,
            "reached": reached,
            "margin_ok": margin_ok,
            "j4_margin": j4_margin,
        }

    def sort_key(entry: dict) -> tuple[bool, float]:
        return (not entry.get("valid", False), entry["score"])

    results = []
    report_every = args.report_every if args.report_every > 0 else max(1, args.samples // 10)

    for i in range(args.samples):
        # sample offsets
        db = torch.tensor(
            [
                rng.uniform(-args.bowl_dx, args.bowl_dx),
                rng.uniform(-args.bowl_dy, args.bowl_dy),
                rng.uniform(-args.bowl_dz, args.bowl_dz),
            ],
            device=sim.device,
        )
        df = torch.tensor(
            [
                rng.uniform(-args.face_dx, args.face_dx),
                rng.uniform(-args.face_dy, args.face_dy),
                rng.uniform(-args.face_dz, args.face_dz),
            ],
            device=sim.device,
        )
        if args.mouth_dx is None and args.mouth_dy is None and args.mouth_dz is None:
            dm = df
        else:
            mdx = args.mouth_dx if args.mouth_dx is not None else args.face_dx
            mdy = args.mouth_dy if args.mouth_dy is not None else args.face_dy
            mdz = args.mouth_dz if args.mouth_dz is not None else args.face_dz
            dm = torch.tensor(
                [
                    rng.uniform(-mdx, mdx),
                    rng.uniform(-mdy, mdy),
                    rng.uniform(-mdz, mdz),
                ],
                device=sim.device,
            )
        yaw_deg = rng.uniform(-args.yaw_range, args.yaw_range)
        yaw_rad = math.radians(yaw_deg)
        q_yaw = quat_from_yaw(yaw_rad)

        bowl_pos = base_bowl + db
        face_pos = base_face + df
        mouth_pos = base_mouth + dm

        # rotate face/mouth around bowl to test lateral placement
        face_pos = bowl_pos + rotate_z(face_pos - bowl_pos, yaw_rad)
        mouth_pos = bowl_pos + rotate_z(mouth_pos - bowl_pos, yaw_rad)
        face_rot = quat_mul(q_yaw, base_face_rot)
        mouth_rot = quat_mul(q_yaw, base_mouth_rot)

        # apply poses in sim (optional, mainly for visualization consistency)
        set_pose(bowl, bowl_pos, base_bowl_rot)
        set_pose(face, face_pos, face_rot)
        set_pose(mouth, mouth_pos, mouth_rot)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

        # reset robot to default before evaluating this candidate
        reset_robot()
        home_tool_quat_w = robot.data.body_quat_w[:, ee_body_id].clone()

        tool_yaw_deg = rng.uniform(-args.tool_yaw_range, args.tool_yaw_range)
        if args.tool_yaw_range == 0.0:
            q_tool_yaw = q_id
        else:
            tool_yaw_rad = math.radians(tool_yaw_deg)
            q_tool_yaw = quat_from_yaw(tool_yaw_rad).view(1, 4)
        scoop_tilt_deg = args.scoop_tilt_deg + rng.uniform(-args.scoop_tilt_range, args.scoop_tilt_range)
        scoop_tilt_rad = math.radians(scoop_tilt_deg)
        sin_half = math.sin(scoop_tilt_rad / 2.0)
        cos_half = math.cos(scoop_tilt_rad / 2.0)
        q_tilt_y = torch.tensor([cos_half, 0.0, sin_half, 0.0], device=sim.device).view(1, 4)

        wp_above = (bowl_pos + wp_offset_above).view(1, 3).repeat(args.num_envs, 1)
        wp_bottom = (bowl_pos + wp_offset_bottom).view(1, 3).repeat(args.num_envs, 1)
        wp_mouth = mouth_pos.view(1, 3).repeat(args.num_envs, 1)

        q_tool_yaw_w = q_tool_yaw.expand_as(home_tool_quat_w)
        q_tilt_y_w = q_tilt_y.expand_as(home_tool_quat_w)
        tool_quat_w = quat_mul(home_tool_quat_w, q_tool_yaw_w)

        targets = [
            ("above", wp_above, tool_quat_w),
            ("scoop", wp_bottom, quat_mul(tool_quat_w, q_tilt_y_w)),
            ("mouth", wp_mouth, tool_quat_w),
        ]

        metrics = {}
        penalties = []
        min_margin_all = 1e9
        max_pos_err = 0.0
        max_ori_err = 0.0
        reached_all = True

        for name, tool_pos_w, tool_quat_w in targets:
            m = eval_target(tool_pos_w, tool_quat_w, name)
            metrics[name] = m
            min_margin_all = min(min_margin_all, m["min_margin"])
            max_pos_err = max(max_pos_err, m["pos_err"])
            max_ori_err = max(max_ori_err, m["ori_err"])
            reached_all = reached_all and m["reached"]
            # penalty
            pen = (m["pos_err"] / args.pos_threshold) + (m["ori_err"] / max(args.ori_threshold, 1e-6))
            if not m["reached"]:
                pen += 5.0
            if m["min_margin"] < args.margin_min:
                pen += 5.0 * (args.margin_min - m["min_margin"]) / args.margin_min
            penalties.append(pen)

        score = float(sum(penalties))
        valid = reached_all and (min_margin_all >= args.margin_min)
        if args.require_valid and not valid:
            if (i + 1) % report_every == 0:
                print(f"[Search] {i+1:4d}/{args.samples} no valid candidates yet", flush=True)
            continue

        results.append(
            {
                "score": score,
                "yaw_deg": yaw_deg,
                "tool_yaw_deg": tool_yaw_deg,
                "scoop_tilt_deg": scoop_tilt_deg,
                "bowl_pos": bowl_pos.detach().cpu().tolist(),
                "face_pos": face_pos.detach().cpu().tolist(),
                "mouth_pos": mouth_pos.detach().cpu().tolist(),
                "max_pos_err": max_pos_err,
                "max_ori_err": max_ori_err,
                "min_margin": min_margin_all,
                "reached_all": reached_all,
                "valid": valid,
                "metrics": metrics,
            }
        )

        if (i + 1) % report_every == 0:
            if not results:
                print(f"[Search] {i+1:4d}/{args.samples} no candidates yet", flush=True)
                continue
            best = min(results, key=sort_key)
            print(
                f"[Search] {i+1:4d}/{args.samples} best_score={best['score']:.3f} "
                f"min_margin={best['min_margin']:.3f} max_pos_err={best['max_pos_err']:.3f} "
                f"max_ori_err={best['max_ori_err']:.3f} yaw_deg={best['yaw_deg']:.1f} "
                f"tool_yaw_deg={best['tool_yaw_deg']:.1f} valid={best['valid']}",
                flush=True,
            )

    results_sorted = sorted(results, key=sort_key)
    print("\n[Search] Top candidates:", flush=True)
    for rank, r in enumerate(results_sorted[: args.topk], start=1):
        print(
            f"{rank:2d}) score={r['score']:.3f} yaw_deg={r['yaw_deg']:.1f} "
            f"min_margin={r['min_margin']:.3f} max_pos_err={r['max_pos_err']:.3f} "
            f"max_ori_err={r['max_ori_err']:.3f} tool_yaw_deg={r['tool_yaw_deg']:.1f} "
            f"scoop_tilt_deg={r['scoop_tilt_deg']:.1f} valid={r['valid']}",
            flush=True,
        )
        print(f"    bowl={r['bowl_pos']}", flush=True)
        print(f"    face={r['face_pos']}", flush=True)
        print(f"    mouth={r['mouth_pos']}", flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results_sorted[: args.topk], f, indent=2)
        print(f"[Search] wrote {args.topk} results to {out_path}", flush=True)

    simulation_app.close()


if __name__ == "__main__":
    main()
