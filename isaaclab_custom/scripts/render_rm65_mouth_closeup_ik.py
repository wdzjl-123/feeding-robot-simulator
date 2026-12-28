#!/usr/bin/env python3
"""Render a validated RM65 feeding close-up with direct differential IK.

Searches spoon-tip targets near the mouth anchor in the real RM65 feeding scene and
captures the first pose that satisfies:
  - distance(tool tip, mouth center) <= 0.02 m
  - no mouth-proxy contact
  - no face-proxy contact (if the face proxy exists)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a validated RM65 mouth close-up via differential IK.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ContactEval-v0",
        help="Task config used to build the scene.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--width", type=int, default=1800, help="Output width.")
    parser.add_argument("--height", type=int, default=1080, help="Output height.")
    parser.add_argument("--ik-steps", type=int, default=140, help="Maximum IK iterations per candidate.")
    parser.add_argument("--target-dist-max", type=float, default=0.02, help="Maximum mouth distance in meters.")
    parser.add_argument("--contact-force-max", type=float, default=0.0, help="Maximum allowed proxy contact force.")
    parser.add_argument(
        "--out-path",
        type=str,
        default="outputs/portfolio/rm65_interview_20260401/single/rm65_feed_to_mouth_2cm_validated.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--meta-path",
        type=str,
        default="outputs/portfolio/rm65_interview_20260401/single/rm65_feed_to_mouth_2cm_validated.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


ARGS = parse_args()

os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")
os.environ.setdefault("RM65_FACE_PROXY_ENABLE", "0")

APP = AppLauncher(headless=ARGS.headless, enable_cameras=True).app

import isaaclab.sim as sim_utils
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import save_images_to_file
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_conjugate, quat_error_magnitude, quat_inv, quat_mul, subtract_frame_transforms
from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.contact_eval_env_cfg import (
    setup_spoon_tip_contact_collider,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def _safe_normalize(v: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.vector_norm(v)
    if float(n.item()) < 1.0e-8:
        return fallback.clone()
    return v / n


def _quat_from_yaw_deg(yaw_deg: float, device) -> torch.Tensor:
    half = torch.tensor([math.radians(yaw_deg) * 0.5], device=device)
    z = torch.sin(half)
    w = torch.cos(half)
    zero = torch.zeros_like(z)
    return torch.stack((w, zero, zero, z), dim=-1)


def _capture_rgb(camera: Camera, sim: sim_utils.SimulationContext, eye: np.ndarray, target: np.ndarray, out_path: Path):
    eye_tensor = torch.tensor([eye.tolist()], dtype=torch.float32, device=sim.device)
    target_tensor = torch.tensor([target.tolist()], dtype=torch.float32, device=sim.device)
    camera.set_world_poses_from_view(eyes=eye_tensor, targets=target_tensor)
    for _ in range(6):
        sim.step()
        camera.update(sim.get_physics_dt())
    image = camera.data.output["rgb"][0:1].to(dtype=torch.float32)
    if image.max().item() > 1.0:
        image = image / 255.0
    image = image.clamp(0.0, 1.0).cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_images_to_file(image, str(out_path))


def _sensor_force(sensor) -> float:
    if sensor is None:
        return 0.0
    fm = sensor.data.force_matrix_w
    if fm is None or fm.ndim != 4 or fm.shape[2] < 1:
        return 0.0
    norms = torch.linalg.vector_norm(fm[:, 0, :, :], dim=-1)
    return float(torch.amax(norms, dim=-1)[0].item())


def main() -> int:
    env_cfg = parse_env_cfg(ARGS.task, device=ARGS.device, num_envs=1)
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = ARGS.device

    sim = None
    try:
        sim = sim_utils.SimulationContext(env_cfg.sim)
        scene = InteractiveScene(env_cfg.scene)
        camera = Camera(
            CameraCfg(
                prim_path="/World/ValidationCamera",
                update_period=0,
                height=int(ARGS.height),
                width=int(ARGS.width),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=16.0,
                    focus_distance=400.0,
                    horizontal_aperture=24.0,
                    clipping_range=(0.01, 100.0),
                ),
            )
        )

        sim.reset()
        scene.reset()
        sim_dt = sim.get_physics_dt()
        scene.update(sim_dt)

        robot = scene["robot"]

        # The ContactEval scene includes the mouth proxy and the spoon-tip contact sensor, but the
        # startup collider event does not run in this raw-sim path. Add it manually.
        class _EnvProxy:
            def __init__(self, scene):
                self.scene = scene
                self.num_envs = 1

        setup_spoon_tip_contact_collider(_EnvProxy(scene), None)
        sim.step()
        scene.update(sim_dt)

        contact_sensor = scene["spoon_tip_contact"] if "spoon_tip_contact" in scene.keys() else None
        face_contact_sensor = scene["spoon_tip_face_contact"] if "spoon_tip_face_contact" in scene.keys() else None
        if contact_sensor is not None:
            contact_sensor.reset()
            contact_sensor.update(sim_dt, force_recompute=True)
        if face_contact_sensor is not None:
            face_contact_sensor.reset()
            face_contact_sensor.update(sim_dt, force_recompute=True)

        joint_names = robot.joint_names
        arm_joint_ids = robot.find_joints(["joint[1-6]"])[0]
        joint5_id = robot.find_joints(["joint5"])[0][0]
        link6_id = robot.find_bodies("Link6")[0][0]
        tool_body_id = robot.find_bodies("spoon_tip")[0][0]
        ee_body_id = link6_id
        ee_jacobi_idx = ee_body_id - 1

        # Match the task's startup joint5 expansion.
        j5_expand = float(os.getenv("RM65_J5_LIMIT_EXPAND_RAD", "0.12"))
        if j5_expand > 0.0:
            j5_limits = robot.data.joint_pos_limits[:, joint5_id, :].clone()
            j5_limits[:, 0] = j5_limits[:, 0] - j5_expand
            j5_limits[:, 1] = j5_limits[:, 1] + j5_expand
            robot.write_joint_position_limit_to_sim(
                j5_limits.unsqueeze(1), joint_ids=[joint5_id], env_ids=None, warn_limit_violation=False
            )

        diff_ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=1,
            device=sim.device,
        )

        # Default joint state.
        joint_targets = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()

        def clamp_targets(targets: torch.Tensor):
            limits = robot.data.soft_joint_pos_limits
            if limits is None or not torch.any(limits > 0):
                limits = robot.data.joint_pos_limits
            targets[:, arm_joint_ids] = torch.clamp(
                targets[:, arm_joint_ids],
                limits[:, arm_joint_ids, 0],
                limits[:, arm_joint_ids, 1],
            )

        def reset_joint_state():
            robot.write_joint_state_to_sim(joint_targets, joint_vel)
            robot.set_joint_position_target(joint_targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)
            if contact_sensor is not None:
                contact_sensor.reset()
                contact_sensor.update(sim_dt, force_recompute=True)
            if face_contact_sensor is not None:
                face_contact_sensor.reset()
                face_contact_sensor.update(sim_dt, force_recompute=True)

        reset_joint_state()

        link6_pos_w = robot.data.body_pos_w[:, link6_id]
        link6_quat_w = robot.data.body_quat_w[:, link6_id]
        tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
        tool_quat_w = robot.data.body_quat_w[:, tool_body_id]
        spoon_offset_pos = quat_apply(quat_conjugate(link6_quat_w), tool_pos_w - link6_pos_w)
        spoon_offset_quat = quat_mul(quat_conjugate(link6_quat_w), tool_quat_w)

        # Scene anchors.
        bowl_pos_w = torch.tensor(env_cfg.scene.bowl.init_state.pos, device=sim.device, dtype=torch.float32).view(1, 3)
        face_pos_w = torch.tensor(env_cfg.scene.face.init_state.pos, device=sim.device, dtype=torch.float32).view(1, 3)
        face_rot_w = torch.tensor(env_cfg.scene.face.init_state.rot, device=sim.device, dtype=torch.float32).view(1, 4)
        face_scale_cfg = getattr(env_cfg.scene.face.spawn, "scale", None)
        if face_scale_cfg is None:
            face_scale = torch.ones((1, 3), device=sim.device)
        elif isinstance(face_scale_cfg, (int, float)):
            face_scale = torch.tensor([[float(face_scale_cfg)] * 3], device=sim.device)
        else:
            face_scale = torch.tensor(face_scale_cfg, device=sim.device, dtype=torch.float32).view(1, 3)

        mouth_pos_w = torch.tensor(env_cfg.scene.mouth.init_state.pos, device=sim.device, dtype=torch.float32).view(1, 3)
        if "/Face/" in str(getattr(env_cfg.scene.mouth, "prim_path", "")):
            mouth_pos_w = face_pos_w + quat_apply(face_rot_w, mouth_pos_w * face_scale)

        base_dir = _safe_normalize((mouth_pos_w - face_pos_w).squeeze(0), torch.tensor([1.0, 0.0, 0.0], device=sim.device))
        world_up = torch.tensor([0.0, 0.0, 1.0], device=sim.device)
        side_dir = _safe_normalize(torch.linalg.cross(world_up, base_dir), torch.tensor([0.0, 1.0, 0.0], device=sim.device))

        # Orientation choices. Use the tool "home" frame plus the configured waypoint yaw as the main candidate.
        cmd_cfg = env_cfg.commands.ee_pose
        home_tool_quat = robot.data.body_quat_w[:, tool_body_id].clone()
        q_tool_yaw = _quat_from_yaw_deg(float(getattr(cmd_cfg, "tool_yaw_deg", 0.0)), sim.device)
        quat_candidates = [quat_mul(home_tool_quat, q_tool_yaw)]

        candidate_dirs = [
            base_dir,
            _safe_normalize(base_dir + 0.06 * side_dir, base_dir),
            _safe_normalize(base_dir - 0.06 * side_dir, base_dir),
            _safe_normalize(base_dir + 0.04 * world_up, base_dir),
        ]
        candidate_dists = [0.0200, 0.0190, 0.0180]

        best = None

        def run_ik(goal_tool_pos_w: torch.Tensor, goal_tool_quat_w: torch.Tensor):
            nonlocal joint_targets
            reset_joint_state()

            inv_offset_quat = quat_conjugate(spoon_offset_quat)
            flange_quat_w = quat_mul(goal_tool_quat_w, inv_offset_quat)
            offset_pos_w = quat_apply(flange_quat_w, spoon_offset_pos)
            flange_pos_w = goal_tool_pos_w - offset_pos_w

            root_pose_w = robot.data.root_pose_w
            target_pos_b, target_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], flange_pos_w, flange_quat_w
            )
            target_pose_b = torch.cat([target_pos_b, target_quat_b], dim=1)

            last_pos_err = float("inf")
            last_ori_err = float("inf")
            for _ in range(int(ARGS.ik_steps)):
                ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
                ee_pos_b, ee_quat_b = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
                )
                jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
                base_rot_matrix = matrix_from_quat(quat_inv(root_pose_w[:, 3:7]))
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
                if face_contact_sensor is not None:
                    face_contact_sensor.update(sim_dt, force_recompute=True)

                curr_tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
                curr_tool_quat_w = robot.data.body_quat_w[:, tool_body_id]
                last_pos_err = float(torch.linalg.norm(curr_tool_pos_w - goal_tool_pos_w, dim=-1).item())
                last_ori_err = float(quat_error_magnitude(curr_tool_quat_w, goal_tool_quat_w).item())

            curr_tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
            curr_tool_quat_w = robot.data.body_quat_w[:, tool_body_id]
            mouth_force = _sensor_force(contact_sensor)
            face_force = _sensor_force(face_contact_sensor)
            dist_to_mouth = float(torch.linalg.norm(curr_tool_pos_w - mouth_pos_w, dim=-1).item())
            return {
                "tool_pos_w": curr_tool_pos_w[0].detach().cpu().tolist(),
                "tool_quat_w": curr_tool_quat_w[0].detach().cpu().tolist(),
                "position_error": last_pos_err,
                "orientation_error": last_ori_err,
                "tool_dist_to_actual_mouth": dist_to_mouth,
                "mouth_force_max": mouth_force,
                "face_force_max": face_force,
            }

        for quat_idx, quat_goal in enumerate(quat_candidates):
            for dir_idx, direction in enumerate(candidate_dirs):
                for dist_idx, target_dist in enumerate(candidate_dists):
                    goal_tool_pos_w = mouth_pos_w + direction.view(1, 3) * float(target_dist)
                    metrics = run_ik(goal_tool_pos_w, quat_goal)
                    cand = {
                        "quat_idx": quat_idx,
                        "dir_idx": dir_idx,
                        "dist_idx": dist_idx,
                        "target_dist": float(target_dist),
                        "goal_tool_pos_w": [float(x) for x in goal_tool_pos_w[0].detach().cpu().tolist()],
                        "actual_mouth_w": [float(x) for x in mouth_pos_w[0].detach().cpu().tolist()],
                        "face_pos_w": [float(x) for x in face_pos_w[0].detach().cpu().tolist()],
                        "bowl_pos_w": [float(x) for x in bowl_pos_w[0].detach().cpu().tolist()],
                        **metrics,
                    }
                    print(
                        f"[cand] quat={quat_idx} dir={dir_idx} dist={target_dist:.4f} "
                        f"mouth_d={cand['tool_dist_to_actual_mouth']:.4f} "
                        f"mouth_F={cand['mouth_force_max']:.4f} face_F={cand['face_force_max']:.4f} "
                        f"pos_err={cand['position_error']:.4f}",
                        flush=True,
                    )
                    ok = (
                        cand["tool_dist_to_actual_mouth"] <= float(ARGS.target_dist_max) + 1.0e-6
                        and cand["mouth_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6
                        and cand["face_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6
                    )
                    if ok:
                        best = cand
                        break
                    if best is None or (
                        cand["mouth_force_max"] + cand["face_force_max"],
                        cand["tool_dist_to_actual_mouth"],
                        cand["position_error"],
                    ) < (
                        best["mouth_force_max"] + best["face_force_max"],
                        best["tool_dist_to_actual_mouth"],
                        best["position_error"],
                    ):
                        best = cand
                if best is not None and best["tool_dist_to_actual_mouth"] <= float(ARGS.target_dist_max) + 1.0e-6 and best["mouth_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6 and best["face_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6:
                    break
            if best is not None and best["tool_dist_to_actual_mouth"] <= float(ARGS.target_dist_max) + 1.0e-6 and best["mouth_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6 and best["face_force_max"] <= float(ARGS.contact_force_max) + 1.0e-6:
                break

        if best is None:
            raise RuntimeError("No candidate pose was evaluated.")
        if best["tool_dist_to_actual_mouth"] > float(ARGS.target_dist_max) + 1.0e-6:
            raise RuntimeError(
                f"No <=2cm candidate found. Best distance={best['tool_dist_to_actual_mouth']:.4f} m "
                f"(mouth_force={best['mouth_force_max']:.4f}, face_force={best['face_force_max']:.4f})."
            )
        if best["mouth_force_max"] > float(ARGS.contact_force_max) + 1.0e-6 or best["face_force_max"] > float(ARGS.contact_force_max) + 1.0e-6:
            raise RuntimeError(
                f"Closest candidate still had contact. distance={best['tool_dist_to_actual_mouth']:.4f} m "
                f"(mouth_force={best['mouth_force_max']:.4f}, face_force={best['face_force_max']:.4f})."
            )

        # Re-run the chosen candidate once to ensure the rendered frame matches the saved metrics.
        chosen_goal = torch.tensor(best["goal_tool_pos_w"], device=sim.device, dtype=torch.float32).view(1, 3)
        chosen_quat = quat_candidates[int(best["quat_idx"])]
        final_metrics = run_ik(chosen_goal, chosen_quat)
        best.update(final_metrics)

        # Camera framing: keep the spoon-mouth region central and leave the bowl in frame.
        mouth = mouth_pos_w[0]
        bowl = bowl_pos_w[0]
        eye = (mouth + base_dir * 0.28 - side_dir * 0.20 + world_up * 0.12).detach().cpu().numpy()
        target = (0.72 * mouth + 0.28 * bowl + world_up * 0.01).detach().cpu().numpy()

        out_path = Path(str(ARGS.out_path)).expanduser().resolve()
        meta_path = Path(str(ARGS.meta_path)).expanduser().resolve()
        _capture_rgb(camera, sim, eye, target, out_path)

        best["camera_eye"] = [float(x) for x in eye.tolist()]
        best["camera_target"] = [float(x) for x in target.tolist()]
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[DONE] Wrote image: {out_path}", flush=True)
        print(json.dumps(best, indent=2, ensure_ascii=False), flush=True)
        return 0
    finally:
        if sim is not None:
            sim.clear_all_callbacks()
            sim.clear_instance()
        APP.close()


if __name__ == "__main__":
    raise SystemExit(main())
