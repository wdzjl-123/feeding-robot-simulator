#!/usr/bin/env python3
"""Render validation screenshots for the RM65 USD asset."""

from __future__ import annotations

import argparse
import json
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


def parse_args() -> argparse.Namespace:
    default_usd = ROOT / "source" / "isaaclab_assets" / "data" / "robots" / "rm65" / "rm65_with_spoon.usd"
    default_output_dir = default_usd.parent / "render_validation"

    parser = argparse.ArgumentParser(description="Render multi-view validation images for the RM65 USD asset.")
    parser.add_argument("--usd", type=str, default=str(default_usd), help="Path to the USD asset to validate.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(default_output_dir),
        help="Directory where validation PNGs and metadata will be written.",
    )
    parser.add_argument("--width", type=int, default=1600, help="Output image width in pixels.")
    parser.add_argument("--height", type=int, default=900, help="Output image height in pixels.")
    parser.add_argument("--warmup-steps", type=int, default=8, help="Initial render warmup steps.")
    parser.add_argument("--settle-steps", type=int, default=6, help="Render steps after each camera move.")
    parser.add_argument("--gui", dest="headless", action="store_false", help="Run with an interactive viewport.")
    parser.set_defaults(headless=True)
    return parser.parse_args()


ARGS = parse_args()

from isaaclab.app import AppLauncher

APP = AppLauncher(headless=ARGS.headless, enable_cameras=True).app

import omni.usd
import isaacsim.core.utils.stage as stage_utils

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors import save_images_to_file
from isaaclab.sensors.camera import Camera, CameraCfg
from pxr import Usd, UsdGeom

DISPLAY_JOINT_POS = {
    "joint1": -0.35,
    "joint2": 0.95,
    "joint3": -1.35,
    "joint4": 0.80,
    "joint5": 1.05,
    "joint6": 0.15,
}


def _compute_body_bounds(robot: Articulation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy()
    body_min = body_pos.min(axis=0).astype(np.float64)
    body_max = body_pos.max(axis=0).astype(np.float64)
    body_center = 0.5 * (body_min + body_max)
    return body_min, body_max, body_center


def _find_body_center(robot: Articulation, preferred_names: list[str]) -> tuple[str | None, np.ndarray | None]:
    names = [name.lower() for name in robot.body_names]
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy()
    for token in preferred_names:
        token_lower = token.lower()
        for idx, name in enumerate(names):
            if token_lower == name:
                return robot.body_names[idx], body_pos[idx].astype(np.float64)
    for token in preferred_names:
        token_lower = token.lower()
        for idx, name in enumerate(names):
            if token_lower in name:
                return robot.body_names[idx], body_pos[idx].astype(np.float64)
    return None, None


def _build_camera_shots(
    bbox_center: np.ndarray,
    bbox_size: np.ndarray,
    tool_center: np.ndarray | None,
    link6_center: np.ndarray | None,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    span = float(max(np.max(bbox_size), 0.6))
    target_base = bbox_center + np.array([0.0, 0.0, 0.12 * max(float(bbox_size[2]), 0.5)], dtype=np.float64)

    shots: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "01_overall_front_oblique",
            bbox_center + np.array([1.85 * span, -1.35 * span, 1.10 * span], dtype=np.float64),
            target_base,
        ),
        (
            "02_overall_side",
            bbox_center + np.array([0.20 * span, -2.15 * span, 0.95 * span], dtype=np.float64),
            target_base,
        ),
        (
            "03_overall_top_oblique",
            bbox_center + np.array([1.20 * span, 1.05 * span, 1.85 * span], dtype=np.float64),
            bbox_center + np.array([0.0, 0.0, 0.18 * max(float(bbox_size[2]), 0.5)], dtype=np.float64),
        ),
    ]

    if tool_center is not None and np.all(np.isfinite(tool_center)):
        if link6_center is not None and np.all(np.isfinite(link6_center)):
            close_target = 0.55 * tool_center + 0.45 * link6_center + np.array([0.0, 0.0, 0.03], dtype=np.float64)
            profile_target = 0.75 * tool_center + 0.25 * link6_center + np.array([0.0, 0.0, 0.02], dtype=np.float64)
        else:
            close_target = tool_center + np.array([0.0, 0.0, 0.03], dtype=np.float64)
            profile_target = tool_center + np.array([0.0, 0.0, 0.02], dtype=np.float64)
        close_eye = close_target + np.array([0.58, -0.40, 0.30], dtype=np.float64)
        shots.insert(1, ("04_tool_closeup", close_eye, close_target))
        profile_eye = profile_target + np.array([0.50, 0.24, 0.18], dtype=np.float64)
        shots.append(("05_tool_profile_closeup", profile_eye, profile_target))

    return shots


def _design_scene(usd_path: Path) -> tuple[sim_utils.SimulationContext, Articulation]:
    stage_utils.create_new_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0))

    ground_cfg = sim_utils.GroundPlaneCfg(color=(0.22, 0.22, 0.24), size=(6.0, 6.0))
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    key_cfg = sim_utils.DistantLightCfg(intensity=3200.0, color=(1.0, 0.98, 0.95), angle=0.53)
    key_cfg.func("/World/Lights/Key", key_cfg)

    fill_cfg = sim_utils.DistantLightCfg(intensity=1400.0, color=(0.82, 0.88, 1.0), angle=0.53)
    fill_cfg.func("/World/Lights/Fill", fill_cfg)

    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(usd_path)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=DISPLAY_JOINT_POS),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=["joint[1-6]"],
                    stiffness=800.0,
                    damping=80.0,
                )
            },
        )
    )

    stage_utils.update_stage()
    return sim, robot


def _make_camera(width: int, height: int) -> Camera:
    camera_cfg = CameraCfg(
        prim_path="/World/ValidationCamera",
        update_period=0,
        height=height,
        width=width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=400.0,
            horizontal_aperture=24.0,
            clipping_range=(0.01, 100.0),
        ),
    )
    return Camera(camera_cfg)


def _capture_rgb(camera: Camera, sim: sim_utils.SimulationContext, eye: np.ndarray, target: np.ndarray, out_path: Path):
    eye_tensor = torch.tensor([eye.tolist()], dtype=torch.float32, device=sim.device)
    target_tensor = torch.tensor([target.tolist()], dtype=torch.float32, device=sim.device)
    camera.set_world_poses_from_view(eyes=eye_tensor, targets=target_tensor)

    for _ in range(max(int(ARGS.settle_steps), 1)):
        sim.step()
        camera.update(sim.get_physics_dt())

    image = camera.data.output["rgb"][0:1].to(dtype=torch.float32)
    if image.max().item() > 1.0:
        image = image / 255.0
    image = image.clamp(0.0, 1.0).cpu()
    save_images_to_file(image, str(out_path))


def _set_body_visibility(stage: Usd.Stage, body_names: list[str], visible_names: set[str]):
    for body_name in body_names:
        prim = stage.GetPrimAtPath(f"/World/Robot/{body_name}")
        if not prim.IsValid():
            continue
        imageable = UsdGeom.Imageable(prim)
        if not imageable:
            continue
        if body_name in visible_names:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


def main() -> int:
    usd_path = Path(str(ARGS.usd)).expanduser().resolve()
    output_dir = Path(str(ARGS.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not usd_path.exists():
        raise FileNotFoundError(f"USD file does not exist: {usd_path}")

    sim = None
    robot = None
    try:
        sim, robot = _design_scene(usd_path)
        camera = _make_camera(ARGS.width, ARGS.height)
        sim.reset()

        robot_joint_pos = robot.data.default_joint_pos.clone()
        robot_joint_vel = robot.data.default_joint_vel.clone()
        robot.write_joint_state_to_sim(robot_joint_pos, robot_joint_vel)
        robot.set_joint_position_target(robot_joint_pos)
        robot.write_data_to_sim()
        robot.reset()

        for _ in range(max(int(ARGS.warmup_steps), 1)):
            robot.set_joint_position_target(robot_joint_pos)
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim.get_physics_dt())
            camera.update(sim.get_physics_dt())

        stage = omni.usd.get_context().get_stage()
        authored_root = stage.GetPrimAtPath("/World/Robot")
        body_min, body_max, body_center = _compute_body_bounds(robot)
        body_size = body_max - body_min

        tool_body_name, tool_center = _find_body_center(robot, ["spoon_tip", "spoon", "ee_tool", "link6"])
        _, link6_center = _find_body_center(robot, ["link6"])
        shots = _build_camera_shots(body_center, body_size, tool_center, link6_center)

        metadata: dict[str, object] = {
            "usd_path": str(usd_path),
            "robot_root": "/World/Robot",
            "authored_root_prim": str(authored_root.GetPath()) if authored_root.IsValid() else None,
            "body_bbox_min_m": body_min.tolist(),
            "body_bbox_max_m": body_max.tolist(),
            "body_bbox_center_m": body_center.tolist(),
            "body_bbox_size_m": body_size.tolist(),
            "display_joint_pos_rad": DISPLAY_JOINT_POS,
            "tool_focus_body": tool_body_name,
            "tool_focus_center_m": None if tool_center is None else tool_center.tolist(),
            "shots": [],
        }

        for shot_name, eye, target in shots:
            out_path = output_dir / f"{shot_name}.png"
            _capture_rgb(camera, sim, eye, target, out_path)
            metadata["shots"].append(
                {
                    "name": shot_name,
                    "file": str(out_path),
                    "eye_m": eye.tolist(),
                    "target_m": target.tolist(),
                }
            )
            print(f"[INFO] Wrote screenshot: {out_path}", flush=True)

        tool_visible_names = {"Link6", "ee_tool", "spoon", "spoon_tip"}
        _set_body_visibility(stage, robot.body_names, tool_visible_names)
        tool_target = tool_center if tool_center is not None else body_center
        tool_eye = tool_target + np.array([0.35, -0.28, 0.12], dtype=np.float64)
        tool_profile_eye = tool_target + np.array([0.28, 0.24, 0.10], dtype=np.float64)
        for shot_name, eye, target in [
            ("06_tool_only_oblique", tool_eye, tool_target),
            ("07_tool_only_profile", tool_profile_eye, tool_target),
        ]:
            out_path = output_dir / f"{shot_name}.png"
            _capture_rgb(camera, sim, eye, target, out_path)
            metadata["shots"].append(
                {
                    "name": shot_name,
                    "file": str(out_path),
                    "eye_m": eye.tolist(),
                    "target_m": target.tolist(),
                    "visible_bodies": sorted(tool_visible_names),
                }
            )
            print(f"[INFO] Wrote screenshot: {out_path}", flush=True)

        _set_body_visibility(stage, robot.body_names, set(robot.body_names))

        metadata_path = output_dir / "render_validation_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[INFO] Wrote metadata: {metadata_path}", flush=True)

        if not ARGS.headless:
            print("[INFO] GUI mode enabled. Close the viewport window to exit.", flush=True)
            while APP.is_running():
                APP.update()

        return 0
    finally:
        if sim is not None:
            sim.clear_all_callbacks()
            sim.clear_instance()
        APP.close()


if __name__ == "__main__":
    raise SystemExit(main())
