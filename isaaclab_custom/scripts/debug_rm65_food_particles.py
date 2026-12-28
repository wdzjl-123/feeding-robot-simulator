from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab.utils import math as math_utils
import isaacsim.core.utils.stage as stage_utils
from pxr import UsdGeom


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _get_bowl_pose(bowl, device):
    bowl_pos = None
    bowl_quat = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos = bowl.data.root_pos_w
        bowl_quat = getattr(bowl.data, "root_quat_w", None)
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos, bowl_quat = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos, bowl_quat = bowl.get_world_pose()
    if bowl_pos is None:
        return None, None
    if not torch.is_tensor(bowl_pos):
        bowl_pos = torch.as_tensor(bowl_pos, device=device)
    if bowl_quat is None:
        bowl_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(bowl_pos.shape[0], 1)
    elif not torch.is_tensor(bowl_quat):
        bowl_quat = torch.as_tensor(bowl_quat, device=device)
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)
    if bowl_quat.ndim == 1:
        bowl_quat = bowl_quat.unsqueeze(0)
    return bowl_pos, bowl_quat


def main() -> None:
    task = os.getenv("RM65_FOOD_TASK", "Isaac-Feed-RM65-Waypoint-PPO-v0")
    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    env = gym.make(task, cfg=env_cfg)
    env.reset()
    # Allow physics to settle (without taking actions) if requested.
    settle_steps = int(_env_float("RM65_FOOD_DEBUG_SETTLE_STEPS", 0))
    if settle_steps > 0:
        for _ in range(settle_steps):
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)

    uenv = env.unwrapped
    device = uenv.device
    robot = uenv.scene["robot"]
    bowl = uenv.scene["bowl"]

    try:
        tool_id = robot.find_bodies("spoon_tip")[0][0]
    except Exception:
        tool_id = robot.find_bodies("spoon")[0][0]

    tool_pos = robot.data.body_pos_w[0, tool_id]
    tool_quat = robot.data.body_quat_w[0, tool_id]

    bowl_pos_w, bowl_quat_w = _get_bowl_pose(bowl, device)
    if bowl_pos_w is None:
        print("[FoodDebug] bowl pose not available.")
        return
    bowl_pos = bowl_pos_w[0]
    bowl_quat = bowl_quat_w[0]

    stage = stage_utils.get_current_stage()
    points_path = f"{uenv.scene.env_ns}/env_0/FoodParticles"
    points_prim = UsdGeom.Points.Get(stage, points_path)
    if points_prim is None or not points_prim.GetPrim().IsValid():
        print(f"[FoodDebug] particles prim not found: {points_path}")
        return
    pts = points_prim.GetPointsAttr().Get()
    if not pts:
        print("[FoodDebug] particles empty.")
        return

    pts_np = np.asarray([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)
    pts_t = torch.as_tensor(pts_np, device=device)

    # Particle stats in world.
    world_min = pts_t.min(dim=0).values
    world_max = pts_t.max(dim=0).values
    world_mean = pts_t.mean(dim=0)

    # Particle stats in bowl local frame.
    bowl_quat_rep = bowl_quat.unsqueeze(0).expand(pts_t.shape[0], -1)
    local_pts = math_utils.quat_apply_inverse(bowl_quat_rep, pts_t - bowl_pos.unsqueeze(0))
    local_min = local_pts.min(dim=0).values
    local_max = local_pts.max(dim=0).values
    radial = torch.linalg.norm(local_pts[:, :2], dim=1)

    # Spoon box hit count.
    x_min = _env_float("RM65_FOOD_SPOON_X_MIN", -0.03)
    x_max = _env_float("RM65_FOOD_SPOON_X_MAX", 0.09)
    y_half = _env_float("RM65_FOOD_SPOON_Y_HALF", 0.03)
    z_min = _env_float("RM65_FOOD_SPOON_Z_MIN", -0.02)
    z_max = _env_float("RM65_FOOD_SPOON_Z_MAX", 0.03)
    spoon_quat_rep = tool_quat.unsqueeze(0).expand(pts_t.shape[0], -1)
    spoon_local = math_utils.quat_apply_inverse(spoon_quat_rep, pts_t - tool_pos.unsqueeze(0))
    in_spoon = (
        (spoon_local[:, 0] >= x_min)
        & (spoon_local[:, 0] <= x_max)
        & (torch.abs(spoon_local[:, 1]) <= y_half)
        & (spoon_local[:, 2] >= z_min)
        & (spoon_local[:, 2] <= z_max)
    )

    # Distances to spoon tip.
    dists = torch.linalg.norm(pts_t - tool_pos.unsqueeze(0), dim=1)

    print("[FoodDebug] spoon_tip pos (world):", tool_pos.detach().cpu().numpy())
    print("[FoodDebug] bowl pos (world):", bowl_pos.detach().cpu().numpy())
    print("[FoodDebug] particles:", pts_t.shape[0])
    print("[FoodDebug] particles world min:", world_min.detach().cpu().numpy())
    print("[FoodDebug] particles world max:", world_max.detach().cpu().numpy())
    print("[FoodDebug] particles world mean:", world_mean.detach().cpu().numpy())
    print("[FoodDebug] particles bowl-local min:", local_min.detach().cpu().numpy())
    print("[FoodDebug] particles bowl-local max:", local_max.detach().cpu().numpy())
    print("[FoodDebug] particles bowl-local radial (min/mean/max):", float(radial.min()), float(radial.mean()), float(radial.max()))
    print("[FoodDebug] spoon_local box:", (x_min, x_max, y_half, z_min, z_max))
    print("[FoodDebug] in_spoon count:", int(in_spoon.sum().item()))
    print("[FoodDebug] in_spoon ratio:", float(in_spoon.float().mean().item()))
    print("[FoodDebug] dist to spoon tip (min/mean/max):", float(dists.min()), float(dists.mean()), float(dists.max()))

    env.close()
    app.close()


if __name__ == "__main__":
    main()
