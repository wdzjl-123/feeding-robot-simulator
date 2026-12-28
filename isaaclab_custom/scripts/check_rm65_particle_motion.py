#!/usr/bin/env python3
"""Check whether RM65 food particles actually move under physics.

This is a lightweight diagnostic:
  - reset env
  - read FoodParticles points (USD)
  - step the env with zero actions for N steps
  - read points again and report bowl-local z stats delta

Run:
  PYTHONUNBUFFERED=1 ./isaaclab.sh -p scripts/check_rm65_particle_motion.py --headless --steps 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _add_repo_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=60, help="Number of env steps with zero actions.")
    p.add_argument("--headless", action="store_true")
    return p.parse_args()


def _read_points(stage, path: str) -> np.ndarray:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return np.zeros((0, 3), dtype=np.float32)
    pts = UsdGeom.Points.Get(stage, path).GetPointsAttr().Get()
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    print("[Check] launching app...", flush=True)
    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    env = None
    try:
        import gymnasium as gym
        import omni.physx as omni_physx
        import torch

        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from isaaclab.utils import math as math_utils
        from isaacsim.core.utils import stage as stage_utils

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        print(f"[Check] creating env task={args.task} num_envs={args.num_envs}...", flush=True)
        env = gym.make(args.task, cfg=env_cfg)
        print("[Check] env created, resetting...", flush=True)
        env.reset()
        print("[Check] env reset done.", flush=True)

        uenv = env.unwrapped
        device = uenv.device

        print("[Check] accessing bowl pose...", flush=True)
        bowl = uenv.scene["bowl"]
        bowl_pos_w = None
        bowl_quat_w = None
        if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
            bowl_pos_w = bowl.data.root_pos_w[0]
            bowl_quat_w = getattr(bowl.data, "root_quat_w", None)
            if bowl_quat_w is not None:
                bowl_quat_w = bowl_quat_w[0]
        elif hasattr(bowl, "get_world_pose"):
            bowl_pos_w, bowl_quat_w = bowl.get_world_pose()
        elif hasattr(bowl, "get_world_poses"):
            bowl_pos_w, bowl_quat_w = bowl.get_world_poses()
            if bowl_pos_w is not None:
                bowl_pos_w = bowl_pos_w[0]
            if bowl_quat_w is not None:
                bowl_quat_w = bowl_quat_w[0]
        if bowl_pos_w is None:
            raise RuntimeError(f"Unable to read bowl pose from scene entity 'bowl' (type={type(bowl).__name__}).")
        if bowl_quat_w is None:
            bowl_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
        if not torch.is_tensor(bowl_pos_w):
            bowl_pos_w = torch.as_tensor(bowl_pos_w, device=device, dtype=torch.float32)
        if not torch.is_tensor(bowl_quat_w):
            bowl_quat_w = torch.as_tensor(bowl_quat_w, device=device, dtype=torch.float32)
        print("[Check] bowl pose read.", flush=True)

        print("[Check] reading USD points...", flush=True)
        stage = stage_utils.get_current_stage()
        points_path = f"{uenv.scene.env_ns}/env_0/FoodParticles"

        from pxr import PhysicsSchemaTools, UsdGeom

        pts_attr = UsdGeom.Points.Get(stage, points_path).GetPointsAttr()
        try:
            n_ts = int(pts_attr.GetNumTimeSamples())
        except Exception:
            n_ts = -1
        try:
            ts = pts_attr.GetTimeSamples()
        except Exception:
            ts = []
        print(f"[Particles] points_attr time_samples={n_ts} last={ts[-3:] if ts else ts}", flush=True)

        physx_stats_if = None
        physx_stats_stage_id = None
        physx_stats_scene_path_int = None
        physx_stats_scene = None
        try:
            import omni.physx.bindings._physx as physx

            sim_if = omni_physx.get_physx_simulation_interface()
            physx_stats_if = omni_physx.get_physx_statistics_interface()
            physx_stats_stage_id = int(sim_if.get_attached_stage())
            scene_path = str(getattr(uenv.scene, "physics_scene_path", "/physicsScene") or "/physicsScene")
            physx_stats_scene_path_int = int(PhysicsSchemaTools.sdfPathToInt(scene_path))
            physx_stats_scene = physx.PhysicsSceneStats()
            print(
                f"[Particles] physx scene stats attached stage_id={physx_stats_stage_id} scene={scene_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Particles][WARN] physx scene stats unavailable: {type(exc).__name__}: {exc}", flush=True)

        def _sample_physx_particle_contacts() -> float | None:
            if (
                physx_stats_if is None
                or physx_stats_scene is None
                or physx_stats_stage_id is None
                or physx_stats_scene_path_int is None
            ):
                return None
            try:
                ok = bool(
                    physx_stats_if.get_physx_scene_statistics(
                        int(physx_stats_stage_id),
                        int(physx_stats_scene_path_int),
                        physx_stats_scene,
                    )
                )
                if not ok:
                    return None
                return float(getattr(physx_stats_scene, "gpu_mem_particle_contacts", 0.0))
            except Exception:
                return None

        pts0 = _read_points(stage, points_path)
        print(f"[Particles] points={pts0.shape[0]} path={points_path}", flush=True)
        if pts0.shape[0] == 0:
            return

        pts0_t = torch.as_tensor(pts0, device=device, dtype=torch.float32)
        bowl_pos = bowl_pos_w.to(dtype=torch.float32)
        bowl_quat = bowl_quat_w.to(dtype=torch.float32)
        bowl_quat_rep = bowl_quat.view(1, 4).expand(pts0_t.shape[0], -1)
        local0 = math_utils.quat_apply_inverse(bowl_quat_rep, pts0_t - bowl_pos.view(1, 3))
        z0 = local0[:, 2]
        print(
            f"[Particles] z0 local min/mean/max = {float(z0.min()):.4f} / {float(z0.mean()):.4f} / {float(z0.max()):.4f}",
            flush=True,
        )

        action_dim = int(uenv.action_space.shape[-1])
        actions = torch.zeros((int(args.num_envs), action_dim), device=device)
        contacts_max = 0.0
        for _ in range(max(0, int(args.steps))):
            env.step(actions)
            contacts = _sample_physx_particle_contacts()
            if contacts is not None:
                contacts_max = max(contacts_max, float(contacts))

        pts1 = _read_points(stage, points_path)
        pts1_t = torch.as_tensor(pts1, device=device, dtype=torch.float32)
        bowl_quat_rep = bowl_quat.view(1, 4).expand(pts1_t.shape[0], -1)
        local1 = math_utils.quat_apply_inverse(bowl_quat_rep, pts1_t - bowl_pos.view(1, 3))
        z1 = local1[:, 2]
        dz = z1.mean() - z0.mean()
        print(
            f"[Particles] z1 local min/mean/max = {float(z1.min()):.4f} / {float(z1.mean()):.4f} / {float(z1.max()):.4f}",
            flush=True,
        )
        print(f"[Particles] delta mean z = {float(dz):.6f} m", flush=True)
        print(f"[Particles] physx gpu_mem_particle_contacts max = {contacts_max:.0f}", flush=True)
        if abs(float(dz)) <= 1.0e-6 and contacts_max > 0.0:
            print(
                "[Particles][DIAG] USD points remained static, but PhysX particle contacts were present. "
                "This usually means the backend particle system is active while the visible FoodParticles USD prim "
                "is stale.",
                flush=True,
            )
            print(
                "[Particles][DIAG] For visual validation, prefer PhysX particle debug drawing "
                "(see scripts/visualize_rm65_food_settling.py).",
                flush=True,
            )
        elif contacts_max <= 0.0:
            print(
                "[Particles][DIAG] No PhysX particle contacts were observed. This suggests the particle backend "
                "itself may not be active.",
                flush=True,
            )
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
