#!/usr/bin/env python3
"""
Verify that the ContactEval MouthProxy is located near the visual face mouth region.

This script:
  - spawns the ContactEval RM65 task (env_0)
  - reads world position of /World/envs/env_0/Face/MouthProxy
  - finds the largest Mesh under /World/envs/env_0/Face
  - computes the proxy position in the mesh local frame and the nearest mesh vertex distance (approx.)

Example:
  RM65_FOOD_ENABLE=0 ./isaaclab.sh -p scripts/verify_rm65_mouth_proxy_alignment.py --headless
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
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the viewer window open after finishing (ignored in --headless mode).",
    )
    return p.parse_args()


def _world_translation(stage, prim_path: str) -> np.ndarray | None:
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    xf = UsdGeom.Xformable(prim)
    m = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    tr = m.ExtractTranslation()
    return np.array([float(tr[0]), float(tr[1]), float(tr[2])], dtype=np.float64)


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    env = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()

        from isaacsim.core.utils import stage as stage_utils
        from pxr import Usd, UsdGeom

        stage = stage_utils.get_current_stage()
        if stage is None:
            raise RuntimeError("No USD stage found.")

        env_root = "/World/envs/env_0"
        face_path = f"{env_root}/Face"
        mouth_proxy_path = f"{env_root}/Face/MouthProxy"

        mouth_p = _world_translation(stage, mouth_proxy_path)
        if mouth_p is None:
            raise RuntimeError(f"MouthProxy prim not found: {mouth_proxy_path}")

        face_prim = stage.GetPrimAtPath(face_path)
        if not face_prim or not face_prim.IsValid():
            raise RuntimeError(f"Face prim not found: {face_path}")

        # Find the largest mesh under Face (the visual head mesh).
        best_mesh_prim = None
        best_n = -1
        best_pts = None
        for prim in Usd.PrimRange(face_prim):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            if pts is None:
                continue
            n = len(pts)
            if n > best_n:
                best_n = n
                best_mesh_prim = prim
                best_pts = pts

        if best_mesh_prim is None or best_pts is None or best_n <= 0:
            raise RuntimeError("No Mesh with points found under Face.")

        mesh_path = str(best_mesh_prim.GetPath())
        mesh_xf = UsdGeom.Xformable(best_mesh_prim)
        mesh_m = np.array(mesh_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        mesh_m_inv = np.linalg.inv(mesh_m)

        # Proxy center in mesh-local coordinates (row-vector convention for pxr matrices).
        mouth_p_h = np.array([mouth_p[0], mouth_p[1], mouth_p[2], 1.0], dtype=np.float64)
        mouth_local_h = mouth_p_h @ mesh_m_inv
        mouth_local = mouth_local_h[:3]

        # Nearest-vertex distance in world coordinates (approx. proximity to surface).
        pts = np.asarray(best_pts, dtype=np.float64)
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
        pts_w = pts_h @ mesh_m
        pts_w = pts_w[:, :3]
        dists = np.linalg.norm(pts_w - mouth_p[None, :], axis=1)
        i = int(np.argmin(dists))

        print("[RM65][MouthProxy][Verify] OK", flush=True)
        print(f"  Face mesh: {mesh_path} (points={best_n})", flush=True)
        print(f"  MouthProxy world: ({mouth_p[0]:.4f}, {mouth_p[1]:.4f}, {mouth_p[2]:.4f})", flush=True)
        print(
            f"  MouthProxy in mesh-local: ({mouth_local[0]:.4f}, {mouth_local[1]:.4f}, {mouth_local[2]:.4f})",
            flush=True,
        )
        print(
            f"  Nearest mesh vertex dist: {float(dists[i]):.4f} m (vertex=({pts_w[i,0]:.4f}, {pts_w[i,1]:.4f}, {pts_w[i,2]:.4f}))",
            flush=True,
        )
    finally:
        if not args.headless and args.keep_open:
            print("[INFO] Keeping viewer open (Ctrl+C or close the window to exit).", flush=True)
            try:
                while hasattr(app, "is_running") and app.is_running():
                    app.update()
            except KeyboardInterrupt:
                pass
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
