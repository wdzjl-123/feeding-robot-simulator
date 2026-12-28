#!/usr/bin/env python3
"""Find collision prims related to Link6 in the spawned RM65 scene (env_0)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--match", type=str, default="Link6", help="Substring to match in prim path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    from isaacsim.core.utils import stage as stage_utils
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = stage_utils.get_current_stage()
    if stage is None:
        raise RuntimeError("No USD stage found.")

    match = args.match
    print(f"[Find] Searching for collision prims containing '{match}'...", flush=True)
    hits = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        path = str(prim.GetPath())
        if match not in path:
            continue
        has_col = bool(UsdPhysics.CollisionAPI(prim))
        has_mesh = bool(UsdPhysics.MeshCollisionAPI(prim))
        has_sdf = bool(PhysxSchema.PhysxSDFMeshCollisionAPI(prim))
        if not (has_col or has_mesh or has_sdf):
            continue
        hits += 1
        col_enabled = None
        approx = None
        if has_col:
            try:
                col_enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            except Exception:
                col_enabled = None
        if has_mesh:
            try:
                approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            except Exception:
                approx = None
        print(
            f"  {path} type={prim.GetTypeName()} col={has_col} colEnabled={col_enabled} mesh={has_mesh} approx={approx} sdf={has_sdf}",
            flush=True,
        )
    print(f"[Find] Total hits: {hits}", flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
