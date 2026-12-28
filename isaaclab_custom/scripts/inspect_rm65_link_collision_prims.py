#!/usr/bin/env python3
"""Inspect collision-enabled prims under an RM65 link for a given task (env_0).

Example:
  ./isaaclab.sh -p scripts/inspect_rm65_link_collision_prims.py --headless --task Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0 --link Link6
"""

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
    p.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0",
        help="Gym task to spawn.",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--link", type=str, default="Link6", help="Link prim name under /World/envs/env_0/Robot/")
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

    link_path = f"/World/envs/env_0/Robot/{args.link}"
    link_prim = stage.GetPrimAtPath(link_path)
    if not link_prim.IsValid():
        raise RuntimeError(f"Link prim not found: {link_path}")

    def _iter_prims(root_prim):
        if root_prim is None or not root_prim.IsValid():
            return []
        try:
            return Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
        except Exception:
            try:
                default_pred = getattr(Usd, "PrimDefaultPredicate", None)
                pred = Usd.TraverseInstanceProxies(default_pred) if default_pred is not None else Usd.TraverseInstanceProxies()
                return Usd.PrimRange(root_prim, pred)
            except Exception:
                return Usd.PrimRange(root_prim)

    print(f"[Inspect] Link prim: {link_path}", flush=True)
    count_collision = 0
    for prim in _iter_prims(link_prim):
        has_col = bool(UsdPhysics.CollisionAPI(prim))
        has_physx = bool(PhysxSchema.PhysxCollisionAPI(prim))
        has_sdf = bool(PhysxSchema.PhysxSDFMeshCollisionAPI(prim))
        if not (has_col or has_physx or has_sdf):
            continue
        count_collision += 1
        col_enabled = None
        if has_col:
            col_enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        print(
            f"  {prim.GetPath()} type={prim.GetTypeName()} isInstance={prim.IsInstance()} "
            f"isInstanceProxy={prim.IsInstanceProxy()} hasCollisionAPI={has_col} "
            f"collisionEnabled={col_enabled} hasPhysxCollisionAPI={has_physx} hasPhysxSDFMeshCollisionAPI={has_sdf}",
            flush=True,
        )
    if count_collision == 0:
        print("[Inspect] No prims with CollisionAPI found under link.", flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
