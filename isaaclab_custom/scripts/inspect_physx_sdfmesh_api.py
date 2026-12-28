#!/usr/bin/env python3
"""Inspect PhysxSDFMeshCollisionAPI attributes on a given prim path.

Example:
  ./isaaclab.sh -p scripts/inspect_physx_sdfmesh_api.py --headless --prim /World/envs/env_0/Robot/Link6/ee_tool/geometry/mesh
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
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--prim",
        type=str,
        default="/World/envs/env_0/Robot/Link6/ee_tool/geometry/mesh",
        help="Prim path to inspect.",
    )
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
    from pxr import PhysxSchema, UsdPhysics

    stage = stage_utils.get_current_stage()
    prim = stage.GetPrimAtPath(args.prim)
    if not prim.IsValid():
        raise RuntimeError(f"Invalid prim: {args.prim}")

    print(f"[Inspect] prim={prim.GetPath()} type={prim.GetTypeName()}", flush=True)

    col_api = UsdPhysics.CollisionAPI(prim)
    if col_api:
        print(f"[Inspect] UsdPhysics.CollisionAPI.collisionEnabled={col_api.GetCollisionEnabledAttr().Get()}", flush=True)
    else:
        print("[Inspect] UsdPhysics.CollisionAPI: <none>", flush=True)

    sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI(prim)
    if not sdf_api:
        print("[Inspect] PhysxSDFMeshCollisionAPI: <none>", flush=True)
    else:
        names = sdf_api.GetSchemaAttributeNames(True)
        print(f"[Inspect] PhysxSDFMeshCollisionAPI attrs ({len(names)}):", flush=True)
        for name in names:
            try:
                attr = prim.GetAttribute(name)
                val = attr.Get() if attr.IsValid() else None
            except Exception:
                val = None
            print(f"  - {name} = {val}", flush=True)

    # Also dump a compact list of other collision-related attributes on the prim.
    extra_attrs = []
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith("physics:") or name.startswith("physxCollision:") or name.startswith("physxSDFMeshCollision:"):
            try:
                extra_attrs.append((name, attr.Get()))
            except Exception:
                extra_attrs.append((name, None))
    if extra_attrs:
        print("[Inspect] Other physics/collision attrs:", flush=True)
        for name, val in sorted(extra_attrs, key=lambda x: x[0]):
            print(f"  - {name} = {val}", flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
