#!/usr/bin/env python3
"""
Inspect the bowl USD asset and report collision-related API schemas on mesh prims.

Run:
  ./isaaclab.sh -p scripts/inspect_bowl_asset_usd.py --usd source/isaaclab_assets/data/props/bowl/bowl.usd
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--usd",
        type=str,
        default="source/isaaclab_assets/data/props/bowl/bowl.usd",
        help="Path to bowl USD (repo-relative).",
    )
    p.add_argument("--load", action="store_true", help="Load payloads (stage.Load()).")
    return p.parse_args()


def _add_repo_to_syspath(repo_root: Path) -> None:
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    _add_repo_to_syspath(repo_root)

    usd_path = (repo_root / args.usd).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    try:
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"Failed to open USD: {usd_path}")
        if args.load:
            stage.Load()

        print(f"[Bowl][Inspect] usd={usd_path}", flush=True)
        print(f"[Bowl][Inspect] defaultPrim={stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None}", flush=True)

        root = stage.GetPseudoRoot()
        mesh_paths: list[str] = []
        for prim in Usd.PrimRange(root):
            if prim.GetTypeName() == "Mesh":
                mesh_paths.append(str(prim.GetPath()))

        if not mesh_paths:
            print("[Bowl][Inspect] No Mesh prims found.", flush=True)
            return

        print(f"[Bowl][Inspect] Mesh prims ({len(mesh_paths)}):", flush=True)
        for p in mesh_paths:
            prim = stage.GetPrimAtPath(p)
            applied = list(prim.GetAppliedSchemas())
            # Collision enabled?
            collision_api = UsdPhysics.CollisionAPI(prim)
            coll_enabled = None
            if collision_api and collision_api.GetCollisionEnabledAttr():
                try:
                    coll_enabled = collision_api.GetCollisionEnabledAttr().Get()
                except Exception:
                    coll_enabled = None
            # Mesh collision approximation (USD API).
            mesh_coll_api = UsdPhysics.MeshCollisionAPI(prim)
            approx = None
            if mesh_coll_api and mesh_coll_api.GetApproximationAttr():
                try:
                    approx = mesh_coll_api.GetApproximationAttr().Get()
                except Exception:
                    approx = None

            print(f" - {p}", flush=True)
            print(f"    appliedSchemas={applied}", flush=True)
            print(f"    collisionEnabled={coll_enabled}", flush=True)
            print(f"    meshApproximation={approx}", flush=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()

