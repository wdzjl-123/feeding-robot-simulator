#!/usr/bin/env python3
"""
Fix the bowl USD collision to be concave (triangle-mesh) instead of a convex hull.

The current `source/isaaclab_assets/data/props/bowl/bowl.usd` was generated with
`meshApproximation=convexHull` (see `config.yaml`). A convex hull makes the bowl *solid*,
so the spoon cannot enter the bowl and the scooping phases stall.

This script rewrites the mesh collision schema on the bowl mesh prim to use
`PhysxTriangleMeshCollisionAPI` and removes the `PhysicsMeshCollisionAPI` convex-hull
approximation.

Run:
  ./isaaclab.sh -p scripts/fix_bowl_collision_usd.py --write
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
    p.add_argument(
        "--mode",
        type=str,
        default="sdf",
        choices=("triangleMesh", "sdf"),
        help="Collision mode to apply. Use 'sdf' for kinematic bowls in GPU simulation.",
    )
    p.add_argument("--write", action="store_true", help="Write changes back to the USD.")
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
        from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"Failed to open USD: {usd_path}")
        stage.Load()

        print(f"[Bowl][Fix] usd={usd_path}", flush=True)
        print(f"[Bowl][Fix] defaultPrim={stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None}", flush=True)

        root = stage.GetPseudoRoot()
        mesh_prims = [p for p in Usd.PrimRange(root) if p.GetTypeName() == "Mesh"]
        if not mesh_prims:
            raise RuntimeError("No Mesh prims found in bowl USD.")

        for prim in mesh_prims:
            path = str(prim.GetPath())
            applied = list(prim.GetAppliedSchemas())
            mesh_coll = UsdPhysics.MeshCollisionAPI(prim)
            approx = None
            if mesh_coll and mesh_coll.GetApproximationAttr():
                approx = mesh_coll.GetApproximationAttr().Get()

            print(f"[Bowl][Fix] mesh={path}", flush=True)
            print(f"[Bowl][Fix]  before.appliedSchemas={applied}", flush=True)
            print(f"[Bowl][Fix]  before.meshApproximation={approx}", flush=True)

            desired_schema = (
                "PhysxTriangleMeshCollisionAPI" if args.mode == "triangleMesh" else "PhysxSDFMeshCollisionAPI"
            )
            print(f"[Bowl][Fix]  patch.mode={args.mode} desired={desired_schema}", flush=True)

            # Remove convex-hull approximation (USD mesh collision API) and any previous PhysX mesh collision modes.
            applied = [
                s
                for s in applied
                if s
                not in (
                    "PhysicsMeshCollisionAPI",
                    "PhysxTriangleMeshCollisionAPI",
                    "PhysxSDFMeshCollisionAPI",
                )
            ]
            applied.append(desired_schema)

            # Update apiSchemas explicitly to avoid lingering approximation mode.
            if args.write:
                print("[Bowl][Fix]  patch: updating apiSchemas...", flush=True)
                prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(applied))
                print("[Bowl][Fix]  patch: apiSchemas updated.", flush=True)

                # Remove the approximation attribute to prevent convexHull fallback.
                try:
                    approx_attr = mesh_coll.GetApproximationAttr() if mesh_coll else None
                    if approx_attr and approx_attr.IsValid():
                        print(f"[Bowl][Fix]  patch: removing {approx_attr.GetName()}...", flush=True)
                        prim.RemoveProperty(approx_attr.GetName())
                        print("[Bowl][Fix]  patch: approximation removed.", flush=True)
                except Exception:
                    pass

                # Apply PhysX mesh collision schema (creates required attributes).
                if args.mode == "triangleMesh":
                    print("[Bowl][Fix]  patch: applying PhysxTriangleMeshCollisionAPI...", flush=True)
                    PhysxSchema.PhysxTriangleMeshCollisionAPI.Apply(prim)
                    print("[Bowl][Fix]  patch: PhysxTriangleMeshCollisionAPI applied.", flush=True)
                else:
                    print("[Bowl][Fix]  patch: applying PhysxSDFMeshCollisionAPI...", flush=True)
                    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
                    print("[Bowl][Fix]  patch: PhysxSDFMeshCollisionAPI applied.", flush=True)

            after = list(prim.GetAppliedSchemas())
            mesh_coll_after = UsdPhysics.MeshCollisionAPI(prim)
            approx_after = None
            if mesh_coll_after and mesh_coll_after.GetApproximationAttr():
                try:
                    approx_after = mesh_coll_after.GetApproximationAttr().Get()
                except Exception:
                    approx_after = None
            print(f"[Bowl][Fix]  after.appliedSchemas={after}", flush=True)
            print(f"[Bowl][Fix]  after.meshApproximation={approx_after}", flush=True)

        if args.write:
            stage.GetRootLayer().Save()
            print("[Bowl][Fix] Wrote USD.", flush=True)
        else:
            print("[Bowl][Fix] Dry-run (not written). Use --write to save.", flush=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
