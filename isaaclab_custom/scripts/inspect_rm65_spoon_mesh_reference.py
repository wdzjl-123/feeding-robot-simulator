#!/usr/bin/env python
"""
Inspect the RM65 tool spoon mesh prim to verify:
  - which mesh prims exist under ee_tool/spoon/spoon_tip
  - the authored mesh extent/point count
  - PhysX collision settings on those prims

Usage:
  ./isaaclab.sh -p scripts/inspect_rm65_spoon_mesh_reference.py --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_pkgs_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect RM65 spoon mesh prim reference + collision attrs.")
    parser.add_argument(
        "--usd",
        type=str,
        default="source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd",
        help="Robot USD layer to inspect.",
    )
    parser.add_argument(
        "--prim",
        type=str,
        default="",
        help="Optional single prim path to inspect directly.",
    )
    parser.add_argument(
        "--roots",
        nargs="*",
        default=["/rm65_matlab/ee_tool", "/rm65_matlab/spoon", "/rm65_matlab/spoon_tip"],
        help="Root prim paths to recursively inspect when --prim is not set.",
    )
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_pkgs_to_syspath()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless).app

    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(args.usd)
    if stage is None:
        raise RuntimeError(f"Failed to open USD: {args.usd}")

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

    def _get_attr(prim, name: str):
        a = prim.GetAttribute(name)
        return a.Get() if a and a.IsValid() else None

    def _print_prim(prim):
        print("prim:", prim.GetPath(), flush=True)
        print("type:", prim.GetTypeName(), flush=True)
        print("references:", prim.GetMetadata("references"), flush=True)
        print("collision_enabled:", _get_attr(prim, "physics:collisionEnabled"), flush=True)
        print("physics:approximation:", _get_attr(prim, "physics:approximation"), flush=True)
        print("physxSDFMeshCollision:sdfResolution:", _get_attr(prim, "physxSDFMeshCollision:sdfResolution"), flush=True)
        print(
            "physxSDFMeshCollision:sdfSubgridResolution:",
            _get_attr(prim, "physxSDFMeshCollision:sdfSubgridResolution"),
            flush=True,
        )
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get() or []
            extent = mesh.GetExtentAttr().Get()
            print("points:", len(points), flush=True)
            print("extent:", extent, flush=True)
        try:
            col_api = UsdPhysics.CollisionAPI(prim)
            print("has_collision_api:", bool(col_api), flush=True)
        except Exception:
            print("has_collision_api:", False, flush=True)
        try:
            sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI(prim)
            print("has_sdf_api:", bool(sdf_api), flush=True)
        except Exception:
            print("has_sdf_api:", False, flush=True)
        print("-", flush=True)

    print("usd:", args.usd, flush=True)
    print("defaultPrim:", stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None, flush=True)

    if args.prim:
        prim = stage.GetPrimAtPath(args.prim)
        print("direct_prim_valid:", prim.IsValid(), flush=True)
        if prim and prim.IsValid():
            _print_prim(prim)
    else:
        for root_path in args.roots:
            root = stage.GetPrimAtPath(root_path)
            print("root:", root_path, "valid:", root.IsValid(), flush=True)
            if not root or not root.IsValid():
                continue
            for prim in _iter_prims(root):
                if not prim.IsValid():
                    continue
                if prim.IsA(UsdGeom.Mesh) or prim.GetName().lower() in ("visuals", "collisions", "contactcollider"):
                    _print_prim(prim)

    app.close()


if __name__ == "__main__":
    main()
