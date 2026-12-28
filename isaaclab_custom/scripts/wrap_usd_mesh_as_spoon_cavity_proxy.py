#!/usr/bin/env python
"""Wrap a USD Mesh into the expected cavity-proxy prim path.

Creates a new USD with:
  /Spoon (Xform)
  /Spoon/geometry (Xform)
  /Spoon/geometry/cavity_volume (Mesh)

This is useful when converting from non-USD DCC exports (OBJ/STL/GLB) via
`scripts/convert_glb_to_usd.py`, where the resulting mesh prim path may vary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _eprint(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _resolve_existing_usd_path(path_str: str) -> Path:
    raw = Path(str(path_str)).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        candidates.append(REPO_ROOT / raw)
    if raw.suffix.lower() in (".usd", ".usda"):
        alt_suffix = ".usda" if raw.suffix.lower() == ".usd" else ".usd"
        candidates.extend([c.with_suffix(alt_suffix) for c in candidates])
    tried = []
    for c in candidates:
        tried.append(str(c))
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"USD not found. Tried: {tried}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wrap an input USD Mesh into /Spoon/geometry/cavity_volume.")
    p.add_argument("--in-usd", type=str, required=True, help="Input USD containing a Mesh.")
    p.add_argument("--in-prim", type=str, default="", help="Input Mesh prim path (auto-detect if empty).")
    p.add_argument(
        "--out-usd",
        type=str,
        default="source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc.usd",
        help="Output USD path.",
    )
    p.add_argument(
        "--out-prim",
        type=str,
        default="/Spoon/geometry/cavity_volume",
        help="Output Mesh prim path (must be under /Spoon/geometry).",
    )
    p.add_argument(
        "--apply-xform",
        action="store_true",
        help="Apply the input prim's local-to-world xform to points before writing.",
    )
    p.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    return p.parse_args()


def _find_first_mesh_prim_path(stage) -> str | None:
    from pxr import UsdGeom

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            return str(prim.GetPath())
    return None


def main() -> None:
    args = parse_args()
    # Launch Kit so pxr bindings are available.
    source_dir = REPO_ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        pkg_path = source_dir / pkg_root
        if pkg_path.exists():
            sys.path.insert(0, str(pkg_path))

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    try:
        from pxr import Gf, Usd, UsdGeom, Vt

        in_usd = _resolve_existing_usd_path(args.in_usd)
        out_usd = Path(args.out_usd).expanduser()
        if not out_usd.is_absolute():
            out_usd = (REPO_ROOT / out_usd).resolve()
        else:
            out_usd = out_usd.resolve()
        out_usd.parent.mkdir(parents=True, exist_ok=True)

        in_stage = Usd.Stage.Open(str(in_usd))
        if in_stage is None:
            raise RuntimeError(f"Failed to open input USD: {in_usd}")

        in_prim_path = str(args.in_prim).strip()
        if not in_prim_path:
            auto = _find_first_mesh_prim_path(in_stage)
            if auto is None:
                raise RuntimeError(f"No UsdGeom.Mesh found in: {in_usd}")
            in_prim_path = auto

        in_prim = in_stage.GetPrimAtPath(in_prim_path)
        if in_prim is None or not in_prim.IsValid():
            raise RuntimeError(f"Missing input prim '{in_prim_path}' in {in_usd}")
        in_mesh = UsdGeom.Mesh(in_prim)
        if in_mesh is None:
            raise RuntimeError(f"Input prim '{in_prim_path}' is not a UsdGeom.Mesh: {in_usd}")

        pts = in_mesh.GetPointsAttr().Get() or []
        if not pts:
            raise RuntimeError(f"Input mesh has no points: {in_prim_path}")
        if args.apply_xform:
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            xform = xform_cache.GetLocalToWorldTransform(in_prim)
            pts = [xform.Transform(p) for p in pts]

        face_counts = in_mesh.GetFaceVertexCountsAttr().Get() or []
        face_indices = in_mesh.GetFaceVertexIndicesAttr().Get() or []
        if not face_counts or not face_indices:
            raise RuntimeError(f"Input mesh has no faces: {in_prim_path}")

        out_prim_path = str(args.out_prim).strip()
        if not out_prim_path.startswith("/Spoon/geometry/"):
            raise ValueError("--out-prim must be under /Spoon/geometry (e.g. /Spoon/geometry/cavity_volume)")

        out_stage = Usd.Stage.CreateNew(str(out_usd))
        out_stage.SetMetadata("metersPerUnit", 1.0)
        UsdGeom.SetStageUpAxis(out_stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(out_stage, "/Spoon")
        UsdGeom.Xform.Define(out_stage, "/Spoon/geometry")

        out_mesh = UsdGeom.Mesh.Define(out_stage, out_prim_path)
        out_mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        out_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts]))
        out_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([int(x) for x in face_counts]))
        out_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(x) for x in face_indices]))
        out_mesh.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        out_mesh.CreateDoubleSidedAttr().Set(False)

        mn = [min(float(p[i]) for p in pts) for i in range(3)]
        mx = [max(float(p[i]) for p in pts) for i in range(3)]
        out_mesh.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*mn), Gf.Vec3f(*mx)]))

        out_stage.Save()
        _eprint("[CavityProxyWrap] wrote:", str(out_usd))
        _eprint("[CavityProxyWrap] in_usd:", str(in_usd))
        _eprint("[CavityProxyWrap] in_prim:", in_prim_path)
        _eprint("[CavityProxyWrap] out_prim:", out_prim_path)
    finally:
        app.close()


if __name__ == "__main__":
    main()
