#!/usr/bin/env python3
"""Export a single Blender mesh object to STL (headless-friendly).

This is a helper for users who want a CLI-only pipeline:
  1) Model a watertight cavity volume in Blender and save a .blend.
  2) Export that object to STL via this script.
  3) Convert STL -> USD via `scripts/convert_glb_to_usd.py`.
  4) Wrap the resulting USD mesh into the expected prim path
     (`/Spoon/geometry/cavity_volume`) for the RM65 cavity pipeline.

Usage:
  blender -b <your.blend> --python scripts/blender_export_mesh_stl.py -- \\
    --object cavity_volume \\
    --out source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc.stl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Export a single mesh object to STL.")
    p.add_argument("--object", type=str, default="cavity_volume", help="Mesh object name to export.")
    p.add_argument("--out", type=str, required=True, help="Output .stl path.")
    p.add_argument("--ascii", action="store_true", help="Write ASCII STL (larger).")
    p.add_argument("--apply-modifiers", action="store_true", help="Apply modifiers when exporting.")
    return p.parse_args(argv)


def main() -> None:
    args = _parse_args()

    import bpy
    import addon_utils

    addon_utils.enable("io_mesh_stl")

    obj = bpy.data.objects.get(str(args.object))
    if obj is None:
        raise RuntimeError(f"Object not found: {args.object}")
    if obj.type != "MESH":
        raise RuntimeError(f"Object is not a mesh: {args.object} (type={obj.type})")

    out_path = Path(str(args.out)).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure Object mode for selection ops.
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.export_mesh.stl(
        filepath=str(out_path),
        use_selection=True,
        ascii=bool(args.ascii),
        use_scene_unit=True,
        use_mesh_modifiers=bool(args.apply_modifiers),
        global_scale=1.0,
    )
    print(f"[BlenderSTLExport] wrote: {out_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

