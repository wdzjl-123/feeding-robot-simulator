#!/usr/bin/env python3
"""Convert a mesh asset (e.g. .glb) to USD using Isaac Sim's asset converter.

This is mainly used to import a new spoon model, then reference its mesh prim from the RM65 tool
mesh prim (which already carries PhysX SDF collision settings in the robot USD).

Example:
  ./isaaclab.sh -p scripts/convert_glb_to_usd.py --headless \\
    --input source/isaaclab_assets/data/props/spoon_measure/raw/poly_pizza_measuring_spoon.glb \\
    --output source/isaaclab_assets/data/props/spoon_measure/raw/poly_pizza_measuring_spoon.usd
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert GLB/OBJ/FBX/STL to USD via omni.kit.asset_converter.")
    p.add_argument("--input", type=str, required=True, help="Input asset path (e.g. .glb).")
    p.add_argument("--output", type=str, required=True, help="Output USD path.")
    p.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    p.add_argument("--load-materials", action="store_true", help="Load/convert materials (slower).")
    p.add_argument("--single-mesh", action="store_true", help="Try to flatten into a single mesh.")
    return p.parse_args()


async def _convert(in_file: str, out_file: str, *, load_materials: bool, single_mesh: bool) -> bool:
    import omni.kit.asset_converter

    ctx = omni.kit.asset_converter.AssetConverterContext()
    ctx.ignore_materials = not load_materials
    ctx.single_mesh = bool(single_mesh)
    ctx.use_meter_as_world_unit = True

    # Silence progress spam; Isaac Sim will print converter logs if it fails.
    def _progress(_progress: float, _total_steps: int) -> None:
        return

    inst = omni.kit.asset_converter.get_instance()
    task = inst.create_converter_task(in_file, out_file, _progress, ctx)
    while True:
        ok = await task.wait_until_finished()
        if ok:
            return True
        await asyncio.sleep(0.05)


def _print_mesh_prims(usd_path: Path) -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD: {usd_path}")

    meshes: list[str] = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            meshes.append(str(prim.GetPath()))

    print(f"[Convert] USD saved: {usd_path}", flush=True)
    print(f"[Convert] Mesh prims ({len(meshes)}):", flush=True)
    for p in meshes[:50]:
        print(f"  - {p}", flush=True)
    if len(meshes) > 50:
        print("  ...", flush=True)


def main() -> None:
    args = parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.is_file():
        raise FileNotFoundError(f"Input asset not found: {in_path}")

    # Launch kit first; omni.* extensions only exist after SimulationApp is created.
    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_DIR = ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = SOURCE_DIR / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("omni.kit.asset_converter")
        ok = asyncio.get_event_loop().run_until_complete(
            _convert(str(in_path), str(out_path), load_materials=args.load_materials, single_mesh=args.single_mesh)
        )
        if not ok:
            raise RuntimeError("Asset conversion failed.")
        _print_mesh_prims(out_path)
    finally:
        # Avoid Kit hanging in CI/CLI.
        try:
            os.sync()
        except Exception:
            pass
        app.close()


if __name__ == "__main__":
    main()

