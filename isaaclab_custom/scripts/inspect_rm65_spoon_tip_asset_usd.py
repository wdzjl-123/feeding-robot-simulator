#!/usr/bin/env python3
"""
Inspect the RM65 robot USD asset to locate the spoon tool mesh and the fixed joint/link used for `spoon_tip`.

This runs inside Isaac Sim (kit) so `pxr` is available.

Run:
  ./isaaclab.sh -p scripts/inspect_rm65_spoon_tip_asset_usd.py --usd source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_sdf_r128_s6.usd
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--usd",
        type=str,
        default="source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_sdf_r128_s6.usd",
        help="Path to the RM65 USD (relative to repo root).",
    )
    parser.add_argument("--load", action="store_true", help="Load all payloads (stage.Load()).")
    return parser.parse_args()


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

    print(f"[RM65][Asset] Launching AppLauncher (headless)...", flush=True)
    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    print(f"[RM65][Asset] AppLauncher ready.", flush=True)
    try:
        from pxr import Usd

        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"Failed to open USD stage: {usd_path}")
        print(f"[RM65][Asset] Stage opened: {usd_path}", flush=True)
        print(f"[RM65][Asset] args.load={bool(args.load)}", flush=True)
        if args.load:
            print("[RM65][Asset] Calling stage.Load()...", flush=True)
            stage.Load()
            print("[RM65][Asset] stage.Load() done.", flush=True)

        print("[RM65][Asset] Getting pseudo-root...", flush=True)
        root = stage.GetPseudoRoot()
        print("[RM65][Asset] Pseudo-root ok.", flush=True)
        print(f"[RM65][Asset] usd={usd_path}", flush=True)
        print(
            f"[RM65][Asset] defaultPrim={stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None}",
            flush=True,
        )
        try:
            print(f"[RM65][Asset] metersPerUnit={stage.GetMetadata('metersPerUnit')}", flush=True)
            print(f"[RM65][Asset] upAxis={stage.GetMetadata('upAxis')}", flush=True)
        except Exception:
            pass

        # Find key prims by name.
        hits: dict[str, list[str]] = {"spoon_tip": [], "ee_tool": [], "ToolTip": [], "fixed_tip": []}
        for prim in Usd.PrimRange(root):
            name = prim.GetName()
            if name in hits:
                hits[name].append(f"{prim.GetPath()} (type={prim.GetTypeName()})")
            if "ee_tool" in name.lower() and name != "ee_tool":
                # Still useful to see nested tool structure quickly.
                hits.setdefault("ee_tool_like", []).append(f"{prim.GetPath()} (type={prim.GetTypeName()})")
            if name.lower().endswith("tip") and name not in hits:
                hits.setdefault("tip_like", []).append(f"{prim.GetPath()} (type={prim.GetTypeName()})")

        for k, v in hits.items():
            if not v:
                continue
            print(f"[RM65][Asset] prims named '{k}':", flush=True)
            for s in v:
                print(" ", s, flush=True)

        # Find joints containing "tip" in the path/name and dump their key attributes.
        print("[RM65][Asset] joints containing 'tip':", flush=True)
        for prim in Usd.PrimRange(root):
            path = str(prim.GetPath())
            if "joint" not in prim.GetTypeName().lower():
                continue
            if "tip" not in path.lower():
                continue
            print(f" - {path} (type={prim.GetTypeName()})", flush=True)
            for rel_name in ("physics:body0", "physics:body1"):
                rel = prim.GetRelationship(rel_name)
                if rel and rel.IsValid():
                    print(f"    {rel_name}={rel.GetTargets()}", flush=True)
            for attr_name in (
                "physics:localPos0",
                "physics:localRot0",
                "physics:localPos1",
                "physics:localRot1",
                "physics:localPos",
                "physics:localRot",
            ):
                attr = prim.GetAttribute(attr_name)
                if attr and attr.IsValid():
                    try:
                        val = attr.Get()
                    except Exception:
                        val = None
                    print(f"    {attr_name}={val}", flush=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
