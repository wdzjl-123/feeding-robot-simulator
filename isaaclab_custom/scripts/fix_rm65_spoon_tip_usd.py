#!/usr/bin/env python3
"""
Fix RM65 USD asset: align the `spoon_tip` rigid body to the visible tool mesh tip.

We patch the fixed joint:
  /rm_65_6f_description/joints/spoon_tip_fixed_joint

By default we keep (x,y) and only move along the mesh's longest axis (in Link6 frame) to the
chosen end ("max" by default). This matches how the mesh is mounted and avoids changing lateral
offsets.

Run (recommended):
  ./isaaclab.sh -p scripts/fix_rm65_spoon_tip_usd.py --all --write

Or single file:
  ./isaaclab.sh -p scripts/fix_rm65_spoon_tip_usd.py --usd source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_sdf_r128_s6.usd --write
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_to_syspath(repo_root: Path) -> None:
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--usd",
        type=str,
        default="",
        help="USD to patch (repo-relative). If empty, use --all.",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Patch both rm65_with_spoon(.usd) and rm65_with_spoon_sdf_r128_s6.usd.",
    )
    p.add_argument(
        "--tip-end",
        type=str,
        default="max",
        choices=("max", "min"),
        help="Which end of the longest axis to use as the mesh 'tip' in Link6 frame.",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Actually write changes back to the USD. Otherwise runs as a dry-run.",
    )
    return p.parse_args()


def _mesh_aabb_in_link6(stage, link6_path: str, mesh_path: str) -> tuple[list[float], list[float], int]:
    """Return (mins, maxs, long_axis) for mesh AABB expressed in Link6 frame.

    IMPORTANT: This must be computed from a *live* simulation stage, where PhysX has already
    applied articulation joint transforms to the USD prims. Computing this directly from the
    static asset USD can be wildly wrong because joints don't affect authored XformOps.
    """
    from pxr import Gf, Usd, UsdGeom

    link6_prim = stage.GetPrimAtPath(link6_path)
    mesh_prim = stage.GetPrimAtPath(mesh_path)
    if not link6_prim or not link6_prim.IsValid():
        raise RuntimeError(f"Link6 prim not found: {link6_path}")
    if not mesh_prim or not mesh_prim.IsValid():
        raise RuntimeError(f"Mesh prim not found: {mesh_path}")

    time = Usd.TimeCode.Default()
    bbox_cache = UsdGeom.BBoxCache(time, ["default", "render"], useExtentsHint=True)
    local_bbox = bbox_cache.ComputeLocalBound(mesh_prim)
    r = local_bbox.GetRange()
    bb_min = r.GetMin()
    bb_max = r.GetMax()

    # Use a parent-chain multiplication (instead of local-to-world) to better handle
    # instance proxies and xform stack resets.
    def _relative_xform(parent_prim, child_prim) -> Gf.Matrix4d:
        m = Gf.Matrix4d(1.0)
        prim = child_prim
        while prim and prim.IsValid() and prim.GetPath() != parent_prim.GetPath():
            xf = UsdGeom.Xformable(prim)
            if xf:
                res = xf.GetLocalTransformation(time)
                if isinstance(res, tuple):
                    local_m = res[0]
                    resets = bool(res[1]) if len(res) > 1 else False
                else:
                    local_m = res
                    resets = False
                m = local_m * m
                if resets:
                    break
            prim = prim.GetParent()
        if (not prim) or (not prim.IsValid()) or prim.GetPath() != parent_prim.GetPath():
            raise RuntimeError(f"Failed to compute relative transform: {child_prim.GetPath()} -> {parent_prim.GetPath()}")
        return m

    mesh_to_link6 = _relative_xform(link6_prim, mesh_prim)

    corners: list[Gf.Vec3d] = []
    for x in (float(bb_min[0]), float(bb_max[0])):
        for y in (float(bb_min[1]), float(bb_max[1])):
            for z in (float(bb_min[2]), float(bb_max[2])):
                corners.append(mesh_to_link6.Transform(Gf.Vec3d(x, y, z)))

    mins = [min(p[0] for p in corners), min(p[1] for p in corners), min(p[2] for p in corners)]
    maxs = [max(p[0] for p in corners), max(p[1] for p in corners), max(p[2] for p in corners)]
    lens = [maxs[i] - mins[i] for i in range(3)]
    long_axis = int(max(range(3), key=lambda i: lens[i]))
    return ([float(x) for x in mins], [float(x) for x in maxs], long_axis)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    _add_repo_to_syspath(repo_root)

    targets: list[Path] = []
    if args.all:
        targets.append(repo_root / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_sdf_r128_s6.usd")
        targets.append(repo_root / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd")
    elif args.usd:
        targets.append((repo_root / args.usd).resolve())
    else:
        raise SystemExit("Provide --usd <path> or use --all.")

    from isaaclab.app import AppLauncher

    # Launch kit once; AppLauncher shutdown can be forceful, so patch all targets in a single session.
    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    try:
        from pxr import Gf, Usd

        # 1) Create a live env to compute the correct tool mesh bounds in Link6 frame.
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from isaacsim.core.utils import stage as stage_utils

        task = "Isaac-Feed-RM65-Waypoint-PPO-v0"
        env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
        env = gym.make(task, cfg=env_cfg)
        env.reset()
        live_stage = stage_utils.get_current_stage()
        if live_stage is None:
            raise RuntimeError("No live USD stage found (env not created?)")

        live_link6_path = "/World/envs/env_0/Robot/Link6"
        live_mesh_path = "/World/envs/env_0/Robot/Link6/ee_tool/geometry/mesh"
        mins, maxs, long_axis = _mesh_aabb_in_link6(live_stage, live_link6_path, live_mesh_path)
        axis_name = ("x", "y", "z")[long_axis]
        tip_value = maxs[long_axis] if args.tip_end == "max" else mins[long_axis]

        print(f"[RM65][FixTip] mesh_aabb_link6_min={tuple(mins)}", flush=True)
        print(f"[RM65][FixTip] mesh_aabb_link6_max={tuple(maxs)}", flush=True)
        print(
            f"[RM65][FixTip] longest_axis={axis_name} tip_end={args.tip_end} tip_value={tip_value:.6f}",
            flush=True,
        )

        env.close()

        # 2) Patch each asset USD with the computed target.
        joint_path = "/rm_65_6f_description/joints/spoon_tip_fixed_joint"
        for usd_path in targets:
            if not usd_path.is_file():
                raise FileNotFoundError(f"USD not found: {usd_path}")

            stage = Usd.Stage.Open(str(usd_path))
            if stage is None:
                raise RuntimeError(f"Failed to open USD stage: {usd_path}")
            stage.Load()

            root = stage.GetDefaultPrim()
            print(f"[RM65][FixTip] usd={usd_path}", flush=True)
            print(f"[RM65][FixTip] defaultPrim={root.GetPath() if root else None}", flush=True)

            joint = stage.GetPrimAtPath(joint_path)
            if not joint or not joint.IsValid():
                raise RuntimeError(f"Joint prim not found: {joint_path}")

            pos0_attr = joint.GetAttribute("physics:localPos0")
            if not pos0_attr or not pos0_attr.IsValid():
                raise RuntimeError("Missing attribute physics:localPos0 on spoon_tip_fixed_joint")
            old_pos0 = pos0_attr.Get()
            if old_pos0 is None:
                raise RuntimeError("physics:localPos0 has no value")

            new_pos0 = [float(old_pos0[0]), float(old_pos0[1]), float(old_pos0[2])]
            new_pos0[long_axis] = float(tip_value)
            for i in range(3):
                if i == long_axis:
                    continue
                new_pos0[i] = max(mins[i], min(maxs[i], new_pos0[i]))

            print(f"[RM65][FixTip] old_localPos0={tuple(float(x) for x in old_pos0)}", flush=True)
            print(f"[RM65][FixTip] new_localPos0={tuple(new_pos0)}", flush=True)

            if args.write:
                pos0_attr.Set(Gf.Vec3f(*[float(x) for x in new_pos0]))
                stage.GetRootLayer().Save()
                print("[RM65][FixTip] Wrote USD.", flush=True)
            else:
                print("[RM65][FixTip] Dry-run (not written). Use --write to save.", flush=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
