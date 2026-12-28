#!/usr/bin/env python3
"""
Verify that the RM65 articulation body named "spoon_tip" corresponds to the physical spoon tip on the tool mesh.

This script prints:
  - the robot body index + world pose for "spoon_tip"
  - the USD prim path for the spoon tip frame and the tool mesh
  - the "spoon_tip" position expressed in the tool-mesh local frame
  - the tool-mesh local AABB (min/max) so you can see whether spoon_tip lies near an extreme (the tip)

Run:
  ./isaaclab.sh -p scripts/verify_rm65_spoon_tip.py --task Isaac-Feed-RM65-Waypoint-PPO-v0 --headless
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


def _find_first_valid(stage, candidates: list[str]) -> str | None:
    for p in candidates:
        prim = stage.GetPrimAtPath(p)
        if prim and prim.IsValid():
            return p
    return None


def _iter_prims(root_prim):
    from pxr import Usd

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


def _relative_xform(parent_prim, child_prim, time):
    """Return transform matrix that maps points from child-local frame to parent-local frame."""
    from pxr import Gf, UsdGeom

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
                # This prim does not inherit transforms above it.
                break
        prim = prim.GetParent()
    if (not prim) or (not prim.IsValid()) or prim.GetPath() != parent_prim.GetPath():
        raise RuntimeError(f"Failed to compute relative transform: {child_prim.GetPath()} -> {parent_prim.GetPath()}")
    return m


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--spoon-tip-prim",
        type=str,
        default="/World/envs/env_0/Robot/spoon_tip",
        help="USD prim path for the spoon_tip frame (env_0).",
    )
    p.add_argument(
        "--tool-mesh-prim",
        type=str,
        default="/World/envs/env_0/Robot/spoon/visuals/spoon_from_step/node_STL_BINARY_/mesh",
        help="USD prim path for the spoon/tool mesh used for collision & particle counting (env_0).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    print("[RM65][Verify] Launching app...", flush=True)
    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    print(f"[RM65][Verify] Creating env: task={args.task}", flush=True)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    uenv = env.unwrapped
    robot = uenv.scene["robot"]

    # --- Articulation body pose for spoon_tip (and other candidates) ---
    body_candidates = [
        "spoon_tip",
        "spoon",
        "ToolTip",
        "ee_tool",
        "tool",
        "tool0",
        "joint6_flange",
        "Link6",
    ]
    body_info: dict[str, dict] = {}
    for name in body_candidates:
        try:
            found = robot.find_bodies(name)[0]
        except Exception:
            found = []
        if not found:
            continue
        body_id = int(found[0])
        pos_w = robot.data.body_pos_w[0, body_id]
        quat_w = robot.data.body_quat_w[0, body_id]
        body_info[name] = {"id": body_id, "pos_w": pos_w, "quat_w": quat_w}
        print(f"[RM65][Verify] robot.find_bodies('{name}') -> body_id={body_id}", flush=True)
        print(f"[RM65][Verify] {name}.pos_w = {pos_w.detach().cpu().numpy().tolist()}", flush=True)

    # --- USD stage inspection ---
    from isaacsim.core.utils import stage as stage_utils
    from pxr import Gf, Usd, UsdGeom

    stage = stage_utils.get_current_stage()
    if stage is None:
        raise RuntimeError("No USD stage found.")

    # Bowl pose sanity check (world)
    try:
        bowl = uenv.scene["bowl"]
        bowl_pos = getattr(getattr(bowl, "data", None), "root_pos_w", None)
        if bowl_pos is not None:
            bowl_pos = bowl_pos[0].detach().cpu().numpy().tolist()
            print(f"[RM65][Verify] bowl.pos_w = {bowl_pos}", flush=True)
    except Exception:
        pass

    spoon_tip_path = _find_first_valid(stage, [args.spoon_tip_prim, "/World/envs/env_0/Robot/spoon_tip"])
    tool_mesh_path = _find_first_valid(
        stage,
        [
            args.tool_mesh_prim,
            "/World/envs/env_0/Robot/spoon/visuals/spoon_from_step/node_STL_BINARY_/mesh",
            "/World/envs/env_0/Robot/spoon/collisions/spoon_from_step/node_STL_BINARY_/mesh",
            "/World/envs/env_0/Robot/spoon/visuals/spoon_from_igs/node_STL_BINARY_/mesh",
            "/World/envs/env_0/Robot/spoon/collisions/spoon_from_igs/node_STL_BINARY_/mesh",
            "/World/envs/env_0/Robot/Link6/ee_tool/geometry/mesh",
            "/World/envs/env_0/Robot/Link6/ee_tool/geometry",
        ],
    )

    if spoon_tip_path is None:
        raise RuntimeError(f"Could not find spoon tip prim. Tried: {args.spoon_tip_prim}")
    if tool_mesh_path is None:
        raise RuntimeError(f"Could not find tool mesh prim. Tried: {args.tool_mesh_prim}")

    spoon_tip_prim = stage.GetPrimAtPath(spoon_tip_path)
    tool_mesh_prim = stage.GetPrimAtPath(tool_mesh_path)

    print(f"[RM65][Verify] USD spoon_tip prim: {spoon_tip_path} (type={spoon_tip_prim.GetTypeName()})", flush=True)
    print(f"[RM65][Verify] USD tool mesh prim: {tool_mesh_path} (type={tool_mesh_prim.GetTypeName()})", flush=True)
    # Optional prims often present in the RM65 tool asset.
    for extra in (
        "/World/envs/env_0/Robot/spoon",
        "/World/envs/env_0/Robot/spoon_tip/visual",
        "/World/envs/env_0/Robot/Link6/ee_tool/ToolTip",
    ):
        prim = stage.GetPrimAtPath(extra)
        if prim and prim.IsValid():
            print(f"[RM65][Verify] USD prim: {extra} (type={prim.GetTypeName()})", flush=True)

    # --- Compare spoon_tip to tool mesh bounds in mesh-local frame ---
    time = Usd.TimeCode.Default()
    xform_cache = UsdGeom.XformCache(time)
    mesh_l2w = xform_cache.GetLocalToWorldTransform(tool_mesh_prim)
    mesh_w2l = mesh_l2w.GetInverse()

    # If ToolTip exists, compute its pose in the *simulated* world frame by combining:
    #   (Link6 world pose from PhysX) * (ToolTip relative transform from USD).
    tool_tip_path = "/World/envs/env_0/Robot/Link6/ee_tool/ToolTip"
    link6_path = "/World/envs/env_0/Robot/Link6"
    tool_tip_prim = stage.GetPrimAtPath(tool_tip_path)
    link6_prim = stage.GetPrimAtPath(link6_path)
    if tool_tip_prim and tool_tip_prim.IsValid() and link6_prim and link6_prim.IsValid() and ("Link6" in body_info):
        import numpy as np

        # USD-relative: Link6 -> ToolTip (static, computed from local xform ops)
        link6_to_tip = _relative_xform(link6_prim, tool_tip_prim, time)

        def _quat_wxyz_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
            n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
            if n <= 1.0e-12:
                return np.eye(3, dtype=np.float64)
            qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
            return np.array(
                [
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
                ],
                dtype=np.float64,
            )

        link6_pos_w = body_info["Link6"]["pos_w"]
        link6_quat_w = body_info["Link6"]["quat_w"]
        R = _quat_wxyz_to_rot(
            float(link6_quat_w[0]), float(link6_quat_w[1]), float(link6_quat_w[2]), float(link6_quat_w[3])
        )
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = np.array([float(link6_pos_w[0]), float(link6_pos_w[1]), float(link6_pos_w[2])], dtype=np.float64)

        rel = np.array(link6_to_tip, dtype=np.float64)
        tip_world = T @ rel
        tip_pos_w = tip_world[:3, 3]
        print(
            f"[RM65][Verify] ToolTip (computed from Link6 sim pose) pos_w = [{tip_pos_w[0]:.6f}, {tip_pos_w[1]:.6f}, {tip_pos_w[2]:.6f}]",
            flush=True,
        )
        if "spoon_tip" in body_info:
            stp_pos = body_info["spoon_tip"]["pos_w"].detach().cpu().numpy()
            dist = float(np.linalg.norm(tip_pos_w - stp_pos))
            print(f"[RM65][Verify] dist(ToolTip_sim, spoon_tip_body) = {dist:.6f} m", flush=True)

    bbox_cache = UsdGeom.BBoxCache(time, ["default", "render"], useExtentsHint=True)
    local_bbox = bbox_cache.ComputeLocalBound(tool_mesh_prim)
    local_range = local_bbox.GetRange()
    bb_min = local_range.GetMin()
    bb_max = local_range.GetMax()

    # Also compute bounds without relying on authored extents hints (can differ for referenced assets).
    bbox_cache_geom = UsdGeom.BBoxCache(time, ["default", "render"], useExtentsHint=False)
    local_bbox_geom = bbox_cache_geom.ComputeLocalBound(tool_mesh_prim)
    local_range_geom = local_bbox_geom.GetRange()
    bb_min_geom = local_range_geom.GetMin()
    bb_max_geom = local_range_geom.GetMax()

    # NOTE: world bounds from USD are not guaranteed to match the current PhysX state when Fabric is enabled.
    world_bbox = bbox_cache.ComputeWorldBound(tool_mesh_prim)
    world_range = world_bbox.ComputeAlignedBox()
    wmin = world_range.GetMin()
    wmax = world_range.GetMax()

    def _axis_report(name: str, p: float, lo: float, hi: float) -> str:
        return f"{name}: p={p:.6f}, min={lo:.6f} (p-min={p - lo:.6f}), max={hi:.6f} (max-p={hi - p:.6f})"

    print("[RM65][Verify] tool mesh local AABB:", flush=True)
    print(f"  bb_min = [{bb_min[0]:.6f}, {bb_min[1]:.6f}, {bb_min[2]:.6f}]", flush=True)
    print(f"  bb_max = [{bb_max[0]:.6f}, {bb_max[1]:.6f}, {bb_max[2]:.6f}]", flush=True)
    print("[RM65][Verify] tool mesh local AABB (no extents hint):", flush=True)
    print(f"  bb_min_geom = [{bb_min_geom[0]:.6f}, {bb_min_geom[1]:.6f}, {bb_min_geom[2]:.6f}]", flush=True)
    print(f"  bb_max_geom = [{bb_max_geom[0]:.6f}, {bb_max_geom[1]:.6f}, {bb_max_geom[2]:.6f}]", flush=True)
    print("[RM65][Verify] tool mesh world AABB:", flush=True)
    print(f"  w_min = [{wmin[0]:.6f}, {wmin[1]:.6f}, {wmin[2]:.6f}]", flush=True)
    print(f"  w_max = [{wmax[0]:.6f}, {wmax[1]:.6f}, {wmax[2]:.6f}]", flush=True)

    def _dist_to_aabb(p: Gf.Vec3d, lo: Gf.Vec3d, hi: Gf.Vec3d) -> float:
        dx = 0.0 if lo[0] <= p[0] <= hi[0] else (lo[0] - p[0] if p[0] < lo[0] else p[0] - hi[0])
        dy = 0.0 if lo[1] <= p[1] <= hi[1] else (lo[1] - p[1] if p[1] < lo[1] else p[1] - hi[1])
        dz = 0.0 if lo[2] <= p[2] <= hi[2] else (lo[2] - p[2] if p[2] < lo[2] else p[2] - hi[2])
        return float((dx * dx + dy * dy + dz * dz) ** 0.5)

    def _quat_wxyz_to_rot(qw: float, qx: float, qy: float, qz: float):
        import numpy as np

        n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
        if n <= 1.0e-12:
            return np.eye(3, dtype=np.float64)
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
        return np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )

    parent_candidates = ("spoon", "ee_tool", "Link6")
    mesh_parent_name = None
    mesh_to_parent = None
    for name in parent_candidates:
        parent_prim = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{name}")
        if not parent_prim or not parent_prim.IsValid() or name not in body_info:
            continue
        try:
            mesh_to_parent = _relative_xform(parent_prim, tool_mesh_prim, time)
            mesh_parent_name = name
            break
        except Exception:
            continue
    if mesh_parent_name is not None and mesh_to_parent is not None:
        import numpy as np

        parent_pos_w = body_info[mesh_parent_name]["pos_w"].detach().cpu().numpy()
        parent_quat_w = body_info[mesh_parent_name]["quat_w"].detach().cpu().numpy()
        mesh_world_sim = np.eye(4, dtype=np.float64)
        mesh_world_sim[:3, :3] = _quat_wxyz_to_rot(
            float(parent_quat_w[0]), float(parent_quat_w[1]), float(parent_quat_w[2]), float(parent_quat_w[3])
        )
        mesh_world_sim[:3, 3] = np.array(
            [float(parent_pos_w[0]), float(parent_pos_w[1]), float(parent_pos_w[2])],
            dtype=np.float64,
        )
        mesh_world_sim = mesh_world_sim @ np.array(mesh_to_parent, dtype=np.float64)
        mesh_world_sim_inv = np.linalg.inv(mesh_world_sim)
        print(f"[RM65][Verify] mesh articulated parent = {mesh_parent_name}", flush=True)
        print(
            f"[RM65][Verify] mesh origin (sim world) = [{mesh_world_sim[0,3]:.6f}, {mesh_world_sim[1,3]:.6f}, {mesh_world_sim[2,3]:.6f}]",
            flush=True,
        )
        print("[RM65][Verify] body positions expressed in tool-mesh local frame (sim parent corrected):", flush=True)
        for name, info in body_info.items():
            p = info["pos_w"].detach().cpu().numpy()
            local = mesh_world_sim_inv @ np.array([float(p[0]), float(p[1]), float(p[2]), 1.0], dtype=np.float64)
            print(f"  [{name}] p_local_sim = [{local[0]:.6f}, {local[1]:.6f}, {local[2]:.6f}]", flush=True)

    # Compare spoon_tip (link frame) to the tool mesh AABB expressed in the Link6 frame (static USD geometry).
    link6_path = "/World/envs/env_0/Robot/Link6"
    link6_prim = stage.GetPrimAtPath(link6_path)
    if link6_prim and link6_prim.IsValid() and ("Link6" in body_info) and ("spoon_tip" in body_info):
        # mesh-local -> Link6-local transform from USD (static, computed from local xform ops)
        try:
            mesh_to_link6 = _relative_xform(link6_prim, tool_mesh_prim, time)
        except Exception:
            mesh_to_link6 = None
        if mesh_to_link6 is None:
            print("[RM65][Verify] Could not express tool mesh directly in Link6 frame from USD hierarchy.", flush=True)
        else:
            import numpy as np

            def _aabb_to_link6(aabb_min: Gf.Vec3d, aabb_max: Gf.Vec3d) -> tuple[Gf.Vec3d, Gf.Vec3d]:
                corners: list[Gf.Vec3d] = []
                for x in (float(aabb_min[0]), float(aabb_max[0])):
                    for y in (float(aabb_min[1]), float(aabb_max[1])):
                        for z in (float(aabb_min[2]), float(aabb_max[2])):
                            corners.append(mesh_to_link6.Transform(Gf.Vec3d(x, y, z)))
                return (
                    Gf.Vec3d(min(p[0] for p in corners), min(p[1] for p in corners), min(p[2] for p in corners)),
                    Gf.Vec3d(max(p[0] for p in corners), max(p[1] for p in corners), max(p[2] for p in corners)),
                )

            lmin_hint, lmax_hint = _aabb_to_link6(bb_min, bb_max)
            lmin_geom, lmax_geom = _aabb_to_link6(bb_min_geom, bb_max_geom)

            print("[RM65][Verify] tool mesh AABB expressed in Link6 frame:", flush=True)
            print(f"  link6_min(hint) = [{lmin_hint[0]:.6f}, {lmin_hint[1]:.6f}, {lmin_hint[2]:.6f}]", flush=True)
            print(f"  link6_max(hint) = [{lmax_hint[0]:.6f}, {lmax_hint[1]:.6f}, {lmax_hint[2]:.6f}]", flush=True)
            print(f"  link6_min(geom) = [{lmin_geom[0]:.6f}, {lmin_geom[1]:.6f}, {lmin_geom[2]:.6f}]", flush=True)
            print(f"  link6_max(geom) = [{lmax_geom[0]:.6f}, {lmax_geom[1]:.6f}, {lmax_geom[2]:.6f}]", flush=True)

            # Body positions expressed in Link6 frame using PhysX link poses (link frames).
            link6_pos_w = body_info["Link6"]["pos_w"].detach().cpu().numpy()
            link6_quat_w = body_info["Link6"]["quat_w"].detach().cpu().numpy()
            R_link6 = _quat_wxyz_to_rot(
                float(link6_quat_w[0]), float(link6_quat_w[1]), float(link6_quat_w[2]), float(link6_quat_w[3])
            )
            for name in ("Link6", "spoon", "spoon_tip"):
                if name not in body_info:
                    continue
                p_w = body_info[name]["pos_w"].detach().cpu().numpy()
                p_in_link6 = R_link6.T @ (p_w - link6_pos_w)
                p_vec = Gf.Vec3d(*[float(x) for x in p_in_link6.tolist()])
                d_hint = _dist_to_aabb(p_vec, lmin_hint, lmax_hint)
                d_geom = _dist_to_aabb(p_vec, lmin_geom, lmax_geom)
                print(
                    f"[RM65][Verify] {name} pos in Link6 frame = [{p_in_link6[0]:.6f}, {p_in_link6[1]:.6f}, {p_in_link6[2]:.6f}]  "
                    f"dist_to_mesh_aabb_link6(hint)={d_hint:.6f} m  dist_to_mesh_aabb_link6(geom)={d_geom:.6f} m",
                    flush=True,
                )

    # List other meshes under env_0/Robot containing 'spoon' or 'ee_tool' to confirm which prim is the visible tool.
    mesh_paths: list[str] = []
    for prim in _iter_prims(stage.GetPseudoRoot()):
        if prim.GetTypeName() != "Mesh":
            continue
        path = str(prim.GetPath())
        low = path.lower()
        if "/world/envs/env_0/robot" not in low:
            continue
        if ("spoon" in low) or ("ee_tool" in low):
            mesh_paths.append(path)
    if mesh_paths:
        print("[RM65][Verify] Mesh prims under /World/envs/env_0/Robot matching {'spoon','ee_tool'}:", flush=True)
        for p in sorted(set(mesh_paths)):
            print(" ", p, flush=True)

    print("[RM65][Verify] body positions expressed in tool-mesh local frame:", flush=True)
    for name, info in body_info.items():
        pos_w = info["pos_w"]
        p_w = Gf.Vec3d(float(pos_w[0]), float(pos_w[1]), float(pos_w[2]))
        p_local = mesh_w2l.Transform(Gf.Vec3d(float(pos_w[0]), float(pos_w[1]), float(pos_w[2])))
        d_world = _dist_to_aabb(p_w, wmin, wmax)
        print(f"  [{name}] p_local = [{p_local[0]:.6f}, {p_local[1]:.6f}, {p_local[2]:.6f}]", flush=True)
        print(f"    dist_to_tool_mesh_world_aabb = {d_world:.6f} m", flush=True)
        print("   ", _axis_report("x", float(p_local[0]), float(bb_min[0]), float(bb_max[0])), flush=True)
        print("   ", _axis_report("y", float(p_local[1]), float(bb_min[1]), float(bb_max[1])), flush=True)
        print("   ", _axis_report("z", float(p_local[2]), float(bb_min[2]), float(bb_max[2])), flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
