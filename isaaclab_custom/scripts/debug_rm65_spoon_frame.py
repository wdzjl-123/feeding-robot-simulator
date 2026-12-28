from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab.utils import math as math_utils
import isaacsim.core.utils.stage as stage_utils
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Usd

from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles as food_utils


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _collect_meshes(root_prim, name_filter: str | None = None):
    meshes = []
    name_filter_l = name_filter.lower() if name_filter else None
    for prim in _iter_prims(root_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name_l = prim.GetName().lower()
        path_l = str(prim.GetPath()).lower()
        if "collision" in name_l:
            continue
        if name_filter_l and name_filter_l not in name_l and name_filter_l not in path_l:
            continue
        meshes.append(prim)
    return meshes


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


def _mesh_extent_points(mesh_prim):
    mesh = UsdGeom.Mesh(mesh_prim)
    extent = mesh.GetExtentAttr().Get()
    if extent and len(extent) == 2:
        mn = extent[0]
        mx = extent[1]
        corners = []
        for x in (mn[0], mx[0]):
            for y in (mn[1], mx[1]):
                for z in (mn[2], mx[2]):
                    corners.append((float(x), float(y), float(z)))
        return np.asarray(corners, dtype=np.float32)
    points = mesh.GetPointsAttr().Get()
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray([[p[0], p[1], p[2]] for p in points], dtype=np.float32)
    return pts


def _find_bound_physx_material(prim):
    p = prim
    while p and p.IsValid():
        mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        if mat:
            mat_prim = mat.GetPrim()
            static = dynamic = restitution = None
            # Prefer USD physics material API when available.
            if UsdPhysics.MaterialAPI.CanApply(mat_prim):
                usd_api = UsdPhysics.MaterialAPI(mat_prim)
                static = usd_api.GetStaticFrictionAttr().Get()
                dynamic = usd_api.GetDynamicFrictionAttr().Get()
                restitution = usd_api.GetRestitutionAttr().Get()
            if static is None and dynamic is None and restitution is None:
                physx_api = PhysxSchema.PhysxMaterialAPI(mat_prim)
                for name, key in (
                    ("GetStaticFrictionAttr", "static"),
                    ("GetDynamicFrictionAttr", "dynamic"),
                    ("GetRestitutionAttr", "restitution"),
                ):
                    getter = getattr(physx_api, name, None)
                    if getter is None:
                        continue
                    try:
                        value = getter().Get()
                    except Exception:
                        value = None
                    if key == "static":
                        static = value
                    elif key == "dynamic":
                        dynamic = value
                    else:
                        restitution = value
            if static is not None or dynamic is not None or restitution is not None:
                return mat_prim, static, dynamic, restitution
        p = p.GetParent()
    return None, None, None, None


def _get_attr_value(prim, names: list[str]):
    for name in names:
        attr = prim.GetAttribute(name)
        if not attr or not attr.IsValid():
            continue
        try:
            value = attr.Get()
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def _read_collision_approximation(prim):
    approx = None
    try:
        mesh_api = UsdPhysics.MeshCollisionAPI(prim)
        approx = mesh_api.GetApproximationAttr().Get()
    except Exception:
        approx = None
    if approx is None:
        approx = _get_attr_value(prim, ["physics:approximation", "physxCollision:approximation"])
    return approx


def _read_sdf_params(prim):
    params = {}
    try:
        sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI(prim)
        params["sdfResolution"] = sdf_api.GetSdfResolutionAttr().Get()
        params["sdfSubgridResolution"] = sdf_api.GetSdfSubgridResolutionAttr().Get()
        params["sdfNarrowBandThickness"] = sdf_api.GetSdfNarrowBandThicknessAttr().Get()
        params["sdfMargin"] = sdf_api.GetSdfMarginAttr().Get()
    except Exception:
        params["sdfResolution"] = _get_attr_value(prim, ["physxSDFMeshCollision:sdfResolution"])
        params["sdfSubgridResolution"] = _get_attr_value(prim, ["physxSDFMeshCollision:sdfSubgridResolution"])
        params["sdfNarrowBandThickness"] = _get_attr_value(prim, ["physxSDFMeshCollision:sdfNarrowBandThickness"])
        params["sdfMargin"] = _get_attr_value(prim, ["physxSDFMeshCollision:sdfMargin"])
    return params


def main() -> None:
    task = os.getenv("RM65_FOOD_TASK", "Isaac-Feed-RM65-Waypoint-PPO-v0")
    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    env = gym.make(task, cfg=env_cfg)
    env.reset()

    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    bowl = uenv.scene["bowl"]
    device = uenv.device

    gravity = None
    if hasattr(uenv, "sim") and hasattr(uenv.sim, "cfg"):
        gravity = uenv.sim.cfg.gravity
    elif hasattr(uenv, "cfg") and hasattr(uenv.cfg, "sim"):
        gravity = uenv.cfg.sim.gravity
    print("[SpoonFrame] gravity:", gravity)

    # Resolve tool pose
    try:
        tool_id = robot.find_bodies("spoon_tip")[0][0]
        tool_name = "spoon_tip"
    except Exception:
        tool_id = robot.find_bodies("spoon")[0][0]
        tool_name = "spoon"
    tool_pos = robot.data.body_pos_w[0, tool_id]
    tool_quat = robot.data.body_quat_w[0, tool_id]

    stage = stage_utils.get_current_stage()
    env_path = f"{uenv.scene.env_ns}/env_0"
    robot_path = f"{env_path}/Robot"
    robot_prim = stage.GetPrimAtPath(robot_path)
    if not robot_prim or not robot_prim.IsValid():
        print("[SpoonFrame] Robot prim not found:", robot_path)
        return

    # Collect spoon meshes
    prefer_auto = os.getenv("RM65_FOOD_SPOON_AUTO_PRIM", "").strip()
    prefer = os.getenv("RM65_SPOON_MESH_FILTER", "spoon").strip()
    if prefer_auto:
        print("[SpoonFrame] prefer auto prim:", prefer_auto)
    print("[SpoonFrame] prefer filter:", prefer)
    all_meshes = _collect_meshes(robot_prim, name_filter=None)
    print("[SpoonFrame] mesh prim count:", len(all_meshes))
    for prim in all_meshes:
        name_l = prim.GetName().lower()
        tag = "spoon" if "spoon" in name_l else "-"
        print("[SpoonFrame] mesh prim:", tag, prim.GetPath())

    meshes = _collect_meshes(robot_prim, name_filter=prefer)
    if not meshes:
        meshes = _collect_meshes(robot_prim, name_filter=None)

    if not meshes:
        print("[SpoonFrame] No mesh prims found under robot.")
        return

    spoon_collision_prim = None
    if prefer_auto:
        prim = stage.GetPrimAtPath(prefer_auto)
        if prim and prim.IsValid():
            spoon_collision_prim = prim
    if spoon_collision_prim is None:
        for prim in meshes:
            if "spoon" in prim.GetName().lower():
                spoon_collision_prim = prim
                break
    if spoon_collision_prim is None:
        spoon_collision_prim = meshes[0]

    # Convert mesh extents into spoon_tip frame
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    tool_world = xform_cache.GetLocalToWorldTransform(robot_prim)
    tool_world_inv = tool_world.GetInverse()
    # Use the actual tool prim if available for transform
    tool_prim = None
    for prim in _iter_prims(robot_prim):
        if prim.GetName() == tool_name:
            tool_prim = prim
            break
    if tool_prim is not None:
        tool_world = xform_cache.GetLocalToWorldTransform(tool_prim)
        tool_world_inv = tool_world.GetInverse()

    mins = None
    maxs = None
    for mesh_prim in meshes:
        mesh_world = xform_cache.GetLocalToWorldTransform(mesh_prim)
        mesh_to_tool = tool_world_inv * mesh_world
        pts = _mesh_extent_points(mesh_prim)
        if pts.shape[0] == 0:
            continue
        for pt in pts:
            if isinstance(pt, (Gf.Vec3d, Gf.Vec3f)):
                vec = pt
            else:
                vec = Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))
            local = mesh_to_tool.Transform(vec)
            if mins is None:
                mins = [local[0], local[1], local[2]]
                maxs = [local[0], local[1], local[2]]
            else:
                mins[0] = min(mins[0], local[0])
                mins[1] = min(mins[1], local[1])
                mins[2] = min(mins[2], local[2])
                maxs[0] = max(maxs[0], local[0])
                maxs[1] = max(maxs[1], local[1])
                maxs[2] = max(maxs[2], local[2])

    if mins is None or maxs is None:
        print("[SpoonFrame] Unable to compute mesh extents.")
        return

    x_len = maxs[0] - mins[0]
    y_len = maxs[1] - mins[1]
    z_len = maxs[2] - mins[2]
    lens = np.array([x_len, y_len, z_len], dtype=np.float32)
    axis_names = ["x", "y", "z"]
    longest_axis = axis_names[int(np.argmax(lens))]

    # Compute PCA axis alignment (tool frame vs mesh)
    # Sample points from mesh bounds for a coarse PCA
    pts_sample = []
    for mesh_prim in meshes:
        mesh_world = xform_cache.GetLocalToWorldTransform(mesh_prim)
        pts = _mesh_extent_points(mesh_prim)
        if pts.shape[0] == 0:
            continue
        for pt in pts:
            if isinstance(pt, (Gf.Vec3d, Gf.Vec3f)):
                vec = pt
            else:
                vec = Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))
            world = mesh_world.Transform(vec)
            pts_sample.append([world[0], world[1], world[2]])
    pts_sample = np.asarray(pts_sample, dtype=np.float32)
    if pts_sample.shape[0] > 0:
        pts_t = torch.as_tensor(pts_sample, device=device)
        tool_quat_rep = tool_quat.unsqueeze(0).expand(pts_t.shape[0], -1)
        local_pts = math_utils.quat_apply_inverse(tool_quat_rep, pts_t - tool_pos.unsqueeze(0))
        centered = local_pts - local_pts.mean(dim=0, keepdim=True)
        cov = centered.T @ centered / max(1.0, float(centered.shape[0]))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        principal = eigvecs[:, -1]
        axes = torch.eye(3, device=device)
        align = torch.abs(axes @ principal)
        align_vals = align.detach().cpu().numpy()
    else:
        align_vals = np.zeros(3, dtype=np.float32)

    auto_result = food_utils._compute_spoon_box_auto(
        env=uenv,
        tool_body_name=tool_name,
        prefer_name=prefer_auto or prefer,
        ratio=_env_float("RM65_FOOD_SPOON_AUTO_RATIO", 0.45),
        pad=_env_float("RM65_FOOD_SPOON_AUTO_PAD_M", 0.003),
        yz_ratio=_env_float("RM65_FOOD_SPOON_AUTO_YZ_RATIO", 1.0),
    )
    if auto_result is None:
        auto_box = None
        axis_map = None
        mesh_center = None
    else:
        auto_box, axis_map, mesh_center = auto_result

    print("[SpoonFrame] tool body:", tool_name)
    print("[SpoonFrame] tool pos (world):", tool_pos.detach().cpu().numpy())
    print("[SpoonFrame] mesh bounds in tool frame (min/max):", mins, maxs)
    print("[SpoonFrame] axis lengths (x,y,z):", (x_len, y_len, z_len), "longest:", longest_axis)
    print("[SpoonFrame] PCA axis alignment (x,y,z):", align_vals)
    print("[SpoonFrame] auto spoon box:", auto_box)
    print("[SpoonFrame] auto axis map:", axis_map)
    print("[SpoonFrame] mesh center (tool frame):", mesh_center)
    if spoon_collision_prim is not None:
        approx = _read_collision_approximation(spoon_collision_prim)
        sdf_params = _read_sdf_params(spoon_collision_prim)
        collision_enabled = None
        try:
            col_api = UsdPhysics.CollisionAPI(spoon_collision_prim)
            if col_api:
                collision_enabled = col_api.GetCollisionEnabledAttr().Get()
        except Exception:
            collision_enabled = _get_attr_value(spoon_collision_prim, ["physics:collisionEnabled"])
        contact_offset = None
        rest_offset = None
        try:
            physx_col_api = PhysxSchema.PhysxCollisionAPI(spoon_collision_prim)
            if physx_col_api:
                contact_offset = physx_col_api.GetContactOffsetAttr().Get()
                rest_offset = physx_col_api.GetRestOffsetAttr().Get()
        except Exception:
            contact_offset = _get_attr_value(spoon_collision_prim, ["physxCollision:contactOffset"])
            rest_offset = _get_attr_value(spoon_collision_prim, ["physxCollision:restOffset"])
        print("[SpoonFrame] collision prim:", spoon_collision_prim.GetPath())
        print(
            "[SpoonFrame] collision prim instance/proxy:",
            spoon_collision_prim.IsInstance(),
            spoon_collision_prim.IsInstanceProxy(),
        )
        print(
            "[SpoonFrame] collision enabled/contact/rest:",
            collision_enabled,
            contact_offset,
            rest_offset,
        )
        print("[SpoonFrame] collisionApproximation:", approx)
        print("[SpoonFrame] SDF params:", sdf_params)

    # PBD parameters (cfg or env defaults)
    cfg = uenv.cfg
    pbd_params = getattr(cfg, "_food_pbd_params", None)
    if pbd_params is None:
        pbd_params = {
            "friction": _env_float("RM65_FOOD_PBD_FRICTION", 0.2),
            "viscosity": _env_float("RM65_FOOD_PBD_VISCOSITY", 0.001),
            "surface_tension": _env_float("RM65_FOOD_PBD_SURFACE_TENSION", 0.02),
            "cohesion": _env_float("RM65_FOOD_PBD_COHESION", 0.01),
            "damping": _env_float("RM65_FOOD_PBD_DAMPING", 0.05),
        }
    print("[SpoonFrame] PBD params:", pbd_params)
    print(
        "[SpoonFrame] particle count/spacing/mass/density:",
        int(_env_float("RM65_FOOD_PARTICLE_COUNT", 800)),
        _env_float("RM65_FOOD_PARTICLE_SPACING_M", 0.005),
        _env_float("RM65_FOOD_PARTICLE_MASS", 0.0),
        _env_float("RM65_FOOD_PARTICLE_DENSITY", 1000.0),
    )
    print(
        "[SpoonFrame] solver iters/max neighborhood:",
        int(_env_float("RM65_FOOD_SOLVER_ITERS", 4)),
        int(_env_float("RM65_FOOD_MAX_NEIGHBORHOOD", 96)),
    )

    # Physics material for bowl
    bowl_prim = stage.GetPrimAtPath(f"{env_path}/Bowl")
    if bowl_prim and bowl_prim.IsValid():
        mat_prim, static, dynamic, restitution = _find_bound_physx_material(bowl_prim)
        print("[SpoonFrame] bowl material:", mat_prim.GetPath() if mat_prim else None)
        print("[SpoonFrame] bowl friction (static/dynamic/restitution):", static, dynamic, restitution)
    else:
        print("[SpoonFrame] bowl prim not found.")

    sim_mat = getattr(getattr(uenv.cfg, "sim", None), "physics_material", None)
    if sim_mat is not None:
        print(
            "[SpoonFrame] sim default material (static/dynamic/restitution):",
            getattr(sim_mat, "static_friction", None),
            getattr(sim_mat, "dynamic_friction", None),
            getattr(sim_mat, "restitution", None),
        )

    env.close()
    app.close()


if __name__ == "__main__":
    main()
