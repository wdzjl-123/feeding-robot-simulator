# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as sim_utils
from omni.physx.scripts import particleUtils, physicsUtils
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.utils import math as math_utils


def _resolve_env_ids(env, env_ids) -> list[int]:
    if env_ids is None or isinstance(env_ids, slice):
        return list(range(int(env.scene.num_envs)))
    if torch.is_tensor(env_ids):
        return [int(x) for x in env_ids.detach().cpu().tolist()]
    return [int(x) for x in env_ids]


def _get_stage():
    return stage_utils.get_current_stage()


def _env_prim_path(env, env_id: int) -> str:
    return f"{env.scene.env_ns}/env_{env_id}"


def _resolve_env_prim_path_template(env, env_id: int, prim_path: str) -> str:
    env_root = _env_prim_path(env, env_id)
    if "{ENV_REGEX_NS}" in prim_path:
        return prim_path.replace("{ENV_REGEX_NS}", env_root)
    if "/env_0/" in prim_path:
        return prim_path.replace("/env_0/", f"/env_{env_id}/")
    return prim_path


def _points_prim(stage, path: str):
    if not stage.GetPrimAtPath(path):
        return None
    return UsdGeom.Points.Get(stage, path)


def _grid_cylinder_points(radius: float, z_min: float, z_max: float, spacing: float) -> np.ndarray:
    xs = np.arange(-radius, radius + 1.0e-9, spacing)
    ys = np.arange(-radius, radius + 1.0e-9, spacing)
    zs = np.arange(z_min, z_max + 1.0e-9, spacing)
    pts = []
    r2 = radius * radius
    for x in xs:
        for y in ys:
            if x * x + y * y <= r2:
                for z in zs:
                    pts.append((float(x), float(y), float(z)))
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def _sample_food_points(
    rng: np.random.Generator,
    radius: float,
    z_min: float,
    z_max: float,
    spacing: float,
    count: int,
) -> np.ndarray:
    pts = _grid_cylinder_points(radius, z_min, z_max, spacing)
    if pts.shape[0] == 0:
        return pts
    if count <= 0:
        return pts
    if pts.shape[0] >= count:
        idx = rng.choice(pts.shape[0], size=count, replace=False)
        return pts[idx]
    repeats = int(math.ceil(count / float(pts.shape[0])))
    tiled = np.tile(pts, (repeats, 1))
    return tiled[:count]


def _ensure_particle_system(
    stage,
    system_path: str,
    material_path: str,
    simulation_owner: str,
    contact_offset: float,
    rest_offset: float,
    particle_contact_offset: float,
    solid_rest_offset: float,
    fluid_rest_offset: float,
    solver_position_iterations: int,
    max_neighborhood: int,
    pbd_params: dict,
) -> None:
    if stage.GetPrimAtPath(system_path):
        return
    particle_system = particleUtils.add_physx_particle_system(
        stage,
        Sdf.Path(system_path),
        simulation_owner=simulation_owner,
        contact_offset=contact_offset,
        rest_offset=rest_offset,
        particle_contact_offset=particle_contact_offset,
        solid_rest_offset=solid_rest_offset,
        fluid_rest_offset=fluid_rest_offset,
        solver_position_iterations=solver_position_iterations,
        max_neighborhood=max_neighborhood,
        non_particle_collision_enabled=True,
        global_self_collision_enabled=True,
    )
    particleUtils.add_pbd_particle_material(stage, material_path, **pbd_params)
    physicsUtils.add_physics_material_to_prim(stage, particle_system.GetPrim(), material_path)


def _spawn_or_update_particles(
    stage,
    points_path: str,
    system_path: str,
    positions: Iterable[Gf.Vec3f],
    velocities: Iterable[Gf.Vec3f],
    widths: Iterable[float],
    fluid: bool,
    particle_group: int,
    particle_mass: float,
    density: float,
) -> None:
    if stage.GetPrimAtPath(points_path):
        points = UsdGeom.Points.Get(stage, points_path)
        points.GetPointsAttr().Set(positions)
        points.GetVelocitiesAttr().Set(velocities)
        points.GetWidthsAttr().Set(widths)
        return
    particleUtils.add_physx_particleset_points(
        stage=stage,
        path=Sdf.Path(points_path),
        positions_list=list(positions),
        velocities_list=list(velocities),
        widths_list=list(widths),
        particle_system_path=Sdf.Path(system_path),
        self_collision=True,
        fluid=fluid,
        particle_group=particle_group,
        particle_mass=particle_mass,
        density=density,
    )


def _ensure_cache(env) -> dict:
    cache = getattr(env, "_food_particles_cache", None)
    if cache is None:
        cache = {
            "points_paths": {},
            "points_prims": {},
            "particle_counts": torch.zeros(env.num_envs, device=env.device),
            "last_step": -1,
            "last_in_spoon": torch.zeros(env.num_envs, device=env.device),
            "last_outside": torch.zeros(env.num_envs, device=env.device),
            "last_stats_step": -1,
            "last_z_stats": torch.full((env.num_envs, 3), float("nan"), device=env.device),
            "spoon_box_auto": None,
            "spoon_box_key": None,
            "spoon_mesh_center": None,
            "spoon_axis_map": None,
            "spoon_mesh_key": None,
            "spoon_mesh_paths": None,
            "tool_prim_path": None,
        }
        env._food_particles_cache = cache
    return cache


def _find_named_prim(root_prim, name: str):
    if root_prim is None or not root_prim.IsValid():
        return None
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() == name:
            return prim
    return None


def _collect_mesh_paths(
    root_prim,
    name_contains: str | None = None,
    allow_collision: bool = False,
) -> list[str]:
    if root_prim is None or not root_prim.IsValid():
        return []
    mesh_paths = []
    name_filter = name_contains.lower() if name_contains else None
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        prim_name = prim.GetName().lower()
        if (not allow_collision) and "collision" in prim_name:
            continue
        if name_filter and name_filter not in prim_name:
            continue
        mesh_paths.append(str(prim.GetPath()))
    return mesh_paths


def _mesh_extent_points(mesh_prim) -> list[Gf.Vec3d]:
    mesh = UsdGeom.Mesh(mesh_prim)
    extent = mesh.GetExtentAttr().Get()
    if extent and len(extent) == 2:
        mn = extent[0]
        mx = extent[1]
        corners = []
        for x in (mn[0], mx[0]):
            for y in (mn[1], mx[1]):
                for z in (mn[2], mx[2]):
                    corners.append(Gf.Vec3d(float(x), float(y), float(z)))
        return corners
    points = mesh.GetPointsAttr().Get()
    if not points:
        return []
    mn = Gf.Vec3d(float(points[0][0]), float(points[0][1]), float(points[0][2]))
    mx = Gf.Vec3d(float(points[0][0]), float(points[0][1]), float(points[0][2]))
    for p in points[1:]:
        mn[0] = min(mn[0], float(p[0]))
        mn[1] = min(mn[1], float(p[1]))
        mn[2] = min(mn[2], float(p[2]))
        mx[0] = max(mx[0], float(p[0]))
        mx[1] = max(mx[1], float(p[1]))
        mx[2] = max(mx[2], float(p[2]))
    corners = []
    for x in (mn[0], mx[0]):
        for y in (mn[1], mx[1]):
            for z in (mn[2], mx[2]):
                corners.append(Gf.Vec3d(float(x), float(y), float(z)))
    return corners


def _compute_spoon_box_auto(
    env,
    tool_body_name: str,
    prefer_name: str | None,
    ratio: float,
    pad: float,
    yz_ratio: float,
) -> tuple[tuple[float, float, float, float, float], tuple[int, int, int], tuple[float, float, float]] | None:
    stage = _get_stage()
    env_path = _env_prim_path(env, 0)
    robot_path = f"{env_path}/Robot"
    robot_prim = stage.GetPrimAtPath(robot_path)
    if not robot_prim or not robot_prim.IsValid():
        return None

    tool_prim = _find_named_prim(robot_prim, tool_body_name)
    if tool_prim is None:
        return None

    prefer_prim = None
    if prefer_name:
        if "/" in prefer_name:
            prefer_prim = stage.GetPrimAtPath(prefer_name)
        else:
            prefer_prim = _find_named_prim(robot_prim, prefer_name)

    mesh_paths = []
    if prefer_prim:
        mesh_paths = _collect_mesh_paths(prefer_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(prefer_prim, allow_collision=True)
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(tool_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(tool_prim, allow_collision=True)
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(robot_prim, name_contains="spoon")
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(robot_prim, name_contains="spoon", allow_collision=True)
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(robot_prim, name_contains=None)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(robot_prim, name_contains=None, allow_collision=True)
    if not mesh_paths:
        return None

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    tool_world = xform_cache.GetLocalToWorldTransform(tool_prim)
    tool_world_inv = tool_world.GetInverse()

    mins = None
    maxs = None
    for mesh_path in mesh_paths:
        mesh_prim = stage.GetPrimAtPath(mesh_path)
        if not mesh_prim or not mesh_prim.IsValid():
            continue
        mesh_world = xform_cache.GetLocalToWorldTransform(mesh_prim)
        mesh_to_tool = tool_world_inv * mesh_world
        corners = _mesh_extent_points(mesh_prim)
        if not corners:
            continue
        for corner in corners:
            local = mesh_to_tool.Transform(corner)
            if mins is None:
                mins = [float(local[0]), float(local[1]), float(local[2])]
                maxs = [float(local[0]), float(local[1]), float(local[2])]
            else:
                mins[0] = min(mins[0], float(local[0]))
                mins[1] = min(mins[1], float(local[1]))
                mins[2] = min(mins[2], float(local[2]))
                maxs[0] = max(maxs[0], float(local[0]))
                maxs[1] = max(maxs[1], float(local[1]))
                maxs[2] = max(maxs[2], float(local[2]))

    if mins is None or maxs is None:
        return None

    x_len = maxs[0] - mins[0]
    y_len = maxs[1] - mins[1]
    z_len = maxs[2] - mins[2]
    if x_len <= 1.0e-6 or y_len <= 1.0e-6 or z_len <= 1.0e-6:
        return None

    axis_lengths = [x_len, y_len, z_len]
    axis_order = sorted(range(3), key=lambda idx: axis_lengths[idx], reverse=True)
    long_axis, mid_axis, short_axis = axis_order
    axis_map = (long_axis, mid_axis, short_axis)
    center = (
        0.5 * (mins[0] + maxs[0]),
        0.5 * (mins[1] + maxs[1]),
        0.5 * (mins[2] + maxs[2]),
    )
    center_m = [center[long_axis], center[mid_axis], center[short_axis]]
    mins_m = [mins[long_axis] - center_m[0], mins[mid_axis] - center_m[1], mins[short_axis] - center_m[2]]
    maxs_m = [maxs[long_axis] - center_m[0], maxs[mid_axis] - center_m[1], maxs[short_axis] - center_m[2]]
    x_len = maxs_m[0] - mins_m[0]
    y_len = maxs_m[1] - mins_m[1]
    z_len = maxs_m[2] - mins_m[2]
    if x_len <= 1.0e-6 or y_len <= 1.0e-6 or z_len <= 1.0e-6:
        return None

    ratio = max(0.1, min(1.0, float(ratio)))
    yz_ratio = max(0.1, min(1.0, float(yz_ratio)))
    pad = max(0.0, float(pad))

    x_max = maxs_m[0] - pad
    x_min = maxs_m[0] - x_len * ratio + pad
    if x_min > x_max:
        x_min = maxs_m[0] - x_len * ratio

    y_half = 0.5 * y_len * yz_ratio
    if y_half <= 0.0:
        y_half = 0.5 * y_len
    y_half = max(y_half - pad, 0.001)

    z_center = 0.5 * (mins_m[2] + maxs_m[2])
    z_half = 0.5 * z_len * yz_ratio
    if z_half <= 0.0:
        z_half = 0.5 * z_len
    z_half = max(z_half - pad, 0.001)
    z_min = z_center - z_half
    z_max = z_center + z_half

    return (
        (float(x_min), float(x_max), float(y_half), float(z_min), float(z_max)),
        axis_map,
        (float(center[0]), float(center[1]), float(center[2])),
    )


def _resolve_spoon_box(
    env,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float] | dict,
) -> tuple[float, float, float, float, float]:
    cache = _ensure_cache(env)
    if not isinstance(spoon_box, dict):
        cache["spoon_axis_map"] = (0, 1, 2)
        cache["spoon_mesh_center"] = (0.0, 0.0, 0.0)
        return spoon_box
    if spoon_box.get("mode") != "auto":
        fallback = spoon_box.get("fallback", None)
        if fallback is not None:
            cache["spoon_axis_map"] = (0, 1, 2)
            cache["spoon_mesh_center"] = (0.0, 0.0, 0.0)
            return tuple(float(x) for x in fallback)
        cache["spoon_axis_map"] = (0, 1, 2)
        cache["spoon_mesh_center"] = (0.0, 0.0, 0.0)
        return tuple(float(x) for x in spoon_box.get("box", (-0.03, 0.09, 0.03, -0.02, 0.03)))

    ratio = float(spoon_box.get("ratio", 0.45))
    pad = float(spoon_box.get("pad", 0.003))
    yz_ratio = float(spoon_box.get("yz_ratio", 1.0))
    prefer = spoon_box.get("prefer", None)
    key = (tool_body_name, prefer, ratio, pad, yz_ratio)
    if cache.get("spoon_box_key") == key and cache.get("spoon_box_auto") is not None:
        return cache["spoon_box_auto"]
    auto_result = _compute_spoon_box_auto(
        env=env,
        tool_body_name=tool_body_name,
        prefer_name=prefer,
        ratio=ratio,
        pad=pad,
        yz_ratio=yz_ratio,
    )
    if auto_result is None:
        fallback = spoon_box.get("fallback", (-0.03, 0.09, 0.03, -0.02, 0.03))
        auto_box = tuple(float(x) for x in fallback)
        axis_map = (0, 1, 2)
        center = (0.0, 0.0, 0.0)
    else:
        auto_box, axis_map, center = auto_result
    cache["spoon_box_auto"] = auto_box
    cache["spoon_box_key"] = key
    cache["spoon_axis_map"] = axis_map
    cache["spoon_mesh_center"] = center
    return auto_box


def _ramp_factor(env, ramp_steps: int) -> float:
    if ramp_steps <= 0:
        return 1.0
    step = float(getattr(env, "common_step_counter", 0))
    if step <= 0.0:
        return 0.0
    return min(1.0, step / float(ramp_steps))


def _guess_asset_mesh_path(stage: Usd.Stage, stage_path: str | None) -> str | None:
    if not stage_path:
        return None
    stage_path = stage_path.strip()
    if not stage_path:
        return None
    candidate = None
    default_prim = stage.GetDefaultPrim()
    if "/Robot/" in stage_path:
        candidate = stage_path[stage_path.index("/Robot/") :]
    elif default_prim is not None and default_prim.IsValid():
        name = default_prim.GetName()
        token = f"/{name}/"
        if token in stage_path:
            candidate = stage_path[stage_path.index(token) :]
    if candidate and stage.GetPrimAtPath(candidate).IsValid():
        return candidate
    if stage.GetPrimAtPath(stage_path).IsValid():
        return stage_path
    return None


def _find_spoon_mesh_in_usd(stage: Usd.Stage, prefer_path: str | None) -> Usd.Prim | None:
    if prefer_path:
        guess = _guess_asset_mesh_path(stage, prefer_path)
        if guess:
            prim = stage.GetPrimAtPath(guess)
            if prim and prim.IsValid() and prim.IsA(UsdGeom.Mesh):
                return prim
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "ee_tool" in path and "geometry" in path:
            return prim
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if "spoon" in prim.GetName().lower():
            return prim
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.IsA(UsdGeom.Mesh):
            return prim
    return None


def prepare_spoon_collision_usd(
    src_usd_path: str,
    *,
    prefer_stage_mesh_path: str | None,
    mode: str,
    sdf_resolution: int,
    sdf_subgrid_resolution: int,
    sdf_narrow_band_thickness: float,
    sdf_margin: float,
) -> str | None:
    if not src_usd_path:
        return None
    src_path = Path(src_usd_path)
    if not src_path.is_file():
        return None
    mode_norm = (mode or "").strip().lower()
    if mode_norm in ("none", "off", "disable"):
        return None
    tag = None
    if mode_norm in ("sdf", "sdfmesh", "mesh"):
        tag = f"sdf_r{sdf_resolution}_s{sdf_subgrid_resolution}"
    elif mode_norm in ("tri", "triangle", "trimesh", "trianglemesh"):
        tag = "triangle"
    elif mode_norm in ("convex", "convexhull"):
        tag = "convex"
    else:
        return None
    # If the source file already matches the requested baked collision tag, reuse it.
    # This avoids producing paths like `*_sdf_r128_s6_sdf_r128_s6.usd` when the task already
    # prefers a baked SDF asset by default.
    if src_path.stem.endswith(f"_{tag}"):
        return str(src_path)
    dst_path = src_path.with_name(f"{src_path.stem}_{tag}.usd")
    if dst_path.is_file():
        return str(dst_path)
    stage = Usd.Stage.Open(str(src_path))
    if stage is None:
        return None
    mesh_prim = _find_spoon_mesh_in_usd(stage, prefer_stage_mesh_path)
    if mesh_prim is None:
        return None
    # Ensure the mesh is collidable. MeshCollisionAPI only specifies approximation; CollisionAPI enables collision.
    if not UsdPhysics.CollisionAPI(mesh_prim):
        UsdPhysics.CollisionAPI.Apply(mesh_prim)
    try:
        UsdPhysics.CollisionAPI(mesh_prim).CreateCollisionEnabledAttr(True)
    except Exception:
        pass
    if not UsdPhysics.MeshCollisionAPI.CanApply(mesh_prim):
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
    mesh_api = UsdPhysics.MeshCollisionAPI(mesh_prim)
    if mode_norm in ("sdf", "sdfmesh", "mesh"):
        mesh_api.GetApproximationAttr().Set("sdf")
        sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mesh_prim)
        sdf_api.GetSdfResolutionAttr().Set(int(sdf_resolution))
        sdf_api.GetSdfSubgridResolutionAttr().Set(int(sdf_subgrid_resolution))
        sdf_api.GetSdfNarrowBandThicknessAttr().Set(float(sdf_narrow_band_thickness))
        sdf_api.GetSdfMarginAttr().Set(float(sdf_margin))
    elif mode_norm in ("tri", "triangle", "trimesh", "trianglemesh"):
        mesh_api.GetApproximationAttr().Set("triangleMesh")
        PhysxSchema.PhysxTriangleMeshCollisionAPI.Apply(mesh_prim)
    elif mode_norm in ("convex", "convexhull"):
        mesh_api.GetApproximationAttr().Set("convexHull")
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh_prim)
    root_layer = stage.GetRootLayer()
    saved = False
    export_path = str(dst_path)
    try:
        if hasattr(root_layer, "Export"):
            root_layer.Export(export_path)
            saved = True
        elif hasattr(stage, "Export"):
            stage.Export(export_path)
            saved = True
    except Exception:
        saved = False
    if not saved:
        save_as = getattr(root_layer, "SaveAs", None)
        if callable(save_as):
            try:
                save_as(export_path)
                saved = True
            except Exception:
                saved = False
    if not saved:
        try:
            stage.Export(export_path)
            saved = True
        except Exception:
            saved = False
    if not saved:
        return None
    return str(dst_path)


def _set_mesh_collision_approximation(prim, token: str) -> None:
    if not token:
        return
    try:
        if not UsdPhysics.MeshCollisionAPI.CanApply(prim):
            UsdPhysics.MeshCollisionAPI.Apply(prim)
        api = UsdPhysics.MeshCollisionAPI(prim)
        api.GetApproximationAttr().Set(token)
        return
    except Exception:
        pass
    try:
        attr = prim.GetAttribute("physics:approximation")
        if not attr or not attr.IsValid():
            attr = prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token)
        attr.Set(token)
    except Exception:
        return


def setup_spoon_mesh_collision(
    env,
    env_ids,
    *,
    mesh_prim_path: str,
    mode: str = "sdf",
    collision_enabled: bool = True,
    force_uninstanceable: bool = False,
    sdf_resolution: int = 128,
    sdf_subgrid_resolution: int = 6,
    sdf_narrow_band_thickness: float = 0.02,
    sdf_margin: float = 0.01,
    contact_offset: float | None = None,
    rest_offset: float | None = None,
) -> None:
    if not mesh_prim_path:
        return
    mode_norm = (mode or "").strip().lower()
    if mode_norm in ("none", "off", "disable"):
        return
    stage = _get_stage()
    env_ids_list = _resolve_env_ids(env, env_ids)
    approx_token = None
    if mode_norm in ("sdf", "sdfmesh", "mesh"):
        approx_token = "sdf"
    elif mode_norm in ("tri", "triangle", "trimesh", "trianglemesh"):
        approx_token = "triangleMesh"
    elif mode_norm in ("convex", "convexhull"):
        approx_token = "convexHull"
    for env_id in env_ids_list:
        prim_path = _resolve_env_prim_path_template(env, env_id, mesh_prim_path)
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            continue
        if force_uninstanceable:
            try:
                sim_utils.make_uninstanceable(prim_path, stage=stage)
            except Exception:
                pass
        if collision_enabled:
            col_cfg = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
            if contact_offset is not None:
                col_cfg.contact_offset = float(contact_offset)
            if rest_offset is not None:
                col_cfg.rest_offset = float(rest_offset)
            sim_utils.define_collision_properties(prim_path, col_cfg, stage=stage)
        if approx_token:
            _set_mesh_collision_approximation(prim, approx_token)
        mesh_cfg = None
        if mode_norm in ("sdf", "sdfmesh", "mesh"):
            mesh_cfg = sim_utils.SDFMeshPropertiesCfg(
                sdf_resolution=int(sdf_resolution),
                sdf_subgrid_resolution=int(sdf_subgrid_resolution),
                sdf_narrow_band_thickness=float(sdf_narrow_band_thickness),
                sdf_margin=float(sdf_margin),
            )
        elif mode_norm in ("tri", "triangle", "trimesh", "trianglemesh"):
            mesh_cfg = sim_utils.TriangleMeshPropertiesCfg()
        elif mode_norm in ("convex", "convexhull"):
            mesh_cfg = sim_utils.ConvexHullPropertiesCfg()
        if mesh_cfg is None:
            continue
        sim_utils.define_mesh_collision_properties(prim_path, mesh_cfg, stage=stage)


def spawn_food_particles(
    env,
    env_ids,
    *,
    enable: bool,
    particle_count: int,
    particle_spacing: float,
    fill_radius_ratio: float,
    fill_z_min: float,
    fill_z_max: float,
    fluid: bool,
    particle_mass: float,
    density: float,
    solver_position_iterations: int,
    max_neighborhood: int,
    pbd_params: dict,
    seed: int,
    bowl_name: str,
    bowl_radius: float,
):
    if not enable:
        return
    stage = _get_stage()
    cache = _ensure_cache(env)
    env_ids_list = _resolve_env_ids(env, env_ids)
    bowl = env.scene[bowl_name]
    bowl_pos_w = None
    bowl_quat_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
        bowl_quat_w = getattr(bowl.data, "root_quat_w", None)
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, bowl_quat_w = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, bowl_quat_w = bowl.get_world_pose()
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if not torch.is_tensor(bowl_pos_w):
        bowl_pos_w = torch.as_tensor(bowl_pos_w, device=env.device)
    if bowl_quat_w is None:
        bowl_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(bowl_pos_w.shape[0], 1)
    elif not torch.is_tensor(bowl_quat_w):
        bowl_quat_w = torch.as_tensor(bowl_quat_w, device=env.device)
    if bowl_pos_w.ndim == 1:
        bowl_pos_w = bowl_pos_w.unsqueeze(0)
    if bowl_quat_w.ndim == 1:
        bowl_quat_w = bowl_quat_w.unsqueeze(0)
    if bowl_pos_w.shape[0] == 1 and env.num_envs > 1:
        bowl_pos_w = bowl_pos_w.expand(env.num_envs, -1)
    if bowl_quat_w.shape[0] == 1 and env.num_envs > 1:
        bowl_quat_w = bowl_quat_w.expand(env.num_envs, -1)
    for env_id in env_ids_list:
        env_path = _env_prim_path(env, env_id)
        system_path = f"{env_path}/FoodParticleSystem"
        points_path = f"{env_path}/FoodParticles"
        material_path = f"{env_path}/FoodPbdMaterial"
        spacing = float(particle_spacing)
        rest_offset = spacing * 0.9
        solid_rest_offset = rest_offset
        fluid_rest_offset = rest_offset * 0.6
        particle_contact_offset = max(solid_rest_offset + 0.001, fluid_rest_offset / 0.6)
        contact_offset = rest_offset + 0.001
        _ensure_particle_system(
            stage=stage,
            system_path=system_path,
            material_path=material_path,
            simulation_owner=env.scene.physics_scene_path,
            contact_offset=contact_offset,
            rest_offset=rest_offset,
            particle_contact_offset=particle_contact_offset,
            solid_rest_offset=solid_rest_offset,
            fluid_rest_offset=fluid_rest_offset,
            solver_position_iterations=solver_position_iterations,
            max_neighborhood=max_neighborhood,
            pbd_params=pbd_params,
        )
        radius = float(fill_radius_ratio) * float(bowl_radius)
        z_min = float(fill_z_min)
        z_max = float(fill_z_max)
        rng = np.random.default_rng(int(seed) + int(env_id))
        local_pts = _sample_food_points(
            rng=rng,
            radius=radius,
            z_min=z_min,
            z_max=z_max,
            spacing=spacing,
            count=int(particle_count),
        )
        bowl_pos = bowl_pos_w[env_id]
        bowl_quat = bowl_quat_w[env_id]
        local_t = torch.as_tensor(local_pts, device=env.device, dtype=bowl_pos.dtype)
        if local_t.numel() == 0:
            positions = []
        else:
            quat = bowl_quat.unsqueeze(0).expand(local_t.shape[0], -1)
            world_t = math_utils.quat_apply(quat, local_t) + bowl_pos.unsqueeze(0)
            positions = [Gf.Vec3f(*p) for p in world_t.detach().cpu().tolist()]
        velocities = [Gf.Vec3f(0.0, 0.0, 0.0)] * len(positions)
        widths = [float(spacing)] * len(positions)
        _spawn_or_update_particles(
            stage=stage,
            points_path=points_path,
            system_path=system_path,
            positions=positions,
            velocities=velocities,
            widths=widths,
            fluid=bool(fluid),
            particle_group=int(env_id),
            particle_mass=float(particle_mass),
            density=float(density),
        )
        cache["points_paths"][env_id] = points_path
        cache["points_prims"][env_id] = _points_prim(stage, points_path)
        cache["particle_counts"][env_id] = float(len(positions))


def reset_food_particles(
    env,
    env_ids,
    *,
    enable: bool,
    particle_count: int,
    particle_spacing: float,
    fill_radius_ratio: float,
    fill_z_min: float,
    fill_z_max: float,
    fluid: bool,
    particle_mass: float,
    density: float,
    solver_position_iterations: int,
    max_neighborhood: int,
    pbd_params: dict,
    seed: int,
    bowl_name: str,
    bowl_radius: float,
):
    spawn_food_particles(
        env,
        env_ids,
        enable=enable,
        particle_count=particle_count,
        particle_spacing=particle_spacing,
        fill_radius_ratio=fill_radius_ratio,
        fill_z_min=fill_z_min,
        fill_z_max=fill_z_max,
        fluid=fluid,
        particle_mass=particle_mass,
        density=density,
        solver_position_iterations=solver_position_iterations,
        max_neighborhood=max_neighborhood,
        pbd_params=pbd_params,
        seed=seed,
        bowl_name=bowl_name,
        bowl_radius=bowl_radius,
    )


def _compute_particle_counts(
    env,
    bowl_name: str,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float],
    bowl_radius: float,
    reward_every: int,
):
    cache = _ensure_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    if cache["last_step"] == step:
        return cache["last_in_spoon"], cache["last_outside"]
    if reward_every > 1 and step % reward_every != 0 and cache["last_step"] >= 0:
        return cache["last_in_spoon"], cache["last_outside"]
    cache["last_step"] = step
    in_spoon = torch.zeros(env.num_envs, device=env.device)
    outside = torch.zeros(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    bowl = env.scene[bowl_name]
    tool_id = robot.find_bodies(tool_body_name)[0][0]
    tool_pos = robot.data.body_pos_w[:, tool_id]
    tool_quat = robot.data.body_quat_w[:, tool_id]
    bowl_pos = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos, _ = bowl.get_world_pose()
    if bowl_pos is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if not torch.is_tensor(bowl_pos):
        bowl_pos = torch.as_tensor(bowl_pos, device=env.device, dtype=tool_pos.dtype)
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)
    if bowl_pos.shape[0] == 1 and env.num_envs > 1:
        bowl_pos = bowl_pos.expand(env.num_envs, -1)
    x_min, x_max, y_half, z_min, z_max = _resolve_spoon_box(env, tool_body_name, spoon_box)
    stage = _get_stage()
    for env_id, points_path in cache["points_paths"].items():
        if env_id >= env.num_envs:
            continue
        points_prim = cache["points_prims"].get(env_id)
        if points_prim is None:
            points_prim = _points_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = points_prim.GetPointsAttr().Get()
        if not pts:
            continue
        pts_t = torch.as_tensor([[p[0], p[1], p[2]] for p in pts], device=env.device, dtype=tool_pos.dtype)
        quat = tool_quat[env_id].unsqueeze(0).expand(pts_t.shape[0], -1)
        local = math_utils.quat_apply_inverse(quat, pts_t - tool_pos[env_id].unsqueeze(0))
        center = cache.get("spoon_mesh_center", None)
        if center is not None:
            if not torch.is_tensor(center):
                center = torch.as_tensor(center, device=env.device, dtype=tool_pos.dtype)
            local = local - center.view(1, 3)
        axis_map = cache.get("spoon_axis_map", (0, 1, 2))
        if axis_map is not None and axis_map != (0, 1, 2):
            local = local[:, axis_map]
        mask = (
            (local[:, 0] >= x_min)
            & (local[:, 0] <= x_max)
            & (torch.abs(local[:, 1]) <= y_half)
            & (local[:, 2] >= z_min)
            & (local[:, 2] <= z_max)
        )
        in_spoon[env_id] = mask.sum()
        dist_xy = torch.linalg.norm(pts_t[:, :2] - bowl_pos[env_id, :2], dim=1)
        outside[env_id] = (dist_xy > bowl_radius).sum()
    cache["last_in_spoon"] = in_spoon
    cache["last_outside"] = outside
    return in_spoon, outside


def food_particle_z_stats(
    env,
    bowl_name: str,
    stats_every: int = 1,
):
    cache = _ensure_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    last_step = int(cache.get("last_stats_step", -1))
    if last_step == step:
        return cache["last_z_stats"]
    if stats_every > 1 and step % stats_every != 0 and last_step >= 0:
        return cache["last_z_stats"]
    stats = torch.full((env.num_envs, 3), float("nan"), device=env.device)

    bowl = env.scene[bowl_name]
    bowl_pos = None
    bowl_quat = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos = bowl.data.root_pos_w
        bowl_quat = getattr(bowl.data, "root_quat_w", None)
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos, bowl_quat = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos, bowl_quat = bowl.get_world_pose()
    if bowl_pos is None:
        cache["last_stats_step"] = step
        cache["last_z_stats"] = stats
        return stats
    if not torch.is_tensor(bowl_pos):
        bowl_pos = torch.as_tensor(bowl_pos, device=env.device)
    if bowl_quat is None:
        bowl_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(bowl_pos.shape[0], 1)
    elif not torch.is_tensor(bowl_quat):
        bowl_quat = torch.as_tensor(bowl_quat, device=env.device)
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)
    if bowl_quat.ndim == 1:
        bowl_quat = bowl_quat.unsqueeze(0)
    if bowl_pos.shape[0] == 1 and env.num_envs > 1:
        bowl_pos = bowl_pos.expand(env.num_envs, -1)
    if bowl_quat.shape[0] == 1 and env.num_envs > 1:
        bowl_quat = bowl_quat.expand(env.num_envs, -1)

    stage = _get_stage()
    for env_id, points_path in cache["points_paths"].items():
        if env_id >= env.num_envs:
            continue
        points_prim = cache["points_prims"].get(env_id)
        if points_prim is None:
            points_prim = _points_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = points_prim.GetPointsAttr().Get()
        if not pts:
            continue
        pts_t = torch.as_tensor([[p[0], p[1], p[2]] for p in pts], device=env.device, dtype=bowl_pos.dtype)
        quat = bowl_quat[env_id].unsqueeze(0).expand(pts_t.shape[0], -1)
        local = math_utils.quat_apply_inverse(quat, pts_t - bowl_pos[env_id].unsqueeze(0))
        z = local[:, 2]
        stats[env_id, 0] = torch.min(z)
        stats[env_id, 1] = torch.mean(z)
        stats[env_id, 2] = torch.max(z)

    cache["last_stats_step"] = step
    cache["last_z_stats"] = stats
    return stats


def food_particle_in_spoon_ratio(
    env,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box: tuple[float, float, float, float, float],
    bowl_radius: float,
    reward_every: int = 1,
    reward_norm_count: int = 0,
):
    cache = _ensure_cache(env)
    if particle_count <= 0:
        particle_count = float(cache["particle_counts"].max().item())
    norm_count = float(reward_norm_count) if reward_norm_count > 0 else float(particle_count)
    if norm_count <= 0:
        return torch.zeros(env.num_envs, device=env.device)
    in_spoon, _ = _compute_particle_counts(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
    )
    ratio = in_spoon / norm_count
    return torch.clamp(ratio, min=0.0, max=1.0).to(dtype=torch.float32)


def food_particle_scoop_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box: tuple[float, float, float, float, float],
    bowl_radius: float,
    progress_threshold: float = 0.0,
    waypoint_idx: int | None = 1,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    ramp_steps: int = 0,
):
    cache = _ensure_cache(env)
    if particle_count <= 0:
        particle_count = float(cache["particle_counts"].max().item())
    norm_count = float(reward_norm_count) if reward_norm_count > 0 else float(particle_count)
    if norm_count <= 0:
        return torch.zeros(env.num_envs, device=env.device)
    in_spoon, _ = _compute_particle_counts(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
    )
    reward = in_spoon / norm_count
    reward = torch.clamp(reward, min=0.0, max=1.0)
    if progress_threshold > 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            progress = metrics.get("scoop_progress", None)
            if progress is not None:
                if not torch.is_tensor(progress):
                    progress = torch.as_tensor(progress, device=env.device)
                reward = reward * (progress >= float(progress_threshold)).float()
    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()
    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        reward = reward * ramp
    return reward.to(dtype=torch.float32)


def food_particle_spill_penalty(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box: tuple[float, float, float, float, float],
    bowl_radius: float,
    progress_threshold: float = 0.0,
    waypoint_idx: int | None = 1,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    ramp_steps: int = 0,
):
    cache = _ensure_cache(env)
    if particle_count <= 0:
        particle_count = float(cache["particle_counts"].max().item())
    norm_count = float(reward_norm_count) if reward_norm_count > 0 else float(particle_count)
    if norm_count <= 0:
        return torch.zeros(env.num_envs, device=env.device)
    _, outside = _compute_particle_counts(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
    )
    penalty = outside / norm_count
    penalty = torch.clamp(penalty, min=0.0, max=1.0)
    if progress_threshold > 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            progress = metrics.get("scoop_progress", None)
            if progress is not None:
                if not torch.is_tensor(progress):
                    progress = torch.as_tensor(progress, device=env.device)
                penalty = penalty * (progress >= float(progress_threshold)).float()
    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            penalty = penalty * (idx == int(waypoint_idx)).float()
    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        penalty = penalty * ramp
    return penalty.to(dtype=torch.float32)
