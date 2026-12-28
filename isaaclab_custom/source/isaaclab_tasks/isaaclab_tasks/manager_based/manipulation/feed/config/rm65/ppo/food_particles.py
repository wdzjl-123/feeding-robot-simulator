# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
import sys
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


def _get_prim_world_pose(stage, prim_path: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    """Read a prim world pose directly from USD.

    This is needed for `prestartup` event terms where physics handles are not initialized yet,
    so asset tensor/state accessors are unavailable.
    """
    try:
        prim = stage.GetPrimAtPath(str(prim_path))
    except Exception:
        prim = None
    if prim is None or not prim.IsValid():
        return None
    try:
        world_tf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetOrthonormalized()
        pos = world_tf.ExtractTranslation()
        quat = world_tf.ExtractRotationQuat()
        imag = quat.GetImaginary()
        return (
            (float(pos[0]), float(pos[1]), float(pos[2])),
            (float(quat.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])),
        )
    except Exception:
        return None


def _get_asset_world_pose_from_stage(
    env,
    stage,
    asset,
    *,
    default_prim_path: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read per-env asset poses from USD when runtime handles are not available."""
    prim_path_tmpl = getattr(getattr(asset, "cfg", None), "prim_path", None) or default_prim_path
    if not prim_path_tmpl:
        return None
    positions: list[tuple[float, float, float]] = []
    quaternions: list[tuple[float, float, float, float]] = []
    for env_id in range(int(env.scene.num_envs)):
        prim_path = _resolve_env_prim_path_template(env, env_id, str(prim_path_tmpl))
        pose = _get_prim_world_pose(stage, prim_path)
        if pose is None:
            return None
        pos, quat = pose
        positions.append(pos)
        quaternions.append(quat)
    bowl_pos_w = torch.as_tensor(positions, device=env.device, dtype=torch.float32)
    bowl_quat_w = torch.as_tensor(quaternions, device=env.device, dtype=torch.float32)
    return bowl_pos_w, bowl_quat_w


def _particle_prim(stage, path: str):
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsValid():
        return prim
    return None


def _points_prim(stage, path: str):
    # Backward-compatible helper (some debug/eval scripts still import `_points_prim`).
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return None
    prim_type = str(prim.GetTypeName() or "").strip()
    if prim_type == "PointInstancer":
        try:
            return UsdGeom.PointInstancer.Get(stage, path)
        except Exception:
            return None
    try:
        return UsdGeom.Points.Get(stage, path)
    except Exception:
        return None


def _get_attr_latest(attr):
    if attr is None or not attr.IsValid():
        return None
    # Prefer the latest time sample (if authored). Otherwise read the default value.
    try:
        n_ts = int(attr.GetNumTimeSamples())
        if n_ts > 0:
            samples = attr.GetTimeSamples()
            if samples:
                return attr.Get(Usd.TimeCode(float(samples[-1])))
    except Exception:
        pass
    try:
        return attr.Get(Usd.TimeCode.Default())
    except Exception:
        return None


def _read_particle_positions(prim) -> list | None:
    """Read particle world positions from a particle-set prim.

    Supports both representations:
      - `UsdGeom.Points` (attr: `points`)
      - `UsdGeom.PointInstancer` (attr: `positions`)

    Additionally tries `physxParticle:simulationPoints` when available.
    """
    if prim is None or not prim.IsValid():
        return None
    def _read_attr(p, names: tuple[str, ...]) -> list | None:
        for name in names:
            try:
                attr = p.GetAttribute(name)
            except Exception:
                attr = None
            if attr is None or not attr.IsValid():
                continue
            val = _get_attr_latest(attr)
            if val is None:
                continue
            if hasattr(val, "__len__") and len(val) == 0:
                continue
            return val
        return None

    # Prefer PhysX simulationPoints target prim (relationship) when available.
    try:
        rel = prim.GetRelationship("physxParticle:simulationPoints")
    except Exception:
        rel = None
    if rel is not None:
        try:
            targets = rel.GetTargets() or []
        except Exception:
            targets = []
        if targets:
            try:
                stage = prim.GetStage()
            except Exception:
                stage = None
            for t in targets:
                if stage is None:
                    break
                try:
                    sim_prim = stage.GetPrimAtPath(str(t))
                except Exception:
                    sim_prim = None
                if sim_prim is None or not sim_prim.IsValid():
                    continue
                val = _read_attr(sim_prim, ("points", "positions"))
                if val is not None:
                    return val

    # Fallback: read directly from the particle prim.
    return _read_attr(prim, ("points", "positions"))


def _is_fabric_enabled(env) -> bool:
    """Return whether IsaacLab is running with Fabric enabled for simulation state.

    When Fabric is enabled, PhysX updates are generally *not* reflected in USD attributes for performance.
    In that case, particle positions must be read from the USDRT (Fabric) stage instead of the USD stage.
    """
    try:
        sim = getattr(env, "sim", None)
        if sim is not None and hasattr(sim, "is_fabric_enabled"):
            return bool(sim.is_fabric_enabled())
    except Exception:
        pass
    try:
        return bool(getattr(getattr(env, "cfg", None), "sim", None).use_fabric)
    except Exception:
        return False


def _get_usdrt_stage(env):
    """Attach to the current stage via USDRT (Fabric). Returns a usdrt.Usd.Stage or None."""
    cache = _ensure_cache(env)
    try:
        import usdrt  # only available inside Isaac Sim
    except Exception:
        return None
    try:
        stage_id = int(sim_utils.get_current_stage_id())
    except Exception:
        stage_id = None
    if stage_id is None:
        return None
    if cache.get("usdrt_stage") is None or cache.get("usdrt_stage_id") != stage_id:
        try:
            cache["usdrt_stage_id"] = stage_id
            cache["usdrt_stage"] = usdrt.Usd.Stage.Attach(stage_id)
            cache["usdrt_points_prims"] = {}
        except Exception:
            cache["usdrt_stage_id"] = None
            cache["usdrt_stage"] = None
            cache["usdrt_points_prims"] = {}
            return None
    return cache.get("usdrt_stage")


def _read_particle_positions_usdrt(env, points_path: str) -> list | None:
    """Read particle positions from the USDRT/Fabric stage (needed when sim.use_fabric=True)."""
    stage = _get_usdrt_stage(env)
    if stage is None:
        return None
    cache = _ensure_cache(env)
    prim = cache.get("usdrt_points_prims", {}).get(points_path, None)
    try:
        prim_ok = prim is not None and prim.IsValid()
    except Exception:
        prim_ok = False
    if not prim_ok:
        try:
            prim = stage.GetPrimAtPath(str(points_path))
        except Exception:
            prim = None
        if prim is None:
            return None
        try:
            if not prim.IsValid():
                return None
        except Exception:
            return None
        try:
            cache.setdefault("usdrt_points_prims", {})[str(points_path)] = prim
        except Exception:
            pass
    def _get_sim_points_targets(p) -> list[str]:
        # In USD, `physxParticle:simulationPoints` is typically a *relationship* pointing to a UsdGeom.Points prim.
        # Some pipelines may expose it as an attribute; support both.
        targets: list[str] = []
        try:
            rel = p.GetRelationship("physxParticle:simulationPoints")
        except Exception:
            rel = None
        if rel is not None:
            try:
                if (not hasattr(rel, "IsValid")) or rel.IsValid():
                    rel_targets = rel.GetTargets() or []
                    targets = [str(t) for t in rel_targets]
            except Exception:
                targets = []
        if targets:
            return [t for t in targets if isinstance(t, str) and t.startswith("/")]
        # Fallback: attribute-style.
        try:
            attr = p.GetAttribute("physxParticle:simulationPoints")
        except Exception:
            attr = None
        if attr is not None:
            try:
                if (not hasattr(attr, "IsValid")) or attr.IsValid():
                    val = attr.Get()
                else:
                    val = None
            except Exception:
                val = None
            if val is not None:
                if isinstance(val, (list, tuple)):
                    targets = [str(t) for t in val]
                else:
                    targets = [str(val)]
        return [t for t in targets if isinstance(t, str) and t.startswith("/")]

    def _read_points_attr(p, names: tuple[str, ...]) -> list | None:
        for name in names:
            try:
                attr = p.GetAttribute(name)
            except Exception:
                attr = None
            if attr is None:
                continue
            try:
                if hasattr(attr, "IsValid") and not attr.IsValid():
                    continue
            except Exception:
                pass
            try:
                val = attr.Get()
            except Exception:
                val = None
            if val is None:
                continue
            if hasattr(val, "__len__") and len(val) == 0:
                continue
            return val
        return None

    # Prefer simulationPoints target prims (if authored).
    for t in _get_sim_points_targets(prim):
        try:
            sim_prim = stage.GetPrimAtPath(str(t))
        except Exception:
            sim_prim = None
        try:
            sim_ok = sim_prim is not None and sim_prim.IsValid()
        except Exception:
            sim_ok = False
        if not sim_ok:
            continue
        val = _read_points_attr(sim_prim, ("points", "positions"))
        if val is not None:
            return val

    # Fallback: read directly from the particle prim.
    try:
        prim_type = str(prim.GetTypeName() or "").strip()
    except Exception:
        prim_type = ""
    if prim_type == "PointInstancer":
        return _read_points_attr(prim, ("positions", "points"))
    return _read_points_attr(prim, ("points", "positions"))


def _read_particle_positions_live(env, points_path: str, usd_prim) -> list | None:
    """Read particle positions using the best available backend (USDRT when Fabric is enabled)."""
    if _is_fabric_enabled(env):
        pts = _read_particle_positions_usdrt(env, str(points_path))
        if pts:
            return pts
    return _read_particle_positions(usd_prim)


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
    *,
    enable_ccd: bool | None = None,
    global_self_collision_enabled: bool = True,
    non_particle_collision_enabled: bool = True,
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
        enable_ccd=enable_ccd,
        solver_position_iterations=solver_position_iterations,
        max_neighborhood=max_neighborhood,
        non_particle_collision_enabled=bool(non_particle_collision_enabled),
        global_self_collision_enabled=bool(global_self_collision_enabled),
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
    *,
    self_collision: bool = True,
    prim_type: str = "points",
) -> None:
    # NOTE:
    # - For GPU particle pipelines, USD attributes often do not update per-step.
    # - For visualization in the GUI, a PointInstancer with small sphere prototypes is much more robust than
    #   a Points prim (and still supports PhysX particle simulation via PhysxParticleSetAPI).
    positions_list = list(positions)
    velocities_list = list(velocities)
    widths_list = list(widths)

    def _set_instancer_prototype_radius(inst: UsdGeom.PointInstancer, radius: float) -> None:
        if radius is None or float(radius) <= 0.0:
            return
        try:
            targets = inst.GetPrototypesRel().GetTargets() or []
        except Exception:
            targets = []
        for t in targets:
            try:
                sphere = UsdGeom.Sphere.Get(stage, str(t))
                if sphere:
                    sphere.GetRadiusAttr().Set(float(radius))
            except Exception:
                continue

    # `UsdGeom.Points.widths` stores diameters. Use half of it for instanced sphere radius.
    inst_radius = None
    if widths_list:
        try:
            inst_radius = 0.5 * float(widths_list[0])
        except Exception:
            inst_radius = None

    prim = stage.GetPrimAtPath(points_path)
    if prim and prim.IsValid():
        # Update existing prim (Points or PointInstancer).
        try:
            if prim.GetTypeName() == "PointInstancer":
                inst = UsdGeom.PointInstancer.Get(stage, points_path)
                inst.GetPositionsAttr().Set(positions_list)
                inst.GetVelocitiesAttr().Set(velocities_list)
                try:
                    _set_instancer_prototype_radius(inst, float(inst_radius) if inst_radius is not None else 0.0)
                except Exception:
                    pass
                return
        except Exception:
            pass
        try:
            points = UsdGeom.Points.Get(stage, points_path)
            points.GetPointsAttr().Set(positions_list)
            points.GetVelocitiesAttr().Set(velocities_list)
            points.GetWidthsAttr().Set(widths_list)
            return
        except Exception:
            return

    prim_type_norm = str(prim_type or "points").strip().lower()
    if prim_type_norm in ("pointinstancer", "point_instancer", "instancer"):
        particleUtils.add_physx_particleset_pointinstancer(
            stage=stage,
            path=Sdf.Path(points_path),
            positions=positions_list,
            velocities=velocities_list,
            particle_system_path=Sdf.Path(system_path),
            self_collision=bool(self_collision),
            fluid=fluid,
            particle_group=particle_group,
            particle_mass=particle_mass,
            density=density,
        )
        # Make sure the render prototype spheres match the physical particle diameter scale.
        try:
            inst = UsdGeom.PointInstancer.Get(stage, points_path)
            if inst:
                _set_instancer_prototype_radius(inst, float(inst_radius) if inst_radius is not None else 0.0)
        except Exception:
            pass
        return

    particleUtils.add_physx_particleset_points(
        stage=stage,
        path=Sdf.Path(points_path),
        positions_list=positions_list,
        velocities_list=velocities_list,
        widths_list=widths_list,
        particle_system_path=Sdf.Path(system_path),
        self_collision=bool(self_collision),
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
            # USDRT/Fabric handles (used when IsaacLab runs with sim.use_fabric=True).
            "usdrt_stage_id": None,
            "usdrt_stage": None,
            "usdrt_points_prims": {},
            "last_step": -1,
            "last_in_spoon": torch.zeros(env.num_envs, device=env.device),
            "last_outside": torch.zeros(env.num_envs, device=env.device),
            "last_stats_step": -1,
            "last_z_stats": torch.full((env.num_envs, 3), float("nan"), device=env.device),
            "last_speed_step": -1,
            "last_speed_stats": torch.full((env.num_envs, 3), float("nan"), device=env.device),
            "speed_prev_step": -1,
            "speed_prev_pts": {},
            "last_world_z_step": -1,
            "last_world_z_stats": torch.full((env.num_envs, 3), float("nan"), device=env.device),
            "spoon_box_auto": None,
            "spoon_box_key": None,
            "spoon_mesh_center": None,
            "spoon_axis_map": None,
            "spoon_mesh_key": None,
            "spoon_mesh_paths": None,
            "spoon_mesh_tip_offset": None,
            "spoon_mesh_tip_offset_key": None,
            "cavity_sdf_key": None,
            "cavity_sdf_grid": None,
            "cavity_sdf_origin": None,
            "cavity_sdf_voxel_size": None,
            "tool_prim_path": None,
        }
        env._food_particles_cache = cache
    return cache


REPO_ROOT = Path(__file__).resolve().parents[9]


def _resolve_path_maybe_repo(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(str(path_str)).expanduser()
    if p.is_file():
        return p
    repo_rel = (REPO_ROOT / p).resolve()
    if repo_rel.is_file():
        return repo_rel
    cwd_rel = (Path.cwd() / p).resolve()
    if cwd_rel.is_file():
        return cwd_rel
    return None


def _load_cavity_sdf_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a cavity SDF grid (npz) and return (grid[nx,ny,nz], origin[3], voxel_size[3])."""
    data = np.load(str(path))
    if "sdf" in data:
        grid = data["sdf"]
    elif "grid" in data:
        grid = data["grid"]
    else:
        raise KeyError(f"Missing 'sdf' array in {path}")
    origin = data["origin"] if "origin" in data else data.get("min", None)
    voxel = data["voxel_size"] if "voxel_size" in data else data.get("spacing", None)
    if origin is None or voxel is None:
        raise KeyError(f"Missing 'origin'/'voxel_size' arrays in {path}")
    grid = np.asarray(grid, dtype=np.float32)
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    voxel = np.asarray(voxel, dtype=np.float32).reshape(3)
    if grid.ndim != 3:
        raise ValueError(f"Expected sdf grid to be 3D, got shape {grid.shape} in {path}")
    if np.any(~np.isfinite(grid)):
        raise ValueError(f"SDF grid contains non-finite values: {path}")
    if np.any(~np.isfinite(origin)) or np.any(~np.isfinite(voxel)):
        raise ValueError(f"SDF origin/voxel contains non-finite values: {path}")
    if np.any(voxel <= 0):
        raise ValueError(f"SDF voxel_size must be > 0, got {voxel} in {path}")
    return grid, origin, voxel


def _warn_once(cache: dict, key: str, msg: str) -> None:
    warned = cache.get("_warned_keys", None)
    if warned is None or not isinstance(warned, set):
        warned = set()
        cache["_warned_keys"] = warned
    if key in warned:
        return
    print(msg, file=sys.stderr, flush=True)
    warned.add(key)


def _ensure_cavity_sdf_cache(env, cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return (grid, origin, voxel_size) on env.device, or None if unavailable."""
    cache = _ensure_cache(env)
    strict = bool(cfg.get("strict", False))
    sdf_path_raw = cfg.get("sdf_path", None) or cfg.get("sdf", None) or cfg.get("path", None)
    sdf_path = _resolve_path_maybe_repo(str(sdf_path_raw)) if sdf_path_raw else None
    if sdf_path is None:
        key = f"missing:{str(sdf_path_raw)}"
        cache["cavity_sdf_key"] = key
        cache["cavity_sdf_grid"] = None
        cache["cavity_sdf_origin"] = None
        cache["cavity_sdf_voxel_size"] = None
        msg = f"[CavitySDF] missing/invalid path: '{sdf_path_raw}'."
        if strict:
            raise FileNotFoundError(msg)
        _warn_once(cache, key, msg + " Falling back to spoon box.")
        return None

    key = str(sdf_path)
    if cache.get("cavity_sdf_key") == key:
        if cache.get("cavity_sdf_grid") is None:
            return None
        return cache["cavity_sdf_grid"], cache["cavity_sdf_origin"], cache["cavity_sdf_voxel_size"]

    try:
        grid_np, origin_np, voxel_np = _load_cavity_sdf_npz(sdf_path)
    except Exception as exc:
        cache["cavity_sdf_key"] = key
        cache["cavity_sdf_grid"] = None
        cache["cavity_sdf_origin"] = None
        cache["cavity_sdf_voxel_size"] = None
        msg = f"[CavitySDF] failed to load '{sdf_path}': {type(exc).__name__}: {exc}"
        if strict:
            raise RuntimeError(msg) from exc
        _warn_once(cache, key, msg + " Falling back to spoon box.")
        return None

    grid = torch.as_tensor(grid_np, device=env.device, dtype=torch.float32).contiguous()
    origin = torch.as_tensor(origin_np, device=env.device, dtype=torch.float32).contiguous()
    voxel = torch.as_tensor(voxel_np, device=env.device, dtype=torch.float32).contiguous()
    cache["cavity_sdf_key"] = key
    cache["cavity_sdf_grid"] = grid
    cache["cavity_sdf_origin"] = origin
    cache["cavity_sdf_voxel_size"] = voxel
    return grid, origin, voxel


def _sdf_threshold_from_cfg(env, cfg: dict) -> float:
    start = float(cfg.get("threshold_start", cfg.get("thresh_start", 0.0)) or 0.0)
    end = float(cfg.get("threshold_end", cfg.get("thresh_end", 0.0)) or 0.0)
    margin = float(cfg.get("threshold_margin", cfg.get("thresh_margin", 0.0)) or 0.0)
    if not math.isfinite(margin):
        margin = 0.0
    ramp_steps = int(cfg.get("threshold_ramp_steps", cfg.get("thresh_ramp_steps", 0)) or 0)
    if ramp_steps <= 0:
        return end - margin
    ramp = _ramp_factor(env, ramp_steps)
    return (start + (end - start) * float(ramp)) - margin


def _trilinear_sample_sdf(
    grid: torch.Tensor, origin: torch.Tensor, voxel_size: torch.Tensor, pts: torch.Tensor, *, fill_value: float
) -> torch.Tensor:
    """Trilinear sample a node-based SDF grid at query points.

    Args:
      grid: (nx, ny, nz) float32
      origin: (3,) float32, position of grid[0,0,0]
      voxel_size: (3,) float32, spacing along x/y/z
      pts: (N,3) float, query points in the same frame as origin/voxel_size
      fill_value: value for points outside the grid
    """
    nx, ny, nz = (int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2]))
    if nx < 2 or ny < 2 or nz < 2:
        return torch.full((pts.shape[0],), float(fill_value), device=pts.device, dtype=torch.float32)
    pts_f = pts.to(dtype=torch.float32)
    uvw = (pts_f - origin.view(1, 3)) / voxel_size.view(1, 3)
    valid = (
        (uvw[:, 0] >= 0.0)
        & (uvw[:, 0] <= float(nx - 1))
        & (uvw[:, 1] >= 0.0)
        & (uvw[:, 1] <= float(ny - 1))
        & (uvw[:, 2] >= 0.0)
        & (uvw[:, 2] <= float(nz - 1))
    )
    i0 = torch.floor(uvw).to(dtype=torch.int64)
    i0x = torch.clamp(i0[:, 0], 0, nx - 2)
    i0y = torch.clamp(i0[:, 1], 0, ny - 2)
    i0z = torch.clamp(i0[:, 2], 0, nz - 2)
    fx = torch.clamp(uvw[:, 0] - i0x.to(dtype=torch.float32), 0.0, 1.0)
    fy = torch.clamp(uvw[:, 1] - i0y.to(dtype=torch.float32), 0.0, 1.0)
    fz = torch.clamp(uvw[:, 2] - i0z.to(dtype=torch.float32), 0.0, 1.0)

    i1x = i0x + 1
    i1y = i0y + 1
    i1z = i0z + 1

    stride_x = ny * nz
    stride_y = nz
    base = i0x * stride_x + i0y * stride_y + i0z
    grid_flat = grid.view(-1)

    idx000 = base
    idx100 = i1x * stride_x + i0y * stride_y + i0z
    idx010 = i0x * stride_x + i1y * stride_y + i0z
    idx110 = i1x * stride_x + i1y * stride_y + i0z
    idx001 = i0x * stride_x + i0y * stride_y + i1z
    idx101 = i1x * stride_x + i0y * stride_y + i1z
    idx011 = i0x * stride_x + i1y * stride_y + i1z
    idx111 = i1x * stride_x + i1y * stride_y + i1z

    v000 = grid_flat[idx000]
    v100 = grid_flat[idx100]
    v010 = grid_flat[idx010]
    v110 = grid_flat[idx110]
    v001 = grid_flat[idx001]
    v101 = grid_flat[idx101]
    v011 = grid_flat[idx011]
    v111 = grid_flat[idx111]

    c00 = v000 + (v100 - v000) * fx
    c10 = v010 + (v110 - v010) * fx
    c01 = v001 + (v101 - v001) * fx
    c11 = v011 + (v111 - v011) * fx
    c0 = c00 + (c10 - c00) * fy
    c1 = c01 + (c11 - c01) * fy
    out = c0 + (c1 - c0) * fz
    if fill_value is not None:
        out = torch.where(valid, out, torch.full_like(out, float(fill_value)))
    return out


def _iter_prims(root_prim):
    """Iterate prims under root, including instance proxies when possible."""
    if root_prim is None or not root_prim.IsValid():
        return []
    # Some assets are authored as instanceable; by default Usd.PrimRange may not traverse into instance proxies.
    # Try to include them when the USD build supports it.
    try:
        return Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
    except Exception:
        try:
            default_pred = getattr(Usd, "PrimDefaultPredicate", None)
            pred = Usd.TraverseInstanceProxies(default_pred) if default_pred is not None else Usd.TraverseInstanceProxies()
            return Usd.PrimRange(root_prim, pred)
        except Exception:
            return Usd.PrimRange(root_prim)


def _find_named_prim(root_prim, name: str):
    if root_prim is None or not root_prim.IsValid():
        return None
    for prim in _iter_prims(root_prim):
        if prim.GetName() == name:
            return prim
    return None


def _find_named_prim_contains(root_prim, needle: str):
    if root_prim is None or not root_prim.IsValid() or not needle:
        return None
    n = str(needle).lower()
    for prim in _iter_prims(root_prim):
        if n in prim.GetName().lower():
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
    for prim in _iter_prims(root_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        prim_name = prim.GetName().lower()
        prim_path = str(prim.GetPath()).lower()
        if (not allow_collision) and "collision" in prim_name:
            continue
        if name_filter and (name_filter not in prim_name) and (name_filter not in prim_path):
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
    # Some RM65 assets are authored with payloads; ensure they are loaded so Mesh prims are discoverable.
    try:
        stage.Load()
    except Exception:
        pass
    env_path = _env_prim_path(env, 0)
    robot_path = f"{env_path}/Robot"
    robot_prim = stage.GetPrimAtPath(robot_path)
    if not robot_prim or not robot_prim.IsValid():
        return None

    # Allow callers to pass templated stage paths (common in IsaacLab configs).
    prefer_name_resolved = prefer_name
    if prefer_name_resolved:
        try:
            prefer_name_resolved = str(prefer_name_resolved)
            if "{ENV_REGEX_NS}" in prefer_name_resolved:
                prefer_name_resolved = prefer_name_resolved.replace("{ENV_REGEX_NS}", env_path)
        except Exception:
            prefer_name_resolved = prefer_name

    tool_prim = _find_named_prim(robot_prim, tool_body_name)
    if tool_prim is None:
        tool_prim = _find_named_prim_contains(robot_prim, tool_body_name)
    if tool_prim is None:
        return None

    prefer_prim = None
    if prefer_name_resolved:
        if "/" in str(prefer_name_resolved):
            prefer_prim = stage.GetPrimAtPath(str(prefer_name_resolved))
        else:
            prefer_prim = _find_named_prim(robot_prim, str(prefer_name_resolved))
            if prefer_prim is None:
                prefer_prim = _find_named_prim_contains(robot_prim, str(prefer_name_resolved))

    mesh_paths = []
    if prefer_prim:
        mesh_paths = _collect_mesh_paths(prefer_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(prefer_prim, allow_collision=True)
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(tool_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(tool_prim, allow_collision=True)
    # RM65 spoon mesh is often authored under Link6/ee_tool/geometry. Prefer this subtree before falling back
    # to broader "spoon" or whole-robot searches (which can produce absurd extents).
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(robot_prim, name_contains="ee_tool")
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(robot_prim, name_contains="ee_tool", allow_collision=True)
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

    # NOTE:
    # We intentionally do *not* rely on USD world transforms for articulated bodies.
    # With Fabric enabled, link prim Xforms in USD can remain at authored defaults (not the simulated pose),
    # and even without Fabric, articulated link poses are defined via joints and may not be recoverable from
    # Xform ops alone. Instead, we:
    #   1) Use USD to get mesh geometry extents in the *parent body* frame (static, authored).
    #   2) Use IsaacLab articulation state (robot.data.*_w) to convert those points into `tool_body_name` frame.
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    try:
        robot = env.scene["robot"]
    except Exception:
        return None
    try:
        tool_id = robot.find_bodies(tool_body_name)[0][0]
    except Exception:
        return None
    tool_pos_w = robot.data.body_pos_w[0, tool_id]
    tool_quat_w = robot.data.body_quat_w[0, tool_id]
    tool_quat_inv_w = math_utils.quat_inv(tool_quat_w.view(1, 4))

    mins = None
    maxs = None
    for mesh_path in mesh_paths:
        mesh_prim = stage.GetPrimAtPath(mesh_path)
        if not mesh_prim or not mesh_prim.IsValid():
            continue
        # Infer the parent body (link) name from the mesh path:
        #   /.../Robot/<BodyName>/.../<Mesh>
        # and read the simulated body pose from the articulation.
        body_name = None
        try:
            rel = str(mesh_path).split(robot_path + "/", 1)[1]
            body_name = rel.split("/", 1)[0]
        except Exception:
            body_name = None
        if not body_name:
            continue
        body_prim = stage.GetPrimAtPath(f"{robot_path}/{body_name}")
        if not body_prim or not body_prim.IsValid():
            continue
        try:
            body_id = robot.find_bodies(body_name)[0][0]
        except Exception:
            continue
        body_pos_w = robot.data.body_pos_w[0, body_id]
        body_quat_w = robot.data.body_quat_w[0, body_id]

        # Mesh points -> body frame (USD-authored static xforms).
        body_world_usd = xform_cache.GetLocalToWorldTransform(body_prim)
        mesh_world_usd = xform_cache.GetLocalToWorldTransform(mesh_prim)
        # NOTE: Gf.Matrix4d uses row-vector convention in `Transform()`, so the relative transform must be
        # composed as (mesh_world * inv(body_world)) to map mesh-local points into the body frame.
        mesh_to_body = mesh_world_usd * body_world_usd.GetInverse()

        # Body frame -> tool frame (sim state; robust with Fabric/joint-defined kinematics).
        rel_quat = math_utils.quat_mul(tool_quat_inv_w, body_quat_w.view(1, 4))
        rel_trans = math_utils.quat_apply_inverse(tool_quat_w.view(1, 4), (body_pos_w - tool_pos_w).view(1, 3))
        corners = _mesh_extent_points(mesh_prim)
        if not corners:
            continue
        for corner in corners:
            p_body = mesh_to_body.Transform(corner)
            p_body_t = torch.tensor(
                [[float(p_body[0]), float(p_body[1]), float(p_body[2])]],
                device=tool_pos_w.device,
                dtype=tool_pos_w.dtype,
            )
            local_t = math_utils.quat_apply(rel_quat, p_body_t) + rel_trans
            local = local_t[0]
            if mins is None:
                mins = [float(local[0].item()), float(local[1].item()), float(local[2].item())]
                maxs = [float(local[0].item()), float(local[1].item()), float(local[2].item())]
            else:
                mins[0] = min(mins[0], float(local[0].item()))
                mins[1] = min(mins[1], float(local[1].item()))
                mins[2] = min(mins[2], float(local[2].item()))
                maxs[0] = max(maxs[0], float(local[0].item()))
                maxs[1] = max(maxs[1], float(local[1].item()))
                maxs[2] = max(maxs[2], float(local[2].item()))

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


def compute_spoon_mesh_tip_offset(
    env,
    tool_body_name: str,
    tool_prim_path: str | None = None,
    prefer_name: str | None = None,
    tip_end: str = "max",
    max_norm: float | None = None,
) -> tuple[float, float, float] | None:
    """Estimate the spoon mesh "tip" position in the tool body frame.

    This is primarily used to align the commanded tool point with the *visual* spoon tip when the
    named tool body (e.g., ``spoon_tip``) is slightly offset from the mesh.

    Returns a translation vector (meters) from the tool body's origin to the estimated mesh tip,
    expressed in the tool body frame.
    """
    cache = _ensure_cache(env)
    debug = os.getenv("RM65_DEBUG_TIP_ALIGN", "0") == "1"
    filter_radius = float(os.getenv("RM65_MESH_TIP_FILTER_RADIUS_M", "0.25"))
    filter_radius = max(0.01, float(filter_radius))
    key = (str(tool_body_name), str(prefer_name) if prefer_name else None, str(tip_end).lower())
    if cache.get("spoon_mesh_tip_offset_key") == key and cache.get("spoon_mesh_tip_offset") is not None:
        return cache["spoon_mesh_tip_offset"]

    stage = _get_stage()
    env_path = _env_prim_path(env, 0)
    robot_path = f"{env_path}/Robot"
    robot_prim = stage.GetPrimAtPath(robot_path)
    if not robot_prim or not robot_prim.IsValid():
        if debug:
            print(f"[SpoonMeshTip] robot prim not found: {robot_path}", flush=True)
        return None

    tool_prim = None
    if tool_prim_path:
        try:
            tool_prim = stage.GetPrimAtPath(tool_prim_path)
            if not tool_prim or not tool_prim.IsValid():
                tool_prim = None
        except Exception:
            tool_prim = None
    if tool_prim is None:
        tool_prim = _find_named_prim(robot_prim, tool_body_name)
        if tool_prim is None:
            tool_prim = _find_named_prim_contains(robot_prim, tool_body_name)
    if tool_prim is None:
        if debug:
            print(f"[SpoonMeshTip] tool prim not found under {robot_path}: {tool_body_name}", flush=True)
        return None

    prefer_prim = None
    if prefer_name:
        if "/" in prefer_name:
            prefer_prim = stage.GetPrimAtPath(prefer_name)
        else:
            prefer_prim = _find_named_prim(robot_prim, prefer_name)
            if prefer_prim is None:
                prefer_prim = _find_named_prim_contains(robot_prim, prefer_name)

    mesh_paths = []
    mesh_source = None
    if prefer_prim:
        mesh_paths = _collect_mesh_paths(prefer_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(prefer_prim, allow_collision=True)
        if mesh_paths:
            mesh_source = "prefer"
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(tool_prim)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(tool_prim, allow_collision=True)
        if mesh_paths:
            mesh_source = "tool"
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(robot_prim, name_contains="spoon")
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(robot_prim, name_contains="spoon", allow_collision=True)
        if mesh_paths:
            mesh_source = "robot_spoon"
    if not mesh_paths:
        mesh_paths = _collect_mesh_paths(robot_prim, name_contains=None)
        if not mesh_paths:
            mesh_paths = _collect_mesh_paths(robot_prim, name_contains=None, allow_collision=True)
        if mesh_paths:
            mesh_source = "robot_all"
    if not mesh_paths:
        if debug:
            print(
                f"[SpoonMeshTip] no meshes found (tool_body_name={tool_body_name}, prefer_name={prefer_name})",
                flush=True,
            )
        return None

    # Prefer the tool geometry mesh when present (avoids using whole-arm meshes).
    ee_tool_meshes = [p for p in mesh_paths if "/ee_tool/" in str(p).lower()]
    if ee_tool_meshes:
        mesh_paths = ee_tool_meshes
        mesh_source = (mesh_source or "unknown") + "+ee_tool"

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    # ---- Simulation-aware tip estimation ----
    # Use simulated link poses to project mesh points into the tool-body frame. This stays correct even when
    # link-to-link transforms are driven by PhysX joints (not authored as USD Xforms).
    try:
        robot_asset = env.scene["robot"]
        tool_id = robot_asset.find_bodies(tool_body_name)[0][0]
        tool_pos_w = robot_asset.data.body_pos_w[0, tool_id]
        tool_quat_w = robot_asset.data.body_quat_w[0, tool_id]

        mins = None
        maxs = None
        for mesh_path in mesh_paths:
            mesh_prim = stage.GetPrimAtPath(mesh_path)
            if not mesh_prim or not mesh_prim.IsValid():
                continue
            try:
                rel = str(mesh_path).split(robot_path + "/", 1)[1]
                link_name = rel.split("/", 1)[0]
            except Exception:
                link_name = None
            if not link_name:
                continue
            link_id = robot_asset.find_bodies(link_name)[0][0]
            link_pos_w = robot_asset.data.body_pos_w[0, link_id]
            link_quat_w = robot_asset.data.body_quat_w[0, link_id]

            link_prim = stage.GetPrimAtPath(f"{robot_path}/{link_name}")
            if not link_prim or not link_prim.IsValid():
                continue

            link_world = xform_cache.GetLocalToWorldTransform(link_prim)
            mesh_world = xform_cache.GetLocalToWorldTransform(mesh_prim)
            # NOTE: Gf.Matrix4d uses row-vector convention in `Transform()`, so the relative transform must be
            # composed as (mesh_world * inv(link_world)) to map mesh-local points into the link frame.
            mesh_to_link = mesh_world * link_world.GetInverse()

            corners = _mesh_extent_points(mesh_prim)
            if not corners:
                continue
            for corner in corners:
                p_link = mesh_to_link.Transform(corner)
                p_link_t = torch.tensor(
                    [float(p_link[0]), float(p_link[1]), float(p_link[2])],
                    device=env.device,
                    dtype=tool_pos_w.dtype,
                )
                p_w = link_pos_w + math_utils.quat_apply(link_quat_w.unsqueeze(0), p_link_t.unsqueeze(0)).squeeze(0)
                p_tool = math_utils.quat_apply_inverse(
                    tool_quat_w.unsqueeze(0), (p_w - tool_pos_w).unsqueeze(0)
                ).squeeze(0)
                if mins is None:
                    mins = [float(p_tool[0].item()), float(p_tool[1].item()), float(p_tool[2].item())]
                    maxs = [float(p_tool[0].item()), float(p_tool[1].item()), float(p_tool[2].item())]
                else:
                    mins[0] = min(mins[0], float(p_tool[0].item()))
                    mins[1] = min(mins[1], float(p_tool[1].item()))
                    mins[2] = min(mins[2], float(p_tool[2].item()))
                    maxs[0] = max(maxs[0], float(p_tool[0].item()))
                    maxs[1] = max(maxs[1], float(p_tool[1].item()))
                    maxs[2] = max(maxs[2], float(p_tool[2].item()))

        if mins is not None and maxs is not None:
            axis_lengths = [maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]]
            if max(axis_lengths) > 1.0e-6:
                long_axis = max(range(3), key=lambda idx: axis_lengths[idx])
                end = str(tip_end).strip().lower()
                if end in ("min", "negative", "-"):
                    tip_axis_value = float(mins[long_axis])
                elif end in ("auto", "near_origin", "near", "closest"):
                    tip_axis_value = (
                        float(maxs[long_axis])
                        if abs(maxs[long_axis]) <= abs(mins[long_axis])
                        else float(mins[long_axis])
                    )
                else:
                    tip_axis_value = float(maxs[long_axis])

                tip = [0.5 * (mins[0] + maxs[0]), 0.5 * (mins[1] + maxs[1]), 0.5 * (mins[2] + maxs[2])]
                tip[long_axis] = tip_axis_value
                result = (float(tip[0]), float(tip[1]), float(tip[2]))

                if debug:
                    tool_path_dbg = str(tool_prim.GetPath()) if tool_prim is not None else None
                    prefer_path_dbg = str(prefer_prim.GetPath()) if prefer_prim is not None else None
                    mesh0 = mesh_paths[0] if mesh_paths else None
                    print(
                        f"[SpoonMeshTip] sim tool={tool_body_name} tool_path={tool_path_dbg} prefer={prefer_name} "
                        f"prefer_path={prefer_path_dbg} mesh_source={mesh_source} meshes={len(mesh_paths)} mesh0={mesh0} "
                        f"mins={tuple(mins)} maxs={tuple(maxs)} long_axis={long_axis} tip={result}",
                        flush=True,
                    )

                if max_norm is not None:
                    n = float(math.sqrt(result[0] * result[0] + result[1] * result[1] + result[2] * result[2]))
                    if n > float(max_norm):
                        if debug:
                            print(
                                f"[SpoonMeshTip] reject tip offset (norm {n:.3f} > {float(max_norm):.3f})",
                                flush=True,
                            )
                        return None

                cache["spoon_mesh_tip_offset_key"] = key
                cache["spoon_mesh_tip_offset"] = result
                return result
    except Exception as exc:
        if debug:
            print(f"[SpoonMeshTip] sim method failed: {exc}", flush=True)

    # ---- Static USD fallback (best-effort) ----
    tool_world = xform_cache.GetLocalToWorldTransform(tool_prim)
    tool_world_inv = tool_world.GetInverse()

    mesh_infos = []
    for mesh_path in mesh_paths:
        mesh_prim = stage.GetPrimAtPath(mesh_path)
        if not mesh_prim or not mesh_prim.IsValid():
            continue
        mesh_world = xform_cache.GetLocalToWorldTransform(mesh_prim)
        # NOTE: row-vector convention, see above.
        mesh_to_tool = mesh_world * tool_world_inv
        corners = _mesh_extent_points(mesh_prim)
        if not corners:
            continue
        mn = None
        mx = None
        for corner in corners:
            local = mesh_to_tool.Transform(corner)
            if mn is None:
                mn = [float(local[0]), float(local[1]), float(local[2])]
                mx = [float(local[0]), float(local[1]), float(local[2])]
            else:
                mn[0] = min(mn[0], float(local[0]))
                mn[1] = min(mn[1], float(local[1]))
                mn[2] = min(mn[2], float(local[2]))
                mx[0] = max(mx[0], float(local[0]))
                mx[1] = max(mx[1], float(local[1]))
                mx[2] = max(mx[2], float(local[2]))
        if mn is None or mx is None:
            continue
        cx = 0.5 * (mn[0] + mx[0])
        cy = 0.5 * (mn[1] + mx[1])
        cz = 0.5 * (mn[2] + mx[2])
        dist = float(math.sqrt(cx * cx + cy * cy + cz * cz))
        mesh_infos.append((dist, mn, mx, mesh_path))

    if not mesh_infos:
        if debug:
            print(f"[SpoonMeshTip] failed to compute bounds from {len(mesh_paths)} meshes", flush=True)
        return None

    # If the selected set is broad (e.g., whole robot), keep only meshes close to the tool origin.
    mesh_infos.sort(key=lambda x: x[0])
    if debug:
        print(f"[SpoonMeshTip] mesh_infos (sorted by dist, total={len(mesh_infos)}):", flush=True)
        for dist, mn, mx, p in mesh_infos[: min(30, len(mesh_infos))]:
            link = ""
            try:
                rel = str(p).split(robot_path + "/", 1)[1]
                link = rel.split("/", 1)[0]
            except Exception:
                link = ""
            size = (float(mx[0] - mn[0]), float(mx[1] - mn[1]), float(mx[2] - mn[2]))
            print(f"  - d={dist:.3f} link={link} size={size} path={p}", flush=True)
    near = [m for m in mesh_infos if m[0] <= filter_radius]
    if not near:
        # Always keep at least a few closest meshes to avoid an empty set.
        near = mesh_infos[: min(5, len(mesh_infos))]
    mins = None
    maxs = None
    for _, mn, mx, _ in near:
        if mins is None:
            mins = list(mn)
            maxs = list(mx)
        else:
            mins[0] = min(mins[0], mn[0])
            mins[1] = min(mins[1], mn[1])
            mins[2] = min(mins[2], mn[2])
            maxs[0] = max(maxs[0], mx[0])
            maxs[1] = max(maxs[1], mx[1])
            maxs[2] = max(maxs[2], mx[2])

    axis_lengths = [maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]]
    if max(axis_lengths) <= 1.0e-6:
        return None
    long_axis = max(range(3), key=lambda idx: axis_lengths[idx])

    end = str(tip_end).strip().lower()
    if end in ("min", "negative", "-"):
        tip_axis_value = float(mins[long_axis])
    elif end in ("auto", "near_origin", "near", "closest"):
        tip_axis_value = float(maxs[long_axis]) if abs(maxs[long_axis]) <= abs(mins[long_axis]) else float(mins[long_axis])
    else:
        # Default: take the positive extreme.
        tip_axis_value = float(maxs[long_axis])

    tip = [0.5 * (mins[0] + maxs[0]), 0.5 * (mins[1] + maxs[1]), 0.5 * (mins[2] + maxs[2])]
    tip[long_axis] = tip_axis_value

    result = (float(tip[0]), float(tip[1]), float(tip[2]))
    if debug:
        tool_path_dbg = str(tool_prim.GetPath()) if tool_prim is not None else None
        prefer_path_dbg = str(prefer_prim.GetPath()) if prefer_prim is not None else None
        mesh0 = mesh_paths[0] if mesh_paths else None
        near0 = near[0][3] if near else None
        near_d0 = near[0][0] if near else float("nan")
        near_dn = near[-1][0] if near else float("nan")
        print(
            f"[SpoonMeshTip] tool={tool_body_name} tool_path={tool_path_dbg} prefer={prefer_name} "
            f"prefer_path={prefer_path_dbg} mesh_source={mesh_source} meshes={len(mesh_paths)} mesh0={mesh0} "
            f"near_meshes={len(near)} filter_radius={filter_radius:.3f} near_d_range=[{near_d0:.3f},{near_dn:.3f}] near0={near0} "
            f"mins={tuple(mins)} maxs={tuple(maxs)} long_axis={long_axis} tip={result}",
            flush=True,
        )
    if max_norm is not None:
        n = float(math.sqrt(result[0] * result[0] + result[1] * result[1] + result[2] * result[2]))
        if n > float(max_norm):
            if debug:
                print(f"[SpoonMeshTip] reject tip offset (norm {n:.3f} > {float(max_norm):.3f})", flush=True)
            return None

    cache["spoon_mesh_tip_offset_key"] = key
    cache["spoon_mesh_tip_offset"] = result
    return result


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
    # Sanity check: sometimes USD transforms are not yet reliable at startup, leading to an absurd auto box
    # (e.g., huge offsets far from the tool frame). In that case, fall back to the authored bowl-box.
    sanity_on = os.getenv("RM65_FOOD_SPOON_AUTO_SANITY", "1").strip().lower() not in ("0", "false", "no", "off")
    if sanity_on and auto_result is not None:
        try:
            auto_box, axis_map, center = auto_result
            x_min, x_max, y_half, z_min, z_max = (float(x) for x in auto_box)
            cx, cy, cz = (float(c) for c in center)
            max_abs = float(os.getenv("RM65_FOOD_SPOON_AUTO_MAX_ABS_M", "0.25"))
            max_center = float(os.getenv("RM65_FOOD_SPOON_AUTO_MAX_CENTER_NORM_M", str(max_abs)))
            ok = True
            ok = ok and all(math.isfinite(v) for v in (x_min, x_max, y_half, z_min, z_max, cx, cy, cz))
            ok = ok and (x_max > x_min) and (y_half > 0.0) and (z_max > z_min)
            if max_abs > 0.0:
                ok = ok and (
                    max(abs(x_min), abs(x_max), abs(y_half), abs(z_min), abs(z_max)) <= float(max_abs)
                )
            if max_center > 0.0:
                center_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
                ok = ok and (center_norm <= float(max_center))
            if not ok:
                auto_result = None
        except Exception:
            auto_result = None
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


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _scale_spoon_box(box: tuple[float, float, float, float, float], scale: float) -> tuple[float, float, float, float, float]:
    """Scale a (x_min, x_max, y_half, z_min, z_max) box about its center."""
    if scale <= 1.0:
        return box
    x_min, x_max, y_half, z_min, z_max = (float(x) for x in box)
    cx = 0.5 * (x_min + x_max)
    hx = 0.5 * (x_max - x_min) * float(scale)
    cz = 0.5 * (z_min + z_max)
    hz = 0.5 * (z_max - z_min) * float(scale)
    return (cx - hx, cx + hx, float(y_half) * float(scale), cz - hz, cz + hz)


def _log_scoop_yield_metrics_to_command(
    env,
    *,
    in_spoon: torch.Tensor,
    outside: torch.Tensor,
    norm_count: float,
) -> None:
    """Best-effort: write scoop_yield/spill metrics into the command term for training-time logging.

    These metrics will be logged by :class:`isaaclab.managers.CommandManager` under:
      - Metrics/ee_pose/scoop_yield_max
      - Metrics/ee_pose/scoop_yield_end
      - Metrics/ee_pose/spill_rate_max
      - Metrics/ee_pose/spill_rate_end
    """
    if norm_count <= 0.0:
        return
    cmd_name = os.getenv("RM65_FOOD_METRICS_COMMAND_NAME", "ee_pose").strip()
    if not cmd_name:
        return
    try:
        cmd_term = env.command_manager.get_term(cmd_name)
    except Exception:
        return
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return

    ratio = torch.clamp(in_spoon / float(norm_count), 0.0, 1.0).to(dtype=torch.float32)
    spill = torch.clamp(outside / float(norm_count), 0.0, 1.0).to(dtype=torch.float32)

    def _ensure(key: str) -> torch.Tensor:
        value = metrics.get(key, None)
        if not torch.is_tensor(value) or value.shape != ratio.shape:
            value = torch.zeros_like(ratio)
            metrics[key] = value
        return value

    yield_max = _ensure("scoop_yield_max")
    torch.maximum(yield_max, ratio, out=yield_max)
    _ensure("scoop_yield_end").copy_(ratio)
    spill_max = _ensure("spill_rate_max")
    torch.maximum(spill_max, spill, out=spill_max)
    _ensure("spill_rate_end").copy_(spill)


def _food_in_spoon_ratio_delta_cached(
    env,
    *,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box,
    bowl_radius: float,
    reward_every: int,
    reward_norm_count: int,
    box_scale_start: float,
    box_scale_end: float,
    box_scale_ramp_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (ratio, delta, delta_pos, delta_neg) and updates an internal per-step cache."""
    cache = _ensure_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    last_step = int(cache.get("ratio_delta_step", -1))
    if last_step == step:
        return (
            cache.get("ratio_current", torch.zeros(env.num_envs, device=env.device)),
            cache.get("ratio_delta", torch.zeros(env.num_envs, device=env.device)),
            cache.get("ratio_delta_pos", torch.zeros(env.num_envs, device=env.device)),
            cache.get("ratio_delta_neg", torch.zeros(env.num_envs, device=env.device)),
        )

    if particle_count <= 0:
        particle_count = float(cache["particle_counts"].max().item())
    norm_count = float(reward_norm_count) if reward_norm_count > 0 else float(particle_count)
    if norm_count <= 0:
        zeros = torch.zeros(env.num_envs, device=env.device)
        cache["ratio_delta_step"] = step
        cache["ratio_current"] = zeros
        cache["ratio_delta"] = zeros
        cache["ratio_delta_pos"] = zeros
        cache["ratio_delta_neg"] = zeros
        return zeros, zeros, zeros, zeros

    if isinstance(spoon_box, dict) and spoon_box.get("mode") == "cavity_sdf":
        # Cavity SDF counting does not use box scaling. Any coarse-to-fine behavior is handled via an SDF threshold.
        scaled_box = spoon_box
    else:
        # Resolve spoon box and apply coarse-to-fine scaling schedule (scale in tool-local frame).
        x_min, x_max, y_half, z_min, z_max = _resolve_spoon_box(env, tool_body_name, spoon_box)
        ramp = _ramp_factor(env, int(box_scale_ramp_steps))
        scale = float(box_scale_start) + (float(box_scale_end) - float(box_scale_start)) * float(ramp)
        scale = max(1.0, float(scale))
        scaled_box = _scale_spoon_box((x_min, x_max, y_half, z_min, z_max), scale)

    in_spoon, outside = _compute_particle_counts(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        spoon_box=scaled_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
    )
    ratio = torch.clamp(in_spoon / float(norm_count), 0.0, 1.0).to(dtype=torch.float32)
    _log_scoop_yield_metrics_to_command(env, in_spoon=in_spoon, outside=outside, norm_count=float(norm_count))

    prev = cache.get("prev_in_spoon_ratio", None)
    if prev is None or (not torch.is_tensor(prev)) or prev.shape != ratio.shape:
        prev = ratio.clone()
        cache["prev_in_spoon_ratio"] = prev
        delta = torch.zeros_like(ratio)
    else:
        delta = ratio - prev.to(dtype=ratio.dtype)

    # Avoid giving "free" delta reward on the first step after reset.
    ep_len = getattr(env, "episode_length_buf", None)
    if torch.is_tensor(ep_len) and ep_len.shape == ratio.shape:
        first = ep_len.to(device=ratio.device) <= 1
        delta = torch.where(first, torch.zeros_like(delta), delta)

    delta_pos = torch.clamp(delta, 0.0, 1.0)
    delta_neg = torch.clamp(-delta, 0.0, 1.0)

    # Update prev for the next step; clear on reset envs (the next step is episode_length_buf==1 anyway).
    prev[:] = ratio
    reset_buf = getattr(env, "reset_buf", None)
    if torch.is_tensor(reset_buf) and reset_buf.shape == ratio.shape:
        prev[reset_buf.to(device=prev.device)] = 0.0

    cache["ratio_delta_step"] = step
    cache["ratio_current"] = ratio
    cache["ratio_delta"] = delta
    cache["ratio_delta_pos"] = delta_pos
    cache["ratio_delta_neg"] = delta_neg
    return ratio, delta, delta_pos, delta_neg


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
    for prim in _iter_prims(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath()).lower()
        if "/spoon/" in path and "/visual" in path:
            return prim
    for prim in _iter_prims(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath()).lower()
        if "/spoon/" in path:
            return prim
    for prim in _iter_prims(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath()).lower()
        if "/ee_tool/" in path and "/visual" in path:
            return prim
    for prim in _iter_prims(stage.GetPseudoRoot()):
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
    decomp_hull_vertex_limit: int | None = None,
    decomp_max_convex_hulls: int | None = None,
    decomp_min_thickness: float | None = None,
    decomp_voxel_resolution: int | None = None,
    decomp_error_percentage: float | None = None,
    decomp_shrink_wrap: bool | None = None,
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
        # Include band/margin in the baked tag so changing these parameters actually produces a new asset.
        # Otherwise a pre-existing `*_sdf_r128_s6.usd` would be reused even if users tuned narrow-band/margin,
        # leading to confusing "my env vars have no effect" behavior.
        band_um = int(round(max(float(sdf_narrow_band_thickness), 0.0) * 1.0e6))
        margin_um = int(round(max(float(sdf_margin), 0.0) * 1.0e6))
        tag = f"sdf_r{sdf_resolution}_s{sdf_subgrid_resolution}_b{band_um}um_m{margin_um}um"
    elif mode_norm in ("tri", "triangle", "trimesh", "trianglemesh"):
        tag = "triangle"
    elif mode_norm in ("decomp", "decomposition", "convexdecomposition", "convex_decomposition"):
        # Include decomp settings in the tag so tuning via env vars actually produces a new baked asset.
        # Otherwise, a pre-existing `*_decomp.usd` would be reused and users would observe "no effect".
        vtx = int(decomp_hull_vertex_limit) if decomp_hull_vertex_limit is not None else 64
        hulls = int(decomp_max_convex_hulls) if decomp_max_convex_hulls is not None else 32
        voxel = int(decomp_voxel_resolution) if decomp_voxel_resolution is not None else 500_000
        err = float(decomp_error_percentage) if decomp_error_percentage is not None else 10.0
        thick_um = int(round(max(float(decomp_min_thickness) if decomp_min_thickness is not None else 0.001, 0.0) * 1.0e6))
        shrink = 1 if bool(decomp_shrink_wrap) else 0
        err_d1 = int(round(max(err, 0.0) * 10.0))
        tag = f"decomp_v1_h{hulls}_vx{voxel}_e{err_d1}d1_vtx{vtx}_t{thick_um}um_sw{shrink}"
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
    # New URDF-imported RM65 tool meshes may live under instance proxies created by USD references.
    # Authoring collision APIs onto an instance proxy is not allowed and would fail during config creation.
    # In that case, fall back to the source USD unchanged and let runtime/default colliders handle contact.
    if mesh_prim.IsInstanceProxy():
        return None
    # Ensure the mesh is actually collidable. MeshCollisionAPI only specifies approximation; CollisionAPI enables
    # collisions. This matters especially when users swap in a custom tool USD authored without collision APIs.
    try:
        if not UsdPhysics.CollisionAPI(mesh_prim):
            UsdPhysics.CollisionAPI.Apply(mesh_prim)
        try:
            UsdPhysics.CollisionAPI(mesh_prim).CreateCollisionEnabledAttr(True)
        except Exception:
            pass
        if not UsdPhysics.MeshCollisionAPI.CanApply(mesh_prim):
            UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
        mesh_api = UsdPhysics.MeshCollisionAPI(mesh_prim)
    except Exception:
        return None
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
    elif mode_norm in ("decomp", "decomposition", "convexdecomposition", "convex_decomposition"):
        mesh_api.GetApproximationAttr().Set("convexDecomposition")
        decomp_api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh_prim)
        if decomp_hull_vertex_limit is not None:
            decomp_api.GetHullVertexLimitAttr().Set(int(decomp_hull_vertex_limit))
        if decomp_max_convex_hulls is not None:
            decomp_api.GetMaxConvexHullsAttr().Set(int(decomp_max_convex_hulls))
        if decomp_min_thickness is not None:
            decomp_api.GetMinThicknessAttr().Set(float(decomp_min_thickness))
        if decomp_voxel_resolution is not None:
            decomp_api.GetVoxelResolutionAttr().Set(int(decomp_voxel_resolution))
        if decomp_error_percentage is not None:
            decomp_api.GetErrorPercentageAttr().Set(float(decomp_error_percentage))
        if decomp_shrink_wrap is not None:
            decomp_api.GetShrinkWrapAttr().Set(bool(decomp_shrink_wrap))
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
    decomp_hull_vertex_limit: int | None = None,
    decomp_max_convex_hulls: int | None = None,
    decomp_min_thickness: float | None = None,
    decomp_voxel_resolution: int | None = None,
    decomp_error_percentage: float | None = None,
    decomp_shrink_wrap: bool | None = None,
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
    elif mode_norm in ("decomp", "decomposition", "convexdecomposition", "convex_decomposition"):
        approx_token = "convexDecomposition"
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
        elif mode_norm in ("decomp", "decomposition", "convexdecomposition", "convex_decomposition"):
            mesh_cfg = sim_utils.ConvexDecompositionPropertiesCfg(
                hull_vertex_limit=int(decomp_hull_vertex_limit) if decomp_hull_vertex_limit is not None else None,
                max_convex_hulls=int(decomp_max_convex_hulls) if decomp_max_convex_hulls is not None else None,
                min_thickness=float(decomp_min_thickness) if decomp_min_thickness is not None else None,
                voxel_resolution=int(decomp_voxel_resolution) if decomp_voxel_resolution is not None else None,
                error_percentage=float(decomp_error_percentage) if decomp_error_percentage is not None else None,
                shrink_wrap=bool(decomp_shrink_wrap) if decomp_shrink_wrap is not None else None,
            )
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
    # IsaacLab app profiles set `/physics/updateParticlesToUsd=false` for performance.
    # Enable it optionally so particle `UsdGeom.Points.points` updates reflect the live simulation (useful for
    # debugging/verification and for any metric that reads particle positions from USD).
    if os.getenv("RM65_FOOD_UPDATE_PARTICLES_TO_USD", "0").strip().lower() in ("1", "true", "yes", "on"):
        try:
            import carb
            import omni.physx.bindings._physx as _physx

            settings = carb.settings.get_settings()
            settings.set_bool(_physx.SETTING_ENABLE_PARTICLE_AUTHORING, True)
            settings.set_bool(_physx.SETTING_UPDATE_TO_USD, True)
            settings.set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD, True)
            settings.set_bool(_physx.SETTING_UPDATE_VELOCITIES_TO_USD, True)
            settings.set_bool(_physx.SETTING_SUPPRESS_READBACK, False)
        except Exception:
            pass
    stage = _get_stage()
    cache = _ensure_cache(env)
    env_ids_list = _resolve_env_ids(env, env_ids)
    particle_prim_type_raw = os.getenv("RM65_FOOD_PARTICLE_PRIM_TYPE", "").strip().lower()
    if particle_prim_type_raw:
        particle_prim_type = particle_prim_type_raw
    else:
        # Default:
        # - GUI: prefer a PointInstancer (stable visualization when Fabric/GPU pipelines don't author to USD).
        # - Headless: keep Points (lighter / avoids prototype geometry).
        try:
            particle_prim_type = "pointinstancer" if bool(env.sim.has_gui()) else "points"
        except Exception:
            particle_prim_type = "points"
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
        stage_pose = _get_asset_world_pose_from_stage(env, stage, bowl, default_prim_path="{ENV_REGEX_NS}/Bowl")
        if stage_pose is not None:
            bowl_pos_w, bowl_quat_w = stage_pose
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
    self_collision = os.getenv("RM65_FOOD_SELF_COLLISION", "1").strip().lower() not in ("0", "false", "no", "off")
    for env_id in env_ids_list:
        env_path = _env_prim_path(env, env_id)
        system_path = f"{env_path}/FoodParticleSystem"
        points_path = f"{env_path}/FoodParticles"
        material_path = f"{env_path}/FoodPbdMaterial"
        spacing = float(particle_spacing)

        def _env_float(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return float(default)
            try:
                return float(raw)
            except Exception:
                return float(default)

        def _env_flag(name: str, default: bool = True) -> bool:
            raw = os.getenv(name, "1" if default else "0").strip().lower()
            return raw not in ("0", "false", "no", "off")

        # NOTE:
        # PhysX particle systems use rest/contact offsets as their effective collision radii.
        #
        # In this task, `particle_spacing` is treated as the *visual grain diameter* (and spawn spacing). Therefore,
        # the nominal physical particle radius is `spacing * 0.5`.
        #
        # If these offsets are too large (relative to the spoon cavity), the spoon can look like it "can't insert"
        # because particles get pushed away early and maintain a visible air gap. Expose overrides so we can tune
        # this per setup.
        # Offset add is the "extra margin" between restOffset and contactOffset. Keep it proportional to the
        # particle spacing so smaller particles don't end up with an overly large effective radius (which makes
        # scooping look like it can't insert and increases contact forces).
        contact_add_default = max(0.0002, 0.2 * float(spacing))
        contact_add = _env_float("RM65_FOOD_PSYS_CONTACT_OFFSET_ADD_M", float(contact_add_default))
        enable_ccd = _env_flag("RM65_FOOD_PSYS_ENABLE_CCD", True)

        # Keep the default rest offset close to the nominal particle radius.
        rest_offset = _env_float("RM65_FOOD_PSYS_REST_OFFSET_M", spacing * 0.5)
        solid_rest_offset = _env_float("RM65_FOOD_PSYS_SOLID_REST_OFFSET_M", rest_offset)
        fluid_rest_offset = _env_float("RM65_FOOD_PSYS_FLUID_REST_OFFSET_M", rest_offset * 0.6)

        particle_contact_default = max(solid_rest_offset + contact_add, fluid_rest_offset / 0.6)
        particle_contact_offset = _env_float("RM65_FOOD_PSYS_PARTICLE_CONTACT_OFFSET_M", particle_contact_default)
        contact_offset = _env_float("RM65_FOOD_PSYS_CONTACT_OFFSET_M", rest_offset + contact_add)

        # Enforce PhysX constraints (avoid startup errors if users provide inconsistent values).
        rest_offset = max(rest_offset, 0.0)
        solid_rest_offset = max(solid_rest_offset, 0.0)
        fluid_rest_offset = max(fluid_rest_offset, 0.0)
        if contact_offset <= rest_offset:
            contact_offset = rest_offset + max(contact_add, 1.0e-4)
        min_particle_contact = max(solid_rest_offset, fluid_rest_offset) + 1.0e-6
        if particle_contact_offset <= min_particle_contact:
            particle_contact_offset = min_particle_contact
        if os.getenv("RM65_FOOD_PSYS_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on"):
            try:
                import sys as _sys

                print(
                    "[FoodPsys] "
                    f"env={int(env_id)} "
                    f"spacing={spacing:.6f} "
                    f"enable_ccd={bool(enable_ccd)} "
                    f"rest_offset={rest_offset:.6f} "
                    f"contact_offset={contact_offset:.6f} "
                    f"particle_contact_offset={particle_contact_offset:.6f} "
                    f"solid_rest_offset={solid_rest_offset:.6f} "
                    f"fluid_rest_offset={fluid_rest_offset:.6f} "
                    f"solver_iters={int(solver_position_iterations)} "
                    f"max_neighborhood={int(max_neighborhood)}",
                    file=_sys.stderr,
                    flush=True,
                )
            except Exception:
                pass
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
            enable_ccd=bool(enable_ccd),
            solver_position_iterations=solver_position_iterations,
            max_neighborhood=max_neighborhood,
            pbd_params=pbd_params,
            global_self_collision_enabled=bool(self_collision),
            non_particle_collision_enabled=True,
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
            self_collision=bool(self_collision),
            prim_type=particle_prim_type,
        )
        # Optional: prevent the *robot tool mesh* collider from interacting with the particles when using a
        # dedicated kinematic spoon proxy for particle contact.
        #
        # Rationale:
        # - Many RM65 tool assets use a conservative collision representation (often "solid") for robustness against
        #   rigid contacts. That representation can block particles from ever entering the spoon cavity.
        # - In this evaluation setup, the proxy is the intended concave SDF collider for particles; the articulated
        #   robot mesh should primarily constrain the bowl walls (preventing the proxy from being driven through).
        #
        # This filters tool↔particles contacts while keeping tool↔bowl rigid contacts.
        #
        # Notes on implementations:
        # - FilteredPairsAPI avoids the "only one collision group" limitation that can show up when assets already use
        #   collision groups for other filtering.
        # - CollisionGroups can be more effective for some PhysX particle pipelines; keep it as an opt-in fallback.
        try:
            def _env_flag2(name: str, default: bool = True) -> bool:
                raw = os.getenv(name, "1" if default else "0").strip().lower()
                return raw not in ("0", "false", "no", "off")

            proxy_enabled = _env_flag2("RM65_SPOON_PARTICLE_PROXY_ENABLE", False)
            if proxy_enabled and _env_flag2("RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS", True):
                proxy_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_MODE", "").strip().lower()
                proxy_mode_mesh = proxy_mode in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh")
                disable_source_collision = _env_flag2("RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION", False)
                if proxy_mode_mesh and (not disable_source_collision):
                    src_mesh_tmpl = os.getenv(
                        "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM",
                        "{ENV_REGEX_NS}/Robot/Link6/ee_tool/geometry/mesh",
                    ).strip()
                    if src_mesh_tmpl:
                        src_mesh_path = _resolve_env_prim_path_template(env, env_id, src_mesh_tmpl)
                        src_prim = stage.GetPrimAtPath(str(src_mesh_path))
                        pts_prim = stage.GetPrimAtPath(str(points_path))
                        if src_prim and src_prim.IsValid() and pts_prim and pts_prim.IsValid():
                            printed_envs = cache.setdefault("_tool_particle_filter_printed_envs", set())
                            do_print = False
                            try:
                                do_print = int(env_id) not in printed_envs
                            except Exception:
                                do_print = True
                            if do_print:
                                try:
                                    printed_envs.add(int(env_id))
                                except Exception:
                                    pass
                            # Tool: include all collision prims under the specified source mesh prim (or its parents).
                            # The visual mesh prim path is convenient for users, but collisions may be authored on a
                            # different prim within the ee_tool subtree.
                            tool_targets: list[str] = []
                            tool_search_roots: list[str] = []
                            try:
                                search_prim = src_prim
                                for _ in range(4):
                                    if search_prim is None or not search_prim.IsValid():
                                        break
                                    tool_search_roots.append(str(search_prim.GetPath()))
                                    for p in Usd.PrimRange(search_prim):
                                        try:
                                            if p.HasAPI(UsdPhysics.CollisionAPI):
                                                tool_targets.append(str(p.GetPath()))
                                        except Exception:
                                            continue
                                    if tool_targets:
                                        break
                                    search_prim = search_prim.GetParent()
                            except Exception:
                                tool_targets = []
                                tool_search_roots = []
                            tool_targets = list(dict.fromkeys(tool_targets))
                            if not tool_targets:
                                tool_targets = [str(src_mesh_path)]

                            use_collision_group = _env_flag2(
                                "RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS_USE_COLLISION_GROUP",
                                False,
                            )

                            def _apply_filtered_pairs() -> bool:
                                # Apply FilteredPairs on all discovered tool collider prims, and symmetrically on the
                                # particle prim (best-effort; may be ignored depending on PhysX pipeline).
                                try:
                                    tool_filter_prims = []
                                    for p_path in tool_targets:
                                        try:
                                            p = stage.GetPrimAtPath(str(p_path))
                                        except Exception:
                                            p = None
                                        if p and p.IsValid():
                                            tool_filter_prims.append(p)
                                    if not tool_filter_prims:
                                        tool_filter_prims = [src_prim]

                                    for p in tool_filter_prims:
                                        try:
                                            api = UsdPhysics.FilteredPairsAPI.Apply(p)
                                            rel = api.CreateFilteredPairsRel()
                                            existing = rel.GetTargets() or []
                                            rel.SetTargets(list(dict.fromkeys([*existing, pts_prim.GetPath()])))
                                        except Exception:
                                            continue

                                    # Symmetric authoring can help in configurations where only one side is honored.
                                    try:
                                        api = UsdPhysics.FilteredPairsAPI.Apply(pts_prim)
                                        rel = api.CreateFilteredPairsRel()
                                        existing = rel.GetTargets() or []
                                        tool_paths = [Sdf.Path(str(p)) for p in tool_targets]
                                        rel.SetTargets(list(dict.fromkeys([*existing, *tool_paths])))
                                    except Exception:
                                        pass
                                    return True
                                except Exception:
                                    return False

                            def _apply_collision_group() -> bool:
                                # Collision groups are authored under the env root so they are cloned per env.
                                try:
                                    env_root = _env_prim_path(env, env_id)
                                    groups_root = f"{env_root}/CollisionGroups"
                                    grp_particles_path = f"{groups_root}/FoodParticles"
                                    grp_tool_path = f"{groups_root}/RobotToolNoParticles"

                                    cg_particles = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_particles_path))
                                    cg_tool = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_tool_path))

                                    def _add_colliders(cg, prim_paths: list[str]) -> None:
                                        prim = cg.GetPrim()
                                        if not prim or not prim.IsValid():
                                            return
                                        coll = Usd.CollectionAPI.Apply(prim, "colliders")
                                        try:
                                            coll.CreateExpansionRuleAttr().Set(Usd.Tokens.explicitOnly)
                                        except Exception:
                                            pass
                                        rel = coll.CreateIncludesRel()
                                        existing = rel.GetTargets() or []
                                        targets = [Sdf.Path(str(p)) for p in prim_paths]
                                        rel.SetTargets(list(dict.fromkeys([*existing, *targets])))

                                    # Particles: include the particle set prim.
                                    _add_colliders(cg_particles, [str(points_path)])
                                    # Tool: include the discovered collision prims.
                                    _add_colliders(cg_tool, tool_targets)

                                    # Disable collisions between the tool and particles.
                                    for a, b in ((cg_tool, cg_particles), (cg_particles, cg_tool)):
                                        try:
                                            rel = a.CreateFilteredGroupsRel()
                                            existing = rel.GetTargets() or []
                                            rel.SetTargets(list(dict.fromkeys([*existing, b.GetPath()])))
                                        except Exception:
                                            continue
                                    return True
                                except Exception:
                                    return False

                            ok = False
                            method = "FilteredPairs"
                            if bool(use_collision_group):
                                method = "CollisionGroup"
                                ok = _apply_collision_group()
                                if not ok:
                                    ok = _apply_filtered_pairs()
                                    method = "CollisionGroup->FilteredPairs"
                            else:
                                ok = _apply_filtered_pairs()
                                if not ok:
                                    ok = _apply_collision_group()
                                    method = "FilteredPairs->CollisionGroup"

                            if do_print:
                                sys.stderr.write(
                                    "[RM65 FoodParticles][Source↔ParticlesFilter] "
                                    f"env={int(env_id)} ok={int(bool(ok))} "
                                    f"method={method} "
                                    f"src='{src_mesh_path}' "
                                    f"search_roots={tool_search_roots} "
                                    f"tool_colliders={len(tool_targets)}\n"
                                )
                                sys.stderr.flush()
        except Exception:
            pass
        # Visualization robustness:
        # - Some debug workflows hide the USD particle prim (static under GPU pipelines) and rely on PhysX debug draw.
        # - Ensure subsequent runs can re-enable visibility unless explicitly requested.
        try:
            raw = os.getenv("RM65_FOOD_HIDE_USD_PARTICLES", "0").strip().lower()
            hide_usd = raw in ("1", "true", "yes", "on")
            prim = stage.GetPrimAtPath(str(points_path))
            if prim and prim.IsValid():
                img = UsdGeom.Imageable(prim)
                if img:
                    if hide_usd:
                        img.MakeInvisible()
                    else:
                        img.MakeVisible()
                        try:
                            img.CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
                        except Exception:
                            pass
        except Exception:
            pass
        cache["points_paths"][env_id] = points_path
        cache["points_prims"][env_id] = _particle_prim(stage, points_path)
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
    # IMPORTANT:
    # Particle spawn/reset happens inside the environment reset logic without advancing env.common_step_counter.
    # Cached particle-derived stats/counts are keyed on common_step_counter, so they may remain "valid" across an
    # episode boundary and return stale values (from the previous episode) for the newly reset particles.
    #
    # Invalidate those caches here so the next query (e.g., semantic scoop auto-calibration on reset) recomputes
    # against the freshly spawned particles.
    cache = _ensure_cache(env)
    cache["last_step"] = -1
    cache["last_stats_step"] = -1
    cache["last_speed_step"] = -1
    cache["last_world_z_step"] = -1
    cache["speed_prev_step"] = -1
    cache["speed_prev_pts"] = {}
    try:
        cache["last_in_spoon"].zero_()
        cache["last_outside"].zero_()
    except Exception:
        pass
    try:
        cache["last_z_stats"].fill_(float("nan"))
    except Exception:
        pass
    try:
        cache["last_speed_stats"].fill_(float("nan"))
    except Exception:
        pass
    try:
        cache["last_world_z_stats"].fill_(float("nan"))
    except Exception:
        pass


def settle_food_particles(
    env,
    env_ids,
    *,
    steps: int,
    render: bool | None = None,
):
    """Let particles settle under gravity before an episode starts.

    This performs additional physics steps **without** advancing the RL/env step counters.

    Notes:
      - Stepping the simulator is a global operation; therefore we only run settling when
        *all* environments are being reset simultaneously (e.g. the initial `env.reset()` or
        single-env evaluation). If a subset of envs is being reset (common in training with
        many envs), settling is skipped to avoid advancing other envs "for free".
      - `steps` counts physics steps (sim dt), not env steps (policy dt).
    """
    try:
        steps_i = int(steps)
    except Exception:
        steps_i = 0
    if steps_i <= 0:
        return

    # Only safe when resetting all envs at once.
    env_ids_list = _resolve_env_ids(env, env_ids)
    if env_ids_list and len(env_ids_list) != int(env.scene.num_envs):
        return

    # Freeze robot joint targets during settling. This avoids "carrying over" actuator targets from the previous
    # episode (action_manager.reset happens after reset events), which would otherwise move the robot while
    # we advance physics steps here.
    try:
        robot = env.scene["robot"]
        robot.set_joint_position_target(robot.data.joint_pos.clone())
        robot.set_joint_velocity_target(torch.zeros_like(robot.data.joint_vel))
        robot.write_data_to_sim()
    except Exception:
        pass

    do_render = bool(env.sim.has_gui() or env.sim.has_rtx_sensors())
    if render is not None:
        do_render = bool(render) and do_render

    render_interval = int(getattr(getattr(env.cfg, "sim", None), "render_interval", 1) or 1)
    dt = float(getattr(env, "physics_dt", 0.0) or 0.0)

    # Step the physics forward.
    for i in range(steps_i):
        # Keep the latest scene state synced (robot/bowl etc.). Particles live in USD and are updated by PhysX.
        try:
            env.scene.write_data_to_sim()
        except Exception:
            pass
        env.sim.step(render=False)
        if do_render and (i % render_interval == 0):
            env.sim.render()
        try:
            env.scene.update(dt=dt)
        except Exception:
            pass


def _compute_particle_counts(
    env,
    bowl_name: str,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float] | dict,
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
    mode = None
    if isinstance(spoon_box, dict):
        mode = str(spoon_box.get("mode", "")).strip().lower() or None

    # IMPORTANT:
    # `spoon_box` can be:
    #   - a dict (auto box): needs `_resolve_spoon_box` (sets axis_map/center cache)
    #   - a dict (cavity_sdf): SDF query in tool-local frame (does not use axis_map/center)
    #   - an already-resolved/scaled tuple: must NOT call `_resolve_spoon_box` again (would overwrite axis_map/center)
    x_min = x_max = y_half = z_min = z_max = None
    cavity_sdf = None
    cavity_threshold = 0.0
    cavity_fill = 1.0
    if mode == "cavity_sdf":
        cavity_sdf = _ensure_cavity_sdf_cache(env, spoon_box)
        cavity_threshold = _sdf_threshold_from_cfg(env, spoon_box)
        cavity_fill = float(spoon_box.get("fill_value", 1.0))
        if cavity_sdf is None:
            # Optional fallback to a box if the SDF file is missing.
            fallback = spoon_box.get("fallback", None)
            if fallback is not None:
                x_min, x_max, y_half, z_min, z_max = (float(x) for x in fallback)
                mode = "box"
            else:
                cache["last_in_spoon"] = in_spoon
                cache["last_outside"] = outside
                return in_spoon, outside
    if mode != "cavity_sdf":
        if isinstance(spoon_box, dict):
            x_min, x_max, y_half, z_min, z_max = _resolve_spoon_box(env, tool_body_name, spoon_box)
        else:
            x_min, x_max, y_half, z_min, z_max = (float(x) for x in spoon_box)
            # Preserve previously resolved axis_map/center (for auto), but ensure defaults are set at least once.
            if cache.get("spoon_axis_map") is None:
                cache["spoon_axis_map"] = (0, 1, 2)
            if cache.get("spoon_mesh_center") is None:
                cache["spoon_mesh_center"] = (0.0, 0.0, 0.0)
    stage = _get_stage()
    # Optional visualization aid: when Fabric is enabled, PhysX often doesn't author particle positions into USD.
    # For GUI/debug runs, allow syncing the *simulated* particle positions from USDRT/Fabric into the USD particle
    # prim so the viewport PointInstancer/Points updates visibly.
    #
    # NOTE: This is intentionally opt-in because writing N particle positions into USD every frame is expensive.
    sync_usd_from_fabric = os.getenv("RM65_FOOD_SYNC_USD_FROM_FABRIC", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    try:
        sync_every = int(float(os.getenv("RM65_FOOD_SYNC_USD_EVERY", "1").strip() or "1"))
    except Exception:
        sync_every = 1
    sync_every = max(int(sync_every), 1)
    do_sync_usd = bool(sync_usd_from_fabric) and _is_fabric_enabled(env) and (stage is not None)
    if do_sync_usd:
        last_sync_step = int(cache.get("last_usd_sync_step", -1))
        if step == last_sync_step:
            do_sync_usd = False
        elif sync_every > 1 and (step % sync_every) != 0 and last_sync_step >= 0:
            do_sync_usd = False
        else:
            cache["last_usd_sync_step"] = step
    for env_id, points_path in cache["points_paths"].items():
        if env_id >= env.num_envs:
            continue
        points_prim = cache["points_prims"].get(env_id)
        if points_prim is None:
            points_prim = _particle_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = _read_particle_positions_live(env, str(points_path), points_prim)
        if not pts:
            continue
        if do_sync_usd:
            try:
                prim_type = str(points_prim.GetTypeName() or "").strip()
                attr_name = "positions" if prim_type == "PointInstancer" else "points"
                attr = points_prim.GetAttribute(attr_name)
                if attr is not None and attr.IsValid():
                    # USDRT values are not guaranteed to be directly accepted by USD attributes; convert to Gf.Vec3f.
                    pts_usd: list[Gf.Vec3f] = []
                    for p in pts:
                        try:
                            x, y, z = float(p[0]), float(p[1]), float(p[2])
                        except Exception:
                            try:
                                x, y, z = float(p.x), float(p.y), float(p.z)
                            except Exception:
                                continue
                        pts_usd.append(Gf.Vec3f(x, y, z))
                    if pts_usd:
                        attr.Set(pts_usd)
                        if os.getenv("RM65_FOOD_SYNC_USD_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on"):
                            try:
                                sys.stderr.write(
                                    "[RM65 FoodParticles][UsdSync] "
                                    f"env={int(env_id)} ok=1 prim='{points_path}' type={prim_type} "
                                    f"attr={attr_name} n={len(pts_usd)} "
                                    f"first=({pts_usd[0][0]:+.4f},{pts_usd[0][1]:+.4f},{pts_usd[0][2]:+.4f})\n"
                                )
                                sys.stderr.flush()
                            except Exception:
                                pass
                    elif os.getenv("RM65_FOOD_SYNC_USD_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on"):
                        try:
                            sys.stderr.write(
                                "[RM65 FoodParticles][UsdSync] "
                                f"env={int(env_id)} ok=0 reason=empty_pts prim='{points_path}' type={prim_type}\n"
                            )
                            sys.stderr.flush()
                        except Exception:
                            pass
            except Exception as e:
                if os.getenv("RM65_FOOD_SYNC_USD_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on"):
                    try:
                        sys.stderr.write(
                            "[RM65 FoodParticles][UsdSync] "
                            f"env={int(env_id)} ok=0 error={type(e).__name__}:{e}\n"
                        )
                        sys.stderr.flush()
                    except Exception:
                        pass
        pts_t = torch.as_tensor(
            [[float(p[0]), float(p[1]), float(p[2])] for p in pts], device=env.device, dtype=tool_pos.dtype
        )
        quat = tool_quat[env_id].unsqueeze(0).expand(pts_t.shape[0], -1)
        local = math_utils.quat_apply_inverse(quat, pts_t - tool_pos[env_id].unsqueeze(0))
        if mode == "cavity_sdf" and cavity_sdf is not None:
            grid, origin, voxel_size = cavity_sdf
            local_q = local
            # Optional tool->SDF alignment: translate in tool frame, then rotate into SDF frame.
            offset = spoon_box.get("offset", None) if isinstance(spoon_box, dict) else None
            if offset is not None:
                if not torch.is_tensor(offset):
                    offset = torch.as_tensor(offset, device=env.device, dtype=local_q.dtype)
                local_q = local_q - offset.view(1, 3)
            rot = spoon_box.get("rot_wxyz", None) if isinstance(spoon_box, dict) else None
            if rot is not None:
                if not torch.is_tensor(rot):
                    rot = torch.as_tensor(rot, device=env.device, dtype=local_q.dtype)
                rot = rot.view(1, 4)
                # Normalize for robustness (no-op for already-normalized quaternions).
                rot = rot / torch.linalg.norm(rot, dim=-1, keepdim=True).clamp(min=1.0e-9)
                # Fast path: skip identity rotation.
                if not (float(rot[0, 0].item()) == 1.0 and float(torch.abs(rot[0, 1:]).sum().item()) == 0.0):
                    quat = rot.expand(local_q.shape[0], -1)
                    local_q = math_utils.quat_apply(quat, local_q)
            sdf_val = _trilinear_sample_sdf(
                grid=grid, origin=origin, voxel_size=voxel_size, pts=local_q, fill_value=float(cavity_fill)
            )
            in_spoon[env_id] = (sdf_val <= float(cavity_threshold)).sum()
        else:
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
            points_prim = _particle_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = _read_particle_positions_live(env, str(points_path), points_prim)
        if not pts:
            continue
        pts_t = torch.as_tensor(
            [[float(p[0]), float(p[1]), float(p[2])] for p in pts], device=env.device, dtype=bowl_pos.dtype
        )
        quat = bowl_quat[env_id].unsqueeze(0).expand(pts_t.shape[0], -1)
        local = math_utils.quat_apply_inverse(quat, pts_t - bowl_pos[env_id].unsqueeze(0))
        z = local[:, 2]
        stats[env_id, 0] = torch.min(z)
        stats[env_id, 1] = torch.mean(z)
        stats[env_id, 2] = torch.max(z)

    cache["last_stats_step"] = step
    cache["last_z_stats"] = stats
    return stats


def food_particle_world_z_stats(
    env,
    stats_every: int = 1,
):
    """Compute per-env world-frame particle Z stats: (min_z, mean_z, max_z)."""
    cache = _ensure_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    last_step = int(cache.get("last_world_z_step", -1))
    if last_step == step:
        return cache["last_world_z_stats"]
    if stats_every > 1 and step % stats_every != 0 and last_step >= 0:
        return cache["last_world_z_stats"]
    stats = torch.full((env.num_envs, 3), float("nan"), device=env.device)

    stage = _get_stage()
    for env_id, points_path in cache["points_paths"].items():
        if env_id >= env.num_envs:
            continue
        points_prim = cache["points_prims"].get(env_id)
        if points_prim is None:
            points_prim = _particle_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = _read_particle_positions_live(env, str(points_path), points_prim)
        if not pts:
            continue
        z = torch.as_tensor([float(p[2]) for p in pts], device=env.device, dtype=torch.float32)
        stats[env_id, 0] = torch.min(z)
        stats[env_id, 1] = torch.mean(z)
        stats[env_id, 2] = torch.max(z)

    cache["last_world_z_step"] = step
    cache["last_world_z_stats"] = stats
    return stats


def food_particle_speed_stats(
    env,
    stats_every: int = 1,
):
    """Compute per-env particle speed stats: (min_speed, mean_speed, max_speed) in world frame.

    Notes:
      - The PhysX particle pipeline may not author `velocities` back to USD for GPU particles.
        Therefore we estimate speeds via finite differences on `points` across env steps.
    """
    cache = _ensure_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    last_step = int(cache.get("last_speed_step", -1))
    if last_step == step:
        return cache["last_speed_stats"]
    if stats_every > 1 and step % stats_every != 0 and last_step >= 0:
        return cache["last_speed_stats"]
    stats = torch.full((env.num_envs, 3), float("nan"), device=env.device)

    # Step dt (seconds per env step). Use conservative fallbacks if unavailable.
    dt = float(getattr(env, "step_dt", 0.0) or 0.0)
    if not (dt > 0.0):
        dt = float(getattr(env, "physics_dt", 0.0) or 0.0)
        try:
            decimation = int(getattr(getattr(env, "cfg", None), "decimation", 1) or 1)
        except Exception:
            decimation = 1
        dt = dt * max(decimation, 1)
    if not (dt > 0.0):
        dt = 1.0 / 60.0

    prev_step = int(cache.get("speed_prev_step", -1))
    delta_steps = int(step - prev_step) if prev_step >= 0 else 0
    dt_total = float(dt) * float(max(delta_steps, 1))

    stage = _get_stage()
    for env_id, points_path in cache["points_paths"].items():
        if env_id >= env.num_envs:
            continue
        points_prim = cache["points_prims"].get(env_id)
        if points_prim is None:
            points_prim = _particle_prim(stage, points_path)
            cache["points_prims"][env_id] = points_prim
        if points_prim is None:
            continue
        pts = _read_particle_positions_live(env, str(points_path), points_prim)
        if not pts:
            continue
        pts_t = torch.as_tensor([[float(p[0]), float(p[1]), float(p[2])] for p in pts], device=env.device, dtype=torch.float32)
        prev_pts = None
        try:
            prev_pts = cache.get("speed_prev_pts", {}).get(env_id, None)
        except Exception:
            prev_pts = None
        speed = None
        if prev_pts is not None and hasattr(prev_pts, "shape") and prev_pts.shape == pts_t.shape and dt_total > 0.0:
            speed = torch.linalg.norm((pts_t - prev_pts) / float(dt_total), dim=1)
        else:
            # First sample (or shape mismatch): define speed as zeros for stability.
            speed = torch.zeros(pts_t.shape[0], device=env.device, dtype=torch.float32)
        stats[env_id, 0] = torch.min(speed)
        stats[env_id, 1] = torch.mean(speed)
        stats[env_id, 2] = torch.max(speed)
        try:
            cache.setdefault("speed_prev_pts", {})[env_id] = pts_t.detach()
        except Exception:
            pass

    cache["last_speed_step"] = step
    cache["last_speed_stats"] = stats
    cache["speed_prev_step"] = step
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


def food_particle_in_spoon_ratio_scaled(
    env,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box,
    bowl_radius: float,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 1.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
):
    ratio, _, _, _ = _food_in_spoon_ratio_delta_cached(
        env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )
    return ratio


def food_particle_scoop_delta_reward(
    env,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box,
    bowl_radius: float,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 2.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
):
    """Dense shaping: reward positive *changes* in particles captured in the spoon."""
    _, _, delta_pos, _ = _food_in_spoon_ratio_delta_cached(
        env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )
    return delta_pos


def food_particle_scoop_loss_penalty(
    env,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box,
    bowl_radius: float,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 2.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
):
    """Dense shaping: penalize *loss* of particles from the spoon (delta < 0)."""
    _, _, _, delta_neg = _food_in_spoon_ratio_delta_cached(
        env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )
    return delta_neg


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
        # Only apply progress gating when the command term is using a scoop path (progress is meaningful).
        if getattr(cmd_term, "_scoop_path_enable", True):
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
        # Only apply progress gating when the command term is using a scoop path (progress is meaningful).
        if getattr(cmd_term, "_scoop_path_enable", True):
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
