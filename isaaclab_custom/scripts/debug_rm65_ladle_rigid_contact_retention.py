#!/usr/bin/env python3
"""Prove rigid-grain support by the real RM65 mounted-ladle SDF shell.

This probe writes each grain's initial state once, directly above a support
face selected from the runtime mounted-ladle mesh.  Every later state comes
from PhysX gravity/contact only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
MESH_CONTACT_TOLERANCE_M = 0.0015
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    package_path = SOURCE_DIR / pkg_root
    if package_path.exists():
        sys.path.insert(0, str(package_path))

from isaaclab.app import AppLauncher

from visualize_rm65_scripted_rigid_scoop import (  # noqa: E402
    RM65_ARM_JOINT_NAMES,
    RM65_JOINT_IK_REFERENCE_DEG,
    ROBOT_MOUNTED_LADLE_MESH_PRIM,
    ROBOT_MOUNTED_LADLE_USD,
    _attach_physx_food_visuals,
    _robot_mounted_mesh_shell_summary,
    _set_keyframe_camera_view,
    _sync_physx_food_visuals,
    _tool_frame_positions,
    _write_keyframe,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal real-ladle rigid-contact A/B diagnostic.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-IK-Residual-v0",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--num-grains",
        type=int,
        default=1,
        help="Independent rigid grains. One grain is the strict first contact proof.",
    )
    parser.add_argument("--seed-clearance-m", type=float, default=0.0005)
    parser.add_argument("--static-steps", type=int, default=120)
    parser.add_argument("--motion-steps", type=int, default=120)
    parser.add_argument("--motion-distance-m", type=float, default=0.010)
    parser.add_argument("--warmup-steps", type=int, default=12)
    parser.add_argument("--print-every", type=int, default=30)
    parser.add_argument(
        "--support-surface",
        choices=("inner_cavity", "outer_top"),
        default="inner_cavity",
        help=(
            "Which real-mesh upward-facing surface receives the grain. "
            "outer_top is a contact-pipeline control; inner_cavity is the intended ladle floor."
        ),
    )
    parser.add_argument(
        "--align-support-up",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the existing IK action to align the selected real-mesh support normal with world +Z before seeding.",
    )
    parser.add_argument(
        "--support-align-steps",
        type=int,
        default=90,
        help="Maximum IK control steps for --align-support-up.",
    )
    parser.add_argument(
        "--collision-shell",
        choices=("enabled", "disabled"),
        default="enabled",
        help="Enabled uses only the copied real-ladle SDF shell; disabled is the free-fall control.",
    )
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keyframes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def _set_env_defaults(args: argparse.Namespace) -> None:
    """Configure the exact mounted-ladle collision path before env creation."""
    enabled = args.collision_shell == "enabled"
    settings = {
        "RM65_ROBOT_USD": ROBOT_MOUNTED_LADLE_USD,
        "RM65_SIM_USE_FABRIC": "0",
        "RM65_FORCE_LOCK_WAYPOINT": "0",
        "RM65_SCOOP_TERM_ENABLE": "0",
        "RM65_RESET_JOINTS_MODE": "offset",
        "RM65_RESET_JOINTS_RANGE_RAD": "0.0",
        "RM65_RIGID_FOOD_COUNT": str(max(1, int(args.num_grains))),
        "RM65_RIGID_FOOD_SUCCESS_RATIO": "1.1",
        "RM65_RIGID_FOOD_SPOON_COLLISION_MODE": "none",
        "RM65_RIGID_FOOD_CONTACT_OFFSET_M": "0.0019",
        "RM65_RIGID_FOOD_REST_OFFSET_M": "0.0",
        "RM65_RIGID_FOOD_SOLVER_POS_ITERS": "32",
        "RM65_RIGID_FOOD_SOLVER_VEL_ITERS": "8",
        "RM65_RIGID_FOOD_MAX_DEPEN_VEL": "1.0",
        "RM65_SPOON_TIP_COLLIDER_RADIUS_M": "0",
        "RM65_SPOON_PARTICLE_PROXY_ENABLE": "1" if enabled else "0",
        "RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE": "kinematic",
        "RM65_SPOON_PARTICLE_PROXY_MODE": "mesh",
        "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM": ROBOT_MOUNTED_LADLE_MESH_PRIM,
        "RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE": "sdf",
        "RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS": "1",
        "RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE": "1",
        "RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_CHECK": "1",
        "RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN": "0",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM": "{ENV_REGEX_NS}/Robot/spoon_tip",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY": "spoon_tip",
        "RM65_SPOON_PARTICLE_PROXY_BODY_NAME": "spoon_tip",
        "RM65_SPOON_PARTICLE_PROXY_VISIBLE": "0",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_DEBUG": "1",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_DEBUG_EVERY": "60",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_WRITE_USD_XFORM": "0",
        "RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL": "0",
        "RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION": "1",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS": "1",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_ROBOT_COLLISIONS": "1",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS": "1",
        "RM65_SPOON_PARTICLE_PROXY_MAX_CONTACT_IMPULSE": "-1",
        "RM65_SPOON_PARTICLE_PROXY_CONTACT_OFFSET_M": "0.0019",
        "RM65_SPOON_PARTICLE_PROXY_REST_OFFSET_M": "0.0",
        "RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION": "1.20",
        "RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION": "1.00",
        "RM65_SPOON_PARTICLE_PROXY_RESTITUTION": "0.0",
        "RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE": "max",
        "RM65_SPOON_PARTICLE_PROXY_RESTITUTION_COMBINE": "min",
        "RM65_SPOON_SDF_RESOLUTION": "256",
        "RM65_SPOON_SDF_SUBGRID": "6",
        "RM65_SPOON_SDF_BAND": "0.006",
        "RM65_SPOON_SDF_MARGIN": "0.0015",
        # The rigid-food task still builds reward observations. This broad box
        # is never used for this probe's placement or pass/fail metric.
        "RM65_FOOD_SPOON_COUNT_MODE": "box",
        "RM65_FOOD_SPOON_BOX_MODE": "legacy",
        "RM65_FOOD_SPOON_X_MIN": "-0.03",
        "RM65_FOOD_SPOON_X_MAX": "0.12",
        "RM65_FOOD_SPOON_Y_HALF": "0.04",
        "RM65_FOOD_SPOON_Z_MIN": "-0.06",
        "RM65_FOOD_SPOON_Z_MAX": "0.06",
    }
    os.environ.update(settings)


def _json_safe(value: Any) -> Any:
    if torch.is_tensor(value):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _live_food_state(food) -> tuple[torch.Tensor, torch.Tensor]:
    transforms = food.reshape_view_to_data(food.root_physx_view.get_transforms().clone())
    velocities = food.reshape_view_to_data(food.root_physx_view.get_velocities().clone())
    return transforms[..., :3], velocities[..., :3]


def _triangulate_mesh(vertices: np.ndarray, counts: list[int], indices: list[int]) -> np.ndarray:
    triangles: list[tuple[int, int, int]] = []
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + int(count)]
        cursor += int(count)
        if len(face) < 3:
            continue
        for index in range(1, len(face) - 1):
            triangle = (int(face[0]), int(face[index]), int(face[index + 1]))
            if min(triangle) < 0 or max(triangle) >= len(vertices):
                raise RuntimeError(f"Mounted ladle mesh has an invalid face index: {triangle}.")
            triangles.append(triangle)
    if not triangles:
        raise RuntimeError("Mounted ladle mesh has no triangles.")
    return np.asarray(triangles, dtype=np.int32)


def _extract_mounted_ladle_mesh_tool_local(uenv) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Read the runtime mesh and express its vertices in ``spoon_tip`` coordinates."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    stage = sim_utils.get_current_stage()
    env_root = str(uenv.scene.env_prim_paths[0])
    mesh_path = ROBOT_MOUNTED_LADLE_MESH_PRIM.replace("{ENV_REGEX_NS}", env_root)
    tool_path = f"{env_root}/Robot/spoon_tip"
    mesh_prim = stage.GetPrimAtPath(mesh_path)
    tool_prim = stage.GetPrimAtPath(tool_path)
    if not (mesh_prim and mesh_prim.IsValid() and mesh_prim.IsA(UsdGeom.Mesh)):
        raise RuntimeError(f"Runtime mounted-ladle mesh is missing: {mesh_path}")
    if not (tool_prim and tool_prim.IsValid()):
        raise RuntimeError(f"Runtime spoon_tip prim is missing: {tool_path}")
    mesh = UsdGeom.Mesh(mesh_prim)
    points = mesh.GetPointsAttr().Get() or []
    counts = mesh.GetFaceVertexCountsAttr().Get() or []
    indices = mesh.GetFaceVertexIndicesAttr().Get() or []
    if not points or not counts or not indices:
        raise RuntimeError("Runtime mounted-ladle mesh has no geometry.")
    cache = UsdGeom.XformCache()
    mesh_to_tool = cache.GetLocalToWorldTransform(mesh_prim) * cache.GetLocalToWorldTransform(tool_prim).GetInverse()
    vertices = np.asarray(
        [
            tuple(float(component) for component in mesh_to_tool.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2]))))
            for p in points
        ],
        dtype=np.float64,
    )
    triangles = _triangulate_mesh(vertices, [int(value) for value in counts], [int(value) for value in indices])
    edge_counts: dict[tuple[int, int], int] = {}
    for first, second, third in triangles.tolist():
        for left, right in ((first, second), (second, third), (third, first)):
            edge = (min(left, right), max(left, right))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    metadata: dict[str, object] = {
        "source_mesh_path": mesh_path,
        "tool_prim_path": tool_path,
        "point_count": int(len(vertices)),
        "face_count": int(len(counts)),
        "triangle_count": int(len(triangles)),
        "watertight": bool(edge_counts and all(count == 2 for count in edge_counts.values())),
        "boundary_edge_count": int(sum(count != 2 for count in edge_counts.values())),
        "bounds_min_m": [float(value) for value in bounds_min],
        "bounds_max_m": [float(value) for value in bounds_max],
    }
    return vertices, triangles, metadata


def _ray_hits_downward(vertices: np.ndarray, triangles: np.ndarray, x: float, y: float) -> list[dict[str, object]]:
    """Intersect a tool-local vertical ray with the mesh, ordered high to low."""
    origin = np.asarray((float(x), float(y), float(vertices[:, 2].max() + 0.050)), dtype=np.float64)
    direction = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    raw_hits: list[dict[str, object]] = []
    for tri_id, (ia, ib, ic) in enumerate(triangles.tolist()):
        first, second, third = vertices[ia], vertices[ib], vertices[ic]
        edge_one = second - first
        edge_two = third - first
        pvec = np.cross(direction, edge_two)
        determinant = float(np.dot(edge_one, pvec))
        if abs(determinant) <= 1.0e-10:
            continue
        inverse = 1.0 / determinant
        to_origin = origin - first
        u = float(np.dot(to_origin, pvec) * inverse)
        if u < -1.0e-8 or u > 1.0 + 1.0e-8:
            continue
        qvec = np.cross(to_origin, edge_one)
        v = float(np.dot(direction, qvec) * inverse)
        if v < -1.0e-8 or u + v > 1.0 + 1.0e-8:
            continue
        distance = float(np.dot(edge_two, qvec) * inverse)
        if distance <= 1.0e-9:
            continue
        hit = origin + distance * direction
        normal = np.cross(edge_one, edge_two)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 1.0e-12:
            continue
        raw_hits.append({"z": float(hit[2]), "normal": (normal / normal_norm).tolist(), "triangle": int(tri_id)})
    raw_hits.sort(key=lambda item: float(item["z"]), reverse=True)
    merged: list[dict[str, object]] = []
    for hit in raw_hits:
        if merged and abs(float(hit["z"]) - float(merged[-1]["z"])) <= 1.0e-6:
            current = np.asarray(merged[-1]["normal"], dtype=np.float64)
            incoming = np.asarray(hit["normal"], dtype=np.float64)
            combined = current + incoming
            length = float(np.linalg.norm(combined))
            if length > 1.0e-12:
                merged[-1]["normal"] = (combined / length).tolist()
            continue
        merged.append(hit)
    return merged


def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    direction = end - start
    denominator = float(np.dot(direction, direction))
    if denominator <= 1.0e-16:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(np.dot(point - start, direction) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * direction)))


def _point_triangle_distance(point: np.ndarray, first: np.ndarray, second: np.ndarray, third: np.ndarray) -> float:
    edge_one = second - first
    edge_two = third - first
    normal = np.cross(edge_one, edge_two)
    normal_sq = float(np.dot(normal, normal))
    if normal_sq > 1.0e-16:
        projected = point - normal * (float(np.dot(point - first, normal)) / normal_sq)
        dot00 = float(np.dot(edge_one, edge_one))
        dot01 = float(np.dot(edge_one, edge_two))
        dot11 = float(np.dot(edge_two, edge_two))
        to_projected = projected - first
        dot20 = float(np.dot(to_projected, edge_one))
        dot21 = float(np.dot(to_projected, edge_two))
        denominator = dot00 * dot11 - dot01 * dot01
        if abs(denominator) > 1.0e-16:
            bary_v = (dot11 * dot20 - dot01 * dot21) / denominator
            bary_w = (dot00 * dot21 - dot01 * dot20) / denominator
            if bary_v >= -1.0e-10 and bary_w >= -1.0e-10 and bary_v + bary_w <= 1.0 + 1.0e-10:
                return float(np.linalg.norm(point - projected))
    return min(
        _point_segment_distance(point, first, second),
        _point_segment_distance(point, second, third),
        _point_segment_distance(point, third, first),
    )


def _mesh_distance(point: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> float:
    return min(_point_triangle_distance(point, vertices[a], vertices[b], vertices[c]) for a, b, c in triangles.tolist())


def _sample_real_ladle_seed_positions(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    radius_m: float,
    clearance_m: float,
    count: int,
    support_surface: str = "inner_cavity",
) -> tuple[np.ndarray, dict[str, object], dict[str, float]]:
    """Choose centers above true cavity support faces, not a counting-SDF frame."""
    if count < 1:
        raise ValueError("At least one grain is required.")
    if radius_m <= 0.0 or clearance_m < 0.0:
        raise ValueError("Sphere radius must be positive and seed clearance must be non-negative.")
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    span = bounds_max - bounds_min
    # The bowl head is near this end of the live mounted mesh. Support heights
    # are still computed from the triangles, never from a hard-coded Z plane.
    x_anchor = float(bounds_min[0] + 0.106 * span[0])
    x_values = np.linspace(x_anchor - 0.004, x_anchor + 0.006, 17)
    y_center = float(0.5 * (bounds_min[1] + bounds_max[1]))
    y_half = min(0.0035, max(0.0010, 0.35 * float(span[1])))
    y_values = np.linspace(y_center - y_half, y_center + y_half, 13)
    surface_clearance = float(radius_m + clearance_m)
    required_headroom = float(2.0 * surface_clearance)
    if support_surface not in ("inner_cavity", "outer_top"):
        raise ValueError(f"Unsupported support surface: {support_surface}")
    candidates: list[dict[str, object]] = []
    for x in x_values.tolist():
        for y in y_values.tolist():
            hits = _ray_hits_downward(vertices, triangles, x, y)
            for hit_index, support in enumerate(hits):
                normal = np.asarray(support["normal"], dtype=np.float64)
                normal_z = float(normal[2])
                if normal_z <= 0.30:
                    continue
                if support_surface == "outer_top":
                    # This is intentionally outside the ladle. It tests whether
                    # PhysX receives a supporting SDF shape at all before we draw
                    # conclusions about the inner cavity's signed-distance side.
                    if hit_index != 0:
                        continue
                    upper = None
                    headroom = float("inf")
                else:
                    if hit_index == 0:
                        continue
                    upper = hits[hit_index - 1]
                    upper_normal_z = float(np.asarray(upper["normal"], dtype=np.float64)[2])
                    headroom = float(upper["z"]) - float(support["z"])
                    if upper_normal_z >= -0.30 or headroom < required_headroom:
                        continue
                center = np.asarray((x, y, float(support["z"]) + surface_clearance / normal_z), dtype=np.float64)
                min_distance = _mesh_distance(center, vertices, triangles)
                if min_distance + 1.0e-6 < surface_clearance:
                    continue
                center_distance = math.hypot(float(x - x_anchor), float(y - y_center))
                score = 6.0 * min(headroom, 0.030) - center_distance - 0.15 * abs(center[2] - float(support["z"]))
                candidates.append(
                    {
                        "center": center,
                        "support": support,
                        "upper": upper,
                        "headroom_m": headroom,
                        "minimum_mesh_distance_m": min_distance,
                        "score": score,
                        "ray_hits": hits,
                    }
                )
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    selected: list[dict[str, object]] = []
    required_separation = 2.0 * float(radius_m) + max(float(clearance_m), 0.00025)
    for candidate in candidates:
        center = np.asarray(candidate["center"], dtype=np.float64)
        if all(float(np.linalg.norm(center - np.asarray(item["center"], dtype=np.float64))) >= required_separation for item in selected):
            selected.append(candidate)
        if len(selected) >= count:
            break
    if len(selected) < count:
        raise RuntimeError(
            "The real ladle cavity cannot safely pack the requested number of "
            f"{2.0 * radius_m * 1000.0:.1f} mm grains; requested={count}, feasible={len(selected)}."
        )
    centers = np.asarray([candidate["center"] for candidate in selected], dtype=np.float32)
    supports = [float(candidate["support"]["z"]) for candidate in selected]
    uppers = [float(candidate["upper"]["z"]) for candidate in selected if candidate["upper"] is not None]
    selected_metadata = []
    for candidate in selected:
        support = candidate["support"]
        upper = candidate["upper"]
        selected_metadata.append(
            {
                "center_local_m": [float(value) for value in np.asarray(candidate["center"])],
                "support_z_m": float(support["z"]),
                "support_normal_local": [float(value) for value in support["normal"]],
                "upper_z_m": None if upper is None else float(upper["z"]),
                "upper_normal_local": None if upper is None else [float(value) for value in upper["normal"]],
                "headroom_m": None if not math.isfinite(float(candidate["headroom_m"])) else float(candidate["headroom_m"]),
                "minimum_mesh_distance_m": float(candidate["minimum_mesh_distance_m"]),
                "ray_hits": [
                    {"z_m": float(item["z"]), "normal_local": [float(value) for value in item["normal"]]}
                    for item in candidate["ray_hits"]
                ],
            }
        )
    bound_pad_xy = 0.0075
    seed_bounds = {
        "x_min_m": float(centers[:, 0].min() - bound_pad_xy),
        "x_max_m": float(centers[:, 0].max() + bound_pad_xy),
        "y_min_m": float(centers[:, 1].min() - bound_pad_xy),
        "y_max_m": float(centers[:, 1].max() + bound_pad_xy),
        "z_min_m": float(min(supports) - 0.0015),
        "z_max_m": (
            float(min(uppers) - radius_m - max(clearance_m * 0.5, 0.00025))
            if uppers
            else float(centers[:, 2].max() + 0.010)
        ),
    }
    if seed_bounds["z_min_m"] >= seed_bounds["z_max_m"]:
        raise RuntimeError(f"Invalid real-mesh seed bounds: {seed_bounds}")
    metadata: dict[str, object] = {
        "method": "runtime_mounted_mesh_vertical_ray_support",
        "support_surface": support_surface,
        "radius_m": float(radius_m),
        "requested_clearance_m": float(clearance_m),
        "required_headroom_m": required_headroom,
        "candidate_count": int(len(candidates)),
        "selected": selected_metadata,
    }
    return centers, metadata, seed_bounds


def _seed_bounds_mask(local_positions: torch.Tensor, seed_bounds: dict[str, float]) -> torch.Tensor:
    return (
        (local_positions[..., 0] >= float(seed_bounds["x_min_m"]))
        & (local_positions[..., 0] <= float(seed_bounds["x_max_m"]))
        & (local_positions[..., 1] >= float(seed_bounds["y_min_m"]))
        & (local_positions[..., 1] <= float(seed_bounds["y_max_m"]))
        & (local_positions[..., 2] >= float(seed_bounds["z_min_m"]))
        & (local_positions[..., 2] <= float(seed_bounds["z_max_m"]))
    )


def _quat_angle_wxyz(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = first / torch.linalg.vector_norm(first, dim=-1, keepdim=True).clamp_min(1.0e-9)
    second = second / torch.linalg.vector_norm(second, dim=-1, keepdim=True).clamp_min(1.0e-9)
    cosine_half_angle = torch.abs(torch.sum(first * second, dim=-1)).clamp(max=1.0)
    return 2.0 * torch.acos(cosine_half_angle)


def _quat_apply_wxyz(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by IsaacLab-format WXYZ quaternions without USD state reads."""
    q_xyz = quaternion[..., 1:]
    tangent = 2.0 * torch.cross(q_xyz, vector, dim=-1)
    return vector + quaternion[..., :1] * tangent + torch.cross(q_xyz, tangent, dim=-1)


def _quat_mul_wxyz(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return the WXYZ Hamilton product ``first * second``."""
    fw, fx, fy, fz = first.unbind(dim=-1)
    sw, sx, sy, sz = second.unbind(dim=-1)
    return torch.stack(
        (
            fw * sw - fx * sx - fy * sy - fz * sz,
            fw * sx + fx * sw + fy * sz - fz * sy,
            fw * sy - fx * sz + fy * sw + fz * sx,
            fw * sz + fx * sy - fy * sx + fz * sw,
        ),
        dim=-1,
    )


def _quat_from_two_vectors_wxyz(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Construct the shortest WXYZ rotation taking ``source`` to ``target``."""
    source = source / torch.linalg.vector_norm(source, dim=-1, keepdim=True).clamp_min(1.0e-9)
    target = target / torch.linalg.vector_norm(target, dim=-1, keepdim=True).clamp_min(1.0e-9)
    dot = torch.sum(source * target, dim=-1, keepdim=True).clamp(-1.0, 1.0)
    axis = torch.cross(source, target, dim=-1)
    quaternion = torch.cat((1.0 + dot, axis), dim=-1)
    opposite = dot.squeeze(-1) < -0.9999
    if bool(torch.any(opposite)):
        basis_x = torch.zeros_like(source)
        basis_x[..., 0] = 1.0
        fallback_axis = torch.cross(source, basis_x, dim=-1)
        fallback_near_zero = torch.linalg.vector_norm(fallback_axis, dim=-1) < 1.0e-6
        if bool(torch.any(fallback_near_zero)):
            basis_y = torch.zeros_like(source)
            basis_y[..., 1] = 1.0
            fallback_axis = torch.where(
                fallback_near_zero.unsqueeze(-1), torch.cross(source, basis_y, dim=-1), fallback_axis
            )
        fallback_axis = fallback_axis / torch.linalg.vector_norm(fallback_axis, dim=-1, keepdim=True).clamp_min(1.0e-9)
        opposite_quaternion = torch.cat((torch.zeros_like(dot), fallback_axis), dim=-1)
        quaternion = torch.where(opposite.unsqueeze(-1), opposite_quaternion, quaternion)
    return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-9)


def _tool_physx_pose(uenv, spoon_tip_id: int) -> tuple[torch.Tensor, torch.Tensor, str]:
    robot = uenv.scene["robot"]
    try:
        poses = robot.root_physx_view.get_link_transforms().clone()
        position = poses[:, spoon_tip_id, :3]
        quaternion_xyzw = poses[:, spoon_tip_id, 3:7]
        quaternion = torch.stack(
            (quaternion_xyzw[:, 3], quaternion_xyzw[:, 0], quaternion_xyzw[:, 1], quaternion_xyzw[:, 2]), dim=-1
        )
        return position, quaternion, "physx_link_transforms"
    except Exception:
        return robot.data.body_pos_w[:, spoon_tip_id], robot.data.body_quat_w[:, spoon_tip_id], "robot_data"


def _support_normal_snapshot(
    uenv, spoon_tip_id: int, support_normal_local: torch.Tensor
) -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    """Measure the selected mesh support face in world gravity coordinates."""
    tool_position, tool_quaternion, pose_source = _tool_physx_pose(uenv, spoon_tip_id)
    normal_local = support_normal_local.view(1, 3).expand(tool_quaternion.shape[0], -1)
    normal_world = _quat_apply_wxyz(tool_quaternion, normal_local)
    normal_world = normal_world / torch.linalg.vector_norm(normal_world, dim=-1, keepdim=True).clamp_min(1.0e-9)
    up_dot = normal_world[:, 2].clamp(-1.0, 1.0)
    tilt_deg = torch.acos(up_dot) * (180.0 / math.pi)
    lateral = torch.sqrt(torch.clamp(1.0 - up_dot.square(), min=0.0))
    required_static_friction = lateral / up_dot.clamp_min(1.0e-6)
    return (
        {
            "pose_source": pose_source,
            "support_normal_local": [float(value) for value in support_normal_local.detach().cpu().tolist()],
            "support_normal_world": [float(value) for value in normal_world[0].detach().cpu().tolist()],
            "world_up_dot": float(up_dot[0].item()),
            "tilt_deg": float(tilt_deg[0].item()),
            "required_static_friction": float(required_static_friction[0].item()),
            "tool_position_w_m": [float(value) for value in tool_position[0].detach().cpu().tolist()],
            "tool_quaternion_wxyz": [float(value) for value in tool_quaternion[0].detach().cpu().tolist()],
        },
        tool_position,
        tool_quaternion,
    )


def _align_selected_support_up(
    env,
    uenv,
    spoon_tip_id: int,
    support_normal_local: torch.Tensor,
    *,
    steps: int,
) -> dict[str, object]:
    """Command the real spoon through the configured IK action until its support face is level."""
    before, target_position, current_quaternion = _support_normal_snapshot(uenv, spoon_tip_id, support_normal_local)
    world_up = torch.zeros((current_quaternion.shape[0], 3), device=current_quaternion.device, dtype=current_quaternion.dtype)
    world_up[:, 2] = 1.0
    current_normal_world = _quat_apply_wxyz(
        current_quaternion,
        support_normal_local.view(1, 3).expand(current_quaternion.shape[0], -1),
    )
    delta = _quat_from_two_vectors_wxyz(current_normal_world, world_up)
    target_quaternion = _quat_mul_wxyz(delta, current_quaternion)
    target_quaternion = target_quaternion / torch.linalg.vector_norm(
        target_quaternion, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    for _ in range(max(1, int(steps))):
        env.step(_action_for_world_pose(uenv, spoon_tip_id, target_position, target_quaternion))
    after, actual_position, actual_quaternion = _support_normal_snapshot(uenv, spoon_tip_id, support_normal_local)
    return {
        "enabled": True,
        "steps": int(max(1, int(steps))),
        "before": before,
        "after": after,
        "target_quaternion_wxyz": [float(value) for value in target_quaternion[0].detach().cpu().tolist()],
        "orientation_error_rad": float(_quat_angle_wxyz(actual_quaternion, target_quaternion).max().item()),
        "position_error_m": float(torch.linalg.vector_norm(actual_position - target_position, dim=-1).max().item()),
        "support_level": bool(float(after["world_up_dot"]) >= 0.95),
    }


def _proxy_follow_snapshot(uenv, spoon_tip_id: int, *, enabled: bool) -> dict[str, object]:
    result: dict[str, object] = {"enabled": bool(enabled), "callback": _json_safe(getattr(uenv, "_spoon_particle_proxy_follow_status", {}))}
    if not enabled:
        return result
    try:
        proxy = uenv.scene["spoon_particle_proxy"]
        transforms = proxy.root_physx_view.get_transforms().clone()
        proxy_position = transforms[:, :3]
        proxy_xyzw = transforms[:, 3:7]
        proxy_quat = torch.stack((proxy_xyzw[:, 3], proxy_xyzw[:, 0], proxy_xyzw[:, 1], proxy_xyzw[:, 2]), dim=-1)
        tool_position, tool_quat, source = _tool_physx_pose(uenv, spoon_tip_id)
        result.update(
            {
                "pose_source": source,
                "proxy_position_w_m": [float(value) for value in proxy_position[0].detach().cpu().tolist()],
                "tool_position_w_m": [float(value) for value in tool_position[0].detach().cpu().tolist()],
                "position_error_m": float(torch.linalg.vector_norm(proxy_position - tool_position, dim=-1).max().item()),
                "orientation_error_rad": float(_quat_angle_wxyz(proxy_quat, tool_quat).max().item()),
            }
        )
    except Exception as exc:
        result["snapshot_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _sample_metrics(
    uenv,
    food,
    spoon_tip_id: int,
    *,
    reference_local: torch.Tensor | None,
    seed_bounds: dict[str, float],
    vertices: np.ndarray,
    triangles: np.ndarray,
    food_radius_m: float,
) -> dict[str, object]:
    positions_w, linear_vel_w = _live_food_state(food)
    local = _tool_frame_positions(uenv, food, spoon_tip_id)
    inside = _seed_bounds_mask(local, seed_bounds)
    local_rows = local[0].detach().cpu().numpy()
    mesh_distances = [_mesh_distance(row.astype(np.float64), vertices, triangles) for row in local_rows]
    values: dict[str, object] = {
        "mean_linear_speed_mps": float(torch.linalg.vector_norm(linear_vel_w[0], dim=-1).mean().item()),
        "max_linear_speed_mps": float(torch.linalg.vector_norm(linear_vel_w[0], dim=-1).max().item()),
        "world_z_min_m": float(positions_w[0, :, 2].min().item()),
        "world_z_mean_m": float(positions_w[0, :, 2].mean().item()),
        "local_positions_m": [[float(value) for value in row] for row in local_rows.tolist()],
        "in_seed_bounds": int(inside[0].sum().item()),
        "min_mesh_distance_m": [float(value) for value in mesh_distances],
        "min_mesh_surface_gap_m": [float(value - food_radius_m) for value in mesh_distances],
        "near_mesh_contact_count": int(
            sum(abs(value - food_radius_m) <= MESH_CONTACT_TOLERANCE_M for value in mesh_distances)
        ),
    }
    if reference_local is not None:
        relative = torch.linalg.vector_norm(local[0] - reference_local[0], dim=-1)
        values["local_shift_mean_m"] = float(relative.mean().item())
        values["local_shift_max_m"] = float(relative.max().item())
    return values


def _set_camera_closeup(camera, uenv, spoon_tip_id: int, focus_local: torch.Tensor) -> None:
    from isaaclab.utils import math as math_utils

    robot = uenv.scene["robot"]
    tool_pos = robot.data.body_pos_w[0, spoon_tip_id]
    tool_quat = robot.data.body_quat_w[0, spoon_tip_id]
    target = math_utils.quat_apply(tool_quat.unsqueeze(0), focus_local.view(1, 3))[0] + tool_pos
    world_up = torch.tensor((0.0, 0.0, 1.0), device=uenv.device, dtype=tool_pos.dtype)
    side_local = torch.tensor((0.0, 1.0, 0.0), device=uenv.device, dtype=tool_pos.dtype)
    side = math_utils.quat_apply(tool_quat.unsqueeze(0), side_local.view(1, 3))[0]
    side = side / torch.linalg.vector_norm(side).clamp_min(1.0e-6)
    eye = target + world_up * 0.105 + side * 0.040
    _set_keyframe_camera_view(
        camera,
        uenv,
        tuple(float(value) for value in eye.tolist()),
        tuple(float(value) for value in target.tolist()),
    )
    camera.reset()


def _bowl_position_w(uenv) -> torch.Tensor:
    bowl = uenv.scene["bowl"]
    position = getattr(getattr(bowl, "data", None), "root_pos_w", None)
    if position is None and hasattr(bowl, "get_world_poses"):
        position, _ = bowl.get_world_poses()
    if position is None and hasattr(bowl, "get_world_pose"):
        position, _ = bowl.get_world_pose()
    if position is None:
        raise RuntimeError("Unable to read bowl world position from the scene entity.")
    if not torch.is_tensor(position):
        position = torch.as_tensor(position, device=uenv.device, dtype=torch.float32)
    if position.ndim == 1:
        position = position.unsqueeze(0)
    return position


def _action_for_world_pose(uenv, spoon_tip_id: int, target_pos_w: torch.Tensor, target_quat_w: torch.Tensor) -> torch.Tensor:
    from isaaclab.utils import math as math_utils

    robot = uenv.scene["robot"]
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        target_pos_w,
        target_quat_w,
    )
    return torch.cat((target_pos_b, target_quat_b), dim=1)


def _write_initial_food_state(uenv, food, spoon_tip_id: int, cavity_local_m: np.ndarray) -> torch.Tensor:
    from isaaclab.utils import math as math_utils

    robot = uenv.scene["robot"]
    tool_pos_w = robot.data.body_pos_w[:, spoon_tip_id]
    tool_quat_w = robot.data.body_quat_w[:, spoon_tip_id]
    local = torch.as_tensor(cavity_local_m, device=uenv.device, dtype=tool_pos_w.dtype).unsqueeze(0)
    state = food.data.default_object_state.clone()
    state[..., :3] = tool_pos_w.unsqueeze(1) + math_utils.quat_apply(
        tool_quat_w.unsqueeze(1).expand(-1, food.num_objects, -1), local
    )
    state[..., 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=uenv.device, dtype=state.dtype)
    state[..., 7:13] = 0.0
    # This is the only physical write to the food bodies in the entire run.
    food.write_object_state_to_sim(state)
    food.reset()
    return local


def _mesh_shell_ok(
    mesh_shell: dict[str, object], expected_source_path: str, proxy_sdf_runtime: dict[str, object] | None = None
) -> bool:
    setup = mesh_shell.get("setup", {})
    if not isinstance(setup, dict):
        return False
    authored_sdf_ok = True
    if proxy_sdf_runtime is not None:
        authored_sdf_ok = bool(
            proxy_sdf_runtime.get("mesh_has_collision_api")
            and proxy_sdf_runtime.get("mesh_has_mesh_collision_api")
            and proxy_sdf_runtime.get("mesh_has_physx_sdf_api")
            and bool(proxy_sdf_runtime.get("collision_enabled"))
            and str(proxy_sdf_runtime.get("approximation") or "") == "sdf"
            and proxy_sdf_runtime.get("root_has_rigid_body_api")
            and bool(proxy_sdf_runtime.get("root_kinematic_enabled"))
        )
    return bool(
        mesh_shell.get("registered")
        and mesh_shell.get("source_mesh_path") == expected_source_path
        and mesh_shell.get("geometry_identical")
        and mesh_shell.get("source_collision_enabled") is False
        and mesh_shell.get("proxy_collision_enabled")
        and mesh_shell.get("proxy_collision_mode") == "sdf"
        and not mesh_shell.get("legacy_proxy_prims_present")
        and not mesh_shell.get("unexpected_proxy_collision_paths")
        and not mesh_shell.get("old_tool_collision_paths")
        and setup.get("mirror_xforms") is True
        and setup.get("alignment_pass") is True
        and setup.get("topology_identical") is True
        and authored_sdf_ok
    )


def _proxy_sdf_runtime_summary(uenv, mesh_shell: dict[str, object]) -> dict[str, object]:
    """Record the authored collision schemas that PhysX must consume at startup.

    USD geometry equality alone cannot prove that the copied mesh became a live
    SDF collision shape. Keep this evidence next to every static-support sample.
    """
    result: dict[str, object] = {
        "proxy_mesh_path": "",
        "proxy_root_path": "",
        "mesh_has_collision_api": False,
        "mesh_has_mesh_collision_api": False,
        "mesh_has_physx_sdf_api": False,
        "collision_enabled": None,
        "approximation": "",
        "sdf_resolution": None,
        "sdf_subgrid_resolution": None,
        "sdf_narrow_band_thickness": None,
        "sdf_margin": None,
        "root_has_rigid_body_api": False,
        "root_kinematic_enabled": None,
        "root_max_contact_impulse": None,
        "physics_scene_enable_gpu_dynamics": None,
        "physics_scene_broadphase_type": "",
    }
    try:
        from pxr import PhysxSchema, UsdPhysics

        import isaaclab.sim as sim_utils

        setup = mesh_shell.get("setup", {})
        if not isinstance(setup, dict):
            return result
        mesh_path = str(setup.get("proxy_mesh_path") or mesh_shell.get("proxy_mesh_path") or "")
        root_path = str(setup.get("proxy_root_path") or "")
        result["proxy_mesh_path"] = mesh_path
        result["proxy_root_path"] = root_path
        stage = sim_utils.get_current_stage()
        mesh = stage.GetPrimAtPath(mesh_path) if mesh_path else None
        root = stage.GetPrimAtPath(root_path) if root_path else None

        def _attr(prim, name: str):
            attr = prim.GetAttribute(name) if prim and prim.IsValid() else None
            return attr.Get() if attr and attr.IsValid() else None

        if mesh and mesh.IsValid():
            result["mesh_has_collision_api"] = bool(mesh.HasAPI(UsdPhysics.CollisionAPI))
            result["mesh_has_mesh_collision_api"] = bool(mesh.HasAPI(UsdPhysics.MeshCollisionAPI))
            result["mesh_has_physx_sdf_api"] = bool(mesh.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI))
            result["collision_enabled"] = _attr(mesh, "physics:collisionEnabled")
            result["approximation"] = str(_attr(mesh, "physics:approximation") or "")
            result["sdf_resolution"] = _attr(mesh, "physxSDFMeshCollision:sdfResolution")
            result["sdf_subgrid_resolution"] = _attr(mesh, "physxSDFMeshCollision:sdfSubgridResolution")
            result["sdf_narrow_band_thickness"] = _attr(mesh, "physxSDFMeshCollision:sdfNarrowBandThickness")
            result["sdf_margin"] = _attr(mesh, "physxSDFMeshCollision:sdfMargin")
            result["mesh_applied_schemas"] = sorted(str(item) for item in mesh.GetAppliedSchemas())
        if root and root.IsValid():
            result["root_has_rigid_body_api"] = bool(root.HasAPI(UsdPhysics.RigidBodyAPI))
            result["root_kinematic_enabled"] = _attr(root, "physics:kinematicEnabled")
            result["root_max_contact_impulse"] = _attr(root, "physxRigidBody:maxContactImpulse")
            result["root_applied_schemas"] = sorted(str(item) for item in root.GetAppliedSchemas())
        scene_path = str(getattr(uenv.scene, "physics_scene_path", ""))
        scene = stage.GetPrimAtPath(scene_path) if scene_path else None
        result["physics_scene_enable_gpu_dynamics"] = _attr(scene, "physxScene:enableGPUDynamics")
        result["physics_scene_broadphase_type"] = str(_attr(scene, "physxScene:broadphaseType") or "")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _follow_ok(snapshot: dict[str, object]) -> bool:
    callback = snapshot.get("callback", {})
    if not isinstance(callback, dict):
        return False
    return bool(
        callback.get("registered")
        and int(callback.get("callback_ticks", 0)) > 0
        and int(callback.get("write_count", 0)) > 0
        and float(snapshot.get("position_error_m", float("inf"))) <= 0.002
        and float(snapshot.get("orientation_error_rad", float("inf"))) <= 0.050
    )


def main() -> None:
    args = parse_args()
    if int(args.num_grains) < 1:
        raise ValueError("--num-grains must be at least one.")
    _set_env_defaults(args)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = ROOT / "logs/debug/ladle_rigid_contact" / f"{args.collision_shell}_{timestamp}"
    output_path = Path(args.output) if args.output else output_dir / "metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    keyframe_dir = output_path.parent / "keyframes"
    if args.keyframes:
        keyframe_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_path.parent / "run_trace.log"

    def trace(message: str) -> None:
        line = f"[LadleContact] {message}"
        print(line, flush=True)
        with trace_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    trace(
        f"start shell={args.collision_shell} grains={args.num_grains} "
        f"keyframes={int(args.keyframes)} clearance={args.seed_clearance_m:.6f}"
    )
    app = AppLauncher(headless=args.headless, enable_cameras=args.keyframes).app
    env = None
    try:
        import gymnasium as gym
        import isaaclab.sim as sim_utils
        import isaaclab_tasks  # noqa: F401
        from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
        from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
        from isaaclab.managers import EventTermCfg as EventTerm
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.scoop_contact_eval_env_cfg import (
            set_link_collision_enabled,
        )
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        trace("imports_complete")
        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 12.0)
        entry_joints = [math.radians(value) for value in RM65_JOINT_IK_REFERENCE_DEG["entry"]]
        env_cfg.scene.robot.init_state.joint_pos = dict(zip(RM65_ARM_JOINT_NAMES, entry_joints, strict=True))
        env_cfg.events.ladle_contact_disable_legacy_collisions = EventTerm(
            func=set_link_collision_enabled,
            mode="prestartup",
            params={
                "link_names": [
                    "base_link",
                    "Link1",
                    "Link2",
                    "Link3",
                    "Link4",
                    "Link5",
                    "Link6",
                    "ee_tool",
                    "spoon",
                    "spoon_tip",
                ],
                "collision_enabled": False,
            },
        )
        env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=RM65_ARM_JOINT_NAMES,
            body_name="spoon_tip",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            scale=1.0,
        )
        if args.keyframes:
            env_cfg.scene.ladle_contact_camera = CameraCfg(
                prim_path="{ENV_REGEX_NS}/LadleContactCamera",
                offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
                update_period=0,
                height=720,
                width=1280,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0,
                    focus_distance=400.0,
                    horizontal_aperture=24.0,
                    clipping_range=(0.01, 100.0),
                ),
            )

        trace("environment_configured")
        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.keyframes else None)
        trace("environment_created")
        env.reset()
        trace("environment_reset")
        uenv = env.unwrapped
        robot = uenv.scene["robot"]
        food = uenv.scene["food_rigid"]
        spoon_tip_id = int(robot.find_bodies("spoon_tip")[0][0])
        food_radius_m = float(os.getenv("RM65_RIGID_FOOD_RADIUS_M", "0.0035"))
        food_visual_state = _attach_physx_food_visuals(uenv, food, food_radius_m) if args.keyframes else None
        camera = uenv.scene.sensors.get("ladle_contact_camera") if args.keyframes else None
        trace(f"scene_handles_ready food_visuals={int(food_visual_state is not None)}")

        target_pos_w = robot.data.body_pos_w[:, spoon_tip_id].clone()
        target_quat_w = robot.data.body_quat_w[:, spoon_tip_id].clone()
        trace("warmup_begin")
        for _ in range(max(1, int(args.warmup_steps))):
            env.step(_action_for_world_pose(uenv, spoon_tip_id, target_pos_w, target_quat_w))
        trace("warmup_complete")

        vertices, triangles, mesh_geometry = _extract_mounted_ladle_mesh_tool_local(uenv)
        cavity_local_m, seed_geometry, seed_bounds = _sample_real_ladle_seed_positions(
            vertices,
            triangles,
            radius_m=food_radius_m,
            clearance_m=float(args.seed_clearance_m),
            count=int(food.num_objects),
            support_surface=args.support_surface,
        )
        support_normal_local = torch.as_tensor(
            seed_geometry["selected"][0]["support_normal_local"], device=uenv.device, dtype=torch.float32
        )
        if args.align_support_up:
            trace("support_align_begin")
            support_alignment = _align_selected_support_up(
                env,
                uenv,
                spoon_tip_id,
                support_normal_local,
                steps=int(args.support_align_steps),
            )
            trace(
                "support_align_complete "
                f"tilt_before={support_alignment['before']['tilt_deg']:.2f} "
                f"tilt_after={support_alignment['after']['tilt_deg']:.2f} "
                f"ik_error={support_alignment['orientation_error_rad']:.4f}"
            )
        else:
            support_snapshot, _, _ = _support_normal_snapshot(uenv, spoon_tip_id, support_normal_local)
            support_alignment = {"enabled": False, "before": support_snapshot, "after": support_snapshot}
        seeded_local = _write_initial_food_state(uenv, food, spoon_tip_id, cavity_local_m)
        _sync_physx_food_visuals(uenv, food, food_visual_state)
        focus_local = seeded_local[0].mean(dim=0)
        trace(
            "food_seeded_once "
            f"center={json.dumps([[round(float(value), 6) for value in row] for row in cavity_local_m.tolist()])}"
        )

        mesh_shell = _robot_mounted_mesh_shell_summary(uenv)
        proxy_sdf_runtime = _proxy_sdf_runtime_summary(uenv, mesh_shell)
        expected_source_path = ROBOT_MOUNTED_LADLE_MESH_PRIM.replace("{ENV_REGEX_NS}", str(uenv.scene.env_prim_paths[0]))
        proxy_at_seed = _proxy_follow_snapshot(uenv, spoon_tip_id, enabled=args.collision_shell == "enabled")
        bowl_pos_w = _bowl_position_w(uenv)[0]
        tool_pos_at_seed, _, _ = _tool_physx_pose(uenv, spoon_tip_id)
        tool_to_bowl_m = float(torch.linalg.vector_norm(tool_pos_at_seed[0] - bowl_pos_w).item())
        trace(
            f"mesh_ready watertight={int(bool(mesh_geometry['watertight']))} "
            f"shell_ok={int(_mesh_shell_ok(mesh_shell, expected_source_path, proxy_sdf_runtime))} "
            f"proxy_follow_ok={int(_follow_ok(proxy_at_seed)) if args.collision_shell == 'enabled' else 1} "
            f"surface={args.support_surface} "
            f"sdf_api={int(bool(proxy_sdf_runtime.get('mesh_has_physx_sdf_api')))}"
        )

        metrics: dict[str, object] = {
            "collision_shell": args.collision_shell,
            "food_state_writes": 1,
            "capture_assist_enabled": False,
            "num_grains": int(food.num_objects),
            "food_radius_m": food_radius_m,
            "seed_local_positions_m": [[float(value) for value in row] for row in seeded_local[0].cpu().tolist()],
            "seed_bounds_real_mesh_local": seed_bounds,
            "seed_geometry": seed_geometry,
            "support_alignment": support_alignment,
            "runtime_mesh_geometry": mesh_geometry,
            "tool_to_bowl_at_seed_m": tool_to_bowl_m,
            "mesh_shell": mesh_shell,
            "proxy_sdf_runtime": proxy_sdf_runtime,
            "proxy_follow": {"at_seed": proxy_at_seed},
            "samples": {},
            "keyframes": {},
        }
        if camera is not None:
            _set_camera_closeup(camera, uenv, spoon_tip_id, focus_local)
            initial_path = keyframe_dir / "seed_top.png"
            _write_keyframe(camera, uenv.sim, initial_path)
            metrics["keyframes"]["seed_top"] = str(initial_path)

        target_pos_w = robot.data.body_pos_w[:, spoon_tip_id].clone()
        target_quat_w = robot.data.body_quat_w[:, spoon_tip_id].clone()
        for step in range(max(1, int(args.static_steps))):
            env.step(_action_for_world_pose(uenv, spoon_tip_id, target_pos_w, target_quat_w))
            _sync_physx_food_visuals(uenv, food, food_visual_state)
            if step % max(1, int(args.print_every)) == 0 or step == int(args.static_steps) - 1:
                sample = _sample_metrics(
                    uenv,
                    food,
                    spoon_tip_id,
                    reference_local=seeded_local,
                    seed_bounds=seed_bounds,
                    vertices=vertices,
                    triangles=triangles,
                    food_radius_m=food_radius_m,
                )
                print(f"[LadleContact] static step={step:03d} {json.dumps(sample, sort_keys=True)}", flush=True)
        static_sample = _sample_metrics(
            uenv,
            food,
            spoon_tip_id,
            reference_local=seeded_local,
            seed_bounds=seed_bounds,
            vertices=vertices,
            triangles=triangles,
            food_radius_m=food_radius_m,
        )
        metrics["samples"]["after_static"] = static_sample
        metrics["proxy_follow"]["after_static"] = _proxy_follow_snapshot(
            uenv, spoon_tip_id, enabled=args.collision_shell == "enabled"
        )
        reference_local = _tool_frame_positions(uenv, food, spoon_tip_id).clone()
        static_world_positions, _ = _live_food_state(food)
        if camera is not None:
            _set_camera_closeup(camera, uenv, spoon_tip_id, focus_local)
            static_path = keyframe_dir / "after_static_top.png"
            _write_keyframe(camera, uenv.sim, static_path)
            metrics["keyframes"]["after_static_top"] = str(static_path)

        motion_start_tool, _, _ = _tool_physx_pose(uenv, spoon_tip_id)
        motion_target = target_pos_w.clone()
        motion_target[:, 1] += float(args.motion_distance_m)
        for step in range(max(1, int(args.motion_steps))):
            alpha = float(step + 1) / float(max(1, int(args.motion_steps)))
            interpolated_target = target_pos_w + alpha * (motion_target - target_pos_w)
            env.step(_action_for_world_pose(uenv, spoon_tip_id, interpolated_target, target_quat_w))
            _sync_physx_food_visuals(uenv, food, food_visual_state)
            if step % max(1, int(args.print_every)) == 0 or step == int(args.motion_steps) - 1:
                sample = _sample_metrics(
                    uenv,
                    food,
                    spoon_tip_id,
                    reference_local=reference_local,
                    seed_bounds=seed_bounds,
                    vertices=vertices,
                    triangles=triangles,
                    food_radius_m=food_radius_m,
                )
                print(f"[LadleContact] motion step={step:03d} {json.dumps(sample, sort_keys=True)}", flush=True)
        motion_sample = _sample_metrics(
            uenv,
            food,
            spoon_tip_id,
            reference_local=reference_local,
            seed_bounds=seed_bounds,
            vertices=vertices,
            triangles=triangles,
            food_radius_m=food_radius_m,
        )
        motion_end_tool, _, _ = _tool_physx_pose(uenv, spoon_tip_id)
        positions_w, _ = _live_food_state(food)
        grain_world_shift = torch.linalg.vector_norm(positions_w[0] - static_world_positions[0], dim=-1)
        tool_world_shift = float(torch.linalg.vector_norm(motion_end_tool[0] - motion_start_tool[0]).item())
        motion_sample["tool_world_shift_m"] = tool_world_shift
        motion_sample["grain_world_shift_mean_m"] = float(grain_world_shift.mean().item())
        motion_sample["grain_world_shift_max_m"] = float(grain_world_shift.max().item())
        metrics["samples"]["after_motion"] = motion_sample
        metrics["proxy_follow"]["after_motion"] = _proxy_follow_snapshot(
            uenv, spoon_tip_id, enabled=args.collision_shell == "enabled"
        )
        if camera is not None:
            _set_camera_closeup(camera, uenv, spoon_tip_id, focus_local)
            motion_path = keyframe_dir / "after_motion_top.png"
            _write_keyframe(camera, uenv.sim, motion_path)
            metrics["keyframes"]["after_motion_top"] = str(motion_path)

        static_inside = int(static_sample["in_seed_bounds"])
        motion_inside = int(motion_sample["in_seed_bounds"])
        static_contact_count = int(static_sample["near_mesh_contact_count"])
        motion_contact_count = int(motion_sample["near_mesh_contact_count"])
        metrics["contact_evidence"] = {
            "mesh_distance_tolerance_m": MESH_CONTACT_TOLERANCE_M,
            "required_grains": int(food.num_objects),
            "after_static_near_mesh_contact_count": static_contact_count,
            "after_motion_near_mesh_contact_count": motion_contact_count,
        }
        if args.collision_shell == "enabled":
            shell_ok = _mesh_shell_ok(mesh_shell, expected_source_path, proxy_sdf_runtime)
            follow_static_ok = _follow_ok(metrics["proxy_follow"]["after_static"])
            follow_motion_ok = _follow_ok(metrics["proxy_follow"]["after_motion"])
            static_physical_contact = static_contact_count >= int(food.num_objects)
            motion_physical_contact = motion_contact_count >= int(food.num_objects)
            passed = bool(
                shell_ok
                and follow_static_ok
                and follow_motion_ok
                and static_inside >= int(food.num_objects)
                and motion_inside >= int(food.num_objects)
                and static_physical_contact
                and motion_physical_contact
                and float(static_sample.get("local_shift_max_m", float("inf"))) <= 0.010
                and float(motion_sample.get("local_shift_max_m", float("inf"))) <= 0.010
                and tool_world_shift >= 0.004
                and float(motion_sample["grain_world_shift_mean_m"]) >= 0.003
            )
            criteria = (
                "only the exact mounted-ladle SDF shell is active; every grain stays in the real-mesh seed patch, "
                "is within contact distance of that mesh after both static settling and loaded motion, and follows the moved spoon"
            )
        else:
            passed = bool(static_inside == 0 and motion_inside == 0 and float(static_sample["world_z_min_m"]) < -0.5)
            criteria = "without the shell, all grains leave the actual real-mesh seed patch under gravity"
        metrics["pass"] = passed
        metrics["criteria"] = criteria
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(_json_safe(metrics), file, indent=2, sort_keys=True)
        print(
            f"[LadleContact] RESULT shell={args.collision_shell} pass={int(passed)} "
            f"static_in={static_inside}/{food.num_objects} motion_in={motion_inside}/{food.num_objects} "
            f"static_contact={static_contact_count}/{food.num_objects} "
            f"motion_contact={motion_contact_count}/{food.num_objects} "
            f"output={output_path}",
            flush=True,
        )
        if not passed:
            raise SystemExit(2)
    except BaseException as exc:
        trace(f"exception={type(exc).__name__}: {exc}")
        raise
    finally:
        if env is not None:
            env.close()
        app.close()
        trace("application_closed")


if __name__ == "__main__":
    main()
