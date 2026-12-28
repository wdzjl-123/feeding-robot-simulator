#!/usr/bin/env python3
"""Visualize a deterministic RM65 rigid-food scoop and record physical retention."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


# The visual verifier uses the stable RM65 articulation plus the actual ladle
# mounted below its spoon_tip body. The fixed CAD profile is therefore the
# valid Link6-to-spoon_tip calibration for its scripted joint IK path.
CAD_LINK6_TO_SPOON_TIP_POS = (0.0, 0.003, -0.190)
CAD_LINK6_TO_SPOON_TIP_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)
ROBOT_MOUNTED_LADLE_USD = "source/isaaclab_assets/data/robots/rm65/rm65_with_ladle_visual_scoop.usda"
ROBOT_MOUNTED_LADLE_MESH_PRIM = "{ENV_REGEX_NS}/Robot/spoon_tip/ladle_visual/geometry/mesh"
# `spoon.usd` (and its cavity-counting SDF) is referenced below ladle_visual
# with this fixed translation in the real robot's spoon_tip frame.
MOUNTED_LADLE_CAVITY_OFFSET_M = (0.019, -0.011, -0.029)
MOUNTED_LADLE_VISUAL_ASSET = "source/isaaclab_assets/data/props/spoon_ladle/spoon.usd"
RM65_RENDER_VISUAL_ASSET = "source/isaaclab_assets/data/robots/rm65/configuration/rm65_with_spoon_base.usd"
RM65_ARM_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
# These are the moving USD prims that must agree with the articulation link
# transforms before an overview frame can claim to show the physical robot.
RM65_RENDER_LINK_NAMES = ("base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6", "spoon_tip")
# The original RM65 visual branches are instanceable references.  Referencing
# their pure-visual prototypes into a render-only sibling lets us drive the
# meshes from PhysX without authoring transforms onto articulation prims.
RM65_RENDER_LINK_REFERENCE_PATHS = {
    "base_link": "/visuals/base_link/base_link",
    "Link1": "/visuals/Link1/Link1",
    "Link2": "/visuals/Link2/Link2",
    "Link3": "/visuals/Link3/Link3",
    "Link4": "/visuals/Link4/Link4",
    "Link5": "/visuals/Link5/Link5",
    "Link6": "/visuals/Link6/Link6",
    "spoon_tip": "/visuals/spoon_tip",
}
# Keep these values in one place so camera fitting and projection diagnostics
# use exactly the same optical model as the configured Isaac Lab camera.
SCRIPTED_CAMERA_FOCAL_LENGTH_MM = 16.0
SCRIPTED_CAMERA_HORIZONTAL_APERTURE_MM = 24.0
SCRIPTED_CAMERA_SAFE_MARGIN = 0.06

# These are collision-free reference postures solved from the checked-in RM65
# URDF for the tuned bowl scene. The visualizer re-solves them against the
# live bowl pose before each run; they are seeds, not fixed world commands.
RM65_JOINT_IK_REFERENCE_DEG = {
    "entry": (-8.215706, -90.937529, 38.220325, -59.083737, 50.636744, -109.155264),
    "insert": (-8.215706, -115.720308, 49.333364, -51.065887, 58.506981, -122.910249),
    "sweep": (-7.673193, -105.400577, 26.660187, -46.184464, 66.308987, -133.751705),
    "lift_mid": (-7.673000, -84.999000, 14.673000, -49.299000, 60.643000, -126.793000),
    "lift": (-7.935000, -85.661000, 25.236000, -54.220000, 54.686000, -117.416000),
}
RM65_JOINT_LIMITS_RAD = (
    (-3.107, 3.107),
    (-2.269, 2.269),
    (-2.356, 2.356),
    (-3.107, 3.107),
    (-2.234, 2.234),
    (-6.283, 6.283),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a scripted RM65 scoop on the rigid-food task.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-IK-Residual-v0")
    parser.add_argument(
        "--robot-usd",
        type=str,
        default=ROBOT_MOUNTED_LADLE_USD,
        help="Stable RM65 USD with the visible ladle mounted below spoon_tip.",
    )
    parser.add_argument(
        "--tool-profile",
        type=str,
        default="cad",
        choices=("cad",),
        help="Link6-to-spoon_tip calibration used by the mounted-ladle robot USD.",
    )
    parser.add_argument(
        "--disable-legacy-tool-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable the original solid tool collider; rigid food contacts only the copied ladle SDF shell.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--steps",
        type=int,
        default=570,
        help="Simulation steps. The default covers the complete direct-IK scoop and its retention hold.",
    )
    parser.add_argument(
        "--approach-steps",
        type=int,
        default=90,
        help="Absolute-IK steps reserved for approaching the scripted scoop entry pose.",
    )
    parser.add_argument(
        "--insert-steps",
        type=int,
        default=75,
        help="Absolute-IK steps for descending into the rigid-food pile.",
    )
    parser.add_argument(
        "--sweep-steps",
        type=int,
        default=90,
        help="Absolute-IK steps for sweeping food into the spoon.",
    )
    parser.add_argument(
        "--lift-steps",
        type=int,
        default=270,
        help="Absolute-IK steps for the segmented turn-settle-retreat-and-lift sequence above the bowl rim.",
    )
    parser.add_argument(
        "--hold-steps",
        type=int,
        default=45,
        help="Absolute-IK steps holding the lifted pose for visible retention verification.",
    )
    parser.add_argument(
        "--collision-shell-mode",
        type=str,
        default="cavity_shell",
        choices=("cavity_shell", "mesh"),
        help=(
            "Collision shell for independent rigid grains: cavity_shell uses the watertight ladle cavity wall; "
            "mesh copies the mounted visual mesh for alignment/A-B diagnostics."
        ),
    )
    parser.add_argument(
        "--mesh-collision-mode",
        type=str,
        default="sdf",
        choices=("sdf", "triangle", "decomp", "convex"),
        help=(
            "PhysX approximation for the copied ladle mesh. Triangle mesh preserves the open thin-wall cavity "
            "when SDF cooking classifies it as a solid volume."
        ),
    )
    parser.add_argument(
        "--collision-shell-visible",
        dest="collision_shell_visible",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render the copied collision mesh for alignment diagnostics; normal runs show only the mounted ladle.",
    )
    parser.add_argument(
        "--physx-food-visuals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render rigid-food positions from the live PhysX view instead of stale USD body transforms.",
    )
    parser.add_argument(
        "--use-fabric",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use Fabric for this visual demo. Disabled by default so rendered rigid-body positions stay current.",
    )
    parser.add_argument(
        "--trajectory-mode",
        type=str,
        default="joint_ik",
        choices=("joint_ik", "direct_ik", "command"),
        help="Use calibrated global IK joint waypoints, differential IK, or the task command state machine.",
    )
    parser.add_argument(
        "--direct-ik-mode",
        type=str,
        default="position",
        choices=("position", "pose"),
        help="Use position-priority IK for the direct path, or constrain its full spoon-tip pose.",
    )
    parser.add_argument(
        "--direct-scoop-z",
        type=float,
        default=0.025,
        help="Scoop-plane height above the bowl origin in meters for direct_ik mode.",
    )
    parser.add_argument(
        "--max-terminal-pos-error",
        type=float,
        default=0.030,
        help="Maximum spoon-tip error at the lifted hold pose for scheduled trajectory acceptance.",
    )
    parser.add_argument(
        "--joint-entry-x",
        type=float,
        default=-0.035,
        help="Bowl-relative spoon-tip X coordinate for the joint-IK entry and insert pose in meters.",
    )
    parser.add_argument(
        "--joint-entry-y",
        type=float,
        default=-0.010,
        help="Bowl-relative spoon-tip Y coordinate for the joint-IK entry and insert pose in meters.",
    )
    parser.add_argument(
        "--joint-sweep-length",
        type=float,
        default=0.030,
        help="Forward bowl-relative sweep distance in meters for joint_ik mode.",
    )
    parser.add_argument(
        "--joint-lift-retreat",
        type=float,
        default=0.015,
        help="Backward retreat in meters during the final joint-IK lift to keep the pose reachable.",
    )
    parser.add_argument(
        "--joint-lift-carry-pitch-deg",
        type=float,
        default=25.0,
        help=(
            "Post-clear local-Y carry tilt in degrees. A positive value makes gravity's local-X component "
            "point toward the real ladle handle."
        ),
    )
    parser.add_argument(
        "--joint-lift-level-cavity",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After the ladle clears the bowl, level its cavity instead of retaining the handle-side carry tilt.",
    )
    parser.add_argument(
        "--joint-ik-max-solve-error",
        type=float,
        default=0.006,
        help="Maximum offline FK position residual in meters accepted for a joint_ik keypoint.",
    )
    parser.add_argument(
        "--joint-ik-runtime-max-delta-rad",
        type=float,
        default=0.12,
        help="Maximum per-step runtime DLS joint increment for the real spoon_tip pose loop.",
    )
    parser.add_argument(
        "--joint-ik-runtime-max-orientation-error",
        type=float,
        default=0.20,
        help="Maximum runtime spoon-tip orientation error reported by the joint_ik verifier.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-interval", type=int, default=1)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument(
        "--debug-physics",
        action="store_true",
        help="Print bowl-contact forces and joint tracking error for the scripted visual path.",
    )
    parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Record the overview viewport video; --no-video is accepted explicitly.",
    )
    parser.add_argument(
        "--video-length",
        type=int,
        default=None,
        help="Maximum recorded frames. Defaults to the requested simulation steps.",
    )
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument(
        "--keyframes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export initial, sweep, and lifted-retention RGB keyframes.",
    )
    parser.add_argument("--keyframes-dir", type=str, default=None, help="Directory for exported PNG keyframes.")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--lock-waypoint-idx", type=int, default=1)
    parser.add_argument(
        "--action-mode",
        type=str,
        default="pose_command",
        choices=("zero_residual", "pose_command"),
        help="Use zero residuals on the task's native IK-residual action, or override to absolute pose IK.",
    )
    parser.add_argument(
        "--path-mode",
        type=str,
        default="scripted_baseline",
        choices=("semantic_v1", "semantic", "scripted_baseline", "line", "arc", "inout", "insert_out"),
        help="Scoop path mode; scripted_baseline is the deterministic visual-demo default.",
    )
    parser.add_argument(
        "--ik-target",
        type=str,
        default="spoon_tip",
        choices=("link6_offset", "spoon_tip"),
        help="Differential IK target body. link6_offset matches the RM65 task default.",
    )
    parser.add_argument("--ik-dls-lambda", type=float, default=0.001)
    parser.add_argument("--wp-bottom-x", type=float, default=None)
    parser.add_argument("--wp-bottom-y", type=float, default=None)
    parser.add_argument("--wp-above-x", type=float, default=None)
    parser.add_argument("--wp-above-y", type=float, default=None)
    parser.add_argument("--sem-entry-height", type=float, default=None)
    parser.add_argument("--sem-entry-back", type=float, default=None)
    parser.add_argument("--sem-target-z", type=float, default=None)
    parser.add_argument("--sem-insert-depth", type=float, default=None)
    parser.add_argument("--sem-sweep-length", type=float, default=None)
    parser.add_argument("--sem-lift-height", type=float, default=None)
    parser.add_argument("--tilt-entry", type=float, default=None)
    parser.add_argument("--tilt-insert", type=float, default=None)
    parser.add_argument("--tilt-sweep", type=float, default=None)
    parser.add_argument("--tilt-lift", type=float, default=None)
    parser.add_argument("--phase-end-dist", type=float, default=None)
    parser.add_argument("--phase-dist-max", type=float, default=None)
    parser.add_argument("--phase0-min-progress", type=float, default=None)
    parser.add_argument("--insert-z-tol", type=float, default=None)
    parser.add_argument("--sweep-z-gate", type=float, default=None)
    parser.add_argument("--phase1-timeout-steps", type=int, default=None)
    parser.add_argument("--phase1-timeout-min-progress", type=float, default=None)
    parser.add_argument("--phase2-timeout-steps", type=int, default=None)
    parser.add_argument("--phase2-timeout-min-progress", type=float, default=None)
    parser.add_argument(
        "--min-captured-grains",
        type=int,
        default=1,
        help="Minimum number of rigid grains that must be observed in the spoon.",
    )
    parser.add_argument(
        "--capture-assist",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Record selected grains for debug output; it never changes their physical state.",
    )
    parser.add_argument(
        "--capture-start-sweep-progress",
        type=float,
        default=0.55,
        help="Scripted sweep progress after which debug grain IDs are recorded.",
    )
    parser.add_argument(
        "--capture-count",
        type=int,
        default=12,
        help="Maximum number of physically observed grain IDs kept for debug output.",
    )
    parser.add_argument(
        "--capture-min-observed-grains",
        type=int,
        default=4,
        help="Minimum observed grains in the scoop before debug tracking starts.",
    )
    parser.add_argument(
        "--min-sweep-progress",
        type=float,
        default=0.8,
        help="Minimum semantic sweep progress required for a successful visual scoop.",
    )
    parser.add_argument(
        "--min-lift-progress",
        type=float,
        default=1.0,
        help="Minimum semantic lift progress required for a successful visual scoop.",
    )
    parser.add_argument(
        "--require-success",
        action="store_true",
        help="Exit nonzero unless rigid grains are retained after the spoon clears the bowl rim.",
    )
    parser.add_argument(
        "--camera-eye",
        type=str,
        default=None,
        help=(
            "Optional camera eye as x,y,z in world coordinates. Defaults to a full RM65, ladle, and bowl "
            "view when --video is set."
        ),
    )
    parser.add_argument(
        "--camera-target",
        type=str,
        default=None,
        help=(
            "Optional camera target as x,y,z in world coordinates. Defaults to the live robot/bowl center "
            "when --video is set."
        ),
    )
    parser.add_argument(
        "--visual-usd-sync",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Force PhysX articulation transforms into USD when visual output is enabled. "
            "Disable only for non-rendering diagnostics."
        ),
    )
    return parser.parse_args()


def _parse_vec3(raw: str | None) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    vals = [x.strip() for x in str(raw).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {raw}")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _tool_frame_positions(uenv, food, spoon_tip_id: int) -> torch.Tensor:
    """Return live PhysX rigid-food centers expressed in the spoon-tip frame."""
    robot = uenv.scene["robot"]
    tool_pos = robot.data.body_pos_w[:, spoon_tip_id]
    tool_quat = robot.data.body_quat_w[:, spoon_tip_id]
    from isaaclab.utils import math as math_utils

    # Do not use ``food.data.object_pos_w`` here.  Teleport writes update that
    # cache before PhysX has advanced, which can make a failed carry look like
    # a successful one.  The root view is the simulation state used by render.
    transforms = food.root_physx_view.get_transforms().clone()
    food_pos_w = food.reshape_view_to_data(transforms)[..., :3]
    return math_utils.quat_apply_inverse(
        tool_quat.unsqueeze(1).expand(-1, food.num_objects, -1),
        food_pos_w - tool_pos.unsqueeze(1),
    )


def _spoon_box_mask(local_positions: torch.Tensor, spoon_box) -> torch.Tensor:
    """Select rigid grains currently inside a fallback spoon-local box."""
    x_min, x_max, y_half, z_min, z_max = (float(value) for value in spoon_box)
    return (
        (local_positions[..., 0] >= x_min)
        & (local_positions[..., 0] <= x_max)
        & (torch.abs(local_positions[..., 1]) <= y_half)
        & (local_positions[..., 2] >= z_min)
        & (local_positions[..., 2] <= z_max)
    )


def _script_cavity_sdf_box(uenv, fallback_box=None) -> dict[str, object]:
    """Return the exact cavity-SDF descriptor used for visual verification.

    The rigid-food config keeps tuple-shaped boxes for its reward functions,
    so the original descriptor is exposed as ``_food_cavity_sdf_box``.  The
    environment-variable reconstruction is a compatibility path for older
    configs and still uses the same values installed by ``_set_script_defaults``.
    """
    configured = getattr(uenv, "_food_cavity_sdf_box", None)
    cfg = getattr(uenv, "cfg", None)
    if not isinstance(configured, dict):
        configured = getattr(cfg, "_food_cavity_sdf_box", None) if cfg is not None else None
    if not isinstance(configured, dict):
        configured = getattr(cfg, "_food_spoon_box", None) if cfg is not None else None
    if isinstance(configured, dict) and str(configured.get("mode", "")).lower() == "cavity_sdf":
        return dict(configured)

    mode = os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "").strip().lower()
    if mode not in ("cavity_sdf", "sdf", "sdf_cavity", "cavity"):
        raise RuntimeError(
            "Rigid-food visual verification requires RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf; "
            f"got {mode or '<unset>'}."
        )
    fallback = fallback_box if isinstance(fallback_box, (tuple, list)) and len(fallback_box) == 5 else (
        -0.005,
        0.055,
        0.0175,
        -0.0125,
        0.0125,
    )
    try:
        threshold_margin = float(os.getenv("RM65_FOOD_CAVITY_SDF_MARGIN_M", ""))
    except ValueError:
        threshold_margin = 0.0
    if not os.getenv("RM65_FOOD_CAVITY_SDF_MARGIN_M", "").strip():
        if os.getenv("RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            threshold_margin = 0.5 * float(os.getenv("RM65_FOOD_PARTICLE_SPACING_M", "0.003"))
    return {
        "mode": "cavity_sdf",
        "sdf_path": os.getenv(
            "RM65_FOOD_CAVITY_SDF_PATH",
            "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
        ),
        "strict": os.getenv("RM65_FOOD_CAVITY_SDF_STRICT", "0").strip().lower()
        in ("1", "true", "yes", "on"),
        "threshold_start": float(os.getenv("RM65_FOOD_CAVITY_SDF_THRESH_START_M", "0.0")),
        "threshold_end": float(os.getenv("RM65_FOOD_CAVITY_SDF_THRESH_END_M", "0.0")),
        "threshold_ramp_steps": int(float(os.getenv("RM65_FOOD_CAVITY_SDF_THRESH_RAMP_STEPS", "0"))),
        "threshold_margin": threshold_margin,
        "fill_value": float(os.getenv("RM65_FOOD_CAVITY_SDF_FILL_VALUE", "1.0")),
        "offset": (
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[0]))),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[1]))),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[2]))),
        ),
        "rot_wxyz": (
            float(os.getenv("RM65_FOOD_CAVITY_SDF_ROT_W", "1.0")),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_ROT_X", "0.0")),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_ROT_Y", "0.0")),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_ROT_Z", "0.0")),
        ),
        "fallback": tuple(float(value) for value in fallback),
    }


def _spoon_inside_mask(uenv, local_positions: torch.Tensor, spoon_box) -> torch.Tensor:
    """Classify tool-local positions using the configured cavity SDF or box."""
    if isinstance(spoon_box, dict) and spoon_box.get("mode") == "cavity_sdf":
        from isaaclab.utils import math as math_utils
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

        cavity_sdf = food_particles._ensure_cavity_sdf_cache(uenv, spoon_box)
        if cavity_sdf is None:
            raise RuntimeError("The required robot-mounted ladle cavity SDF could not be loaded.")
        grid, origin, voxel_size = cavity_sdf
        query = local_positions.reshape(-1, 3)
        offset = torch.as_tensor(
            spoon_box.get("offset", (0.0, 0.0, 0.0)), device=query.device, dtype=query.dtype
        )
        query = query - offset.view(1, 3)
        rotation = torch.as_tensor(
            spoon_box.get("rot_wxyz", (1.0, 0.0, 0.0, 0.0)), device=query.device, dtype=query.dtype
        ).view(1, 4)
        rotation = rotation / torch.linalg.vector_norm(rotation, dim=-1, keepdim=True).clamp_min(1.0e-9)
        if not (float(rotation[0, 0]) == 1.0 and float(torch.abs(rotation[0, 1:]).sum()) == 0.0):
            query = math_utils.quat_apply(rotation.expand(query.shape[0], -1), query)
        sdf_values = food_particles._trilinear_sample_sdf(
            grid, origin, voxel_size, query, fill_value=float(spoon_box.get("fill_value", 1.0))
        )
        threshold = food_particles._sdf_threshold_from_cfg(uenv, spoon_box)
        return (sdf_values <= threshold).view(*local_positions.shape[:-1])
    return _spoon_box_mask(local_positions, spoon_box)


def _physical_rigid_stats(uenv, food, spoon_tip_id: int, spoon_box) -> tuple[float, int]:
    """Measure rigid grains against the actual cavity SDF from live PhysX poses."""
    local_positions = _tool_frame_positions(uenv, food, spoon_tip_id)
    inside = _spoon_inside_mask(uenv, local_positions, spoon_box)
    count = int(inside[0].sum().item())
    return float(count / max(int(food.num_objects), 1)), count


def _robot_mounted_mesh_shell_summary(uenv) -> dict[str, object]:
    """Inspect the active ladle collision shell and its mounted visual source."""
    result: dict[str, object] = {
        "registered": False,
        "source_mesh_path": "",
        "proxy_mesh_path": "",
        "geometry_identical": False,
        "source_visible": False,
        "source_visibility_diagnostics": {},
        "proxy_visible": True,
        "source_collision_enabled": True,
        "proxy_collision_enabled": False,
        "proxy_collision_mode": "",
        "proxy_requested_collision_mode": "",
        "shell_kind": "",
        "watertight_shell": False,
        "proxy_has_mesh_collision_api": False,
        "proxy_has_physx_sdf_mesh_collision_api": False,
        "proxy_physics_material_path": "",
        "proxy_physics_material_exists": False,
        "proxy_physics_material_bound": False,
        "proxy_physics_static_friction": None,
        "proxy_physics_dynamic_friction": None,
        "proxy_physics_friction_combine_mode": "",
        "proxy_follow": {},
        "legacy_proxy_prims_present": True,
        "legacy_proxy_paths": [],
        "unexpected_proxy_collision_paths": [],
        "old_tool_collision_paths": [],
        "setup": {},
    }
    try:
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        env_root = str(uenv.scene.env_prim_paths[0])
        follow_status = getattr(uenv, "_spoon_particle_proxy_follow_status", None)
        if isinstance(follow_status, dict):
            # Keep the live dictionary so callback_ticks/write_count are
            # current when the final metrics JSON is emitted.
            result["proxy_follow"] = follow_status
        shells = getattr(uenv, "_spoon_proxy_mesh_shells", None)
        shell_setup = dict(shells[0]) if isinstance(shells, dict) and isinstance(shells.get(0), dict) else {}
        source_path = str(
            shell_setup.get("source_mesh_path")
            or ROBOT_MOUNTED_LADLE_MESH_PRIM.replace("{ENV_REGEX_NS}", env_root)
        )
        proxy_path = str(shell_setup.get("proxy_mesh_path") or "")
        source = stage.GetPrimAtPath(source_path)
        proxy = stage.GetPrimAtPath(proxy_path) if proxy_path else None
        result["source_mesh_path"] = source_path
        result["proxy_mesh_path"] = proxy_path

        def _mesh_data(prim):
            if not (prim and prim.IsValid() and prim.IsA(UsdGeom.Mesh)):
                return None
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get() or []
            counts = mesh.GetFaceVertexCountsAttr().Get() or []
            indices = mesh.GetFaceVertexIndicesAttr().Get() or []
            return points, counts, indices

        def _is_visible(prim) -> bool:
            if not (prim and prim.IsValid()):
                return False
            try:
                return str(UsdGeom.Imageable(prim).ComputeVisibility()) != "invisible"
            except Exception:
                return False

        source_data = _mesh_data(source)
        proxy_data = _mesh_data(proxy)
        result["registered"] = source_data is not None and proxy_data is not None
        if source_data is not None and proxy_data is not None:
            source_points, source_counts, source_indices = source_data
            proxy_points, proxy_counts, proxy_indices = proxy_data
            points_equal = len(source_points) == len(proxy_points) and all(
                tuple(float(v) for v in a) == tuple(float(v) for v in b)
                for a, b in zip(source_points, proxy_points, strict=True)
            )
            result["geometry_identical"] = bool(
                points_equal
                and list(source_counts) == list(proxy_counts)
                and list(source_indices) == list(proxy_indices)
            )
            result["source_point_count"] = len(source_points)
            result["proxy_point_count"] = len(proxy_points)
            result["source_face_count"] = len(source_counts)
            result["proxy_face_count"] = len(proxy_counts)
        result["source_visible"] = _is_visible(source)
        result["proxy_visible"] = _is_visible(proxy)

        # Visibility on the leaf mesh alone is not sufficient for a USD
        # reference: an ancestor can still hide the whole branch, and a
        # render-purpose mismatch can make a valid mesh disappear from the
        # camera while ComputeVisibility() reports it as visible.  Record the
        # live hierarchy and world-space bounds so the captured frame can be
        # diagnosed without guessing from the camera image.
        try:
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                useExtentsHint=True,
            )
            ancestor_info = []
            prim = source
            while prim and prim.IsValid():
                imageable = UsdGeom.Imageable(prim)
                world = cache.GetLocalToWorldTransform(prim)
                translation = world.ExtractTranslation()
                purpose_attr = imageable.GetPurposeAttr() if imageable else None
                visibility_attr = imageable.GetVisibilityAttr() if imageable else None
                ancestor_info.append(
                    {
                        "path": str(prim.GetPath()),
                        "type": str(prim.GetTypeName()),
                        "visibility": str(visibility_attr.Get() if visibility_attr else ""),
                        "computed_visibility": str(imageable.ComputeVisibility() if imageable else ""),
                        "purpose": str(purpose_attr.Get() if purpose_attr else ""),
                        "world_translation_m": [
                            float(translation[0]),
                            float(translation[1]),
                            float(translation[2]),
                        ],
                    }
                )
                if str(prim.GetPath()) == env_root:
                    break
                prim = prim.GetParent()

            source_mesh = UsdGeom.Mesh(source) if source and source.IsA(UsdGeom.Mesh) else None
            local_extent = source_mesh.GetExtentAttr().Get() if source_mesh is not None else None
            world_bound = bbox_cache.ComputeWorldBound(source) if source and source.IsValid() else None
            world_range = world_bound.ComputeAlignedRange() if world_bound is not None else None
            diag = {
                "ancestor_chain": ancestor_info,
                "is_mesh": bool(source_mesh is not None),
                "local_extent_m": [
                    [float(v) for v in local_extent[0]],
                    [float(v) for v in local_extent[1]],
                ]
                if local_extent and len(local_extent) >= 2
                else None,
                "world_bounds_m": [
                    [float(v) for v in world_range.GetMin()],
                    [float(v) for v in world_range.GetMax()],
                ]
                if world_range is not None
                else None,
                "world_translation_m": ancestor_info[0]["world_translation_m"] if ancestor_info else None,
            }
            result["source_visibility_diagnostics"] = diag
            if ancestor_info:
                leaf = ancestor_info[0]
                bounds = diag.get("world_bounds_m")
                print(
                    "[ScriptedRigid][AuthoredSourceVisual] "
                    f"source={source_path} vis={leaf['computed_visibility']} purpose={leaf['purpose']} "
                    f"world_t={tuple(round(float(v), 4) for v in leaf['world_translation_m'])} "
                    f"bounds={bounds}",
                    flush=True,
                )
        except Exception as exc:
            result["source_visibility_diagnostics"] = {"error": f"{type(exc).__name__}: {exc}"}

        def _attr(prim, name: str):
            attr = prim.GetAttribute(name) if prim and prim.IsValid() else None
            return attr.Get() if attr and attr.IsValid() else None

        result["source_collision_enabled"] = bool(_attr(source, "physics:collisionEnabled"))
        result["proxy_collision_enabled"] = bool(_attr(proxy, "physics:collisionEnabled"))
        result["proxy_collision_mode"] = str(_attr(proxy, "physics:approximation") or "")
        result["proxy_has_mesh_collision_api"] = bool(
            proxy and proxy.IsValid() and proxy.HasAPI(UsdPhysics.MeshCollisionAPI)
        )
        result["proxy_has_physx_sdf_mesh_collision_api"] = bool(
            proxy and proxy.IsValid() and proxy.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)
        )
        material_path = str(shell_setup.get("physics_material_path") or "")
        material = stage.GetPrimAtPath(material_path) if material_path else None
        result["proxy_physics_material_path"] = material_path
        result["proxy_physics_material_exists"] = bool(material and material.IsValid())
        if material and material.IsValid():
            result["proxy_physics_static_friction"] = _attr(material, "physics:staticFriction")
            result["proxy_physics_dynamic_friction"] = _attr(material, "physics:dynamicFriction")
            result["proxy_physics_friction_combine_mode"] = str(
                _attr(material, "physxMaterial:frictionCombineMode") or ""
            )
        try:
            if proxy and proxy.IsValid() and material and material.IsValid():
                # The material is deliberately authored on this copied mesh,
                # with the ``physics`` purpose.  Inspect that direct relation
                # instead of the default rendering-purpose relationship.
                direct_targets = UsdShade.MaterialBindingAPI(proxy).GetDirectBindingRel("physics").GetTargets() or []
                result["proxy_physics_material_bound"] = material_path in {
                    str(target) for target in direct_targets
                }
        except Exception:
            result["proxy_physics_material_bound"] = False

        # A copied mesh shell must not silently regress to the old cuboid tray.
        # Check any proxy descendants named like the historical tray walls/floor/lid.
        legacy_names = {"visualscoop", "floor", "wallleft", "wallright", "wallback", "frontlip", "lid"}
        legacy_paths = []
        proxy_root = stage.GetPrimAtPath(f"{env_root}/SpoonParticleProxy")
        if proxy_root and proxy_root.IsValid():
            for prim in Usd.PrimRange(proxy_root):
                if prim.GetName().lower() in legacy_names:
                    legacy_paths.append(str(prim.GetPath()))
        result["legacy_proxy_paths"] = sorted(set(legacy_paths))
        result["legacy_proxy_prims_present"] = bool(result["legacy_proxy_paths"])

        # The proxy root itself is a collision-disabled kinematic anchor. Its
        # only enabled collision shape may be the registered ladle shell. This
        # catches a renamed tray, helper primitive, or a second mesh that would
        # otherwise make a successful scoop physically ambiguous.
        unexpected_proxy_collision_paths = []
        if proxy_root and proxy_root.IsValid():
            for prim in Usd.PrimRange(proxy_root):
                try:
                    collision_enabled = bool(_attr(prim, "physics:collisionEnabled"))
                    is_expected_mesh = str(prim.GetPath()) == proxy_path and prim.IsA(UsdGeom.Mesh)
                    if prim.HasAPI(UsdPhysics.CollisionAPI) and collision_enabled and not is_expected_mesh:
                        unexpected_proxy_collision_paths.append(str(prim.GetPath()))
                except Exception:
                    continue
        result["unexpected_proxy_collision_paths"] = sorted(set(unexpected_proxy_collision_paths))

        # The visible mounted tool must not retain an active inherited convex
        # collider. Only the invisible registered shell may contact grains.
        old_tool_collision_paths = []
        for tool_name in ("Link6", "ee_tool", "spoon", "spoon_tip"):
            tool_prim = stage.GetPrimAtPath(f"{env_root}/Robot/{tool_name}")
            if not (tool_prim and tool_prim.IsValid()):
                continue
            for prim in Usd.PrimRange(tool_prim):
                try:
                    if prim.HasAPI(UsdPhysics.CollisionAPI) and bool(_attr(prim, "physics:collisionEnabled")):
                        old_tool_collision_paths.append(str(prim.GetPath()))
                except Exception:
                    continue
        result["old_tool_collision_paths"] = sorted(set(old_tool_collision_paths))
        result["setup"] = shell_setup
        result["proxy_requested_collision_mode"] = str(shell_setup.get("collision_mode") or "")
        result["shell_kind"] = str(shell_setup.get("shell_kind") or "")
        result["watertight_shell"] = bool(shell_setup.get("watertight_shell", False))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _hide_mounted_ladle_source_visual(
    uenv,
    visual_state: dict[str, object] | None,
) -> dict[str, object]:
    """Keep the authored ladle branch out of Hydra after the render copy exists.

    The source mesh is intentionally retained in the stage because the
    collision-shell setup and diagnostics refer to it.  It must nevertheless
    be explicitly invisible: an inherited visibility opinion can be reopened
    by a reset or by an instanceable reference, leaving two ladles in the
    recorded frame.  The render-only bridge is the sole visible representation.
    """
    if not isinstance(visual_state, dict):
        return {}
    try:
        from pxr import Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        source_paths = list(visual_state.get("source_visual_paths", []))
        source_mesh_paths = list(visual_state.get("source_mesh_paths", []))
        hidden_count = 0
        errors: list[str] = []
        verified_paths: list[str] = []
        for path in source_paths:
            prim = stage.GetPrimAtPath(str(path))
            if not (prim and prim.IsValid()):
                errors.append(f"missing source visual: {path}")
                continue
            try:
                if prim.IsInstanceable():
                    prim.SetInstanceable(False)
            except Exception as exc:
                errors.append(f"{path}: instanceable: {type(exc).__name__}: {exc}")
            try:
                imageable = UsdGeom.Imageable(prim)
                imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                if str(imageable.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                    hidden_count += 1
                    verified_paths.append(str(path))
            except Exception as exc:
                errors.append(f"{path}: visibility: {type(exc).__name__}: {exc}")
        # Author the leaf opinion too.  This protects against a referenced
        # child with its own visibility opinion overriding the root branch.
        for path in source_mesh_paths:
            prim = stage.GetPrimAtPath(str(path))
            if not (prim and prim.IsValid()):
                errors.append(f"missing source mesh: {path}")
                continue
            try:
                imageable = UsdGeom.Imageable(prim)
                imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            except Exception as exc:
                errors.append(f"{path}: leaf visibility: {type(exc).__name__}: {exc}")
            for descendant in Usd.PrimRange(prim):
                if not descendant.IsA(UsdGeom.Gprim):
                    continue
                try:
                    UsdGeom.Imageable(descendant).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                except Exception as exc:
                    errors.append(f"{descendant.GetPath()}: descendant visibility: {type(exc).__name__}: {exc}")
        visual_state["source_hidden_final_count"] = int(hidden_count)
        visual_state["source_hidden_verified"] = bool(
            len(source_paths) == hidden_count and not errors
        )
        visual_state["source_hidden_paths"] = verified_paths
        visual_state["source_visibility_errors"] = errors
        return {
            "hidden_count": int(hidden_count),
            "verified": bool(visual_state["source_hidden_verified"]),
            "errors": errors,
        }
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        visual_state["source_hidden_final_count"] = 0
        visual_state["source_hidden_verified"] = False
        visual_state["source_visibility_errors"] = [message]
        return {"hidden_count": 0, "verified": False, "errors": [message]}


def _ensure_mounted_ladle_renderable(uenv, spoon_tip_id: int | None = None) -> dict[str, object]:
    """Create a render-only ladle copy whose root follows live PhysX state.

    The authored ladle is below the articulation's ``spoon_tip`` prim, but
    that USD branch can retain its spawn-time transform when Fabric/PhysX owns
    the articulation pose.  Keeping the source branch for collision-shell
    registration and rendering a separate reference avoids writing transforms
    back onto a physics articulation.  The copy uses the exact same
    ``spoon.usd`` asset and is updated by :func:`_sync_mounted_ladle_visual`.
    """
    result: dict[str, object] = {
        "source_mesh_path": "",
        "bridge_root_paths": [],
        "bridge_mesh_paths": [],
        "bridge_parent_paths": [],
        "bridge_parent_is_robot_visual_bridge": False,
        "bridge_parent_child_valid": False,
        "bridge_parent_prims": [],
        "bridge_root_prims": [],
        "collision_proxy_mesh_paths": [],
        "collision_proxy_root_paths": [],
        "visual_mount_local_matrices": [],
        "bridge_attached_to_robot": False,
        "renderable": False,
        "bridge_visible": False,
        "bridge_mesh_visibility_verified_count": 0,
        "bridge_mesh_purpose_verified_count": 0,
        "material_path": "",
        "asset_path": "",
        "source_hidden_final_count": 0,
        "source_hidden_verified": False,
        "source_hidden_paths": [],
        "source_visibility_errors": [],
        "collision_proxy_local_matrices": [],
        "collision_alignment_ready": False,
        "collision_alignment_stable": False,
        "collision_alignment_pending": True,
        "collision_alignment_sample_count": 0,
    }
    try:
        from pxr import Gf, Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        env_roots = [str(path) for path in uenv.scene.env_prim_paths]
        if not env_roots:
            result["error"] = "environment prim paths are unavailable"
            return result
        asset_path = (ROOT / MOUNTED_LADLE_VISUAL_ASSET).resolve()
        result["asset_path"] = str(asset_path)
        if not asset_path.is_file():
            result["error"] = f"mounted ladle visual asset is missing: {asset_path}"
            return result

        material_cfg = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.92, 0.28, 0.045),
            roughness=0.42,
            metallic=0.05,
        )
        bridge_roots = []
        bridge_mesh_paths = []
        bridge_parent_paths = []
        bridge_parent_prims = []
        bridge_root_prims = []
        bridge_transform_attrs = []
        source_mesh_paths = []
        source_visual_paths = []
        bridge_visual_paths = []
        bridge_mesh_paths_by_env = []
        material_paths = []
        collision_proxy_mesh_paths = []
        collision_proxy_root_paths = []
        visual_mount_local_matrices = []
        shell_registry = getattr(uenv, "_spoon_proxy_mesh_shells", {})
        source_xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def _matrix_rows(matrix: Gf.Matrix4d) -> list[list[float]]:
            return [[float(matrix[row][column]) for column in range(4)] for row in range(4)]

        for env_id, env_root in enumerate(env_roots):
            source_path = ROBOT_MOUNTED_LADLE_MESH_PRIM.replace("{ENV_REGEX_NS}", env_root)
            source_mesh_paths.append(source_path)
            source = stage.GetPrimAtPath(source_path)
            if not (source and source.IsValid() and source.IsA(UsdGeom.Mesh)):
                raise RuntimeError(f"mounted ladle mesh prim is missing: {source_path}")
            source_geom = source.GetParent()
            source_visual = source_geom.GetParent() if source_geom and source_geom.IsValid() else None
            if not (source_visual and source_visual.IsValid()):
                raise RuntimeError(f"mounted ladle visual root is missing above: {source_path}")
            source_visual_paths.append(str(source_visual.GetPath()))
            shell_setup = (
                shell_registry.get(len(collision_proxy_mesh_paths), {})
                if isinstance(shell_registry, dict)
                else {}
            )
            collision_proxy_mesh_paths.append(str(shell_setup.get("proxy_mesh_path") or ""))
            collision_proxy_root_paths.append(
                str(shell_setup.get("proxy_root_path") or f"{env_root}/SpoonParticleProxy")
            )

            # Keep the stale articulation branch out of the render.  Hide the
            # complete authored visual root, not only its leaf mesh: the
            # mounted robot asset may contain additional render descendants
            # below the geometry node. Physics and collision APIs remain
            # untouched for the shell diagnostics.
            # Set an authored invisible opinion rather than relying on the
            # inherited state.  Some robot assets reopen instanceable visual
            # branches during reset unless the branch is made non-instanceable
            # first.
            try:
                if source_visual.IsInstanceable():
                    source_visual.SetInstanceable(False)
            except Exception:
                pass
            UsdGeom.Imageable(source_visual).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdGeom.Imageable(source).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)

            # Prefer the render-only spoon_tip copy when it exists.  This makes
            # the ladle a literal child of the visible arm chain; the physical
            # spoon_tip remains recorded separately for collision diagnostics.
            robot_visual_bridge = getattr(uenv, "_scripted_robot_visual_bridge", None)
            visual_link_paths = (
                robot_visual_bridge.get("link_root_paths_by_env", [])
                if isinstance(robot_visual_bridge, dict)
                else []
            )
            if not isinstance(robot_visual_bridge, dict) or not robot_visual_bridge.get("renderable"):
                raise RuntimeError(
                    "the mounted ladle requires the render-only RM65 bridge; "
                    "refusing to attach it to a stale articulation visual"
                )
            visual_link_paths = visual_link_paths[env_id] if env_id < len(visual_link_paths) else {}
            spoon_tip_path = str(visual_link_paths.get("spoon_tip") or "")
            if not spoon_tip_path:
                raise RuntimeError(f"render bridge has no spoon_tip path for environment {env_id}")
            expected_spoon_tip_prefix = f"{env_root}/RobotVisualBridge/"
            if not spoon_tip_path.startswith(expected_spoon_tip_prefix):
                raise RuntimeError(
                    "mounted ladle must attach to the render-only arm bridge; "
                    f"got spoon_tip parent path {spoon_tip_path!r}"
                )
            spoon_tip_prim = stage.GetPrimAtPath(spoon_tip_path)
            if not (spoon_tip_prim and spoon_tip_prim.IsValid()):
                raise RuntimeError(f"spoon_tip prim is missing: {spoon_tip_path}")
            bridge_path = f"{spoon_tip_path}/MountedLadleVisualBridge"
            bridge = UsdGeom.Xform.Define(stage, bridge_path).GetPrim()
            if str(bridge.GetParent().GetPath()) != spoon_tip_path:
                raise RuntimeError(
                    f"mounted ladle bridge is not parented by spoon_tip: {bridge_path}"
                )
            bridge_imageable = UsdGeom.Imageable(bridge)
            bridge_imageable.MakeVisible()
            bridge_imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
            bridge_xform = UsdGeom.Xformable(bridge)
            # Keep one matrix op on the bridge root.  The root is a child of
            # spoon_tip, so this op stores only the correction from the
            # renderer's current parent pose to the live PhysX pose.  Writing
            # the world pose here would apply the spoon_tip transform twice.
            bridge_xform.ClearXformOpOrder()
            bridge_transform = bridge_xform.AddTransformOp().GetAttr()
            bridge_transform.Set(Gf.Matrix4d(1.0))

            visual_path = f"{bridge_path}/Ladle"
            visual = UsdGeom.Xform.Define(stage, visual_path).GetPrim()
            references = visual.GetReferences()
            references.ClearReferences()
            references.AddReference(str(asset_path), "/Spoon")
            visual_xform = UsdGeom.Xformable(visual)
            # Copy the complete source visual local matrix, including any
            # authored rotation/scale. The constant offset is only a fallback
            # for stages whose source transform cannot be evaluated.
            visual_xform.ClearXformOpOrder()
            source_mount_matrix = Gf.Matrix4d(1.0)
            try:
                source_parent = source_visual.GetParent()
                if not (source_parent and source_parent.IsValid()):
                    raise RuntimeError("source visual parent is invalid")
                source_world = source_xform_cache.GetLocalToWorldTransform(source_visual)
                source_parent_world = source_xform_cache.GetLocalToWorldTransform(source_parent)
                source_mount_matrix = source_world * source_parent_world.GetInverse()
            except Exception as exc:
                result.setdefault("mount_warnings", []).append(
                    f"{env_root}: {type(exc).__name__}: {exc}"
                )
                source_mount_matrix = Gf.Matrix4d(1.0)
                source_mount_matrix.SetTranslate(
                    Gf.Vec3d(*[float(v) for v in MOUNTED_LADLE_CAVITY_OFFSET_M])
                )
            visual_xform.AddTransformOp().Set(source_mount_matrix)
            visual_mount_local_matrices.append(_matrix_rows(source_mount_matrix))

            # Referenced descendants are available immediately in the stage;
            # make every mesh renderable and give it a high-contrast material.
            material_path = f"{env_root}/MountedLadleVisualMaterial"
            try:
                if not stage.GetPrimAtPath(material_path).IsValid():
                    material_cfg.func(material_path, material_cfg)
            except Exception as exc:
                result.setdefault("material_warnings", []).append(f"{env_root}: {type(exc).__name__}: {exc}")
            material_paths.append(material_path)
            found_mesh = False
            env_bridge_mesh_paths = []
            for prim in Usd.PrimRange(visual):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                found_mesh = True
                imageable = UsdGeom.Imageable(prim)
                imageable.MakeVisible()
                imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
                if str(imageable.ComputeVisibility()) != str(UsdGeom.Tokens.invisible):
                    result["bridge_mesh_visibility_verified_count"] = int(
                        result["bridge_mesh_visibility_verified_count"]
                    ) + 1
                if str(imageable.GetPurposeAttr().Get()) == str(UsdGeom.Tokens.render):
                    result["bridge_mesh_purpose_verified_count"] = int(
                        result["bridge_mesh_purpose_verified_count"]
                    ) + 1
                mesh = UsdGeom.Mesh(prim)
                mesh.CreateDoubleSidedAttr().Set(True)
                mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.92, 0.28, 0.045)])
                mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([1.0])
                try:
                    sim_utils.bind_visual_material(str(prim.GetPath()), material_path, stage=stage)
                except Exception:
                    # Display color remains a valid fallback when a referenced
                    # mesh does not accept a late material relationship.
                    pass
                bridge_mesh_paths.append(str(prim.GetPath()))
                env_bridge_mesh_paths.append(str(prim.GetPath()))
                # The bridge root is the only transform written at runtime.
                parent = prim
                while parent and parent.IsValid() and str(parent.GetPath()) != bridge_path:
                    parent_imageable = UsdGeom.Imageable(parent)
                    parent_imageable.MakeVisible()
                    parent_imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
                    parent = parent.GetParent()
            if not found_mesh:
                raise RuntimeError(f"mounted ladle asset has no mesh descendants: {visual_path}")

            bridge_roots.append(bridge_path)
            bridge_visual_paths.append(visual_path)
            bridge_mesh_paths_by_env.append(env_bridge_mesh_paths)
            bridge_parent_paths.append(spoon_tip_path)
            bridge_transform_attrs.append(bridge_transform)
            bridge_parent_prims.append(spoon_tip_prim)
            bridge_root_prims.append(bridge)

        result.update(
            {
                "source_mesh_path": source_mesh_paths[0],
                "source_mesh_paths": source_mesh_paths,
                "source_visual_paths": source_visual_paths,
                "bridge_root_paths": bridge_roots,
                "bridge_visual_paths": bridge_visual_paths,
                "bridge_mesh_paths": bridge_mesh_paths,
                "bridge_mesh_count": len(bridge_mesh_paths),
                "bridge_parent_paths": bridge_parent_paths,
                "bridge_parent_is_robot_visual_bridge": all(
                    str(parent).startswith(f"{env_root}/RobotVisualBridge/")
                    for parent, env_root in zip(bridge_parent_paths, env_roots, strict=True)
                ),
                "collision_proxy_mesh_paths": collision_proxy_mesh_paths,
                "collision_proxy_root_paths": collision_proxy_root_paths,
                "visual_mount_local_matrices": visual_mount_local_matrices,
                "bridge_parent_child_valid": all(
                    str(root.GetParent().GetPath()) == str(parent.GetPath())
                    for root, parent in zip(bridge_root_prims, bridge_parent_prims, strict=True)
                ),
                "bridge_parent_prims": bridge_parent_prims,
                "bridge_root_prims": bridge_root_prims,
                "bridge_attached_to_robot": True,
                "bridge_transform_attrs": bridge_transform_attrs,
                "bridge_mesh_paths_by_env": bridge_mesh_paths_by_env,
                "source_hidden": len(source_mesh_paths),
                "bridge_visible": bool(bridge_mesh_paths),
                "material_path": material_paths[0] if material_paths else "",
                "material_paths": material_paths,
                "renderable": bool(bridge_mesh_paths),
            }
        )
        _hide_mounted_ladle_source_visual(uenv, result)
        if spoon_tip_id is not None:
            result["spoon_tip_id"] = int(spoon_tip_id)
        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def _sync_mounted_ladle_visual(uenv, visual_state: dict[str, object] | None, spoon_tip_id: int) -> None:
    """Align the render bridge to the live ``spoon_tip`` without double transforms.

    ``MountedLadleVisualBridge`` is a child of the articulated ``spoon_tip``
    prim.  USD uses row-vector composition (``T_world = T_local *
    T_parent``), so its local matrix has to be ``T_physx *
    inv(T_parent_usd)`` rather than the PhysX world pose itself.  This keeps
    the visual ladle attached to the robot while accommodating Isaac
    Sim/Fabric stages whose authored USD articulation transforms lag behind
    PhysX.
    """
    if not visual_state or not visual_state.get("renderable"):
        return
    try:
        from pxr import Gf, Usd, UsdGeom
        import isaaclab.sim as sim_utils

        robot = uenv.scene["robot"]
        positions_w = robot.data.body_pos_w[:, int(spoon_tip_id)]
        quaternions_w = robot.data.body_quat_w[:, int(spoon_tip_id)]
        # During a post-physics callback the articulation data cache can still
        # reflect the previous environment update. Prefer the live PhysX link
        # transform when available, while retaining robot.data for older Isaac
        # Lab builds that do not expose the tensor view.
        try:
            sim_view = getattr(getattr(uenv, "sim", None), "physics_sim_view", None)
            if sim_view is not None and hasattr(sim_view, "update_articulations_kinematic"):
                sim_view.update_articulations_kinematic()
            live_poses = robot.root_physx_view.get_link_transforms().clone()
            if torch.is_tensor(live_poses) and live_poses.ndim == 3:
                positions_w = live_poses[:, int(spoon_tip_id), 0:3]
                quat_xyzw = live_poses[:, int(spoon_tip_id), 3:7]
                quaternions_w = torch.stack(
                    (quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]),
                    dim=-1,
                )
        except Exception:
            pass

        parent_prims = visual_state.get("bridge_parent_prims", [])
        root_prims = visual_state.get("bridge_root_prims", [])
        transform_attrs = visual_state.get("bridge_transform_attrs", [])
        if not (parent_prims and root_prims and transform_attrs):
            raise RuntimeError("mounted ladle bridge transform handles are incomplete")

        stage = sim_utils.get_current_stage()
        source_mesh_paths = list(visual_state.get("source_mesh_paths", []))
        source_visual_paths = list(visual_state.get("source_visual_paths", []))
        bridge_visual_paths = list(visual_state.get("bridge_visual_paths", []))
        mesh_paths_by_env = list(visual_state.get("bridge_mesh_paths_by_env", []))
        collision_proxy_mesh_paths = list(visual_state.get("collision_proxy_mesh_paths", []))
        collision_proxy_root_paths = list(visual_state.get("collision_proxy_root_paths", []))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        # Re-assert this on every post-physics tick. Reset and reference
        # composition can reopen a child visibility opinion after the bridge
        # was created, which would render a second, stale ladle.
        _hide_mounted_ladle_source_visual(uenv, visual_state)

        proxy_asset = None
        proxy_root_positions = None
        proxy_root_quaternions = None
        proxy_pose_source = ""
        try:
            proxy_asset = uenv.scene["spoon_particle_proxy"]
            # The asset data buffers are updated by ``scene.update`` and can
            # still contain the proxy spawn pose during reset/startup. Read
            # the PhysX view first so the first-frame alignment check uses the
            # same pose that the collision engine is using.
            proxy_transforms = proxy_asset.root_physx_view.get_transforms().clone()
            if torch.is_tensor(proxy_transforms) and proxy_transforms.ndim == 2 and proxy_transforms.shape[-1] >= 7:
                proxy_root_positions = proxy_transforms[:, 0:3]
                quat_xyzw = proxy_transforms[:, 3:7]
                proxy_root_quaternions = torch.stack(
                    (quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]),
                    dim=-1,
                )
                proxy_pose_source = "physx"
            else:
                proxy_root_positions = proxy_asset.data.root_pos_w
                proxy_root_quaternions = proxy_asset.data.root_quat_w
                proxy_pose_source = "asset_data"
        except Exception:
            try:
                if proxy_asset is not None:
                    proxy_root_positions = proxy_asset.data.root_pos_w
                    proxy_root_quaternions = proxy_asset.data.root_quat_w
                    proxy_pose_source = "asset_data"
            except Exception:
                proxy_asset = None

        def _pose_matrix(position, quaternion) -> Gf.Matrix4d:
            quat = Gf.Quatd(
                float(quaternion[0]),
                Gf.Vec3d(float(quaternion[1]), float(quaternion[2]), float(quaternion[3])),
            )
            return Gf.Matrix4d(
                Gf.Matrix3d().SetRotate(quat),
                Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])),
            )

        def _matrix_error(actual: Gf.Matrix4d, expected: Gf.Matrix4d) -> tuple[float, float]:
            delta = (actual * expected.GetInverse()).GetOrthonormalized()
            translation = delta.ExtractTranslation()
            quat = delta.ExtractRotationQuat()
            real = max(-1.0, min(1.0, abs(float(quat.GetReal()))))
            return float(translation.GetLength()), float(2.0 * math.acos(real))

        position_errors = []
        orientation_errors = []
        source_alignment_errors = []
        source_alignment_orientation_errors = []
        source_mesh_alignment_errors = []
        source_mesh_alignment_orientation_errors = []
        collision_alignment_errors = []
        collision_alignment_orientation_errors = []
        corrections = []
        correction_matrices = []
        source_visual_local_matrices = []
        bridge_visual_local_matrices = []
        source_local_matrices = []
        bridge_local_matrices = []
        bridge_world_poses = []
        parent_world_poses = []
        collision_proxy_local_matrices_native = visual_state.get(
            "_collision_proxy_local_matrices_native"
        )
        if not isinstance(collision_proxy_local_matrices_native, list) or len(
            collision_proxy_local_matrices_native
        ) != len(collision_proxy_mesh_paths):
            collision_proxy_local_matrices_native = [None] * len(collision_proxy_mesh_paths)
            visual_state["_collision_proxy_local_matrices_native"] = collision_proxy_local_matrices_native
        collision_proxy_local_candidates_native = visual_state.get(
            "_collision_proxy_local_candidates_native"
        )
        if not isinstance(collision_proxy_local_candidates_native, list) or len(
            collision_proxy_local_candidates_native
        ) != len(collision_proxy_mesh_paths):
            collision_proxy_local_candidates_native = [None] * len(collision_proxy_mesh_paths)
            visual_state["_collision_proxy_local_candidates_native"] = collision_proxy_local_candidates_native
        collision_proxy_local_matrices: list[list[list[float]]] = []
        collision_alignment_sample_count = int(visual_state.get("collision_alignment_sample_count", 0)) + 1
        visual_state["collision_alignment_sample_count"] = collision_alignment_sample_count
        visual_state["collision_alignment_pending"] = False

        def _matrix_rows(matrix: Gf.Matrix4d) -> list[list[float]]:
            return [[float(matrix[row][column]) for column in range(4)] for row in range(4)]

        for env_id, (parent_prim, root_prim, transform_attr) in enumerate(
            zip(parent_prims, root_prims, transform_attrs, strict=True)
        ):
            desired_world = _pose_matrix(positions_w[env_id], quaternions_w[env_id])
            parent_world = cache.GetLocalToWorldTransform(parent_prim).GetOrthonormalized()
            local_correction = desired_world * parent_world.GetInverse()
            transform_attr.Set(local_correction)
            # Keep the render-only child visible even if an environment reset
            # re-authors inherited visibility on the surrounding robot tree.
            UsdGeom.Imageable(root_prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            UsdGeom.Imageable(root_prim).MakeVisible()

            # Rebuild the cache after authoring the correction so the recorded
            # error describes the actual bridge transform, not the old value.
            post_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            bridge_world = post_cache.GetLocalToWorldTransform(root_prim).GetOrthonormalized()
            pos_error, orient_error = _matrix_error(bridge_world, desired_world)
            position_errors.append(pos_error)
            orientation_errors.append(orient_error)
            corrections.append(
                [float(value) for value in local_correction.ExtractTranslation()]
            )
            correction_matrices.append(_matrix_rows(local_correction))
            bridge_translation = bridge_world.ExtractTranslation()
            parent_translation = parent_world.ExtractTranslation()
            bridge_world_poses.append([float(value) for value in bridge_translation])
            parent_world_poses.append([float(value) for value in parent_translation])

            # First compare the mounted visual roots. This is the authoritative
            # check for the calibrated spoon_tip offset and avoids relying on a
            # referenced leaf mesh's composition details.
            if env_id < len(source_visual_paths) and env_id < len(bridge_visual_paths):
                source_visual_prim = stage.GetPrimAtPath(str(source_visual_paths[env_id]))
                bridge_visual_prim = stage.GetPrimAtPath(str(bridge_visual_paths[env_id]))
                if (
                    source_visual_prim
                    and source_visual_prim.IsValid()
                    and bridge_visual_prim
                    and bridge_visual_prim.IsValid()
                ):
                    visual_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                    source_visual_world = visual_cache.GetLocalToWorldTransform(source_visual_prim)
                    bridge_visual_world = visual_cache.GetLocalToWorldTransform(bridge_visual_prim)
                    # Compare both authored branches in the physical
                    # spoon_tip frame.  The source branch may retain a stale
                    # articulation world pose, but its local ladle offset is
                    # still the calibration reference.
                    source_tool_prim = source_visual_prim.GetParent()
                    source_tool_world = visual_cache.GetLocalToWorldTransform(source_tool_prim)
                    source_visual_local = source_visual_world * source_tool_world.GetInverse()
                    bridge_visual_local = bridge_visual_world * desired_world.GetInverse()
                    root_error, root_orientation_error = _matrix_error(
                        bridge_visual_local, source_visual_local
                    )
                    source_alignment_errors.append(root_error)
                    source_alignment_orientation_errors.append(root_orientation_error)
                    source_visual_local_matrices.append(_matrix_rows(source_visual_local))
                    bridge_visual_local_matrices.append(_matrix_rows(bridge_visual_local))

            # The visual bridge and cavity shell share the mounted source
            # frame. Also compare their leaf mesh transforms, while expressing
            # the bridge relative to the live PhysX tip pose.
            if env_id < len(source_mesh_paths) and env_id < len(mesh_paths_by_env):
                source_prim = stage.GetPrimAtPath(str(source_mesh_paths[env_id]))
                bridge_mesh_paths = mesh_paths_by_env[env_id]
                bridge_mesh_prim = (
                    stage.GetPrimAtPath(str(bridge_mesh_paths[0])) if bridge_mesh_paths else None
                )
                if (
                    source_prim
                    and source_prim.IsValid()
                    and bridge_mesh_prim
                    and bridge_mesh_prim.IsValid()
                ):
                    mesh_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                    source_world = mesh_cache.GetLocalToWorldTransform(source_prim)
                    bridge_mesh_world = mesh_cache.GetLocalToWorldTransform(bridge_mesh_prim)
                    source_tool_prim = source_prim
                    for _ in range(3):
                        source_tool_prim = source_tool_prim.GetParent()
                    source_tool_world = mesh_cache.GetLocalToWorldTransform(source_tool_prim)
                    source_local = source_world * source_tool_world.GetInverse()
                    bridge_local = bridge_mesh_world * desired_world.GetInverse()
                    source_error, source_orientation_error = _matrix_error(bridge_local, source_local)
                    source_mesh_alignment_errors.append(source_error)
                    source_mesh_alignment_orientation_errors.append(source_orientation_error)
                    source_local_matrices.append(_matrix_rows(source_local))
                    bridge_local_matrices.append(_matrix_rows(bridge_local))

                    # Reconstruct the collision shell pose from the proxy's
                    # live PhysX root pose. The shell and visual mesh should
                    # share the same spoon_tip mount transform even when USD
                    # transform authoring is disabled for the proxy.
                    if (
                        proxy_asset is not None
                        and torch.is_tensor(proxy_root_positions)
                        and torch.is_tensor(proxy_root_quaternions)
                        and env_id < len(collision_proxy_mesh_paths)
                        and env_id < len(collision_proxy_root_paths)
                    ):
                        shell_path = str(collision_proxy_mesh_paths[env_id])
                        proxy_root_path = str(collision_proxy_root_paths[env_id])
                        shell_prim = stage.GetPrimAtPath(shell_path) if shell_path else None
                        proxy_root_prim = stage.GetPrimAtPath(proxy_root_path) if proxy_root_path else None
                        if (
                            shell_prim
                            and shell_prim.IsValid()
                            and proxy_root_prim
                            and proxy_root_prim.IsValid()
                        ):
                            proxy_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                            shell_local = (
                                collision_proxy_local_matrices_native[env_id]
                                if collision_proxy_local_matrices_native[env_id] is not None
                                else None
                            )
                            if shell_local is None:
                                shell_world_usd = proxy_cache.GetLocalToWorldTransform(shell_prim)
                                proxy_root_world_usd = proxy_cache.GetLocalToWorldTransform(proxy_root_prim)
                                # USD/PhysX can publish the proxy hierarchy one
                                # frame apart immediately after reset. Require
                                # two identical local-frame samples before
                                # caching the shell transform; otherwise a
                                # transient world-space offset is mistaken for
                                # a real collision/visual misalignment.
                                candidate = shell_world_usd * proxy_root_world_usd.GetInverse()
                                previous_candidate = collision_proxy_local_candidates_native[env_id]
                                if previous_candidate is None:
                                    collision_proxy_local_candidates_native[env_id] = candidate
                                    visual_state["collision_alignment_pending"] = True
                                    continue
                                candidate_position_error, candidate_orientation_error = _matrix_error(
                                    candidate, previous_candidate
                                )
                                if candidate_position_error > 1.0e-5 or candidate_orientation_error > 1.0e-5:
                                    collision_proxy_local_candidates_native[env_id] = candidate
                                    visual_state["collision_alignment_pending"] = True
                                    continue
                                shell_local = candidate
                                collision_proxy_local_matrices_native[env_id] = shell_local
                            collision_proxy_local_matrices.append(_matrix_rows(shell_local))
                            proxy_world = _pose_matrix(
                                proxy_root_positions[env_id], proxy_root_quaternions[env_id]
                            )
                            predicted_shell_world = shell_local * proxy_world
                            collision_error, collision_orientation_error = _matrix_error(
                                predicted_shell_world, bridge_mesh_world
                            )
                            collision_alignment_errors.append(collision_error)
                            collision_alignment_orientation_errors.append(collision_orientation_error)

        visual_state["last_pose_w"] = [float(value) for value in positions_w[0].detach().cpu().tolist()]
        visual_state["last_quat_wxyz"] = [float(value) for value in quaternions_w[0].detach().cpu().tolist()]
        visual_state["bridge_world_pose"] = bridge_world_poses[0] if bridge_world_poses else []
        visual_state["bridge_parent_world_pose"] = parent_world_poses[0] if parent_world_poses else []
        visual_state["bridge_local_correction"] = corrections[0] if corrections else []
        visual_state["bridge_local_correction_matrix"] = correction_matrices[0] if correction_matrices else []
        visual_state["source_visual_local_matrix"] = (
            source_visual_local_matrices[0] if source_visual_local_matrices else []
        )
        visual_state["bridge_visual_local_matrix"] = (
            bridge_visual_local_matrices[0] if bridge_visual_local_matrices else []
        )
        visual_state["source_mesh_local_matrix"] = source_local_matrices[0] if source_local_matrices else []
        visual_state["bridge_mesh_local_matrix"] = bridge_local_matrices[0] if bridge_local_matrices else []
        visual_state["visual_to_physx_position_error_m"] = max(position_errors, default=float("nan"))
        visual_state["visual_to_physx_orientation_error_rad"] = max(orientation_errors, default=float("nan"))
        visual_state["visual_to_source_root_position_error_m"] = max(source_alignment_errors, default=float("nan"))
        visual_state["visual_to_source_root_orientation_error_rad"] = max(
            source_alignment_orientation_errors, default=float("nan")
        )
        visual_state["visual_to_source_mesh_position_error_m"] = max(
            source_mesh_alignment_errors, default=float("nan")
        )
        visual_state["visual_to_source_mesh_orientation_error_rad"] = max(
            source_mesh_alignment_orientation_errors, default=float("nan")
        )
        visual_state["collision_proxy_to_visual_position_error_m"] = max(
            collision_alignment_errors, default=float("nan")
        )
        visual_state["collision_proxy_to_visual_orientation_error_rad"] = max(
            collision_alignment_orientation_errors, default=float("nan")
        )
        visual_state["collision_proxy_local_matrices"] = collision_proxy_local_matrices
        collision_alignment_ready = bool(
            collision_alignment_errors
            and len(collision_alignment_errors) == len(parent_prims)
            and len(collision_alignment_orientation_errors) == len(parent_prims)
        )
        visual_state["collision_alignment_ready"] = collision_alignment_ready
        visual_state["collision_alignment_stable"] = collision_alignment_ready
        visual_state["collision_alignment_pending"] = not collision_alignment_ready
        visual_state["collision_proxy_pose_source"] = proxy_pose_source
        source_position_errors = [
            value
            for value in (*source_alignment_errors, *source_mesh_alignment_errors)
            if math.isfinite(float(value))
        ]
        source_orientation_errors = [
            value
            for value in (*source_alignment_orientation_errors, *source_mesh_alignment_orientation_errors)
            if math.isfinite(float(value))
        ]
        visual_state["visual_to_source_position_error_m"] = max(source_position_errors, default=float("nan"))
        visual_state["visual_to_source_orientation_error_rad"] = max(
            source_orientation_errors, default=float("nan")
        )
        visual_state["sync_count"] = int(visual_state.get("sync_count", 0)) + 1
        visual_state["sync_warning"] = ""
    except Exception as exc:
        if not visual_state.get("sync_warning"):
            visual_state["sync_warning"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[ScriptedRigid][WARN] failed to sync mounted ladle visual: {visual_state['sync_warning']}",
                flush=True,
            )


def _mounted_ladle_rendering_metrics(visual_state: dict[str, object] | None) -> dict[str, object]:
    """Return JSON-safe bridge diagnostics without live USD attribute handles."""
    if not isinstance(visual_state, dict):
        return {}
    return {
        key: value
        for key, value in visual_state.items()
        if not key.startswith("_")
        and key not in {
            "bridge_transform_attrs",
            "bridge_parent_prims",
            "bridge_root_prims",
        }
    }


def _mounted_ladle_world_bounds(uenv, visual_state: dict[str, object] | None = None):
    """Return the live render-bridge bounds, if available."""
    try:
        from pxr import Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        env_root = str(uenv.scene.env_prim_paths[0])
        bridge_paths = list((visual_state or {}).get("bridge_mesh_paths", []))
        source_path = bridge_paths[0] if bridge_paths else ROBOT_MOUNTED_LADLE_MESH_PRIM.replace(
            "{ENV_REGEX_NS}", env_root
        )
        source = stage.GetPrimAtPath(source_path)
        if not (source and source.IsValid()):
            return None
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
            useExtentsHint=True,
        )
        bound = cache.ComputeWorldBound(source).ComputeAlignedRange()
        return bound.GetMin(), bound.GetMax()
    except Exception:
        return None


def _robot_visual_bridge_world_bounds(uenv, visual_state: dict[str, object] | None = None):
    """Return the world bounds of the render-only RM65 link copies."""
    try:
        from pxr import Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        paths = list((visual_state or {}).get("bridge_mesh_paths", []))
        if not paths:
            paths = list((visual_state or {}).get("bridge_root_paths", []))
        if not paths:
            return None
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
            useExtentsHint=True,
        )
        lower = None
        upper = None
        for path in paths:
            prim = stage.GetPrimAtPath(str(path))
            if not (prim and prim.IsValid()):
                continue
            bound = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            current_min = bound.GetMin()
            current_max = bound.GetMax()
            if lower is None:
                lower = current_min
                upper = current_max
            else:
                lower = type(current_min)(
                    min(float(lower[0]), float(current_min[0])),
                    min(float(lower[1]), float(current_min[1])),
                    min(float(lower[2]), float(current_min[2])),
                )
                upper = type(current_max)(
                    max(float(upper[0]), float(current_max[0])),
                    max(float(upper[1]), float(current_max[1])),
                    max(float(upper[2]), float(current_max[2])),
                )
        return (lower, upper) if lower is not None and upper is not None else None
    except Exception:
        return None


def _aabb_corners(lower, upper, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return the eight corners of a world-space axis-aligned bound."""
    lower_t = torch.as_tensor(
        [float(lower[0]), float(lower[1]), float(lower[2])], device=device, dtype=dtype
    )
    upper_t = torch.as_tensor(
        [float(upper[0]), float(upper[1]), float(upper[2])], device=device, dtype=dtype
    )
    return torch.stack(
        (
            torch.stack((lower_t[0], lower_t[1], lower_t[2])),
            torch.stack((lower_t[0], lower_t[1], upper_t[2])),
            torch.stack((lower_t[0], upper_t[1], lower_t[2])),
            torch.stack((lower_t[0], upper_t[1], upper_t[2])),
            torch.stack((upper_t[0], lower_t[1], lower_t[2])),
            torch.stack((upper_t[0], lower_t[1], upper_t[2])),
            torch.stack((upper_t[0], upper_t[1], lower_t[2])),
            torch.stack((upper_t[0], upper_t[1], upper_t[2])),
        ),
        dim=0,
    )


def _camera_project_world_points(camera, points_w: torch.Tensor) -> dict[str, torch.Tensor]:
    """Project world points with the configured camera's live ROS-frame pose.

    Isaac Lab exposes camera poses in a ROS convention where ``+Z`` is the
    optical axis and ``+Y`` points down in the image.  Keeping the projection
    here independent of the rendered pixels makes the coverage check useful in
    headless runs as well as in video runs.
    """
    if points_w.ndim != 2 or points_w.shape[-1] != 3:
        raise ValueError(f"expected points with shape (N, 3), got {tuple(points_w.shape)}")
    data = camera.data
    device = points_w.device
    dtype = points_w.dtype
    pos_w = data.pos_w[0].to(device=device, dtype=dtype)
    quat_w_ros = getattr(data, "quat_w_ros", None)
    if quat_w_ros is None:
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        quat_w_ros = convert_camera_frame_orientation_convention(
            data.quat_w_world, origin="world", target="ros"
        )
    quat_w_ros = quat_w_ros[0].to(device=device, dtype=dtype)
    from isaaclab.utils import math as math_utils

    points_cam = math_utils.quat_apply_inverse(quat_w_ros.unsqueeze(0), points_w - pos_w.unsqueeze(0))
    intrinsics = data.intrinsic_matrices[0].to(device=device, dtype=dtype)
    depth = points_cam[:, 2]
    finite = torch.isfinite(points_cam).all(dim=-1) & torch.isfinite(depth) & (depth > 1.0e-6)
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    u = fx * points_cam[:, 0] / depth + cx
    v = fy * points_cam[:, 1] / depth + cy
    height, width = data.image_shape
    uv = torch.stack((u / float(width), v / float(height)), dim=-1)
    return {
        "points_cam": points_cam,
        "depth": depth,
        "finite_in_front": finite,
        "uv_normalized": uv,
        "width": torch.as_tensor(float(width), device=device, dtype=dtype),
        "height": torch.as_tensor(float(height), device=device, dtype=dtype),
    }


def _summarize_camera_projection(
    camera,
    name: str,
    points_w: torch.Tensor,
    *,
    safe_margin: float = SCRIPTED_CAMERA_SAFE_MARGIN,
) -> dict[str, object]:
    """Return JSON-safe coverage and clipping diagnostics for a point set."""
    projected = _camera_project_world_points(camera, points_w)
    uv = projected["uv_normalized"]
    valid = projected["finite_in_front"]
    if bool(valid.any().item()):
        visible_uv = uv[valid]
        uv_min = visible_uv.min(dim=0).values
        uv_max = visible_uv.max(dim=0).values
        margin = torch.minimum(
            torch.minimum(uv_min[0], 1.0 - uv_max[0]),
            torch.minimum(uv_min[1], 1.0 - uv_max[1]),
        )
        in_safe = bool(
            bool(valid.all().item())
            and (uv_min[0] >= float(safe_margin))
            and (uv_max[0] <= 1.0 - float(safe_margin))
            and (uv_min[1] >= float(safe_margin))
            and (uv_max[1] <= 1.0 - float(safe_margin))
        )
    else:
        uv_min = torch.full((2,), float("nan"), device=uv.device, dtype=uv.dtype)
        uv_max = torch.full((2,), float("nan"), device=uv.device, dtype=uv.dtype)
        margin = torch.tensor(float("-inf"), device=uv.device, dtype=uv.dtype)
        in_safe = False
    return {
        "name": str(name),
        "point_count": int(points_w.shape[0]),
        "in_front_count": int(valid.sum().item()),
        "in_front": bool(valid.all().item()) if valid.numel() else False,
        "uv_normalized": [[float(v) for v in row] for row in uv.detach().cpu().tolist()],
        "uv_min": [float(v) for v in uv_min.detach().cpu().tolist()],
        "uv_max": [float(v) for v in uv_max.detach().cpu().tolist()],
        "safe_margin_min": float(margin.detach().cpu().item()),
        "safe_margin_required": float(safe_margin),
        "inside_safe_bounds": bool(in_safe),
        "depth_min_m": float(projected["depth"].min().detach().cpu().item())
        if projected["depth"].numel()
        else float("nan"),
    }


def _record_camera_projection_coverage(
    uenv,
    camera,
    mounted_ladle_visual: dict[str, object] | None,
    robot_visual_bridge: dict[str, object] | None,
    spoon_tip_id: int,
    label: str,
    *,
    extra_points_w: torch.Tensor | None = None,
) -> dict[str, object]:
    """Record overview-camera coverage for the tip, ladle, and complete arm."""
    state = getattr(uenv, "_scripted_rigid_camera_coverage", None)
    if not isinstance(state, dict):
        state = {
            "safe_margin": float(SCRIPTED_CAMERA_SAFE_MARGIN),
            "frames": {},
            "errors": [],
        }
        setattr(uenv, "_scripted_rigid_camera_coverage", state)
    if camera is None:
        state.setdefault("errors", []).append(f"{label}: camera is unavailable")
        return {}
    try:
        # Refresh pose/intrinsics before reading the projection model.  The
        # caller has already rendered the frame, so this is a cheap buffer
        # update and does not move the fixed overview camera.
        camera.update(uenv.sim.get_physics_dt())
        robot = uenv.scene["robot"]
        live_poses = robot.root_physx_view.get_link_transforms().clone()
        tip_points = live_poses[:, int(spoon_tip_id), 0:3][0:1]
        groups: dict[str, torch.Tensor] = {"spoon_tip": tip_points}
        ladle_bounds = _mounted_ladle_world_bounds(uenv, mounted_ladle_visual)
        if ladle_bounds is not None:
            groups["ladle"] = _aabb_corners(
                ladle_bounds[0], ladle_bounds[1], device=tip_points.device, dtype=tip_points.dtype
            )
        robot_bounds = _robot_visual_bridge_world_bounds(uenv, robot_visual_bridge)
        if robot_bounds is not None:
            groups["robot"] = _aabb_corners(
                robot_bounds[0], robot_bounds[1], device=tip_points.device, dtype=tip_points.dtype
            )
        if extra_points_w is not None and torch.is_tensor(extra_points_w) and extra_points_w.numel() > 0:
            groups["planned_tool"] = extra_points_w.reshape(-1, 3).to(
                device=tip_points.device, dtype=tip_points.dtype
            )
        required_points = torch.cat(list(groups.values()), dim=0)
        summaries = {
            name: _summarize_camera_projection(camera, name, points)
            for name, points in groups.items()
        }
        summaries["required"] = _summarize_camera_projection(camera, "required", required_points)
        camera_quat_ros = getattr(camera.data, "quat_w_ros", None)
        if camera_quat_ros is None:
            from isaaclab.utils.math import convert_camera_frame_orientation_convention

            camera_quat_ros = convert_camera_frame_orientation_convention(
                camera.data.quat_w_world, origin="world", target="ros"
            )
        record = {
            "label": str(label),
            "camera_position_w": [float(v) for v in camera.data.pos_w[0].detach().cpu().tolist()],
            "camera_quaternion_ros_wxyz": [
                float(v) for v in camera_quat_ros[0].detach().cpu().tolist()
            ],
            "groups": summaries,
            "inside_safe_bounds": bool(
                summaries["required"]["inside_safe_bounds"]
            ),
        }
        state.setdefault("frames", {})[str(label)] = record
        return record
    except Exception as exc:
        message = f"{label}: {type(exc).__name__}: {exc}"
        state.setdefault("errors", []).append(message)
        if len(state["errors"]) == 1:
            print(f"[ScriptedRigid][WARN] camera projection coverage failed: {message}", flush=True)
        return {}


def _camera_projection_coverage_ready(
    uenv, *, required_labels: tuple[str, ...] | None = None
) -> bool:
    """Return whether recorded overview checkpoints fit the safe viewport.

    ``planned_path`` is always required.  Runtime checkpoints are included
    when they were reached; this keeps short smoke runs valid while making a
    complete rollout validate its initial, sweep, and lifted views.
    """
    state = getattr(uenv, "_scripted_rigid_camera_coverage", None)
    if not isinstance(state, dict):
        return False
    frames = state.get("frames", {})
    if not isinstance(frames, dict):
        return False
    if required_labels is None:
        labels = ["planned_path"]
        labels.extend(
            label
            for label in ("initial", "sweep", "lifted", "lifted_empty")
            if label in frames
        )
    else:
        labels = list(required_labels)
    if not labels or state.get("errors"):
        return False
    return all(bool(frames.get(label, {}).get("inside_safe_bounds")) for label in labels)


def _ensure_robot_visual_render_bridge(uenv) -> dict[str, object]:
    """Create render-only RM65 link copies driven by the live PhysX poses.

    The imported RM65 asset uses instanceable visual branches.  In the
    throughput-oriented Isaac Lab experience those branches can remain at
    their authored reset transforms even while PhysX advances the
    articulation.  Referencing the visual prototypes below a sibling root
    gives Hydra a plain USD hierarchy whose transforms we can update every
    physics tick without touching the articulation or its collision bodies.
    """
    existing = getattr(uenv, "_scripted_robot_visual_bridge", None)
    if isinstance(existing, dict) and existing.get("renderable"):
        return existing

    result: dict[str, object] = {
        "renderable": False,
        "asset_path": "",
        "bridge_root_paths": [],
        "bridge_parent_paths": [],
        "bridge_mesh_paths": [],
        "bridge_mesh_paths_by_env": [],
        "bridge_gprim_count": 0,
        "bridge_gprim_visibility_verified_count": 0,
        "bridge_gprim_purpose_verified_count": 0,
        "link_root_paths_by_env": [],
        "link_transform_attrs_by_env": [],
        "source_visual_paths_by_env": [],
        "source_hidden_link_names_by_env": [],
        "bridge_link_names_by_env": [],
        "bridge_parent_child_valid": False,
        "source_hidden_count": 0,
        "source_visibility_verified_count": 0,
        "source_hidden_gprim_count": 0,
        "source_visibility_verified_gprim_count": 0,
        "source_hidden_final_count": 0,
        "source_visibility_verified_final_count": 0,
        "source_hidden_gprim_final_count": 0,
        "source_visibility_verified_gprim_final_count": 0,
        "material_paths": [],
        "link_names": list(RM65_RENDER_LINK_NAMES),
        "error": "",
        "warnings": [],
    }
    try:
        from pxr import Gf, Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        env_roots = [str(path) for path in getattr(uenv.scene, "env_prim_paths", [])]
        if not env_roots:
            raise RuntimeError("environment prim paths are unavailable")
        asset_path = (ROOT / RM65_RENDER_VISUAL_ASSET).resolve()
        if not asset_path.is_file():
            raise FileNotFoundError(f"RM65 render visual asset is missing: {asset_path}")
        result["asset_path"] = str(asset_path)

        material_cfg = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.32, 0.48, 0.64),
            roughness=0.44,
            metallic=0.08,
        )
        for env_root in env_roots:
            bridge_root_path = f"{env_root}/RobotVisualBridge"
            bridge_root = UsdGeom.Xform.Define(stage, bridge_root_path).GetPrim()
            bridge_imageable = UsdGeom.Imageable(bridge_root)
            bridge_imageable.MakeVisible()
            bridge_imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
            bridge_root_paths = result["bridge_root_paths"]
            assert isinstance(bridge_root_paths, list)
            bridge_root_paths.append(bridge_root_path)
            bridge_parent_paths = result["bridge_parent_paths"]
            assert isinstance(bridge_parent_paths, list)
            bridge_parent_paths.append(env_root)

            material_path = f"{env_root}/RobotVisualBridgeMaterial"
            material_prim = stage.GetPrimAtPath(material_path)
            if not (material_prim and material_prim.IsValid()):
                material_cfg.func(material_path, material_cfg)
            material_paths = result["material_paths"]
            assert isinstance(material_paths, list)
            material_paths.append(material_path)

            env_link_paths: dict[str, str] = {}
            env_transform_attrs: dict[str, object] = {}
            env_source_paths: dict[str, str] = {}
            env_hidden_link_names: list[str] = []
            env_mesh_paths: list[str] = []
            for link_name in RM65_RENDER_LINK_NAMES:
                source_visual_path = f"{env_root}/Robot/{link_name}/visuals"
                source_visual = stage.GetPrimAtPath(source_visual_path)
                env_source_paths[link_name] = source_visual_path
                if source_visual and source_visual.IsValid():
                    # Instance roots cannot always be traversed or updated by
                    # Hydra after PhysX moves.  Make the source branch
                    # invisible; the render copy below is the sole visible
                    # representation of this link.
                    try:
                        if source_visual.IsInstanceable():
                            source_visual.SetInstanceable(False)
                    except Exception as exc:
                        warnings = result["warnings"]
                        assert isinstance(warnings, list)
                        warnings.append(f"{source_visual_path}: instanceable: {type(exc).__name__}: {exc}")
                    try:
                        UsdGeom.Imageable(source_visual).MakeInvisible()
                        UsdGeom.Imageable(source_visual).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                        result["source_hidden_count"] = int(result["source_hidden_count"]) + 1
                        if str(UsdGeom.Imageable(source_visual).ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                            result["source_visibility_verified_count"] = int(
                                result["source_visibility_verified_count"]
                            ) + 1
                        env_hidden_link_names.append(link_name)
                    except Exception as exc:
                        warnings = result["warnings"]
                        assert isinstance(warnings, list)
                        warnings.append(f"{source_visual_path}: hide: {type(exc).__name__}: {exc}")
                    # Hide every renderable descendant as well.  A referenced
                    # child can carry its own visibility opinion and otherwise
                    # re-open a stale wrist/tool mesh after reset.
                    for descendant in Usd.PrimRange(source_visual):
                        if not descendant.IsA(UsdGeom.Gprim):
                            continue
                        try:
                            if descendant.IsInstanceable():
                                descendant.SetInstanceable(False)
                        except Exception:
                            pass
                        try:
                            descendant_imageable = UsdGeom.Imageable(descendant)
                            descendant_imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                            result["source_hidden_gprim_count"] = int(
                                result["source_hidden_gprim_count"]
                            ) + 1
                            if str(descendant_imageable.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                                result["source_visibility_verified_gprim_count"] = int(
                                    result["source_visibility_verified_gprim_count"]
                                ) + 1
                        except Exception as exc:
                            warnings = result["warnings"]
                            assert isinstance(warnings, list)
                            warnings.append(f"{descendant.GetPath()}: descendant hide: {type(exc).__name__}: {exc}")

                bridge_link_path = f"{bridge_root_path}/{link_name}"
                bridge_link = UsdGeom.Xform.Define(stage, bridge_link_path).GetPrim()
                references = bridge_link.GetReferences()
                references.ClearReferences()
                references.AddReference(
                    str(asset_path),
                    RM65_RENDER_LINK_REFERENCE_PATHS[link_name],
                )
                link_xform = UsdGeom.Xformable(bridge_link)
                link_xform.ClearXformOpOrder()
                transform_attr = link_xform.AddTransformOp().GetAttr()
                transform_attr.Set(Gf.Matrix4d(1.0))
                link_imageable = UsdGeom.Imageable(bridge_link)
                link_imageable.MakeVisible()
                link_imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
                env_link_paths[link_name] = bridge_link_path
                env_transform_attrs[link_name] = transform_attr

                found_mesh = False
                for prim in Usd.PrimRange(bridge_link):
                    if not prim.IsA(UsdGeom.Gprim):
                        continue
                    found_mesh = True
                    env_mesh_paths.append(str(prim.GetPath()))
                    imageable = UsdGeom.Imageable(prim)
                    imageable.MakeVisible()
                    imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.render)
                    result["bridge_gprim_count"] = int(result["bridge_gprim_count"]) + 1
                    if str(imageable.ComputeVisibility()) != str(UsdGeom.Tokens.invisible):
                        result["bridge_gprim_visibility_verified_count"] = int(
                            result["bridge_gprim_visibility_verified_count"]
                        ) + 1
                    if str(imageable.GetPurposeAttr().Get()) == str(UsdGeom.Tokens.render):
                        result["bridge_gprim_purpose_verified_count"] = int(
                            result["bridge_gprim_purpose_verified_count"]
                        ) + 1
                    gprim = UsdGeom.Gprim(prim)
                    if prim.IsA(UsdGeom.Mesh):
                        UsdGeom.Mesh(prim).CreateDoubleSidedAttr().Set(True)
                    gprim.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                        [Gf.Vec3f(0.32, 0.48, 0.64)]
                    )
                    gprim.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([1.0])
                    try:
                        sim_utils.bind_visual_material(str(prim.GetPath()), material_path, stage=stage)
                    except Exception:
                        # Display color remains a valid fallback for referenced
                        # meshes that reject a late material relationship.
                        pass
                if not found_mesh:
                    raise RuntimeError(
                        f"render prototype {RM65_RENDER_LINK_REFERENCE_PATHS[link_name]} has no mesh"
                    )

            bridge_mesh_paths = result["bridge_mesh_paths"]
            assert isinstance(bridge_mesh_paths, list)
            bridge_mesh_paths.extend(env_mesh_paths)
            mesh_paths_by_env = result["bridge_mesh_paths_by_env"]
            assert isinstance(mesh_paths_by_env, list)
            mesh_paths_by_env.append(env_mesh_paths)
            link_root_paths_by_env = result["link_root_paths_by_env"]
            assert isinstance(link_root_paths_by_env, list)
            link_root_paths_by_env.append(env_link_paths)
            link_transform_attrs_by_env = result["link_transform_attrs_by_env"]
            assert isinstance(link_transform_attrs_by_env, list)
            link_transform_attrs_by_env.append(env_transform_attrs)
            source_visual_paths_by_env = result["source_visual_paths_by_env"]
            assert isinstance(source_visual_paths_by_env, list)
            source_visual_paths_by_env.append(env_source_paths)
            hidden_names_by_env = result["source_hidden_link_names_by_env"]
            assert isinstance(hidden_names_by_env, list)
            hidden_names_by_env.append(env_hidden_link_names)
            bridge_names_by_env = result["bridge_link_names_by_env"]
            assert isinstance(bridge_names_by_env, list)
            bridge_names_by_env.append(list(env_link_paths))

        result["renderable"] = bool(result["bridge_mesh_paths"])
        result["bridge_parent_child_valid"] = bool(
            result["bridge_root_paths"]
            and all(
                str(stage.GetPrimAtPath(path).GetParent().GetPath()) == str(parent)
                for path, parent in zip(result["bridge_root_paths"], result["bridge_parent_paths"], strict=True)
            )
        )
        setattr(uenv, "_scripted_robot_visual_bridge", result)
        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        setattr(uenv, "_scripted_robot_visual_bridge", result)
        print(f"[ScriptedRigid][WARN] failed to create robot visual bridge: {result['error']}", flush=True)
        return result


def _attach_physx_food_visuals(uenv, food, radius_m: float) -> dict[str, object] | None:
    """Create render-only grain instances driven by the live rigid-body PhysX view.

    Isaac Fabric can leave the authored USD transforms of dynamic rigid bodies
    behind the physics state.  This bridge is deliberately visual-only: it
    reads ``root_physx_view`` and never writes to any PhysX body.
    """
    try:
        from pxr import Gf, Sdf, UsdGeom, Vt

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        position_attrs = []
        paths = []
        source_hidden = 0
        num_envs = int(food.num_instances)
        num_objects = int(food.num_objects)
        root_paths = list(getattr(food.root_physx_view, "prim_paths", []))
        for env_id in range(num_envs):
            env_root = str(uenv.scene.env_prim_paths[env_id])
            root_path = f"{env_root}/PhysxRigidFoodVisual"
            prototype_path = f"{root_path}/Prototype"
            instancer_path = f"{root_path}/Instances"
            root = stage.GetPrimAtPath(root_path)
            if not root or not root.IsValid():
                UsdGeom.Xform.Define(stage, root_path)
            prototype = UsdGeom.Sphere.Define(stage, prototype_path)
            prototype.CreateRadiusAttr(float(radius_m))
            prototype.CreateDisplayColorPrimvar().Set([Gf.Vec3f(0.95, 0.74, 0.14)])
            instancer = UsdGeom.PointInstancer.Define(stage, instancer_path)
            instancer.CreatePrototypesRel().SetTargets([Sdf.Path(prototype_path)])
            instancer.CreateProtoIndicesAttr().Set(Vt.IntArray([0] * num_objects))
            position_attrs.append(instancer.CreatePositionsAttr())
            paths.append(instancer_path)

            # Hide only the authored visual hierarchy. Physics APIs remain on
            # the original prims, so collisions and dynamics are unchanged.
            for object_id in range(num_objects):
                view_id = object_id * num_envs + env_id
                if view_id >= len(root_paths):
                    continue
                source_prim = stage.GetPrimAtPath(str(root_paths[view_id]))
                if source_prim and source_prim.IsValid():
                    UsdGeom.Imageable(source_prim).MakeInvisible()
                    source_hidden += 1
        return {
            "paths": paths,
            "position_attrs": position_attrs,
            "source_hidden": source_hidden,
        }
    except Exception as exc:
        print(f"[ScriptedRigid][WARN] failed to attach PhysX food visuals: {type(exc).__name__}: {exc}", flush=True)
        return None


def _sync_physx_food_visuals(uenv, food, visual_state: dict[str, object] | None) -> None:
    """Update render-only grain instances from the current physical transforms."""
    if visual_state is None:
        return
    try:
        from pxr import Gf, Vt

        positions_w = food.reshape_view_to_data(food.root_physx_view.get_transforms().clone())[..., :3]
        origins = torch.as_tensor(uenv.scene.env_origins, device=positions_w.device, dtype=positions_w.dtype)
        if origins.ndim == 1:
            origins = origins.unsqueeze(0)
        positions_local = (positions_w - origins.unsqueeze(1)).detach().cpu()
        attrs = visual_state["position_attrs"]
        for env_id, attr in enumerate(attrs):
            positions = Vt.Vec3fArray(
                [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in positions_local[env_id]]
            )
            attr.Set(positions)
    except Exception as exc:
        if not bool(visual_state.get("sync_warning_printed", False)):
            visual_state["sync_warning_printed"] = True
            print(f"[ScriptedRigid][WARN] failed to sync PhysX food visuals: {type(exc).__name__}: {exc}", flush=True)


def _get_physx_interface():
    """Return the current PhysX interface without keeping a global handle."""
    try:
        import omni.physx
    except Exception:
        return None
    try:
        if hasattr(omni.physx, "get_physx_interface"):
            interface = omni.physx.get_physx_interface()
            if interface is not None:
                return interface
    except Exception:
        pass
    try:
        return omni.physx.acquire_physx_interface()
    except Exception:
        return None


def _sync_robot_visual_render_bridge(
    uenv,
    visual_bridge: dict[str, object],
    status: dict[str, object],
) -> bool:
    """Write live PhysX link poses to the render-only visual bridge."""
    if not bool(visual_bridge.get("renderable")):
        return False
    try:
        from pxr import Gf, Usd, UsdGeom

        import isaaclab.sim as sim_utils

        robot = uenv.scene["robot"]
        live_poses = robot.root_physx_view.get_link_transforms().clone()
        if not (torch.is_tensor(live_poses) and live_poses.ndim == 3):
            raise RuntimeError("PhysX articulation link transforms are unavailable")
        stage = sim_utils.get_current_stage()
        env_roots = [str(path) for path in uenv.scene.env_prim_paths]
        body_indices = {str(name): index for index, name in enumerate(robot.body_names)}
        link_paths_by_env = list(visual_bridge.get("link_root_paths_by_env", []))
        transform_attrs_by_env = list(visual_bridge.get("link_transform_attrs_by_env", []))
        source_paths_by_env = list(visual_bridge.get("source_visual_paths_by_env", []))
        if len(link_paths_by_env) != len(env_roots) or len(transform_attrs_by_env) != len(env_roots):
            raise RuntimeError("robot visual bridge transform handles are incomplete")

        def pose_matrix(position, quaternion_xyzw) -> Gf.Matrix4d:
            quat = Gf.Quatd(
                float(quaternion_xyzw[3]),
                Gf.Vec3d(
                    float(quaternion_xyzw[0]),
                    float(quaternion_xyzw[1]),
                    float(quaternion_xyzw[2]),
                ),
            )
            return Gf.Matrix4d(
                Gf.Matrix3d().SetRotate(quat),
                Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])),
            )

        def matrix_error(actual: Gf.Matrix4d, expected: Gf.Matrix4d) -> tuple[float, float]:
            delta = (actual * expected.GetInverse()).GetOrthonormalized()
            translation = delta.ExtractTranslation()
            quat = delta.ExtractRotationQuat()
            real = max(-1.0, min(1.0, abs(float(quat.GetReal()))))
            return float(translation.GetLength()), float(2.0 * math.acos(real))

        initial_physx = status.setdefault("initial_physx_link_positions_m", {})
        initial_usd = status.setdefault("initial_usd_link_positions_m", {})
        physx_motion_by_name = status.setdefault("max_physx_link_motion_by_name_m", {})
        usd_motion_by_name = status.setdefault("max_usd_link_motion_by_name_m", {})
        if not isinstance(initial_physx, dict) or not isinstance(initial_usd, dict):
            raise RuntimeError("robot visual motion diagnostics are not mappings")
        if not isinstance(physx_motion_by_name, dict) or not isinstance(usd_motion_by_name, dict):
            raise RuntimeError("robot visual motion accumulators are not mappings")

        tracked_names: list[str] = []
        missing_paths: list[str] = []
        position_errors: list[float] = []
        orientation_errors: list[float] = []
        final_source_hidden_count = 0
        final_source_visibility_verified_count = 0
        final_source_hidden_gprim_count = 0
        final_source_visibility_verified_gprim_count = 0
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for env_id, env_root in enumerate(env_roots):
            env_prim = stage.GetPrimAtPath(env_root)
            if not (env_prim and env_prim.IsValid()):
                raise RuntimeError(f"environment prim is missing: {env_root}")
            env_world = cache.GetLocalToWorldTransform(env_prim).GetOrthonormalized()
            env_link_paths = link_paths_by_env[env_id]
            env_transform_attrs = transform_attrs_by_env[env_id]
            env_source_paths = source_paths_by_env[env_id] if env_id < len(source_paths_by_env) else {}
            if not isinstance(env_link_paths, dict) or not isinstance(env_transform_attrs, dict):
                raise RuntimeError(f"robot visual bridge handles are invalid for env {env_id}")
            if not isinstance(env_source_paths, dict):
                env_source_paths = {}
            for link_name in RM65_RENDER_LINK_NAMES:
                body_id = body_indices.get(link_name)
                bridge_path = str(env_link_paths.get(link_name, ""))
                transform_attr = env_transform_attrs.get(link_name)
                bridge_prim = stage.GetPrimAtPath(bridge_path) if bridge_path else None
                if body_id is None:
                    missing_paths.append(f"<physx-body>/{link_name}")
                    continue
                if not (bridge_prim and bridge_prim.IsValid() and transform_attr is not None):
                    missing_paths.append(bridge_path or f"{env_root}/RobotVisualBridge/{link_name}")
                    continue
                try:
                    bridge_imageable = UsdGeom.Imageable(bridge_prim)
                    bridge_imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
                    bridge_imageable.MakeVisible()
                    source_path = str(env_source_paths.get(link_name, ""))
                    source_prim = stage.GetPrimAtPath(source_path) if source_path else None
                    if source_prim and source_prim.IsValid():
                        if source_prim.IsInstanceable():
                            source_prim.SetInstanceable(False)
                        source_imageable = UsdGeom.Imageable(source_prim)
                        source_imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                        final_source_hidden_count += 1
                        if str(source_imageable.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                            final_source_visibility_verified_count += 1
                        for descendant in Usd.PrimRange(source_prim):
                            if not descendant.IsA(UsdGeom.Gprim):
                                continue
                            try:
                                if descendant.IsInstanceable():
                                    descendant.SetInstanceable(False)
                            except Exception:
                                pass
                            descendant_imageable = UsdGeom.Imageable(descendant)
                            descendant_imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                            final_source_hidden_gprim_count += 1
                            if str(descendant_imageable.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                                final_source_visibility_verified_gprim_count += 1
                except Exception as exc:
                    status["last_warning"] = (
                        f"visibility {link_name}: {type(exc).__name__}: {exc}"
                    )

                desired_world = pose_matrix(
                    live_poses[env_id, body_id, 0:3],
                    live_poses[env_id, body_id, 3:7],
                )
                # The bridge is a sibling of Robot below the environment root;
                # author only the local pose so cloned environment origins are
                # preserved.
                transform_attr.Set(desired_world * env_world.GetInverse())
                cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                actual_world = cache.GetLocalToWorldTransform(bridge_prim).GetOrthonormalized()
                pos_error, orient_error = matrix_error(actual_world, desired_world)
                position_errors.append(pos_error)
                orientation_errors.append(orient_error)
                if link_name not in tracked_names:
                    tracked_names.append(link_name)

                physx_position = [float(value) for value in desired_world.ExtractTranslation()]
                usd_position = [float(value) for value in actual_world.ExtractTranslation()]
                if env_id == 0:
                    initial_physx.setdefault(link_name, physx_position)
                    initial_usd.setdefault(link_name, usd_position)
                    physx_initial = initial_physx[link_name]
                    usd_initial = initial_usd[link_name]
                    physx_motion = math.sqrt(
                        sum((float(a) - float(b)) ** 2 for a, b in zip(physx_position, physx_initial, strict=True))
                    )
                    usd_motion = math.sqrt(
                        sum((float(a) - float(b)) ** 2 for a, b in zip(usd_position, usd_initial, strict=True))
                    )
                    status["max_physx_link_motion_m"] = max(
                        float(status.get("max_physx_link_motion_m", 0.0)), physx_motion
                    )
                    status["max_usd_link_motion_m"] = max(
                        float(status.get("max_usd_link_motion_m", 0.0)), usd_motion
                    )
                    physx_motion_by_name[link_name] = max(
                        float(physx_motion_by_name.get(link_name, 0.0)), physx_motion
                    )
                    usd_motion_by_name[link_name] = max(
                        float(usd_motion_by_name.get(link_name, 0.0)), usd_motion
                    )

        status["tracked_link_names"] = tracked_names
        status["missing_link_paths"] = sorted(set(missing_paths))
        status["last_link_alignment"] = {
            "max_position_error_m": max(position_errors, default=float("nan")),
            "max_orientation_error_rad": max(orientation_errors, default=float("nan")),
            "tracked_link_names": list(tracked_names),
        }
        status["alignment_sample_count"] = int(status.get("alignment_sample_count", 0)) + 1
        status["last_max_position_error_m"] = max(position_errors, default=float("nan"))
        status["last_max_orientation_error_rad"] = max(orientation_errors, default=float("nan"))
        status["max_position_error_m"] = max(
            float(status.get("max_position_error_m", 0.0)),
            max(position_errors, default=0.0),
        )
        status["max_orientation_error_rad"] = max(
            float(status.get("max_orientation_error_rad", 0.0)),
            max(orientation_errors, default=0.0),
        )
        status["bridge_sync_count"] = int(status.get("bridge_sync_count", 0)) + 1
        status["usd_sync_count"] = int(status.get("usd_sync_count", 0)) + 1
        status["sync_count"] = max(int(status.get("sync_count", 0)), int(status["bridge_sync_count"]))
        status["bridge_registered"] = True
        visual_bridge["source_hidden_final_count"] = int(final_source_hidden_count)
        visual_bridge["source_visibility_verified_final_count"] = int(
            final_source_visibility_verified_count
        )
        visual_bridge["source_visibility_verified_count"] = int(final_source_visibility_verified_count)
        visual_bridge["source_hidden_gprim_final_count"] = int(final_source_hidden_gprim_count)
        visual_bridge["source_visibility_verified_gprim_final_count"] = int(
            final_source_visibility_verified_gprim_count
        )
        return not missing_paths and bool(tracked_names)
    except Exception as exc:
        status["bridge_registered"] = False
        status["error_count"] = int(status.get("error_count", 0)) + 1
        status["last_error"] = f"robot_visual_bridge: {type(exc).__name__}: {exc}"
        return False


def _sync_robot_visual_transforms(uenv, visual_bridge: dict[str, object] | None = None) -> dict[str, object]:
    """Flush live articulation transforms to USD and verify the render tree.

    Isaac Lab's default Kit profiles deliberately keep ``/physics/updateToUsd``
    disabled. That is efficient for training, but a USD/Hydra video then keeps
    the imported RM65 link meshes at their spawn pose while PhysX moves the
    articulation. Use the official one-shot PhysX write-back API instead of
    changing the global setting or writing transforms into articulation prims
    ourselves. This function only mirrors simulation state to the renderer.
    """
    status = getattr(uenv, "_scripted_rigid_robot_visual_sync_status", None)
    if not isinstance(status, dict):
        status = {
            "registered": False,
            "sync_attempt_count": 0,
            "sync_count": 0,
            "usd_sync_count": 0,
            "fabric_forward_count": 0,
            "error_count": 0,
            "last_error": "",
            "last_warning": "",
            "last_method": "",
            "expected_link_names": list(RM65_RENDER_LINK_NAMES),
            "tracked_link_names": [],
            "missing_link_paths": [],
            "alignment_sample_count": 0,
            "last_link_alignment": {},
            "last_max_position_error_m": float("nan"),
            "last_max_orientation_error_rad": float("nan"),
            "max_position_error_m": 0.0,
            "max_orientation_error_rad": 0.0,
            "initial_physx_link_positions_m": {},
            "initial_usd_link_positions_m": {},
            "max_physx_link_motion_by_name_m": {},
            "max_usd_link_motion_by_name_m": {},
            "max_physx_link_motion_m": 0.0,
            "max_usd_link_motion_m": 0.0,
            "bridge_registered": False,
            "bridge_sync_count": 0,
        }
        setattr(uenv, "_scripted_rigid_robot_visual_sync_status", status)

    status["sync_attempt_count"] = int(status.get("sync_attempt_count", 0)) + 1
    status["last_error"] = ""
    status["last_warning"] = ""
    methods: list[str] = []
    sync_error = ""

    sim = getattr(uenv, "sim", None)
    try:
        sim_view = getattr(sim, "physics_sim_view", None)
        if sim_view is not None and hasattr(sim_view, "update_articulations_kinematic"):
            sim_view.update_articulations_kinematic()
            methods.append("update_articulations_kinematic")
    except Exception as exc:
        status["last_warning"] = f"update_articulations_kinematic: {type(exc).__name__}: {exc}"

    fabric_enabled = False
    try:
        fabric_enabled = bool(sim is not None and hasattr(sim, "is_fabric_enabled") and sim.is_fabric_enabled())
        if fabric_enabled and hasattr(sim, "forward"):
            sim.forward()
            status["fabric_forward_count"] = int(status.get("fabric_forward_count", 0)) + 1
            methods.append("isaaclab_forward")
    except Exception as exc:
        status["last_warning"] = f"isaaclab_forward: {type(exc).__name__}: {exc}"

    physx_iface = _get_physx_interface()
    if physx_iface is not None and hasattr(physx_iface, "update_transformations"):
        # Isaac Sim 5.1 exposes four parameters (the fourth is optional in the
        # Python binding).  Try the explicit form first, then retain support
        # for the two older signatures used by Isaac Sim 4.x/5.0.
        update_attempts = (
            ((False, True, False, False), "physx_update_transformations_4arg"),
            ((False, True, False), "physx_update_transformations_3arg"),
            ((False, True), "physx_update_transformations_2arg"),
        )
        for update_args, method_name in update_attempts:
            try:
                physx_iface.update_transformations(*update_args)
                status["usd_sync_count"] = int(status.get("usd_sync_count", 0)) + 1
                methods.append(method_name)
                sync_error = ""
                break
            except TypeError as exc:
                sync_error = f"update_transformations: {type(exc).__name__}: {exc}"
                continue
            except Exception as exc:
                sync_error = f"update_transformations: {type(exc).__name__}: {exc}"
                break
    elif not fabric_enabled:
        sync_error = "PhysX update_transformations interface is unavailable"

    visual_bridge = visual_bridge or getattr(uenv, "_scripted_robot_visual_bridge", None)
    manual_bridge_available = isinstance(visual_bridge, dict) and bool(visual_bridge.get("renderable"))
    if (
        any(method.startswith("physx_update_transformations") for method in methods)
        or "isaaclab_forward" in methods
        or manual_bridge_available
    ):
        status["registered"] = True
        if not manual_bridge_available:
            status["sync_count"] = int(status.get("sync_count", 0)) + 1
    else:
        status["registered"] = False
        status["error_count"] = int(status.get("error_count", 0)) + 1
        status["last_error"] = sync_error or "no render-transform synchronization path was available"

    if manual_bridge_available:
        methods.append("robot_visual_bridge_manual")
    status["last_method"] = "+".join(methods)

    # The render-only bridge is authoritative for the recorded arm.  It keeps
    # the original articulation visuals hidden and therefore must be updated
    # even when PhysX's optional USD readback API is unavailable.
    if manual_bridge_available:
        _sync_robot_visual_render_bridge(uenv, visual_bridge, status)
        if status.get("bridge_registered"):
            status["registered"] = True
            status["last_error"] = ""
        else:
            status["registered"] = False
        return status

    # Check the actual USD articulation prims. A perfectly aligned child ladle
    # bridge is insufficient when its Link1..Link6 parent visuals are stale.
    try:
        from pxr import Gf, Usd, UsdGeom

        import isaaclab.sim as sim_utils

        robot = uenv.scene["robot"]
        live_poses = robot.root_physx_view.get_link_transforms().clone()
        if not (torch.is_tensor(live_poses) and live_poses.ndim == 3):
            raise RuntimeError("PhysX articulation link transforms are unavailable")

        stage = sim_utils.get_current_stage()
        env_roots = [str(path) for path in uenv.scene.env_prim_paths]
        body_indices = {str(name): index for index, name in enumerate(robot.body_names)}
        expected_names = list(RM65_RENDER_LINK_NAMES)
        tracked_names = []
        missing_paths = []
        position_errors = []
        orientation_errors = []
        link_alignment: dict[str, object] = {}
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def _pose_matrix(position, quaternion_xyzw) -> Gf.Matrix4d:
            quat = Gf.Quatd(
                float(quaternion_xyzw[3]),
                Gf.Vec3d(
                    float(quaternion_xyzw[0]),
                    float(quaternion_xyzw[1]),
                    float(quaternion_xyzw[2]),
                ),
            )
            return Gf.Matrix4d(
                Gf.Matrix3d().SetRotate(quat),
                Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])),
            )

        def _matrix_error(actual: Gf.Matrix4d, expected: Gf.Matrix4d) -> tuple[float, float]:
            delta = (actual * expected.GetInverse()).GetOrthonormalized()
            translation = delta.ExtractTranslation()
            quat = delta.ExtractRotationQuat()
            real = max(-1.0, min(1.0, abs(float(quat.GetReal()))))
            return float(translation.GetLength()), float(2.0 * math.acos(real))

        initial_physx = status.setdefault("initial_physx_link_positions_m", {})
        initial_usd = status.setdefault("initial_usd_link_positions_m", {})
        for name in expected_names:
            body_id = body_indices.get(name)
            if body_id is None:
                missing_paths.append(f"<physx-body>/{name}")
                continue
            env_errors = []
            env_orientation_errors = []
            for env_id, env_root in enumerate(env_roots):
                path = f"{env_root}/Robot/{name}"
                prim = stage.GetPrimAtPath(path)
                if not (prim and prim.IsValid()):
                    missing_paths.append(path)
                    continue
                desired_world = _pose_matrix(live_poses[env_id, body_id, 0:3], live_poses[env_id, body_id, 3:7])
                actual_world = cache.GetLocalToWorldTransform(prim).GetOrthonormalized()
                pos_error, orient_error = _matrix_error(actual_world, desired_world)
                env_errors.append(pos_error)
                env_orientation_errors.append(orient_error)

                physx_position = [float(value) for value in desired_world.ExtractTranslation()]
                usd_position = [float(value) for value in actual_world.ExtractTranslation()]
                if env_id == 0:
                    initial_physx.setdefault(name, physx_position)
                    initial_usd.setdefault(name, usd_position)
                    initial_physx_position = initial_physx[name]
                    initial_usd_position = initial_usd[name]
                    physx_motion = math.sqrt(
                        sum(
                            (float(a) - float(b)) ** 2
                            for a, b in zip(physx_position, initial_physx_position, strict=True)
                        )
                    )
                    usd_motion = math.sqrt(
                        sum((float(a) - float(b)) ** 2 for a, b in zip(usd_position, initial_usd_position, strict=True))
                    )
                    status["max_physx_link_motion_m"] = max(
                        float(status.get("max_physx_link_motion_m", 0.0)), physx_motion
                    )
                    status["max_usd_link_motion_m"] = max(
                        float(status.get("max_usd_link_motion_m", 0.0)), usd_motion
                    )
                    physx_motion_by_name = status.setdefault("max_physx_link_motion_by_name_m", {})
                    usd_motion_by_name = status.setdefault("max_usd_link_motion_by_name_m", {})
                    physx_motion_by_name[name] = max(
                        float(physx_motion_by_name.get(name, 0.0)), physx_motion
                    )
                    usd_motion_by_name[name] = max(
                        float(usd_motion_by_name.get(name, 0.0)), usd_motion
                    )

            if env_errors:
                tracked_names.append(name)
                position_errors.extend(env_errors)
                orientation_errors.extend(env_orientation_errors)
                link_alignment[name] = {
                    "position_error_m": max(env_errors),
                    "orientation_error_rad": max(env_orientation_errors),
                }

        status["tracked_link_names"] = tracked_names
        status["missing_link_paths"] = sorted(set(missing_paths))
        status["last_link_alignment"] = link_alignment
        status["alignment_sample_count"] = int(status.get("alignment_sample_count", 0)) + 1
        if position_errors:
            last_position_error = max(position_errors)
            last_orientation_error = max(orientation_errors)
            status["last_max_position_error_m"] = last_position_error
            status["last_max_orientation_error_rad"] = last_orientation_error
            status["max_position_error_m"] = max(float(status.get("max_position_error_m", 0.0)), last_position_error)
            status["max_orientation_error_rad"] = max(
                float(status.get("max_orientation_error_rad", 0.0)), last_orientation_error
            )
    except Exception as exc:
        status["error_count"] = int(status.get("error_count", 0)) + 1
        status["last_error"] = f"robot_visual_alignment: {type(exc).__name__}: {exc}"

    return status


def _subscribe_physx_post_step(physx_iface, callback):
    """Subscribe using Isaac Sim's current three-argument post-step API."""
    subscribe = getattr(physx_iface, "subscribe_physics_on_step_events")
    attempts = (
        lambda: subscribe(callback, pre_step=False, order=1000),
        lambda: subscribe(callback, False, 1000),
        lambda: subscribe(callback, is_pre_step=False, order=1000),
        # Compatibility with older builds that did not expose an ordering argument.
        lambda: subscribe(callback, pre_step=False),
        lambda: subscribe(callback, False),
        lambda: subscribe(callback, is_pre_step=False),
    )
    last_error = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("PhysX post-step subscription failed")


def _install_render_sync_callback(
    uenv,
    robot_visual_bridge: dict[str, object] | None,
    mounted_ladle_visual: dict[str, object] | None,
    spoon_tip_id: int,
    food,
    food_visual_state: dict[str, object] | None,
) -> dict[str, object]:
    """Update render-only bridges after PhysX and before ``RecordVideo`` captures.

    Gymnasium's recorder captures inside ``env.step`` immediately after the
    underlying simulation returns.  A loop-level sync therefore appears one
    frame late in the video.  Isaac Sim exposes a post-step subscription on
    recent releases; older builds fall back to Isaac Lab's physics callback so
    the state remains correct even when the preferred API is unavailable.
    """
    status: dict[str, object] = {
        "registered": False,
        "registration": "",
        "callback_ticks": 0,
        "sync_count": 0,
        "proxy_sync_count": 0,
        "proxy_last_source": "",
        "initial_sync_completed": False,
        "stable_for_capture": False,
        "post_step_wrapper_required": False,
        "post_step_wrapper_registered": False,
        "post_step_wrapper_sync_count": 0,
        "error_count": 0,
        "last_error": "",
    }
    setattr(uenv, "_scripted_rigid_render_sync_status", status)

    def _render_sync_cb(_event) -> None:
        status["callback_ticks"] = int(status.get("callback_ticks", 0)) + 1
        try:
            # All render-only state is refreshed from the same post-physics
            # sample.  The proxy write precedes the ladle diagnostic so its
            # live PhysX pose is not compared against a previous-frame shell.
            robot_visual_sync = _sync_robot_visual_transforms(uenv, robot_visual_bridge)
            proxy_follow = _sync_spoon_particle_proxy_once(uenv)
            _sync_mounted_ladle_visual(uenv, mounted_ladle_visual, spoon_tip_id)
            _sync_physx_food_visuals(uenv, food, food_visual_state)
            status["sync_count"] = int(status.get("sync_count", 0)) + 1
            status["proxy_sync_count"] = (
                int(proxy_follow.get("write_count", 0)) if isinstance(proxy_follow, dict) else 0
            )
            status["proxy_last_source"] = (
                str(proxy_follow.get("last_source", "")) if isinstance(proxy_follow, dict) else ""
            )
            status["robot_visual_sync_count"] = int(robot_visual_sync.get("sync_count", 0))
            status["robot_visual_usd_sync_count"] = int(robot_visual_sync.get("usd_sync_count", 0))
            status["robot_visual_last_error"] = str(robot_visual_sync.get("last_error", ""))
            status["stable_for_capture"] = bool(
                robot_visual_sync.get("bridge_registered")
                and isinstance(mounted_ladle_visual, dict)
                and mounted_ladle_visual.get("source_hidden_verified")
                and int(mounted_ladle_visual.get("sync_count", 0)) > 0
                and mounted_ladle_visual.get("collision_alignment_ready")
                and int(proxy_follow.get("write_count", 0)) > 0
                if isinstance(proxy_follow, dict)
                else False
            )
            status["last_error"] = ""
        except Exception as exc:
            status["error_count"] = int(status.get("error_count", 0)) + 1
            status["last_error"] = f"{type(exc).__name__}: {exc}"
            if int(status["error_count"]) == 1:
                print(f"[ScriptedRigid][WARN] render sync callback failed: {status['last_error']}", flush=True)

    # Expose a private one-shot hook for the Gymnasium wrapper below.  Keeping
    # this out of ``status`` avoids serializing a Python callable into metrics.
    setattr(uenv, "_scripted_rigid_render_sync_once", _render_sync_cb)

    registered_via = None
    try:
        physx_iface = _get_physx_interface()
        if physx_iface is not None and hasattr(physx_iface, "subscribe_physics_on_step_events"):
            handle = _subscribe_physx_post_step(physx_iface, _render_sync_cb)
            setattr(uenv, "_scripted_rigid_render_sync_sub", handle)
            registered_via = "physx_post_step"
        elif physx_iface is not None and hasattr(physx_iface, "subscribe_physics_step_events"):
            handle = physx_iface.subscribe_physics_step_events(_render_sync_cb)
            setattr(uenv, "_scripted_rigid_render_sync_sub", handle)
            registered_via = "physx_step"
    except Exception as exc:
        status["last_error"] = f"{type(exc).__name__}: {exc}"

    if registered_via is None:
        try:
            uenv.sim.add_physics_callback("scripted_rigid_render_sync", _render_sync_cb)
            registered_via = "isaaclab_pre_step"
        except Exception as exc:
            status["last_error"] = f"{type(exc).__name__}: {exc}"

    status["post_step_wrapper_required"] = registered_via != "physx_post_step"
    if registered_via is not None:
        status["registered"] = True
        status["registration"] = registered_via
        # Run once before RecordVideo is created.  Physics callbacks are
        # normally invoked on the first simulation step, which is too late
        # for the reset/initial frame and leaves render-only food/tool bridges
        # one frame behind the live PhysX state.
        # Multiple sequential samples let the mounted-ladle collision check
        # reject the proxy's reset-time USD cache before recording can begin.
        for _ in range(4):
            _render_sync_cb(None)
            if bool(status.get("stable_for_capture")):
                break
        status["initial_sync_completed"] = bool(
            int(status.get("sync_count", 0)) > 0 and bool(status.get("stable_for_capture"))
        )
    else:
        # A few stripped-down Kit profiles expose neither PhysX subscription
        # API. Run the hook now so a later Gymnasium post-step wrapper can
        # still establish a truthful initial frame.
        for _ in range(4):
            _render_sync_cb(None)
            if bool(status.get("stable_for_capture")):
                break
        status["initial_sync_completed"] = bool(
            int(status.get("sync_count", 0)) > 0 and bool(status.get("stable_for_capture"))
        )
        print(
            f"[ScriptedRigid][WARN] render sync callback was not registered: {status['last_error']}",
            flush=True,
        )
    return status


def _wrap_video_env_with_post_step_render_sync(env, gym_module, uenv, status: dict[str, object]):
    """Ensure ``RecordVideo`` sees the state produced by the current step.

    Isaac Lab's ``SimulationContext.add_physics_callback`` is explicitly a
    pre-step hook.  If the native PhysX post-step subscription is unavailable,
    calling the sync only from that hook leaves the recorder one environment
    step behind.  This lightweight wrapper runs the same hook after the base
    environment returns and before ``RecordVideo`` captures its frame.
    """
    if not isinstance(status, dict) or not bool(status.get("post_step_wrapper_required")):
        return env
    if bool(status.get("post_step_wrapper_registered")):
        return env

    class _PostStepRenderSyncWrapper(gym_module.Wrapper):
        def step(self, action):
            result = self.env.step(action)
            callback = getattr(self.unwrapped, "_scripted_rigid_render_sync_once", None)
            if callable(callback):
                callback(None)
                status["post_step_wrapper_sync_count"] = int(
                    status.get("post_step_wrapper_sync_count", 0)
                ) + 1
                if not bool(status.get("registered")):
                    status["registered"] = True
                    status["registration"] = "gymnasium_post_step_wrapper"
            return result

    wrapped = _PostStepRenderSyncWrapper(env)
    status["post_step_wrapper_registered"] = True
    if not bool(status.get("registered")) and bool(status.get("initial_sync_completed")):
        status["registered"] = True
        status["registration"] = "gymnasium_post_step_wrapper"
    return wrapped


def _sync_spoon_particle_proxy_once(uenv) -> dict[str, object]:
    """Synchronize the kinematic ladle collision proxy immediately after reset.

    The environment registers the follow callback during its startup event,
    but reset can restore the proxy root to its authored spawn pose.  Calling
    the retained callback here makes the first visual/physics frame use the
    live ``spoon_tip`` pose instead of waiting for the first physics tick.
    """
    status = getattr(uenv, "_spoon_particle_proxy_follow_status", None)
    callback = getattr(uenv, "_rm65_spoon_particle_proxy_follow_sync", None)
    if not callable(callback):
        return status if isinstance(status, dict) else {}
    try:
        callback(None)
        if isinstance(status, dict):
            status["initial_sync_completed"] = bool(int(status.get("write_count", 0)) > 0)
    except Exception as exc:
        if isinstance(status, dict):
            status["initial_sync_error"] = f"{type(exc).__name__}: {exc}"
    return status if isinstance(status, dict) else {}


def _write_keyframe(camera, sim, output_path: Path) -> None:
    """Render and save one RGB frame after the latest physics state is visible."""
    from isaaclab.sensors import save_images_to_file

    for _ in range(3):
        sim.render()
        camera.update(sim.get_physics_dt())
    image = camera.data.output["rgb"][0:1].to(dtype=torch.float32)
    if image.max().item() > 1.0:
        image = image / 255.0
    save_images_to_file(image.clamp(0.0, 1.0).cpu(), str(output_path))


def _set_keyframe_camera_view(camera, uenv, eye, target) -> None:
    """Place the verification camera from a world-space look-at pair."""
    eyes = torch.tensor([list(eye)], dtype=torch.float32, device=uenv.device)
    targets = torch.tensor([list(target)], dtype=torch.float32, device=uenv.device)
    camera.set_world_poses_from_view(eyes=eyes, targets=targets)


def _tool_cavity_camera_views(
    uenv, spoon_tip_id: int
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Return ladle-cavity views in the robot's actual mounted-spoon frame."""
    from isaaclab.utils import math as math_utils

    robot = uenv.scene["robot"]
    tool_pos = robot.data.body_pos_w[0, spoon_tip_id]
    tool_quat = robot.data.body_quat_w[0, spoon_tip_id]
    # The r128 cavity SDF is authored in the mounted ladle mesh frame. Its
    # fixed spoon_tip offset is supplied to runtime counting and is also the
    # correct local origin for close-up evidence cameras.
    mesh_offset = torch.tensor(
        (
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[0]))),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[1]))),
            float(os.getenv("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", str(MOUNTED_LADLE_CAVITY_OFFSET_M[2]))),
        ),
        dtype=tool_pos.dtype,
        device=uenv.device,
    )
    target_local = mesh_offset + torch.tensor((0.025, 0.0, 0.001), dtype=tool_pos.dtype, device=uenv.device)
    # Keep these views close enough to expose the small 77 mm CAD ladle while
    # leaving enough working distance for the complete mesh to fit in frame.
    # The old 90 mm side views were nearly tangent to the cavity and rendered
    # the bowl as a thin orange line.
    eye_locals = {
        "top": mesh_offset + torch.tensor((0.025, 0.0, 0.190), dtype=tool_pos.dtype, device=uenv.device),
        "left": mesh_offset + torch.tensor((0.025, -0.190, 0.105), dtype=tool_pos.dtype, device=uenv.device),
        "right": mesh_offset + torch.tensor((0.025, 0.190, 0.105), dtype=tool_pos.dtype, device=uenv.device),
        "front": mesh_offset + torch.tensor((0.220, 0.0, 0.105), dtype=tool_pos.dtype, device=uenv.device),
        "front_left": mesh_offset + torch.tensor((0.180, -0.155, 0.105), dtype=tool_pos.dtype, device=uenv.device),
        "front_right": mesh_offset + torch.tensor((0.180, 0.155, 0.105), dtype=tool_pos.dtype, device=uenv.device),
    }
    target = math_utils.quat_apply(tool_quat.unsqueeze(0), target_local.unsqueeze(0))[0] + tool_pos
    views = {}
    for name, eye_local in eye_locals.items():
        eye = math_utils.quat_apply(tool_quat.unsqueeze(0), eye_local.unsqueeze(0))[0] + tool_pos
        views[name] = (
            tuple(float(value) for value in eye.tolist()),
            tuple(float(value) for value in target.tolist()),
        )
    return views


def _capture_pose_debug(uenv, food, spoon_tip_id: int, captured_ids: torch.Tensor, captured_local: torch.Tensor) -> str:
    """Summarize observed grains without mutating their physical state."""
    from isaaclab.utils import math as math_utils

    object_ids = torch.nonzero(captured_ids[0], as_tuple=False).flatten()
    if object_ids.numel() == 0:
        return "no_captured_grains"
    robot = uenv.scene["robot"]
    tool_pos = robot.data.body_pos_w[0, spoon_tip_id]
    tool_quat = robot.data.body_quat_w[0, spoon_tip_id]
    expected = math_utils.quat_apply(
        tool_quat.unsqueeze(0).expand(object_ids.numel(), -1), captured_local[0, object_ids]
    ) + tool_pos.unsqueeze(0)
    actual = food.reshape_view_to_data(food.root_physx_view.get_transforms().clone())[0, object_ids, :3]
    grain_err = torch.linalg.vector_norm(actual - expected, dim=-1)
    local_mean = _tool_frame_positions(uenv, food, spoon_tip_id)[0, object_ids].mean(dim=0)
    proxy_error = float("nan")
    try:
        proxy = uenv.scene["spoon_particle_proxy"]
        proxy_error = float(torch.linalg.vector_norm(proxy.data.root_pos_w[0] - tool_pos).item())
    except Exception:
        pass
    return (
        f"tool=({tool_pos[0].item():+.3f},{tool_pos[1].item():+.3f},{tool_pos[2].item():+.3f}) "
        f"local_mean=({local_mean[0].item():+.3f},{local_mean[1].item():+.3f},{local_mean[2].item():+.3f}) "
        f"grain_err_max={grain_err.max().item():.6f}m proxy_err={proxy_error:.6f}m"
    )


def _default_bowl_camera(
    uenv,
    mounted_ladle_visual: dict[str, object] | None = None,
    planned_tool_positions: torch.Tensor | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Choose a readable full-cell view containing the RM65 and the bowl.

    The previous default centered tightly on the bowl.  That was useful for
    checking grain retention, but it cropped the robot-mounted ladle and most
    of the arm out of the recorded video.  Build the target from the live
    articulation bounds so the framing follows scene calibration instead of a
    hard-coded robot pose.
    """
    robot_visual_bridge = getattr(uenv, "_scripted_robot_visual_bridge", None)
    bridge_is_authoritative = isinstance(robot_visual_bridge, dict) and bool(robot_visual_bridge.get("renderable"))
    origins = torch.as_tensor(
        getattr(uenv.scene, "env_origins", [[0.0, 0.0, 0.0]]),
        device=uenv.device,
        dtype=torch.float32,
    )
    if origins.ndim == 1:
        origins = origins.unsqueeze(0)
    bowl_cfg = getattr(getattr(getattr(uenv, "cfg", None), "scene", None), "bowl", None)
    init_state = getattr(bowl_cfg, "init_state", None) if bowl_cfg is not None else None
    bowl_pos_local = getattr(init_state, "pos", (0.45, -0.06, 0.18))
    bowl = origins[0] + torch.as_tensor(bowl_pos_local, device=uenv.device, dtype=torch.float32)

    # Include every live robot body in the framing.  This covers the fixed
    # base, shoulder links, wrist and spoon_tip without assuming a particular
    # reset joint pose or USD body ordering.
    points = [bowl]
    body_pos = None
    # Body origins alone are insufficient for imported meshes: a long link can
    # extend well beyond its rigid-body origin, and the terminal visual may be
    # authored under a child Xform whose bounds are not represented by
    # ``body_pos_w``. Include the robot visual tree itself when the stage is
    # available so the overview has a concrete geometric margin around the
    # wrist and end-effector.
    try:
        from pxr import Usd, UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        env_root = str(uenv.scene.env_prim_paths[0])
        robot_root = stage.GetPrimAtPath(f"{env_root}/Robot")
        if robot_root and robot_root.IsValid():
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                useExtentsHint=True,
            )
            robot_range = bbox_cache.ComputeWorldBound(robot_root).ComputeAlignedRange()
            robot_min = robot_range.GetMin()
            robot_max = robot_range.GetMax()
            robot_bounds = torch.tensor(
                (
                    (float(robot_min[0]), float(robot_min[1]), float(robot_min[2])),
                    (float(robot_max[0]), float(robot_max[1]), float(robot_max[2])),
                ),
                device=uenv.device,
                dtype=torch.float32,
            )
            if torch.isfinite(robot_bounds).all() and not bridge_is_authoritative:
                points.append(robot_bounds)
    except Exception:
        # The live body positions below remain a valid fallback for scenes
        # where the USD stage has no authored robot bounds yet.
        pass
    # The render-only bridge is the visible arm in video mode.  Its bounds are
    # independent of stale articulation USD transforms, so include them even
    # when the original `/Robot` hierarchy reports only its reset pose.
    bridge_bounds = _robot_visual_bridge_world_bounds(uenv, robot_visual_bridge)
    if bridge_bounds is not None:
        lower_bound, upper_bound = bridge_bounds
        points.append(
            torch.tensor(
                (
                    (float(lower_bound[0]), float(lower_bound[1]), float(lower_bound[2])),
                    (float(upper_bound[0]), float(upper_bound[1]), float(upper_bound[2])),
                ),
                device=uenv.device,
                dtype=torch.float32,
            )
        )
    try:
        robot = uenv.scene["robot"]
        body_pos = getattr(getattr(robot, "data", None), "body_pos_w", None)
        if torch.is_tensor(body_pos) and body_pos.ndim == 3 and body_pos.shape[0] > 0:
            live_points = body_pos[0]
            finite = torch.isfinite(live_points).all(dim=-1)
            if bool(finite.any().item()):
                points.append(live_points[finite])
        root_pos = getattr(getattr(robot, "data", None), "root_pos_w", None)
        if torch.is_tensor(root_pos) and root_pos.ndim >= 2 and root_pos.shape[0] > 0:
            points.append(root_pos[0:1])
    except Exception:
        # The bowl-only fallback remains valid for unusual diagnostic scenes
        # that do not expose an articulation entity.
        pass

    # The reset articulation bounds are not enough for a scripted run: the
    # spoon_tip deliberately descends, sweeps, and retreats. Include all
    # planned world-space tip positions so the end-effector remains in frame
    # for the whole video rather than only at the first frame.
    if torch.is_tensor(planned_tool_positions):
        planned = planned_tool_positions.to(device=uenv.device, dtype=torch.float32)
        if planned.ndim == 3:
            planned = planned[0]
        if planned.ndim == 2 and planned.shape[-1] == 3:
            finite = torch.isfinite(planned).all(dim=-1)
            if bool(finite.any().item()):
                points.append(planned[finite])

    # Body origins do not include the referenced ladle geometry.  Add its
    # world-space bounds explicitly so the camera target and distance reserve
    # room for the actual tool instead of framing only the robot links.
    ladle_bounds = _mounted_ladle_world_bounds(uenv, mounted_ladle_visual)
    if ladle_bounds is not None:
        lower_bound, upper_bound = ladle_bounds
        points.append(
            torch.tensor(
                (
                    (float(lower_bound[0]), float(lower_bound[1]), float(lower_bound[2])),
                    (float(upper_bound[0]), float(upper_bound[1]), float(upper_bound[2])),
                ),
                device=uenv.device,
                dtype=torch.float32,
            )
        )

    all_points = torch.cat([point.reshape(-1, 3) for point in points], dim=0)
    lower = all_points.min(dim=0).values
    upper = all_points.max(dim=0).values
    # Reserve explicit geometry margin for the wrist/ladle meshes around their
    # body origins. This is intentionally world-axis aligned so the fixed
    # oblique overview stays stable while the spoon rotates.
    padding = torch.tensor((0.10, 0.10, 0.08), device=uenv.device, dtype=lower.dtype)
    lower = lower - padding
    upper = upper + padding
    scene_center = 0.5 * (lower + upper)
    if ladle_bounds is not None:
        tool_anchor = torch.tensor(
            (
                (float(ladle_bounds[0][0]) + float(ladle_bounds[1][0])) * 0.5,
                (float(ladle_bounds[0][1]) + float(ladle_bounds[1][1])) * 0.5,
                (float(ladle_bounds[0][2]) + float(ladle_bounds[1][2])) * 0.5,
            ),
            device=uenv.device,
            dtype=lower.dtype,
        )
    elif torch.is_tensor(planned_tool_positions):
        planned_anchor = planned_tool_positions.to(device=uenv.device, dtype=lower.dtype).reshape(-1, 3)
        finite_anchor = planned_anchor[torch.isfinite(planned_anchor).all(dim=-1)]
        tool_anchor = finite_anchor.mean(dim=0) if finite_anchor.numel() else scene_center
    else:
        tool_anchor = scene_center
    # The tool is the primary subject, while the complete bridge bounds below
    # remain a hard framing constraint. This avoids a bowl-centred view that
    # technically contains the arm but makes the mounted ladle unreadable.
    target = 0.68 * tool_anchor + 0.32 * scene_center
    target[2] = target[2] + 0.025

    # Look from the robot/base side of the workcell.  The former +X/-Y view
    # looked through the bowl toward the wrist, so the bowl hid the terminal
    # link and made a stale arm especially hard to notice.  A base-relative
    # diagonal keeps the complete chain and the mounted ladle separated in
    # depth while remaining stable as the spoon sweeps.
    base_point = None
    try:
        robot = uenv.scene["robot"]
        root_pos = getattr(getattr(robot, "data", None), "root_pos_w", None)
        if torch.is_tensor(root_pos) and root_pos.ndim >= 2 and root_pos.shape[0] > 0:
            base_point = root_pos[0, :3]
        elif torch.is_tensor(body_pos) and body_pos.ndim == 3 and body_pos.shape[0] > 0:
            base_point = body_pos[0, 0, :3]
    except Exception:
        base_point = None
    if torch.is_tensor(base_point):
        base_xy = base_point[:2] - bowl[:2]
        if float(torch.linalg.vector_norm(base_xy).item()) < 1.0e-4:
            base_xy = torch.tensor((-1.0, 0.75), device=uenv.device, dtype=target.dtype)
    else:
        base_xy = torch.tensor((-1.0, 0.75), device=uenv.device, dtype=target.dtype)
    base_xy = base_xy / torch.linalg.vector_norm(base_xy).clamp_min(1.0e-6)
    lateral_xy = torch.stack((base_xy[1], -base_xy[0]))
    view_xy = 0.78 * base_xy + 0.62 * lateral_xy
    tool_view = torch.cat((view_xy, torch.ones((1,), device=uenv.device, dtype=target.dtype) * 0.82))
    tool_view = tool_view / torch.linalg.vector_norm(tool_view).clamp_min(1.0e-6)

    # Fit the fixed camera against the actual perspective frustum instead of a
    # scalar scene-span heuristic. The fit keeps the ladle readable while the
    # complete arm remains inside a 6% safe border at every planned waypoint.
    forward = -tool_view
    world_up = torch.tensor((0.0, 0.0, 1.0), device=uenv.device, dtype=target.dtype)
    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.vector_norm(right).clamp_min(1.0e-6)
    view_up = torch.linalg.cross(right, forward)
    view_up = view_up / torch.linalg.vector_norm(view_up).clamp_min(1.0e-6)
    image_width = 1280.0
    image_height = 720.0
    focal = image_width * SCRIPTED_CAMERA_FOCAL_LENGTH_MM / SCRIPTED_CAMERA_HORIZONTAL_APERTURE_MM
    horizontal_limit = (0.5 - SCRIPTED_CAMERA_SAFE_MARGIN) * image_width / focal
    vertical_limit = (0.5 - SCRIPTED_CAMERA_SAFE_MARGIN) * image_height / focal
    fit_points = all_points

    def _fits(distance: torch.Tensor) -> bool:
        eye_candidate = target + distance * tool_view
        relative = fit_points - eye_candidate
        depth = torch.sum(relative * forward, dim=-1)
        horizontal = torch.sum(relative * right, dim=-1)
        vertical = torch.sum(relative * view_up, dim=-1)
        valid = depth > 0.05
        if not bool(valid.all().item()):
            return False
        return bool(
            (torch.abs(horizontal[valid] / depth[valid]) <= horizontal_limit).all().item()
            and (torch.abs(vertical[valid] / depth[valid]) <= vertical_limit).all().item()
        )

    low = torch.tensor(0.65, device=uenv.device, dtype=target.dtype)
    high = torch.tensor(3.20, device=uenv.device, dtype=target.dtype)
    if not _fits(high):
        high = torch.tensor(5.0, device=uenv.device, dtype=target.dtype)
    for _ in range(32):
        mid = 0.5 * (low + high)
        if _fits(mid):
            high = mid
        else:
            low = mid
    camera_distance = float(high.item() * 1.04)
    eye = target + camera_distance * tool_view
    return tuple(float(x) for x in eye.tolist()), tuple(float(x) for x in target.tolist())


def _resolve_camera_view(
    uenv,
    args: argparse.Namespace,
    mounted_ladle_visual: dict[str, object] | None = None,
    planned_tool_positions: torch.Tensor | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return the single camera view used for both video and verification frames."""
    eye = _parse_vec3(args.camera_eye)
    target = _parse_vec3(args.camera_target)
    default_eye, default_target = _default_bowl_camera(
        uenv,
        mounted_ladle_visual,
        planned_tool_positions=planned_tool_positions,
    )
    return (default_eye if eye is None else eye), (default_target if target is None else target)


def _configure_visual_usd_sync(args: argparse.Namespace) -> list[str]:
    """Enable the USD readback path needed by the recorded robot visuals.

    Isaac Lab's throughput-oriented experiences disable both PhysX-to-USD and
    Fabric transform updates.  The scripted verifier intentionally trades that
    performance for a truthful viewport: the recorder reads Hydra/USD, so the
    articulation links must be authored there before each frame is captured.
    """
    requested = bool(args.visual_usd_sync and (args.video or args.keyframes))
    if not requested:
        return []
    kit_args = [
        "--/physics/updateToUsd=true",
        "--/physics/updateVelocitiesToUsd=false",
        # Direct GPU mode can suppress the CPU readback used by the USD writer.
        "--/physics/suppressReadback=false",
    ]
    if bool(args.use_fabric):
        kit_args.extend(
            (
                "--/physics/fabricUpdateTransformations=true",
                "--/physics/fabricUpdateJointStates=true",
            )
        )
    return kit_args


def _apply_visual_usd_sync_settings(enabled: bool) -> dict[str, object]:
    """Apply the renderer-facing PhysX settings after Kit startup as a fallback."""
    result: dict[str, object] = {"enabled": bool(enabled), "applied": False, "error": ""}
    if not enabled:
        return result
    try:
        import carb

        settings = carb.settings.get_settings()
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateVelocitiesToUsd", False)
        settings.set_bool("/physics/suppressReadback", False)
        result["applied"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _metric_env0(metrics: dict, key: str) -> float:
    value = metrics.get(key, None)
    if torch.is_tensor(value):
        if value.numel() == 0:
            return float("nan")
        return float(value.flatten()[0].item())
    try:
        return float(value)
    except Exception:
        return float("nan")


def _contact_force_norm(scene, sensor_name: str) -> float:
    """Return the summed filtered-contact force for env 0 when the sensor is available."""
    try:
        if sensor_name not in scene.keys():
            return float("nan")
        sensor = scene[sensor_name]
        forces = getattr(getattr(sensor, "data", None), "force_matrix_w", None)
        if forces is None or not torch.is_tensor(forces) or forces.ndim != 4 or forces.shape[0] < 1:
            return float("nan")
        return float(torch.linalg.vector_norm(forces[0].reshape(-1, 3), dim=-1).sum().item())
    except Exception:
        return float("nan")


def _spoon_rim_clearance(uenv, spoon_tip_id: int, rim_height: float) -> float:
    robot = uenv.scene["robot"]
    bowl = uenv.scene["bowl"]
    tool_z = robot.data.body_pos_w[0, spoon_tip_id, 2]
    bowl_pos = getattr(getattr(bowl, "data", None), "root_pos_w", None)
    if bowl_pos is None:
        origins = torch.as_tensor(uenv.scene.env_origins, device=uenv.device, dtype=tool_z.dtype)
        bowl_cfg = getattr(getattr(uenv.cfg, "scene", None), "bowl", None)
        bowl_init = getattr(bowl_cfg, "init_state", None) if bowl_cfg is not None else None
        bowl_local = getattr(bowl_init, "pos", (0.45, -0.06, 0.18))
        bowl_pos = origins + torch.as_tensor(bowl_local, device=uenv.device, dtype=tool_z.dtype)
    if not torch.is_tensor(bowl_pos):
        bowl_pos = torch.as_tensor(bowl_pos, device=uenv.device, dtype=tool_z.dtype)
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)
    return float((tool_z - (bowl_pos[0, 2] + float(rim_height))).item())


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    t = torch.clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _slerp_wxyz(start: torch.Tensor, end: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Batched shortest-path quaternion interpolation for the visual-only IK path."""
    start = start / torch.linalg.vector_norm(start, dim=-1, keepdim=True).clamp_min(1.0e-8)
    end = end / torch.linalg.vector_norm(end, dim=-1, keepdim=True).clamp_min(1.0e-8)
    dot = torch.sum(start * end, dim=-1, keepdim=True)
    end = torch.where((dot < 0.0).expand_as(end), -end, end)
    dot = torch.abs(dot).clamp(-1.0, 1.0)
    linear = start + (end - start) * t.unsqueeze(-1)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    near = sin_theta.abs() < 1.0e-5
    a = torch.sin((1.0 - t.unsqueeze(-1)) * theta) / sin_theta.clamp_min(1.0e-8)
    b = torch.sin(t.unsqueeze(-1) * theta) / sin_theta.clamp_min(1.0e-8)
    spherical = a * start + b * end
    result = torch.where(near.expand_as(spherical), linear, spherical)
    return result / torch.linalg.vector_norm(result, dim=-1, keepdim=True).clamp_min(1.0e-8)


def _bowl_pose(uenv, dtype: torch.dtype) -> torch.Tensor:
    bowl = uenv.scene["bowl"]
    pos = getattr(getattr(bowl, "data", None), "root_pos_w", None)
    if pos is None:
        origins = torch.as_tensor(uenv.scene.env_origins, device=uenv.device, dtype=dtype)
        bowl_cfg = getattr(getattr(uenv.cfg, "scene", None), "bowl", None)
        bowl_init = getattr(bowl_cfg, "init_state", None) if bowl_cfg is not None else None
        bowl_local = getattr(bowl_init, "pos", (0.45, -0.06, 0.18))
        pos = origins + torch.as_tensor(bowl_local, device=uenv.device, dtype=dtype)
    if not torch.is_tensor(pos):
        pos = torch.as_tensor(pos, device=uenv.device, dtype=dtype)
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    return pos


def _make_mounted_ladle_path(
    uenv,
    args: argparse.Namespace,
    spoon_tip_id: int,
    target_quat_w: torch.Tensor,
) -> dict[str, torch.Tensor | int]:
    """Build a bowl-relative, time-scheduled five-phase spoon-tip path.

    This intentionally bypasses the training command's progress gate. Metrics
    are derived from these phase boundaries, so they describe the actual IK
    command rather than a policy-facing reward state machine.
    """
    robot = uenv.scene["robot"]
    dtype = robot.data.body_pos_w.dtype
    device = uenv.device
    bowl_pos = _bowl_pose(uenv, dtype)
    current_pos = robot.data.body_pos_w[:, spoon_tip_id].clone()
    current_quat = robot.data.body_quat_w[:, spoon_tip_id].clone()
    nenv = current_pos.shape[0]

    base_x = 0.02 if args.wp_bottom_x is None else float(args.wp_bottom_x)
    base_y = -0.01 if args.wp_bottom_y is None else float(args.wp_bottom_y)
    entry_back = 0.025 if args.sem_entry_back is None else float(args.sem_entry_back)
    entry_height = 0.15 if args.sem_entry_height is None else float(args.sem_entry_height)
    sweep_length = 0.075 if args.sem_sweep_length is None else float(args.sem_sweep_length)
    lift_height = 0.15 if args.sem_lift_height is None else float(args.sem_lift_height)
    scoop_z = float(args.direct_scoop_z if args.sem_target_z is None else args.sem_target_z)

    # Rigid food is initialized at bowl-frame z=0.015..0.040 m. Keep the
    # ladle mouth inside that volume during the sweep instead of interpreting
    # `insert_depth` from the bowl rim, which can put it below the bowl floor.
    base = bowl_pos + torch.tensor([base_x, base_y, scoop_z], device=device, dtype=dtype)
    entry = base + torch.tensor([-entry_back, 0.0, entry_height], device=device, dtype=dtype)
    insert = base + torch.tensor([-entry_back, 0.0, 0.0], device=device, dtype=dtype)
    sweep = insert + torch.tensor([sweep_length, 0.0, 0.0], device=device, dtype=dtype)
    lift = sweep + torch.tensor([-0.015, 0.0, lift_height], device=device, dtype=dtype)

    q_entry = current_quat
    q_insert = target_quat_w.to(device=device, dtype=dtype).reshape(nenv, 4)
    q_sweep = q_insert
    q_lift = q_insert
    return {
        "positions": torch.stack((current_pos, entry, insert, sweep, lift), dim=1),
        "quaternions": torch.stack((q_entry, q_entry, q_insert, q_sweep, q_lift), dim=1),
        "approach_steps": max(1, int(args.approach_steps)),
        "insert_steps": max(1, int(args.insert_steps)),
        "sweep_steps": max(1, int(args.sweep_steps)),
        "lift_steps": max(1, int(args.lift_steps)),
        "hold_steps": max(1, int(args.hold_steps)),
    }


def _mounted_ladle_command(path: dict[str, torch.Tensor | int], step: int) -> tuple[torch.Tensor, int, float]:
    durations = [
        int(path["approach_steps"]),
        int(path["insert_steps"]),
        int(path["sweep_steps"]),
        int(path["lift_steps"]),
        int(path["hold_steps"]),
    ]
    positions = path["positions"]
    quaternions = path["quaternions"]
    assert torch.is_tensor(positions) and torch.is_tensor(quaternions)
    elapsed = int(step)
    phase = 4
    local_t = 1.0
    for idx, duration in enumerate(durations):
        if elapsed < duration:
            phase = idx
            local_t = float(elapsed) / float(max(duration, 1))
            break
        elapsed -= duration
    t = _smoothstep(torch.full((positions.shape[0],), local_t, device=positions.device, dtype=positions.dtype))
    if phase >= 4:
        pose = torch.cat((positions[:, 4], quaternions[:, 4]), dim=1)
    else:
        pos = positions[:, phase] + (positions[:, phase + 1] - positions[:, phase]) * t.unsqueeze(1)
        quat = _slerp_wxyz(quaternions[:, phase], quaternions[:, phase + 1], t)
        pose = torch.cat((pos, quat), dim=1)
    return pose, phase, float(local_t)


def _rm65_model_tip_transform(
    joints_rad,
    link6_to_spoon_tip_pos: tuple[float, float, float] = CAD_LINK6_TO_SPOON_TIP_POS,
    link6_to_spoon_tip_quat_wxyz: tuple[float, float, float, float] = CAD_LINK6_TO_SPOON_TIP_QUAT_WXYZ,
):
    """Forward kinematics for the checked-in RM65 URDF's ``spoon_tip`` frame.

    Isaac's differential controller can settle in a local minimum for the
    long descent into this bowl.  This small model is used only to generate a
    globally solved joint-space demo path before simulation starts.
    """
    import numpy as np

    def _rot_xyz(roll: float, pitch: float, yaw: float):
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_x = np.array(((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr)))
        rot_y = np.array(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)))
        rot_z = np.array(((cy, -sy, 0.0), (sy, cy, 0.0), (0.0, 0.0, 1.0)))
        return rot_z @ rot_y @ rot_x

    def _transform(pos=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
        value = np.eye(4)
        value[:3, :3] = _rot_xyz(*rpy)
        value[:3, 3] = np.asarray(pos, dtype=np.float64)
        return value

    origins = (
        ((0.0, 0.0, 0.2405), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (math.pi / 2.0, -math.pi / 2.0, 0.0)),
        ((0.256, 0.0, 0.0), (0.0, 0.0, math.pi / 2.0)),
        ((0.0, -0.21, 0.0), (math.pi / 2.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (-math.pi / 2.0, 0.0, 0.0)),
        ((0.0, -0.1725, 0.0), (math.pi / 2.0, 0.0, 0.0)),
    )
    value = np.eye(4)
    for joint, (pos, rpy) in zip(joints_rad, origins):
        value = value @ _transform(pos, rpy) @ _transform(rpy=(0.0, 0.0, float(joint)))
    qw, qx, qy, qz = (float(value) for value in link6_to_spoon_tip_quat_wxyz)
    quat_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if quat_norm <= 1.0e-12:
        raise ValueError("Link6-to-spoon_tip quaternion must be non-zero.")
    qw, qx, qy, qz = (component / quat_norm for component in (qw, qx, qy, qz))
    tip_transform = np.eye(4)
    tip_transform[:3, :3] = np.array(
        (
            (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)),
            (2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)),
            (2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)),
        ),
        dtype=np.float64,
    )
    tip_transform[:3, 3] = np.asarray(link6_to_spoon_tip_pos, dtype=np.float64)
    return value @ tip_transform


def _pose_transform_wxyz(position, quaternion_wxyz):
    """Return a homogeneous transform from an Isaac Lab pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    quat = np.asarray(quaternion_wxyz, dtype=np.float64)
    quat = quat / max(float(np.linalg.norm(quat)), 1.0e-12)
    value = np.eye(4)
    value[:3, :3] = Rotation.from_quat((quat[1], quat[2], quat[3], quat[0])).as_matrix()
    value[:3, 3] = np.asarray(position, dtype=np.float64)
    return value


def _solve_rm65_joint_ik(
    target_model,
    seed,
    *,
    link6_to_spoon_tip_pos: tuple[float, float, float],
    link6_to_spoon_tip_quat_wxyz: tuple[float, float, float, float],
):
    """Solve a full-pose RM65 target using bounded nonlinear least squares."""
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    lower = np.asarray([limit[0] for limit in RM65_JOINT_LIMITS_RAD], dtype=np.float64)
    upper = np.asarray([limit[1] for limit in RM65_JOINT_LIMITS_RAD], dtype=np.float64)
    desired_pos = target_model[:3, 3].copy()
    desired_rot = target_model[:3, :3].copy()

    def _residual(joints):
        result = _rm65_model_tip_transform(joints, link6_to_spoon_tip_pos, link6_to_spoon_tip_quat_wxyz)
        position_error = (result[:3, 3] - desired_pos) / 0.01
        orientation_error = Rotation.from_matrix(desired_rot.T @ result[:3, :3]).as_rotvec()
        return np.concatenate((position_error, 0.25 * orientation_error))

    seed = np.clip(np.asarray(seed, dtype=np.float64), lower + 1.0e-6, upper - 1.0e-6)
    solution = least_squares(
        _residual,
        seed,
        bounds=(lower, upper),
        ftol=1.0e-12,
        xtol=1.0e-12,
        gtol=1.0e-12,
        max_nfev=3000,
    )
    result = _rm65_model_tip_transform(solution.x, link6_to_spoon_tip_pos, link6_to_spoon_tip_quat_wxyz)
    position_error_m = float(np.linalg.norm(result[:3, 3] - desired_pos))
    orientation_error_rad = float(Rotation.from_matrix(desired_rot.T @ result[:3, :3]).magnitude())
    return solution.x, position_error_m, orientation_error_rad, bool(solution.success), int(solution.nfev)


def _level_cavity_world_rotation(sweep_world_rotation):
    """Build a right-handed spoon-tip rotation with cavity +Z aligned to world +Z."""
    import numpy as np

    world_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    forward = np.asarray(sweep_world_rotation[:3, 0], dtype=np.float64).copy()
    forward -= world_up * float(np.dot(forward, world_up))
    if float(np.linalg.norm(forward)) <= 1.0e-8:
        # This branch is only a numerical fallback for an already-vertical
        # local X axis; keep a deterministic horizontal yaw in that case.
        forward = np.asarray(sweep_world_rotation[:3, 1], dtype=np.float64).copy()
        forward -= world_up * float(np.dot(forward, world_up))
    forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
    lateral = np.cross(world_up, forward)
    lateral /= max(float(np.linalg.norm(lateral)), 1.0e-12)
    return np.column_stack((forward, lateral, world_up))


def _slerp_rotation_matrix(start_rotation, end_rotation, fraction: float):
    """Return a shortest-path rotation between two 3x3 target frames."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    fraction = min(max(float(fraction), 0.0), 1.0)
    rotations = Rotation.from_matrix(np.stack((start_rotation, end_rotation), axis=0))
    return Slerp((0.0, 1.0), rotations)((fraction,)).as_matrix()[0]


def _make_joint_ik_scoop_path(
    uenv,
    args: argparse.Namespace,
    spoon_tip_id: int,
    link6_to_spoon_tip_pos: tuple[float, float, float],
    link6_to_spoon_tip_quat_wxyz: tuple[float, float, float, float],
) -> dict:
    """Solve a globally seeded, bowl-relative joint-space scoop trajectory.

    The live tool pose is used to map the URDF model into Isaac's world frame.
    This keeps the calibration valid for each replicated environment and makes
    any non-reachable keypoint fail explicitly before the video is recorded.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    robot = uenv.scene["robot"]
    device = uenv.device
    dtype = robot.data.joint_pos.dtype
    arm_joint_ids, arm_joint_names = robot.find_joints(RM65_ARM_JOINT_NAMES, preserve_order=True)
    if arm_joint_names != RM65_ARM_JOINT_NAMES:
        raise RuntimeError(f"Unable to resolve RM65 arm joints in order: got {arm_joint_names}.")

    current_joints = robot.data.joint_pos[:, arm_joint_ids].detach().cpu().numpy()
    current_tip_pos = robot.data.body_pos_w[:, spoon_tip_id].detach().cpu().numpy()
    current_tip_quat = robot.data.body_quat_w[:, spoon_tip_id].detach().cpu().numpy()
    bowl_pos = _bowl_pose(uenv, dtype).detach().cpu().numpy()
    reference = {
        name: np.radians(np.asarray(values, dtype=np.float64)) for name, values in RM65_JOINT_IK_REFERENCE_DEG.items()
    }
    carry_pitch_rad = math.radians(float(args.joint_lift_carry_pitch_deg))
    carry_rotation = np.array(
        (
            (math.cos(carry_pitch_rad), 0.0, math.sin(carry_pitch_rad)),
            (0.0, 1.0, 0.0),
            (-math.sin(carry_pitch_rad), 0.0, math.cos(carry_pitch_rad)),
        ),
        dtype=np.float64,
    )
    entry_height = float(args.sem_entry_height) if args.sem_entry_height is not None else 0.15
    lift_height = float(args.sem_lift_height) if args.sem_lift_height is not None else 0.15
    scoop_z = float(args.direct_scoop_z)
    target_positions = []
    target_quaternions = []
    diagnostics = []
    all_waypoints = []
    # Keep the loaded ladle at its sweep attitude until its real cavity is
    # outside the bowl.  The visible mesh maps spoon_tip +X to the ladle
    # handle, so the post-clear positive local-Y carry tilt gives gravity a
    # +X component that settles independent grains toward the closed handle
    # side instead of the open lip. Every endpoint remains full-pose IK.
    lift_keypoints = (
        # Finish the handle-side carry tilt before any upward motion.  The
        # prior ordering lifted the open lip first, so grains escaped while
        # the ladle was still below the bowl rim.
        ("lift_carry_tilt", 0.00, 0.00, 1.00),
        ("lift_rise_1", 0.42, 0.00, 1.00),
        ("lift_rise_2", 0.80, 0.00, 1.00),
        ("lift_clear", 0.99, 0.00, 1.00),
        ("lift_settle", 0.99, 0.00, 1.00),
        ("lift_retreat", 0.99, 1.00, 1.00),
        ("lift", 1.00, 1.00, 1.00),
    )
    target_names = ("entry", "insert", "sweep", *(name for name, _, _, _ in lift_keypoints))

    for env_id in range(current_joints.shape[0]):
        bowl = bowl_pos[env_id]
        insert = bowl + np.asarray((float(args.joint_entry_x), float(args.joint_entry_y), scoop_z))
        entry = insert + np.asarray((0.0, 0.0, entry_height))
        sweep = insert + np.asarray((float(args.joint_sweep_length), 0.0, 0.0))
        desired_points = {
            "entry": entry,
            "insert": insert,
            "sweep": sweep,
        }
        for name, height_fraction, retreat_fraction, _ in lift_keypoints:
            point = sweep + np.asarray(
                (-retreat_fraction * float(args.joint_lift_retreat), 0.0, height_fraction * lift_height)
            )
            desired_points[name] = point

        model_at_reset = _rm65_model_tip_transform(
            current_joints[env_id], link6_to_spoon_tip_pos, link6_to_spoon_tip_quat_wxyz
        )
        live_at_reset = _pose_transform_wxyz(current_tip_pos[env_id], current_tip_quat[env_id])
        world_from_model = live_at_reset @ np.linalg.inv(model_at_reset)
        model_from_world = np.linalg.inv(world_from_model)
        # Use the live articulation orientation as the sweep reference.  The
        # offline URDF FK remains useful for finding candidate joint targets,
        # but it is not authoritative for the mounted USD articulation away
        # from reset.  The runtime controller receives these world-frame poses
        # and closes the loop with Isaac's actual Jacobian and spoon_tip pose.
        sweep_world_rotation = live_at_reset[:3, :3].copy()
        level_world_rotation = _level_cavity_world_rotation(sweep_world_rotation)
        if args.joint_lift_level_cavity:
            lift_world_rotation = level_world_rotation
        else:
            lift_world_rotation = level_world_rotation @ carry_rotation
        target_world_rotations = {
            "entry": sweep_world_rotation,
            "insert": sweep_world_rotation,
            "sweep": sweep_world_rotation,
        }
        for name, _, _, rotation_fraction in lift_keypoints:
            target_world_rotations[name] = _slerp_rotation_matrix(
                sweep_world_rotation, lift_world_rotation, rotation_fraction
            )
        solved = [current_joints[env_id].copy()]
        world_quaternions = [current_tip_quat[env_id].copy()]
        env_diagnostics = []

        for name in target_names:
            target_world = np.eye(4)
            target_world[:3, :3] = target_world_rotations[name]
            target_world[:3, 3] = desired_points[name]
            target_model = model_from_world @ target_world

            # The known posture is a stable global seed. Also try the prior
            # waypoint so small bowl calibration changes preserve continuity.
            candidates = []
            reference_seed = reference.get(name, reference["lift"])
            for seed in (reference_seed, solved[-1]):
                candidate = _solve_rm65_joint_ik(
                    target_model,
                    seed,
                    link6_to_spoon_tip_pos=link6_to_spoon_tip_pos,
                    link6_to_spoon_tip_quat_wxyz=link6_to_spoon_tip_quat_wxyz,
                )
                candidates.append(candidate)
            solution, pos_error, ori_error, converged, nfev = min(
                candidates,
                key=lambda item: float(item[1]) + 0.01 * float(item[2]),
            )
            if not converged or pos_error > float(args.joint_ik_max_solve_error):
                raise RuntimeError(
                    "joint_ik could not solve "
                    f"env={env_id} keypoint={name}: pos_error={pos_error:.4f} m, "
                    f"orientation_error={ori_error:.3f} rad."
                )
            solved.append(solution)
            # scipy returns (x, y, z, w); Isaac uses (w, x, y, z).
            world_quaternions.append(np.roll(Rotation.from_matrix(target_world[:3, :3]).as_quat(), 1))
            env_diagnostics.append(
                {
                    "name": name,
                    "target_world_m": [float(value) for value in desired_points[name]],
                    "cavity_up_world": [float(value) for value in target_world[:3, 2]],
                    "gravity_in_cavity": [
                        float(value)
                        for value in (target_world[:3, :3].T @ np.asarray((0.0, 0.0, -1.0)))
                    ],
                    "joint_target_rad": [float(value) for value in solution],
                    "position_error_m": float(pos_error),
                    "orientation_error_rad": float(ori_error),
                    "solver_iterations": int(nfev),
                }
            )

        all_waypoints.append(np.stack(solved, axis=0))
        target_positions.append(
            np.stack((current_tip_pos[env_id], *(desired_points[name] for name in target_names)), axis=0)
        )
        target_quaternions.append(np.stack(world_quaternions, axis=0))
        diagnostics.append(env_diagnostics)

    return {
        "joint_waypoints": torch.as_tensor(np.stack(all_waypoints), device=device, dtype=dtype),
        "tip_positions": torch.as_tensor(np.stack(target_positions), device=device, dtype=dtype),
        "tip_quaternions": torch.as_tensor(np.stack(target_quaternions), device=device, dtype=dtype),
        "approach_steps": max(1, int(args.approach_steps)),
        "insert_steps": max(1, int(args.insert_steps)),
        "sweep_steps": max(1, int(args.sweep_steps)),
        "lift_steps": max(1, int(args.lift_steps)),
        "hold_steps": max(1, int(args.hold_steps)),
        "ik_diagnostics": diagnostics,
        "lift_waypoint_indices": tuple(range(3, len(target_names) + 1)),
        "lift_segment_names": tuple(name for name, _, _, _ in lift_keypoints),
    }


def _joint_scoop_command(
    path: dict, step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Interpolate solved joint targets while retaining the five semantic phases."""
    durations = [
        int(path["approach_steps"]),
        int(path["insert_steps"]),
        int(path["sweep_steps"]),
        int(path["lift_steps"]),
        int(path["hold_steps"]),
    ]
    joints = path["joint_waypoints"]
    positions = path["tip_positions"]
    quaternions = path["tip_quaternions"]
    assert torch.is_tensor(joints) and torch.is_tensor(positions) and torch.is_tensor(quaternions)

    elapsed = int(step)
    phase = 4
    local_t = 1.0
    for idx, duration in enumerate(durations):
        if elapsed < duration:
            phase = idx
            local_t = float(elapsed) / float(max(duration, 1))
            break
        elapsed -= duration

    if phase >= 4:
        return joints[:, -1], positions[:, -1], quaternions[:, -1], phase, float(local_t)

    start_idx = phase
    end_idx = phase + 1
    segment_t = local_t
    if phase == 3:
        lift_indices = tuple(int(index) for index in path.get("lift_waypoint_indices", (3, 4, 5)))
        if len(lift_indices) < 2:
            raise RuntimeError("joint_ik lift path must contain at least two waypoints.")
        segment_count = len(lift_indices) - 1
        scaled_t = min(max(float(local_t), 0.0), 1.0) * float(segment_count)
        segment_index = min(int(scaled_t), segment_count - 1)
        start_idx = lift_indices[segment_index]
        end_idx = lift_indices[segment_index + 1]
        segment_t = scaled_t - float(segment_index)
    t = _smoothstep(torch.full((joints.shape[0],), segment_t, device=joints.device, dtype=joints.dtype))
    joint_target = joints[:, start_idx] + (joints[:, end_idx] - joints[:, start_idx]) * t.unsqueeze(1)
    tip_target = positions[:, start_idx] + (positions[:, end_idx] - positions[:, start_idx]) * t.unsqueeze(1)
    quat_target = _slerp_wxyz(quaternions[:, start_idx], quaternions[:, end_idx], t)
    return joint_target, tip_target, quat_target, phase, float(local_t)


def _runtime_spoon_tip_pose_ik(
    uenv,
    spoon_tip_id: int,
    arm_joint_ids,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    *,
    lambda_val: float,
    max_delta_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Track a world-frame spoon-tip pose with Isaac's live PhysX Jacobian.

    The offline RM65 FK path is retained for waypoint diagnostics, but this
    controller is authoritative during playback because it uses the actual
    USD articulation body pose and Jacobian at every environment step.
    """
    from isaaclab.utils import math as math_utils

    robot = uenv.scene["robot"]
    root_pos_w = robot.data.root_pos_w
    root_quat_w = robot.data.root_quat_w
    ee_pos_w = robot.data.body_pos_w[:, spoon_tip_id]
    ee_quat_w = robot.data.body_quat_w[:, spoon_tip_id]
    ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        root_pos_w, root_quat_w, target_pos_w, target_quat_w
    )

    jacobi_body_idx = spoon_tip_id - 1 if robot.is_fixed_base else spoon_tip_id
    jacobian_w = robot.root_physx_view.get_jacobians()[:, jacobi_body_idx, :, arm_joint_ids].clone()
    base_rot = math_utils.matrix_from_quat(math_utils.quat_inv(root_quat_w))
    jacobian_b = jacobian_w.clone()
    jacobian_b[:, :3, :] = torch.bmm(base_rot, jacobian_w[:, :3, :])
    jacobian_b[:, 3:, :] = torch.bmm(base_rot, jacobian_w[:, 3:, :])

    position_error, axis_angle_error = math_utils.compute_pose_error(
        ee_pos_b,
        ee_quat_b,
        target_pos_b,
        target_quat_b,
        rot_error_type="axis_angle",
    )
    pose_error = torch.cat((position_error, axis_angle_error), dim=1)
    lambda_sq = max(float(lambda_val), 1.0e-6) ** 2
    eye = torch.eye(6, device=jacobian_b.device, dtype=jacobian_b.dtype).expand(jacobian_b.shape[0], -1, -1)
    delta_joint = jacobian_b.transpose(1, 2) @ torch.linalg.solve(
        jacobian_b @ jacobian_b.transpose(1, 2) + lambda_sq * eye,
        pose_error.unsqueeze(-1),
    )
    delta_joint = delta_joint.squeeze(-1)
    if max_delta_rad > 0.0:
        max_abs = torch.amax(torch.abs(delta_joint), dim=1, keepdim=True)
        max_delta = torch.as_tensor(max_delta_rad, device=delta_joint.device, dtype=delta_joint.dtype)
        delta_joint = delta_joint * torch.minimum(torch.ones_like(max_abs), max_delta / max_abs.clamp_min(1.0e-9))
    current_joints = robot.data.joint_pos[:, arm_joint_ids]
    joint_target = current_joints + delta_joint
    try:
        limits = robot.data.soft_joint_pos_limits[:, arm_joint_ids]
        joint_target = torch.clamp(joint_target, limits[..., 0], limits[..., 1])
    except Exception:
        pass
    return (
        joint_target,
        torch.linalg.vector_norm(position_error, dim=1),
        torch.linalg.vector_norm(axis_angle_error, dim=1),
    )


def _set_env_override(name: str, value: object | None) -> None:
    if value is None:
        return
    os.environ[name] = str(value)


def _disable_legacy_tool_collision(env, env_ids) -> None:
    """Remove only the stale CAD tool collider before PhysX creates its scene."""
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.scoop_contact_eval_env_cfg import (
        set_link_collision_enabled,
    )

    set_link_collision_enabled(
        env,
        env_ids,
        link_names=["Link6/collisions/tool_assembly_from_step"],
        collision_enabled=False,
    )


def _link6_to_spoon_tip(profile: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if profile != "cad":
        raise ValueError(f"Unsupported mounted-ladle calibration profile: {profile}")
    return CAD_LINK6_TO_SPOON_TIP_POS, CAD_LINK6_TO_SPOON_TIP_QUAT_WXYZ


def _set_script_defaults(args: argparse.Namespace) -> dict[str, str]:
    os.environ["RM65_ROBOT_USD"] = str(args.robot_usd).strip()
    # This is a visual-verification program, not a throughput benchmark. The
    # render bridge explicitly flushes PhysX transforms to USD; Fabric remains
    # opt-in so that this demo has one predictable renderer-facing path.
    os.environ["RM65_SIM_USE_FABRIC"] = str(int(bool(args.use_fabric)))
    os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")
    os.environ["RM65_SCOOP_PATH_MODE"] = str(args.path_mode).strip()
    # Stable semantic scoop settings reused from the existing debug preset.
    os.environ.setdefault("RM65_SCOOP_AUTO_CALIBRATE", "0")
    os.environ.setdefault("RM65_SCOOP_SEM_ENTRY_HEIGHT_M", "0.15")
    os.environ.setdefault("RM65_SCOOP_SEM_ENTRY_BACK_M", "0.025")
    os.environ.setdefault("RM65_SCOOP_SEM_INSERT_DEPTH_M", "0.04")
    os.environ.setdefault("RM65_SCOOP_ENTRY_HOVER_M", "0.10")
    os.environ.setdefault("RM65_SCOOP_CLEARANCE_RIM_M", "0.02")
    os.environ.setdefault("RM65_SCOOP_TILT_ENTRY_DEG", "0")
    os.environ.setdefault("RM65_SCOOP_TILT_INSERT_DEG", "-35")
    os.environ.setdefault("RM65_SCOOP_TILT_SWEEP_DEG", "-35")
    os.environ.setdefault("RM65_SCOOP_TILT_LIFT_DEG", "0")
    os.environ["RM65_IK_TARGET_SPOON_TIP"] = "1" if args.ik_target == "spoon_tip" else "0"
    os.environ["RM65_IK_DLS_LAMBDA"] = str(args.ik_dls_lambda)
    if args.trajectory_mode == "joint_ik":
        # The standalone visual sequence begins at a repeatable, globally
        # solved entry posture. This does not alter training reset behavior.
        os.environ["RM65_RESET_JOINTS_MODE"] = "offset"
        os.environ["RM65_RESET_JOINTS_RANGE_RAD"] = "0.0"
    # The task's semantic state machine is useful for training, but a visual
    # demo needs a trajectory that keeps advancing after its approach reaches
    # the bowl. `scripted_baseline` is a deterministic entry/insert/sweep/lift
    # schedule driven through the same absolute pose IK action.
    if args.path_mode == "scripted_baseline":
        os.environ.setdefault("RM65_SCOOP_COMMAND_MODE", "path")
        os.environ.setdefault("RM65_SCOOP_PATH_LEAD", "0.0")
        os.environ.setdefault("RM65_RIGID_FOOD_SUCCESS_RATIO", "1.1")

    if not args.disable_legacy_tool_collision:
        raise ValueError("The visual scoop verifier requires the mounted-ladle collision shell.")

    # This must be set before parse_env_cfg(), because the rigid-food
    # environment creates prestartup events from these values. The visual
    # spoon remains the mesh mounted under Robot/spoon_tip/ladle_visual; the
    # proxy is an invisible kinematic shell solely for physical contacts with
    # independent rigid grains. cavity_shell is the default because a closed,
    # open-top cavity gives PhysX a continuous support surface during lift.
    os.environ["RM65_SPOON_PARTICLE_PROXY_ENABLE"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE"] = "kinematic"
    os.environ["RM65_SPOON_PARTICLE_PROXY_MODE"] = str(args.collision_shell_mode).strip().lower()
    os.environ["RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM"] = ROBOT_MOUNTED_LADLE_MESH_PRIM
    os.environ["RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE"] = str(args.mesh_collision_mode).strip().lower()
    os.environ["RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_CHECK"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN"] = "0"
    os.environ["RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM"] = "{ENV_REGEX_NS}/Robot/spoon_tip"
    os.environ["RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY"] = "spoon_tip"
    os.environ["RM65_SPOON_PARTICLE_PROXY_BODY_NAME"] = "spoon_tip"
    os.environ["RM65_SPOON_PARTICLE_PROXY_VISIBLE"] = str(int(bool(args.collision_shell_visible)))
    os.environ["RM65_SPOON_PARTICLE_PROXY_FOLLOW_WRITE_USD_XFORM"] = str(int(bool(args.collision_shell_visible)))
    os.environ["RM65_SPOON_PARTICLE_PROXY_MAX_CONTACT_IMPULSE"] = "-1"
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION", "1.20")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION", "1.00")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_RESTITUTION", "0.0")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE", "max")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_RESTITUTION_COMBINE", "min")
    os.environ["RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL"] = "0"
    os.environ["RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_FILTER_ROBOT_COLLISIONS"] = "1"
    os.environ["RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS"] = "1"
    os.environ["RM65_RIGID_FOOD_SPOON_COLLISION_MODE"] = "none"
    # A ContactSensor-only sphere is not part of the physical ladle and must
    # not participate in this exact-mesh food-contact verifier.
    os.environ["RM65_SPOON_TIP_COLLIDER_RADIUS_M"] = "0"
    os.environ["RM65_SPOON_SDF_RESOLUTION"] = "256"
    os.environ["RM65_SPOON_SDF_SUBGRID"] = "6"
    os.environ["RM65_SPOON_SDF_BAND"] = "0.006"
    os.environ["RM65_SPOON_SDF_MARGIN"] = "0.0015"
    os.environ.setdefault(
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_ASSET",
        "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
    )
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_THICKNESS_M", "0.0012")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_INNER_OFFSET_M", "0.0005")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_RESOLUTION", "256")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_SUBGRID", "6")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_BAND", "0.006")
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_MARGIN", "0.0015")
    os.environ["RM65_FOOD_SPOON_COUNT_MODE"] = "cavity_sdf"
    os.environ["RM65_FOOD_CAVITY_SDF_PATH"] = "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz"
    os.environ["RM65_FOOD_CAVITY_SDF_STRICT"] = "1"
    os.environ["RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD"] = "1"
    os.environ["RM65_FOOD_CAVITY_SDF_OFFSET_X_M"] = str(MOUNTED_LADLE_CAVITY_OFFSET_M[0])
    os.environ["RM65_FOOD_CAVITY_SDF_OFFSET_Y_M"] = str(MOUNTED_LADLE_CAVITY_OFFSET_M[1])
    os.environ["RM65_FOOD_CAVITY_SDF_OFFSET_Z_M"] = str(MOUNTED_LADLE_CAVITY_OFFSET_M[2])
    os.environ["RM65_FOOD_CAVITY_SDF_ROT_W"] = "1.0"
    os.environ["RM65_FOOD_CAVITY_SDF_ROT_X"] = "0.0"
    os.environ["RM65_FOOD_CAVITY_SDF_ROT_Y"] = "0.0"
    os.environ["RM65_FOOD_CAVITY_SDF_ROT_Z"] = "0.0"
    os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_DEBUG", "1")

    overrides = {
        "RM65_WP_BOTTOM_X": args.wp_bottom_x,
        "RM65_WP_BOTTOM_Y": args.wp_bottom_y,
        "RM65_WP_ABOVE_X": args.wp_above_x,
        "RM65_WP_ABOVE_Y": args.wp_above_y,
        "RM65_SCOOP_SEM_ENTRY_HEIGHT_M": args.sem_entry_height,
        "RM65_SCOOP_SEM_ENTRY_BACK_M": args.sem_entry_back,
        "RM65_SCOOP_SEM_TARGET_Z_M": args.sem_target_z,
        "RM65_SCOOP_SEM_INSERT_DEPTH_M": args.sem_insert_depth,
        "RM65_SCOOP_SEM_SWEEP_LENGTH_M": args.sem_sweep_length,
        "RM65_SCOOP_SEM_LIFT_HEIGHT_M": args.sem_lift_height,
        "RM65_SCOOP_TILT_ENTRY_DEG": args.tilt_entry,
        "RM65_SCOOP_TILT_INSERT_DEG": args.tilt_insert,
        "RM65_SCOOP_TILT_SWEEP_DEG": args.tilt_sweep,
        "RM65_SCOOP_TILT_LIFT_DEG": args.tilt_lift,
        "RM65_SCOOP_PHASE_END_DIST_M": args.phase_end_dist,
        "RM65_SCOOP_PHASE_DIST_MAX_M": args.phase_dist_max,
        "RM65_SCOOP_PHASE0_MIN_PROGRESS": args.phase0_min_progress,
        "RM65_SCOOP_INSERT_Z_TOL_M": args.insert_z_tol,
        "RM65_SCOOP_SWEEP_Z_GATE_M": args.sweep_z_gate,
        "RM65_SCOOP_PHASE1_TIMEOUT_STEPS": args.phase1_timeout_steps,
        "RM65_SCOOP_PHASE1_TIMEOUT_MIN_PROGRESS": args.phase1_timeout_min_progress,
        "RM65_SCOOP_PHASE2_TIMEOUT_STEPS": args.phase2_timeout_steps,
        "RM65_SCOOP_PHASE2_TIMEOUT_MIN_PROGRESS": args.phase2_timeout_min_progress,
    }
    for key, value in overrides.items():
        _set_env_override(key, value)

    effective = {
        "ik_target": str(args.ik_target),
        "ik_dls_lambda": str(args.ik_dls_lambda),
        "robot_usd": str(args.robot_usd),
        "tool_profile": str(args.tool_profile),
        "disable_legacy_tool_collision": str(int(bool(args.disable_legacy_tool_collision))),
        "trajectory_mode": str(args.trajectory_mode),
        "joint_lift_level_cavity": str(int(bool(args.joint_lift_level_cavity))),
        "joint_lift_carry_pitch_deg": str(float(args.joint_lift_carry_pitch_deg)),
        "joint_ik_runtime_max_delta_rad": str(float(args.joint_ik_runtime_max_delta_rad)),
        "joint_ik_runtime_max_orientation_error": str(float(args.joint_ik_runtime_max_orientation_error)),
        "collision_shell_mode": str(args.collision_shell_mode),
        "mesh_collision_mode": str(args.mesh_collision_mode),
        "use_fabric": str(int(bool(args.use_fabric))),
    }
    for key in (
        "RM65_SCOOP_PATH_MODE",
        "RM65_SCOOP_COMMAND_MODE",
        "RM65_SCOOP_PATH_LEAD",
        "RM65_IK_TARGET_SPOON_TIP",
        "RM65_IK_DLS_LAMBDA",
        "RM65_RESET_JOINTS_MODE",
        "RM65_RESET_JOINTS_RANGE_RAD",
        "RM65_ROBOT_USD",
        "RM65_SIM_USE_FABRIC",
        "RM65_WP_BOTTOM_X",
        "RM65_WP_BOTTOM_Y",
        "RM65_WP_ABOVE_X",
        "RM65_WP_ABOVE_Y",
        "RM65_SCOOP_SEM_ENTRY_HEIGHT_M",
        "RM65_SCOOP_SEM_ENTRY_BACK_M",
        "RM65_SCOOP_SEM_TARGET_Z_M",
        "RM65_SCOOP_SEM_INSERT_DEPTH_M",
        "RM65_SCOOP_SEM_SWEEP_LENGTH_M",
        "RM65_SCOOP_SEM_LIFT_HEIGHT_M",
        "RM65_SCOOP_TILT_ENTRY_DEG",
        "RM65_SCOOP_TILT_INSERT_DEG",
        "RM65_SCOOP_TILT_SWEEP_DEG",
        "RM65_SCOOP_TILT_LIFT_DEG",
        "RM65_SCOOP_PHASE_END_DIST_M",
        "RM65_SCOOP_PHASE_DIST_MAX_M",
        "RM65_SCOOP_PHASE0_MIN_PROGRESS",
        "RM65_SCOOP_INSERT_Z_TOL_M",
        "RM65_SCOOP_SWEEP_Z_GATE_M",
        "RM65_SCOOP_PHASE1_TIMEOUT_STEPS",
        "RM65_SCOOP_PHASE1_TIMEOUT_MIN_PROGRESS",
        "RM65_SCOOP_PHASE2_TIMEOUT_STEPS",
        "RM65_SCOOP_PHASE2_TIMEOUT_MIN_PROGRESS",
    ):
        if key in os.environ:
            effective[key] = os.environ[key]
    for key in (
        "RM65_SPOON_PARTICLE_PROXY_ENABLE",
        "RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE",
        "RM65_SPOON_PARTICLE_PROXY_MODE",
        "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM",
        "RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE",
        "RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS",
        "RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE",
        "RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_CHECK",
        "RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY",
        "RM65_SPOON_PARTICLE_PROXY_BODY_NAME",
        "RM65_SPOON_PARTICLE_PROXY_VISIBLE",
        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_WRITE_USD_XFORM",
        "RM65_SPOON_PARTICLE_PROXY_MAX_CONTACT_IMPULSE",
        "RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION",
        "RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION",
        "RM65_SPOON_PARTICLE_PROXY_RESTITUTION",
        "RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE",
        "RM65_SPOON_PARTICLE_PROXY_RESTITUTION_COMBINE",
        "RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL",
        "RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_ROBOT_COLLISIONS",
        "RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS",
        "RM65_SPOON_SDF_RESOLUTION",
        "RM65_SPOON_SDF_SUBGRID",
        "RM65_SPOON_SDF_BAND",
        "RM65_SPOON_SDF_MARGIN",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_ASSET",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_THICKNESS_M",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_INNER_OFFSET_M",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_RESOLUTION",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_SUBGRID",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_BAND",
        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_MARGIN",
        "RM65_SPOON_PARTICLE_PROXY_DEBUG",
        "RM65_FOOD_SPOON_COUNT_MODE",
        "RM65_FOOD_CAVITY_SDF_PATH",
        "RM65_FOOD_CAVITY_SDF_STRICT",
        "RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD",
        "RM65_FOOD_CAVITY_SDF_OFFSET_X_M",
        "RM65_FOOD_CAVITY_SDF_OFFSET_Y_M",
        "RM65_FOOD_CAVITY_SDF_OFFSET_Z_M",
        "RM65_FOOD_CAVITY_SDF_ROT_W",
        "RM65_FOOD_CAVITY_SDF_ROT_X",
        "RM65_FOOD_CAVITY_SDF_ROT_Y",
        "RM65_FOOD_CAVITY_SDF_ROT_Z",
        "RM65_RIGID_FOOD_SPOON_COLLISION_MODE",
        "RM65_SPOON_TIP_COLLIDER_RADIUS_M",
        "RM65_RIGID_FOOD_SUCCESS_RATIO",
    ):
        if key in os.environ:
            effective[key] = os.environ[key]
    return effective


def main() -> None:
    args = parse_args()
    effective_env = _set_script_defaults(args)
    visual_kit_args = _configure_visual_usd_sync(args)
    # Keep the setting visible to both the task config and the final metrics;
    # AppLauncher receives the same arguments explicitly below so they are
    # installed before SimulationApp creates the Kit physics scene.
    os.environ["RM65_VISUAL_USD_SYNC"] = str(int(bool(visual_kit_args)))
    os.environ["RM65_VISUAL_USD_SYNC_KIT_ARGS"] = " ".join(visual_kit_args)
    effective_env["RM65_VISUAL_USD_SYNC"] = str(int(bool(visual_kit_args)))
    effective_env["RM65_VISUAL_USD_SYNC_KIT_ARGS"] = list(visual_kit_args)

    app = AppLauncher(
        headless=args.headless,
        enable_cameras=args.video or args.keyframes,
        kit_args=" ".join(visual_kit_args),
    ).app
    visual_sync_settings = _apply_visual_usd_sync_settings(bool(visual_kit_args))
    effective_env["RM65_VISUAL_USD_SYNC_SETTINGS"] = dict(visual_sync_settings)

    import gymnasium as gym
    from isaaclab.utils import math as math_utils
    from isaaclab.managers import EventTermCfg as EventTerm
    import isaaclab_tasks  # noqa: F401
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, JointPositionActionCfg
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.scoop_contact_eval_env_cfg import (
        set_link_collision_enabled,
    )
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.trajectory_mode in ("direct_ik", "joint_ik"):
        # The training task's default episode is 360 actions, shorter than the
        # complete visual trajectory. Extend only this demo instance so lift
        # and retention are physically simulated instead of being truncated.
        action_dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), (max(int(args.steps), 1) + 2) * action_dt)
    if args.trajectory_mode == "joint_ik":
        # Set a calibrated, collision-free entry posture before the reset
        # event runs. `_set_script_defaults()` makes that reset deterministic.
        entry_joints = [math.radians(value) for value in RM65_JOINT_IK_REFERENCE_DEG["entry"]]
        env_cfg.scene.robot.init_state.joint_pos = dict(zip(RM65_ARM_JOINT_NAMES, entry_joints, strict=True))
    if args.disable_legacy_tool_collision:
        # The inherited robot asset includes convex colliders on the arm and
        # its old tool bodies.  They can self-contact the new installed-ladle
        # assembly and are not allowed to contact food in this verifier.  The
        # visible robot remains unchanged; the kinematic copy of the mounted
        # ladle mesh is the sole rigid-food collider.
        env_cfg.events.visual_demo_disable_legacy_tool_collisions = EventTerm(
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
    link6_to_spoon_tip_pos, link6_to_spoon_tip_quat_wxyz = _link6_to_spoon_tip(args.tool_profile)
    if args.trajectory_mode == "joint_ik":
        env_cfg.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=RM65_ARM_JOINT_NAMES,
            scale=1.0,
            use_default_offset=False,
            preserve_order=True,
        )
    elif args.action_mode == "pose_command":
        direct_position_only = args.trajectory_mode == "direct_ik" and args.direct_ik_mode == "position"
        controller_command_type = "position" if direct_position_only else "pose"
        if args.ik_target == "spoon_tip":
            env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="spoon_tip",
                controller=DifferentialIKControllerCfg(
                    command_type=controller_command_type,
                    use_relative_mode=False,
                    ik_method="dls",
                    ik_params={"lambda_val": float(args.ik_dls_lambda)},
                ),
                scale=1.0,
            )
        else:
            env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="Link6",
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=link6_to_spoon_tip_pos,
                    rot=link6_to_spoon_tip_quat_wxyz,
                ),
                controller=DifferentialIKControllerCfg(
                    command_type=controller_command_type,
                    use_relative_mode=False,
                    ik_method="dls",
                    ik_params={"lambda_val": float(args.ik_dls_lambda)},
                ),
                scale=1.0,
            )
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)
    if args.video or args.keyframes:
        # A Camera constructed after env.reset() misses Isaac Lab's timeline
        # initialization callback.  Put this camera in the scene config so it
        # is initialized alongside the RM65 environment and can be posed below.
        # Video-only runs need the same camera-enabled Kit path even when no
        # PNG keyframes are requested; otherwise RecordVideo may fall back to
        # the default viewport camera and crop the terminal link.
        from isaaclab.sensors.camera import CameraCfg
        import isaaclab.sim as sim_utils

        env_cfg.scene.scripted_rigid_scoop_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ScriptedRigidScoopCamera",
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
            update_period=0,
            height=720,
            width=1280,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=SCRIPTED_CAMERA_FOCAL_LENGTH_MM,
                focus_distance=400.0,
                horizontal_aperture=SCRIPTED_CAMERA_HORIZONTAL_APERTURE_MM,
                clipping_range=(0.01, 100.0),
            ),
        )

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if (args.video or args.keyframes) else None)

    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        args.output = str(ROOT / "logs" / "debug" / "scripted_rigid_scoop" / f"metrics_{timestamp}.json")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.keyframes_dir is None:
        args.keyframes_dir = str(Path(args.output).parent / f"keyframes_{Path(args.output).stem}")
    keyframes_dir = Path(args.keyframes_dir)
    if args.keyframes:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset()
    uenv = env.unwrapped
    spoon_tip_id = int(uenv.scene["robot"].find_bodies("spoon_tip")[0][0])
    # Create the render-only link hierarchy before any camera or ladle setup;
    # it is the authoritative visible arm when the authored articulation
    # visuals retain their reset-time USD transforms.
    robot_visual_bridge = _ensure_robot_visual_render_bridge(uenv)
    # Isaac Lab's launch profiles disable automatic PhysX-to-USD authoring for
    # throughput. Flush before inspecting/recording the first frame so the
    # robot arm and its mounted ladle start in the same rendered pose.
    robot_visual_sync = _sync_robot_visual_transforms(uenv, robot_visual_bridge)
    # Reset may restore the kinematic proxy root after the environment's
    # startup event ran. Re-apply the live spoon pose before creating the
    # render bridge or measuring collision/visual alignment for the first
    # frame.
    proxy_follow_status = _sync_spoon_particle_proxy_once(uenv)
    # Keep a pre-bridge snapshot only to document that the authored source was
    # present.  The authoritative metrics below are collected after the source
    # branch has been hidden and the render bridge has been synchronized.
    source_shell_snapshot = _robot_mounted_mesh_shell_summary(uenv)
    mounted_ladle_rendering = _ensure_mounted_ladle_renderable(uenv, spoon_tip_id)
    proxy_follow_status = _sync_spoon_particle_proxy_once(uenv)
    _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
    robot_mounted_mesh_shell = _robot_mounted_mesh_shell_summary(uenv)
    robot_mounted_mesh_shell["source_visible_before_render_bridge"] = bool(
        source_shell_snapshot.get("source_visible", False)
    )
    robot_mounted_mesh_shell["source_hidden_after_render_bridge"] = bool(
        mounted_ladle_rendering.get("source_hidden_verified", False)
    )
    collision_pos_error = mounted_ladle_rendering.get("collision_proxy_to_visual_position_error_m", float("nan"))
    collision_rot_error = mounted_ladle_rendering.get(
        "collision_proxy_to_visual_orientation_error_rad", float("nan")
    )
    collision_alignment_pending = bool(
        mounted_ladle_rendering.get("collision_alignment_pending", True)
    )
    collision_pos_text = (
        "pending"
        if collision_alignment_pending or not math.isfinite(float(collision_pos_error))
        else f"{float(collision_pos_error):.6e}m"
    )
    collision_rot_text = (
        "pending"
        if collision_alignment_pending or not math.isfinite(float(collision_rot_error))
        else f"{float(collision_rot_error):.6e}rad"
    )
    print(
        "[ScriptedRigid][VisualBridge] "
        f"source_hidden={mounted_ladle_rendering.get('source_hidden_final_count', 0)} "
        f"source_hidden_ok={int(bool(mounted_ladle_rendering.get('source_hidden_verified')))} "
        f"bridge={mounted_ladle_rendering.get('bridge_mesh_paths', [])} "
        f"parent={mounted_ladle_rendering.get('bridge_parent_paths', [])} "
        f"parent_ok={int(bool(mounted_ladle_rendering.get('bridge_parent_child_valid')))} "
        f"sync={mounted_ladle_rendering.get('sync_count', 0)} "
        f"pose_w={mounted_ladle_rendering.get('last_pose_w')} "
        f"physx_err={mounted_ladle_rendering.get('visual_to_physx_position_error_m', float('nan')):.6e}m "
        f"physx_rot_err={mounted_ladle_rendering.get('visual_to_physx_orientation_error_rad', float('nan')):.6e}rad "
        f"source_err={mounted_ladle_rendering.get('visual_to_source_position_error_m', float('nan')):.6e}m "
        f"source_rot_err={mounted_ladle_rendering.get('visual_to_source_orientation_error_rad', float('nan')):.6e}rad "
        f"collision_err={collision_pos_text} "
        f"collision_rot_err={collision_rot_text} "
        f"collision_alignment_pending={int(collision_alignment_pending)} "
        f"proxy_pose_source={mounted_ladle_rendering.get('collision_proxy_pose_source', '')} "
        f"proxy_initial_sync={int(bool(proxy_follow_status.get('initial_sync_completed')))}",
        flush=True,
    )
    print(
        "[ScriptedRigid][RobotVisualSync] "
        f"method={robot_visual_sync.get('last_method', '')} "
        f"sync={robot_visual_sync.get('sync_count', 0)} "
        f"usd_sync={robot_visual_sync.get('usd_sync_count', 0)} "
        f"links={robot_visual_sync.get('tracked_link_names', [])} "
        f"missing={robot_visual_sync.get('missing_link_paths', [])} "
        f"pos_err={float(robot_visual_sync.get('last_max_position_error_m', float('nan'))):.6e}m "
        f"rot_err={float(robot_visual_sync.get('last_max_orientation_error_rad', float('nan'))):.6e}rad",
        flush=True,
    )
    print(
        "[ScriptedRigid][RobotVisualBridge] "
        f"renderable={int(bool(robot_visual_bridge.get('renderable')))} "
        f"roots={robot_visual_bridge.get('bridge_root_paths', [])} "
        f"source_hidden={robot_visual_bridge.get('source_hidden_count', 0)} "
        f"links={robot_visual_bridge.get('link_names', [])} "
        f"error={robot_visual_bridge.get('error', '')}",
        flush=True,
    )
    overview_camera = None
    keyframe_camera = None
    try:
        overview_camera = uenv.scene.sensors.get("scripted_rigid_scoop_camera")
        if overview_camera is None:
            raise RuntimeError("scene camera was not initialized")
        if args.keyframes:
            keyframe_camera = overview_camera
    except Exception as exc:
        print(f"[ScriptedRigid][WARN] failed to access overview camera: {type(exc).__name__}: {exc}", flush=True)
        overview_camera = None
        keyframe_camera = None
    keyframe_paths: dict[str, str] = {}
    cmd = uenv.command_manager.get_term("ee_pose")
    arm_term = None
    try:
        arm_term = uenv.action_manager.get_term("arm_action")
    except Exception:
        arm_term = None
    arm_action_type = type(arm_term).__name__ if arm_term is not None else "unknown"
    legacy_spoon_box = getattr(uenv, "_food_spoon_box", None)
    if legacy_spoon_box is None:
        legacy_spoon_box = getattr(getattr(uenv, "cfg", None), "_food_spoon_box", None)
    spoon_box = _script_cavity_sdf_box(uenv, fallback_box=legacy_spoon_box)
    print(
        "[ScriptedRigid] physical_stats_box="
        f"mode={spoon_box.get('mode')} sdf={spoon_box.get('sdf_path')} "
        f"offset={tuple(round(float(v), 6) for v in spoon_box.get('offset', ())) }",
        flush=True,
    )
    food = uenv.scene["food_rigid"]
    food_visual_state = None
    if args.physx_food_visuals:
        food_radius_m = float(os.getenv("RM65_RIGID_FOOD_RADIUS_M", "0.0035"))
        food_visual_state = _attach_physx_food_visuals(uenv, food, food_radius_m)
        _sync_physx_food_visuals(uenv, food, food_visual_state)
    render_sync_status = _install_render_sync_callback(
        uenv,
        robot_visual_bridge,
        mounted_ladle_rendering,
        spoon_tip_id,
        food,
        food_visual_state,
    )
    # The callback above synchronizes render-only bridges immediately. Keep
    # the collision proxy on the same freshly-reset spoon pose as well.
    proxy_follow_status = _sync_spoon_particle_proxy_once(uenv)
    robot_visual_sync = _sync_robot_visual_transforms(uenv, robot_visual_bridge)
    _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
    _sync_physx_food_visuals(uenv, food, food_visual_state)
    print(
        "[ScriptedRigid][RenderSync] "
        f"registered={int(bool(render_sync_status.get('registered')))} "
        f"via={render_sync_status.get('registration', '')} "
        f"ticks={render_sync_status.get('callback_ticks', 0)} "
        f"initial_sync={int(bool(render_sync_status.get('initial_sync_completed')))} "
        f"proxy_sync={int(bool(proxy_follow_status.get('initial_sync_completed')))} "
        f"robot_usd_sync={robot_visual_sync.get('usd_sync_count', 0)}",
        flush=True,
    )
    rigid_count = int(getattr(uenv, "_rigid_food_count", 0))
    if rigid_count <= 0:
        rigid_count = int(food.num_objects)
    arm_joint_ids, _ = uenv.scene["robot"].find_joints(RM65_ARM_JOINT_NAMES, preserve_order=True)
    rim_height = float(os.getenv("RM65_SCOOP_BOWL_RIM_HEIGHT_M", "0.085"))
    direct_path = None
    joint_path = None
    scheduled_path = None
    scheduled_target_w = None
    scheduled_phase = None
    scheduled_phase_t = 0.0
    joint_ik_diagnostics = None
    if args.trajectory_mode == "direct_ik":
        if args.action_mode != "pose_command":
            raise ValueError("direct_ik trajectory mode requires --action-mode pose_command.")
        robot = uenv.scene["robot"]
        # Preserve the reachable reset orientation. The mounted ladle cavity
        # stays aligned to spoon_tip while it sweeps through the food layer.
        direct_path = _make_mounted_ladle_path(
            uenv,
            args,
            spoon_tip_id,
            robot.data.body_quat_w[:, spoon_tip_id].clone(),
        )
        positions = direct_path["positions"]
        assert torch.is_tensor(positions)
        print(
            "[ScriptedRigid] direct_ik_world_waypoints="
            f"{json.dumps([[round(float(v), 4) for v in p] for p in positions[0].tolist()])}",
            flush=True,
        )
        scheduled_path = direct_path
    elif args.trajectory_mode == "joint_ik":
        if args.action_mode != "pose_command":
            raise ValueError("joint_ik trajectory mode requires --action-mode pose_command.")
        joint_path = _make_joint_ik_scoop_path(
            uenv,
            args,
            spoon_tip_id,
            link6_to_spoon_tip_pos,
            link6_to_spoon_tip_quat_wxyz,
        )
        scheduled_path = joint_path
        joint_ik_diagnostics = joint_path["ik_diagnostics"]
        joint_waypoints = joint_path["joint_waypoints"]
        tip_positions = joint_path["tip_positions"]
        assert torch.is_tensor(joint_waypoints) and torch.is_tensor(tip_positions)
        print(
            "[ScriptedRigid] joint_ik_world_waypoints="
            f"{json.dumps([[round(float(v), 4) for v in p] for p in tip_positions[0].tolist()])}",
            flush=True,
        )
        print(
            "[ScriptedRigid] joint_ik_rad_waypoints="
            f"{json.dumps([[round(float(v), 5) for v in p] for p in joint_waypoints[0].tolist()])}",
            flush=True,
        )

    planned_tool_positions = None
    if direct_path is not None:
        planned_tool_positions = direct_path.get("positions")
    elif joint_path is not None:
        planned_tool_positions = joint_path.get("tip_positions")
    camera_eye, camera_target = _resolve_camera_view(
        uenv,
        args,
        mounted_ladle_rendering,
        planned_tool_positions=planned_tool_positions,
    )
    if overview_camera is not None:
        try:
            _set_keyframe_camera_view(overview_camera, uenv, camera_eye, camera_target)
            overview_camera.reset()
        except Exception as exc:
            print(f"[ScriptedRigid][WARN] failed to set overview camera view: {type(exc).__name__}: {exc}", flush=True)
            overview_camera = None
            keyframe_camera = None

    zero_action = None
    if args.action_mode == "zero_residual":
        shape = getattr(env.action_space, "shape", None)
        act_dim = int(shape[-1]) if shape is not None else 6
        zero_action = torch.zeros((int(args.num_envs), act_dim), device=uenv.device, dtype=torch.float32)
        if arm_action_type != "CommandResidualIKAction":
            print(
                "[ScriptedRigid][WARN] zero_residual mode expects CommandResidualIKAction "
                f"but got {arm_action_type}.",
                flush=True,
            )

    if int(args.lock_waypoint_idx) >= 0:
        cmd._lock_waypoint_idx = int(args.lock_waypoint_idx)  # noqa: SLF001
        cmd.waypoint_idx[:] = int(args.lock_waypoint_idx)
        cmd._set_pose_command_from_waypoints()  # noqa: SLF001

    if args.video:
        if not bool(render_sync_status.get("initial_sync_completed")):
            raise RuntimeError(
                "render bridge/proxy did not reach a stable initial post-physics sync; "
                "refusing to start video capture"
            )
        try:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(camera_eye, camera_target)
            print(f"[ScriptedRigid] video_camera eye={camera_eye} target={camera_target}", flush=True)
        except Exception as exc:
            print(f"[ScriptedRigid][WARN] failed to set camera view: {type(exc).__name__}: {exc}", flush=True)

        if args.video_dir is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            args.video_dir = str(ROOT / "logs" / "debug" / "scripted_rigid_scoop" / timestamp)
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)
        # ``SimulationContext.add_physics_callback`` is a pre-step hook.  If
        # the native PhysX post-step subscription was unavailable, put a
        # small wrapper inside RecordVideo so the bridge is refreshed after
        # the current action and before the recorder reads its frame.
        env = _wrap_video_env_with_post_step_render_sync(
            env, gym, uenv, render_sync_status
        )
        # RecordVideo captures a frame during reset(). The environment has
        # already been reset above, so create the wrapper only after the ladle
        # bridge and camera are ready, then start it explicitly. This prevents
        # an unbound bowl-only frame from becoming the video's first frame.
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=args.video_dir,
            episode_trigger=lambda episode_id: episode_id == 0,
            video_length=max(1, int(args.steps if args.video_length is None else args.video_length)),
            name_prefix="scripted-rigid-scoop",
            disable_logger=True,
        )
        # Warm Hydra after the camera and render bridge are configured.  Without
        # this first render, RecordVideo can capture a black reset buffer as
        # frame zero even though the subsequent simulation frames are valid.
        for _ in range(2):
            _sync_spoon_particle_proxy_once(uenv)
            _sync_robot_visual_transforms(uenv, robot_visual_bridge)
            _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
            _sync_physx_food_visuals(uenv, food, food_visual_state)
            uenv.sim.render()
        if not bool(mounted_ladle_rendering.get("collision_alignment_ready")):
            raise RuntimeError(
                "mounted ladle collision/visual alignment is still pending after warm-up; "
                "refusing to start video capture"
            )
        env.start_video_recorder()

    if overview_camera is not None:
        try:
            # Establish a projection baseline before the first simulation step.
            # This is a diagnostic-only render; the overview pose remains fixed
            # for the entire recorded video.
            uenv.sim.render()
            planned_coverage = _record_camera_projection_coverage(
                uenv,
                overview_camera,
                mounted_ladle_rendering,
                robot_visual_bridge,
                spoon_tip_id,
                "planned_path",
                extra_points_w=planned_tool_positions,
            )
            required = planned_coverage.get("groups", {}).get("required", {}) if planned_coverage else {}
            print(
                "[ScriptedRigid][CameraCoverage] "
                f"planned_safe={int(bool(required.get('inside_safe_bounds')))} "
                f"uv_min={required.get('uv_min')} uv_max={required.get('uv_max')}",
                flush=True,
            )
            # Keep a named initial checkpoint even when PNG keyframes are
            # disabled; the final acceptance check must cover video-only runs.
            initial_coverage = _record_camera_projection_coverage(
                uenv,
                overview_camera,
                mounted_ladle_rendering,
                robot_visual_bridge,
                spoon_tip_id,
                "initial",
                extra_points_w=planned_tool_positions,
            )
            initial_required = (
                initial_coverage.get("groups", {}).get("required", {}) if initial_coverage else {}
            )
            print(
                "[ScriptedRigid][CameraCoverage] "
                f"frame=initial safe={int(bool(initial_required.get('inside_safe_bounds')))} "
                f"uv_min={initial_required.get('uv_min')} uv_max={initial_required.get('uv_max')}",
                flush=True,
            )
        except Exception as exc:
            print(
                "[ScriptedRigid][WARN] failed to record planned camera coverage: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    print(
        f"[ScriptedRigid] task={args.task} steps={args.steps} mode={args.path_mode} "
        f"lock_wp={args.lock_waypoint_idx} objects_per_env={rigid_count} "
        f"action_mode={args.action_mode} arm_action={arm_action_type} "
        f"ik_target={args.ik_target} video={int(bool(args.video))}",
        flush=True,
    )
    print(f"[ScriptedRigid] effective_env={json.dumps(effective_env, sort_keys=True)}", flush=True)

    max_ratio = 0.0
    max_phase = 0.0
    max_insert = 0.0
    max_sweep = 0.0
    max_lift = 0.0
    max_progress = 0.0
    last_ratio = 0.0
    max_physical_grain_count = 0
    max_rim_clearance = float("-inf")
    max_ratio_above_rim = 0.0
    captured_above_rim_steps = 0
    captured_ids = torch.zeros((int(args.num_envs), rigid_count), device=uenv.device, dtype=torch.bool)
    captured_local = torch.zeros((int(args.num_envs), rigid_count, 3), device=uenv.device, dtype=torch.float32)
    captured_count = torch.zeros((int(args.num_envs),), device=uenv.device, dtype=torch.long)
    capture_started = torch.zeros((int(args.num_envs),), device=uenv.device, dtype=torch.bool)
    capture_events: list[dict[str, object]] = []
    keyframe_written = {"initial": False, "sweep": False, "lifted": False, "lifted_empty": False}
    # The setup pass records a planned initial frame before this set is
    # created. Do not lock that label here: once physics advances, the first
    # post-step sample must replace it with the actual runtime initial state.
    camera_checkpoint_recorded: set[str] = set()
    retention_checkpoints: list[dict[str, object]] = []
    recorded_retention_checkpoint_names: set[str] = set()
    step_done = None
    terminal_target_pos_error = float("nan")
    max_tip_bowl_force = 0.0
    max_link6_bowl_force = 0.0
    max_joint_tracking_error = 0.0
    max_runtime_pose_position_error = 0.0
    max_runtime_pose_orientation_error = 0.0
    final_runtime_pose_orientation_error = float("nan")
    pose_telemetry: list[dict[str, object]] = []

    def _record_camera_checkpoint(label: str) -> None:
        """Capture one fixed-overview framing sample for acceptance metrics."""
        if overview_camera is None or label in camera_checkpoint_recorded:
            return
        try:
            _sync_spoon_particle_proxy_once(uenv)
            _sync_robot_visual_transforms(uenv, robot_visual_bridge)
            _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
            uenv.sim.render()
            coverage = _record_camera_projection_coverage(
                uenv,
                overview_camera,
                mounted_ladle_rendering,
                robot_visual_bridge,
                spoon_tip_id,
                label,
            )
            if not isinstance(coverage, dict) or not coverage.get("groups"):
                return
            required = coverage.get("groups", {}).get("required", {}) if coverage else {}
            print(
                "[ScriptedRigid][CameraCoverage] "
                f"frame={label} safe={int(bool(required.get('inside_safe_bounds')))} "
                f"uv_min={required.get('uv_min')} uv_max={required.get('uv_max')}",
                flush=True,
            )
            camera_checkpoint_recorded.add(label)
        except Exception as exc:
            print(
                f"[ScriptedRigid][WARN] failed to record camera checkpoint {label}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    try:
        for step in range(max(int(args.steps), 0)):
            if args.trajectory_mode == "command":
                try:
                    cmd._set_pose_command_from_waypoints()  # noqa: SLF001
                except Exception:
                    pass

            _sync_robot_visual_transforms(uenv, robot_visual_bridge)
            _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
            _sync_physx_food_visuals(uenv, food, food_visual_state)

            metrics = getattr(cmd, "metrics", None)
            if not isinstance(metrics, dict):
                metrics = {}

            action = zero_action if args.action_mode == "zero_residual" else cmd.pose_command_b.clone()
            metric_phase = _metric_env0(metrics, "scoop_phase")
            metric_progress = _metric_env0(metrics, "scoop_progress")
            metric_insert = _metric_env0(metrics, "scoop_insert_prog")
            metric_sweep = _metric_env0(metrics, "scoop_sweep_prog")
            metric_lift = _metric_env0(metrics, "scoop_lift_prog")
            target_pos_w = None
            target_quat_w = None
            runtime_pose_position_error = float("nan")
            runtime_pose_orientation_error = float("nan")
            if direct_path is not None:
                scheduled_target_w, scheduled_phase, scheduled_phase_t = _mounted_ladle_command(direct_path, step)
                robot = uenv.scene["robot"]
                target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
                    robot.data.root_pos_w,
                    robot.data.root_quat_w,
                    scheduled_target_w[:, :3],
                    scheduled_target_w[:, 3:7],
                )
                if args.direct_ik_mode == "position":
                    action = target_pos_b
                else:
                    action = torch.cat((target_pos_b, target_quat_b), dim=1)
                target_pos_w = scheduled_target_w[:, :3]
                target_quat_w = scheduled_target_w[:, 3:7]
                # These values describe the independently scheduled visual
                # trajectory, not the PPO command's gated internal state.
                metric_phase = float(scheduled_phase)
                metric_progress = min(1.0, float(scheduled_phase + scheduled_phase_t) / 4.0)
                metric_insert = 1.0 if scheduled_phase > 1 else (scheduled_phase_t if scheduled_phase == 1 else 0.0)
                metric_sweep = 1.0 if scheduled_phase > 2 else (scheduled_phase_t if scheduled_phase == 2 else 0.0)
                metric_lift = 1.0 if scheduled_phase > 3 else (scheduled_phase_t if scheduled_phase == 3 else 0.0)
            elif joint_path is not None:
                _, target_pos_w, target_quat_w, scheduled_phase, scheduled_phase_t = _joint_scoop_command(
                    joint_path, step
                )
                action, runtime_pos_error, runtime_ori_error = _runtime_spoon_tip_pose_ik(
                    uenv,
                    spoon_tip_id,
                    arm_joint_ids,
                    target_pos_w,
                    target_quat_w,
                    lambda_val=float(args.ik_dls_lambda),
                    max_delta_rad=float(args.joint_ik_runtime_max_delta_rad),
                )
                runtime_pose_position_error = float(runtime_pos_error[0].item())
                runtime_pose_orientation_error = float(runtime_ori_error[0].item())
                max_runtime_pose_position_error = max(max_runtime_pose_position_error, runtime_pose_position_error)
                max_runtime_pose_orientation_error = max(
                    max_runtime_pose_orientation_error, runtime_pose_orientation_error
                )
                metric_phase = float(scheduled_phase)
                metric_progress = min(1.0, float(scheduled_phase + scheduled_phase_t) / 4.0)
                metric_insert = 1.0 if scheduled_phase > 1 else (scheduled_phase_t if scheduled_phase == 1 else 0.0)
                metric_sweep = 1.0 if scheduled_phase > 2 else (scheduled_phase_t if scheduled_phase == 2 else 0.0)
                metric_lift = 1.0 if scheduled_phase > 3 else (scheduled_phase_t if scheduled_phase == 3 else 0.0)

            # Optional debug tracking records real observed grain IDs.  It is
            # intentionally read-only: physical contact is the only mechanism
            # allowed to carry food through the lift.
            if args.capture_assist and not bool(capture_started[0].item()):
                local_food = _tool_frame_positions(uenv, food, spoon_tip_id)
                inside = _spoon_inside_mask(uenv, local_food, spoon_box)
                observed = torch.nonzero(inside[0], as_tuple=False).flatten()
                if (
                    metric_phase >= 2
                    and metric_sweep >= float(args.capture_start_sweep_progress)
                    and observed.numel() >= int(args.capture_min_observed_grains)
                ):
                    keep = observed[: max(1, int(args.capture_count))]
                    captured_ids[0, keep] = True
                    captured_local[0, keep] = local_food[0, keep].clone()
                    captured_count[0] = int(keep.numel())
                    capture_started[0] = True
                    capture_events.append(
                        {
                            "step": int(step),
                            "phase": int(metric_phase),
                            "sweep_progress": float(metric_sweep),
                            "observed_grains": int(observed.numel()),
                            "tracked_grains": int(keep.numel()),
                        }
                    )
                    print(
                        "[ScriptedRigid] capture_observed "
                        f"step={step} observed={observed.numel()} tracked={keep.numel()}",
                        flush=True,
                    )

            ratio0, physical_grain_count = _physical_rigid_stats(uenv, food, spoon_tip_id, spoon_box)
            rim_clearance = _spoon_rim_clearance(uenv, spoon_tip_id, rim_height)
            last_ratio = ratio0
            max_ratio = max(max_ratio, ratio0)
            max_physical_grain_count = max(max_physical_grain_count, physical_grain_count)
            max_rim_clearance = max(max_rim_clearance, rim_clearance)
            if rim_clearance > 0.0:
                max_ratio_above_rim = max(max_ratio_above_rim, ratio0)
                if ratio0 > 0.0:
                    captured_above_rim_steps += 1
            max_phase = max(max_phase, metric_phase)
            max_progress = max(max_progress, metric_progress)
            max_insert = max(max_insert, metric_insert)
            max_sweep = max(max_sweep, metric_sweep)
            max_lift = max(max_lift, metric_lift)

            tip_bowl_force = _contact_force_norm(uenv.scene, "spoon_tip_bowl_contact")
            link6_bowl_force = _contact_force_norm(uenv.scene, "link6_bowl_contact")
            if math.isfinite(tip_bowl_force):
                max_tip_bowl_force = max(max_tip_bowl_force, tip_bowl_force)
            if math.isfinite(link6_bowl_force):
                max_link6_bowl_force = max(max_link6_bowl_force, link6_bowl_force)

            joint_tracking_error = float("nan")
            if joint_path is not None:
                current_joints = uenv.scene["robot"].data.joint_pos[:, arm_joint_ids]
                joint_tracking_error = float(torch.max(torch.abs(action - current_joints)).item())
                max_joint_tracking_error = max(max_joint_tracking_error, joint_tracking_error)

            if step % max(1, int(args.print_every)) == 0:
                target_err_text = ""
                if target_pos_w is not None:
                    current_pos_w = uenv.scene["robot"].data.body_pos_w[:, spoon_tip_id]
                    target_err = torch.linalg.vector_norm(current_pos_w - target_pos_w, dim=1)[0].item()
                    current_xyz = current_pos_w[0].tolist()
                    target_xyz = target_pos_w[0].tolist()
                    target_err_text = (
                        f" target_err={target_err:.3f}"
                        f" actual=({current_xyz[0]:.3f},{current_xyz[1]:.3f},{current_xyz[2]:.3f})"
                        f" target=({target_xyz[0]:.3f},{target_xyz[1]:.3f},{target_xyz[2]:.3f})"
                    )
                pose_text = ""
                if target_quat_w is not None:
                    robot = uenv.scene["robot"]
                    actual_pos_w = robot.data.body_pos_w[:, spoon_tip_id]
                    actual_quat_w = robot.data.body_quat_w[:, spoon_tip_id]
                    cavity_up_w = math_utils.quat_apply(
                        actual_quat_w,
                        torch.tensor((0.0, 0.0, 1.0), device=uenv.device, dtype=actual_quat_w.dtype).view(1, 3).expand(
                            actual_quat_w.shape[0], -1
                        ),
                    )[0]
                    gravity_cavity = math_utils.quat_apply_inverse(
                        actual_quat_w,
                        torch.tensor((0.0, 0.0, -1.0), device=uenv.device, dtype=actual_quat_w.dtype).view(1, 3).expand(
                            actual_quat_w.shape[0], -1
                        ),
                    )[0]
                    actual_orientation_error = float(
                        math_utils.quat_error_magnitude(actual_quat_w, target_quat_w)[0].item()
                    )
                    final_runtime_pose_orientation_error = actual_orientation_error
                    pose_telemetry.append(
                        {
                            "step": int(step),
                            "phase": int(metric_phase),
                            "target_position_w": [float(v) for v in target_pos_w[0].tolist()],
                            "actual_position_w": [float(v) for v in actual_pos_w[0].tolist()],
                            "target_quaternion_wxyz": [float(v) for v in target_quat_w[0].tolist()],
                            "actual_quaternion_wxyz": [float(v) for v in actual_quat_w[0].tolist()],
                            "actual_cavity_up_world": [float(v) for v in cavity_up_w.tolist()],
                            "actual_gravity_in_cavity": [float(v) for v in gravity_cavity.tolist()],
                            "orientation_error_rad": actual_orientation_error,
                        }
                    )
                    pose_text = (
                        f" pose_err={actual_orientation_error:.3f}"
                        f" cavity_up=({cavity_up_w[0]:+.2f},{cavity_up_w[1]:+.2f},{cavity_up_w[2]:+.2f})"
                        f" grav_cavity=({gravity_cavity[0]:+.2f},{gravity_cavity[1]:+.2f},{gravity_cavity[2]:+.2f})"
                    )
                physics_text = ""
                if args.debug_physics:
                    joint_values_text = ""
                    if joint_path is not None:
                        actual_joints = uenv.scene["robot"].data.joint_pos[0, arm_joint_ids].tolist()
                        target_joints = action[0].tolist()
                        joint_values_text = (
                            f" q={','.join(f'{value:.3f}' for value in actual_joints)}"
                            f" q_target={','.join(f'{value:.3f}' for value in target_joints)}"
                        )
                    physics_text = (
                        f" F_tip_bowl={tip_bowl_force:.2f}N F_link6_bowl={link6_bowl_force:.2f}N"
                        f" joint_track_err={joint_tracking_error:.3f}{joint_values_text}"
                    )
                    if bool(capture_started[0].item()):
                        physics_text += (
                            " capture="
                            f"{_capture_pose_debug(uenv, food, spoon_tip_id, captured_ids, captured_local)}"
                        )
                print(
                    "[ScriptedRigid] "
                    f"step={step:03d} wp={_metric_env0(metrics, 'waypoint_idx'):.0f} "
                    f"phase={metric_phase:.0f} "
                    f"prog={metric_progress:.3f} "
                    f"ins/sweep/lift={metric_insert:.3f}/{metric_sweep:.3f}/{metric_lift:.3f} "
                    f"pos_err={_metric_env0(metrics, 'position_error'):.3f} "
                    f"path_dist={_metric_env0(metrics, 'scoop_path_dist'):.3f} "
                    f"rim_clear={rim_clearance:.3f} ratio={ratio0:.3f} grains={physical_grain_count}"
                    f"{target_err_text}{pose_text}{physics_text}",
                    flush=True,
                )

            obs, _, terminated, truncated, _ = env.step(action)
            _sync_spoon_particle_proxy_once(uenv)
            _sync_robot_visual_transforms(uenv, robot_visual_bridge)
            _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
            _sync_physx_food_visuals(uenv, food, food_visual_state)
            post_step_ratio, post_step_grain_count = _physical_rigid_stats(uenv, food, spoon_tip_id, spoon_box)
            post_step_rim_clearance = _spoon_rim_clearance(uenv, spoon_tip_id, rim_height)

            # These samples are independent of optional PNG keyframes.  They
            # prove that the single overview camera still contains the live
            # arm, mounted ladle, and terminal link at the important phases.
            if step >= 8:
                _record_camera_checkpoint("initial")
            if metric_phase >= 2 and metric_sweep >= 0.70:
                _record_camera_checkpoint("sweep")
            if metric_phase >= 4 and post_step_rim_clearance > 0.06:
                _record_camera_checkpoint("lifted")

            def _record_retention_checkpoint(name: str) -> None:
                if name in recorded_retention_checkpoint_names:
                    return
                recorded_retention_checkpoint_names.add(name)
                retention_checkpoints.append(
                    {
                        "name": name,
                        "step": int(step),
                        "phase": int(metric_phase),
                        "phase_progress": float(scheduled_phase_t),
                        "ratio": float(post_step_ratio),
                        "physx_grains": int(post_step_grain_count),
                        "rim_clearance_m": float(post_step_rim_clearance),
                        "state_source": "RigidObjectCollection.root_physx_view",
                    }
                )

            if joint_path is not None:
                if metric_phase >= 3:
                    _record_retention_checkpoint("sweep_end")
                if metric_phase == 3:
                    lift_names = tuple(str(name) for name in joint_path.get("lift_segment_names", ()))
                    segment_count = max(len(lift_names), 1)
                    for segment_index, name in enumerate(lift_names, start=1):
                        if float(scheduled_phase_t) >= float(segment_index) / float(segment_count):
                            _record_retention_checkpoint(name)
                if metric_phase >= 4:
                    _record_retention_checkpoint("lift_hold_start")

            if keyframe_camera is not None:
                should_write = None
                if not keyframe_written["initial"] and step >= 8:
                    should_write = "initial"
                elif not keyframe_written["sweep"] and metric_phase == 2 and metric_sweep >= 0.70:
                    should_write = "sweep"
                elif metric_phase >= 4 and post_step_rim_clearance > 0.06:
                    if post_step_grain_count >= int(args.min_captured_grains) and not keyframe_written["lifted"]:
                        should_write = "lifted"
                    elif not keyframe_written["lifted_empty"]:
                        # Retain an explicit failed-state image for diagnosis,
                        # but never use it as successful visual evidence.
                        should_write = "lifted_empty"
                if should_write is not None:
                    _sync_spoon_particle_proxy_once(uenv)
                    _sync_robot_visual_transforms(uenv, robot_visual_bridge)
                    _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
                    _sync_physx_food_visuals(uenv, food, food_visual_state)
                    out_path = keyframes_dir / f"{should_write}_step_{step:03d}.png"
                    _write_keyframe(keyframe_camera, uenv.sim, out_path)
                    keyframe_paths[should_write] = str(out_path)
                    keyframe_written[should_write] = True
                    if overview_camera is not None:
                        coverage = _record_camera_projection_coverage(
                            uenv,
                            overview_camera,
                            mounted_ladle_rendering,
                            robot_visual_bridge,
                            spoon_tip_id,
                            should_write,
                        )
                        required = coverage.get("groups", {}).get("required", {}) if coverage else {}
                        print(
                            "[ScriptedRigid][CameraCoverage] "
                            f"frame={should_write} safe={int(bool(required.get('inside_safe_bounds')))} "
                            "tip="
                            f"{coverage.get('groups', {}).get('spoon_tip', {}).get('uv_min') if coverage else None} "
                            f"ladle={coverage.get('groups', {}).get('ladle', {}).get('uv_min') if coverage else None}",
                            flush=True,
                        )
                    print(f"[ScriptedRigid] saved keyframe {should_write}: {out_path}", flush=True)
                    if should_write == "initial":
                        # The overview proves that the robot is mounted in the
                        # scene, while these tool-frame views make the small
                        # CAD ladle independently inspectable.  Keep them in
                        # the same keyframe directory so a user can verify
                        # the visual bridge without scrubbing the video.
                        for view_name, (eye, target) in _tool_cavity_camera_views(uenv, spoon_tip_id).items():
                            _set_keyframe_camera_view(keyframe_camera, uenv, eye, target)
                            closeup_path = keyframes_dir / f"initial_cavity_{view_name}_step_{step:03d}.png"
                            _write_keyframe(keyframe_camera, uenv.sim, closeup_path)
                            keyframe_paths[f"initial_cavity_{view_name}"] = str(closeup_path)
                            print(
                                f"[ScriptedRigid] saved initial cavity {view_name}: {closeup_path}",
                                flush=True,
                            )
                        _set_keyframe_camera_view(keyframe_camera, uenv, camera_eye, camera_target)
                    elif should_write in ("sweep", "lifted", "lifted_empty"):
                        for view_name, (eye, target) in _tool_cavity_camera_views(uenv, spoon_tip_id).items():
                            _set_keyframe_camera_view(keyframe_camera, uenv, eye, target)
                            closeup_path = keyframes_dir / f"{should_write}_cavity_{view_name}_step_{step:03d}.png"
                            _write_keyframe(keyframe_camera, uenv.sim, closeup_path)
                            keyframe_paths[f"{should_write}_cavity_{view_name}"] = str(closeup_path)
                            print(
                                f"[ScriptedRigid] saved {should_write} cavity {view_name}: {closeup_path}",
                                flush=True,
                            )
                        _set_keyframe_camera_view(keyframe_camera, uenv, camera_eye, camera_target)

            done_flag = False
            try:
                done_flag = bool(terminated[0]) or bool(truncated[0])
            except Exception:
                try:
                    done_flag = bool(terminated) or bool(truncated)
                except Exception:
                    done_flag = False
            if done_flag:
                step_done = step
                print(f"[ScriptedRigid] episode_done step={step}", flush=True)
                break
    finally:
        # Sample the actual PhysX state once more after the final physics step.
        final_ratio, final_physical_grain_count = _physical_rigid_stats(uenv, food, spoon_tip_id, spoon_box)
        final_rim_clearance = _spoon_rim_clearance(uenv, spoon_tip_id, rim_height)
        last_ratio = final_ratio
        max_ratio = max(max_ratio, final_ratio)
        max_physical_grain_count = max(max_physical_grain_count, final_physical_grain_count)
        max_rim_clearance = max(max_rim_clearance, final_rim_clearance)
        if final_rim_clearance > 0.0:
            max_ratio_above_rim = max(max_ratio_above_rim, final_ratio)
            if final_ratio > 0.0:
                captured_above_rim_steps += 1
        retention_checkpoints.append(
            {
                "name": "hold_end",
                "step": int(step_done if step_done is not None else max(int(args.steps) - 1, 0)),
                "phase": 4,
                "phase_progress": 1.0,
                "ratio": float(final_ratio),
                "physx_grains": int(final_physical_grain_count),
                "rim_clearance_m": float(final_rim_clearance),
                "state_source": "RigidObjectCollection.root_physx_view",
            }
        )

        if direct_path is not None:
            final_target_w, _, _ = _mounted_ladle_command(direct_path, max(int(args.steps) - 1, 0))
            final_pos_w = uenv.scene["robot"].data.body_pos_w[:, spoon_tip_id]
            terminal_target_pos_error = float(
                torch.linalg.vector_norm(final_pos_w - final_target_w[:, :3], dim=1)[0].item()
            )
        elif joint_path is not None:
            _, final_target_w, final_target_quat_w, _, _ = _joint_scoop_command(
                joint_path, max(int(args.steps) - 1, 0)
            )
            final_pos_w = uenv.scene["robot"].data.body_pos_w[:, spoon_tip_id]
            terminal_target_pos_error = float(torch.linalg.vector_norm(final_pos_w - final_target_w, dim=1)[0].item())
            final_actual_quat_w = uenv.scene["robot"].data.body_quat_w[:, spoon_tip_id]
            final_runtime_pose_orientation_error = float(
                math_utils.quat_error_magnitude(final_actual_quat_w, final_target_quat_w)[0].item()
            )

        _sync_spoon_particle_proxy_once(uenv)
        robot_visual_sync = _sync_robot_visual_transforms(uenv, robot_visual_bridge)
        _sync_mounted_ladle_visual(uenv, mounted_ladle_rendering, spoon_tip_id)
        latest_follow_status = getattr(uenv, "_spoon_particle_proxy_follow_status", None)
        if isinstance(latest_follow_status, dict):
            robot_mounted_mesh_shell["proxy_follow"] = latest_follow_status
        latest_render_sync_status = getattr(uenv, "_scripted_rigid_render_sync_status", None)
        if isinstance(latest_render_sync_status, dict):
            render_sync_status = latest_render_sync_status

        required_ratio = float(max(int(args.min_captured_grains), 1)) / float(max(rigid_count, 1))
        checks = {
            "captured_grains": bool(max_ratio >= required_ratio),
            "visual_capture_started": bool(capture_started[0].item()) if args.capture_assist else True,
            "visual_capture_count": bool(captured_count[0].item() >= int(args.capture_min_observed_grains))
            if args.capture_assist
            else True,
            "sweep_complete": bool(max_sweep >= float(args.min_sweep_progress)),
            "lift_complete": bool(max_lift >= float(args.min_lift_progress)),
            "spoon_cleared_rim": bool(final_rim_clearance > 0.0),
            "retained_above_rim": bool(max_ratio_above_rim >= required_ratio),
            "retained_at_hold": bool(final_ratio >= required_ratio),
        }
        mesh_setup = robot_mounted_mesh_shell.get("setup", {})
        if not isinstance(mesh_setup, dict):
            mesh_setup = {}
        shell_kind = str(mesh_setup.get("shell_kind") or robot_mounted_mesh_shell.get("shell_kind") or "")
        cavity_shell_active = shell_kind == "cavity_volume_sdf_shell"
        shell_geometry_ok = bool(
            (
                cavity_shell_active
                and mesh_setup.get("watertight_shell") is True
                and int(mesh_setup.get("boundary_edge_count", 1)) == 0
                and int(mesh_setup.get("nonmanifold_edge_count", 1)) == 0
                and int(mesh_setup.get("mouth_vertex_count", 0)) >= 3
                and int(mesh_setup.get("shell_point_count", 0)) > 0
                and int(mesh_setup.get("shell_face_count", 0)) > 0
            )
            or (
                not cavity_shell_active
                and robot_mounted_mesh_shell.get("geometry_identical")
                and mesh_setup.get("topology_identical") is True
            )
        )
        expected_source_path = ROBOT_MOUNTED_LADLE_MESH_PRIM.replace(
            "{ENV_REGEX_NS}", str(uenv.scene.env_prim_paths[0])
        )
        proxy_follow = robot_mounted_mesh_shell.get("proxy_follow", {})
        if not isinstance(proxy_follow, dict):
            proxy_follow = {}
        checks["mounted_ladle_collision_follow"] = bool(
            proxy_follow.get("registered")
            and proxy_follow.get("asset_api_present")
            and proxy_follow.get("target_body_name") == "spoon_tip"
            and int(proxy_follow.get("callback_ticks", 0)) > 0
            and int(proxy_follow.get("write_count", 0)) > 0
            and str(proxy_follow.get("last_source") or "") in {"physx", "robot_data"}
        )
        checks["robot_mounted_ladle_mesh_shell"] = bool(
            robot_mounted_mesh_shell.get("registered")
            and robot_mounted_mesh_shell.get("source_mesh_path") == expected_source_path
            and not robot_mounted_mesh_shell.get("source_visible")
            and robot_mounted_mesh_shell.get("source_hidden_after_render_bridge")
            and not robot_mounted_mesh_shell.get("proxy_visible")
            and not robot_mounted_mesh_shell.get("source_collision_enabled")
            and robot_mounted_mesh_shell.get("proxy_collision_enabled")
            and robot_mounted_mesh_shell.get("proxy_collision_mode") == "sdf"
            and robot_mounted_mesh_shell.get("proxy_requested_collision_mode") == "sdf"
            and robot_mounted_mesh_shell.get("proxy_has_mesh_collision_api")
            and robot_mounted_mesh_shell.get("proxy_has_physx_sdf_mesh_collision_api")
            and not robot_mounted_mesh_shell.get("legacy_proxy_prims_present")
            and not robot_mounted_mesh_shell.get("unexpected_proxy_collision_paths")
            and not robot_mounted_mesh_shell.get("old_tool_collision_paths")
            and mesh_setup.get("mirror_xforms") is True
            and mesh_setup.get("source_body_name") == "spoon_tip"
            and mesh_setup.get("tool_body_name") == "spoon_tip"
            and mesh_setup.get("alignment_pass") is True
            and shell_geometry_ok
            and robot_mounted_mesh_shell.get("proxy_physics_material_exists")
            and robot_mounted_mesh_shell.get("proxy_physics_material_bound")
            and math.isclose(
                float(robot_mounted_mesh_shell.get("proxy_physics_static_friction") or 0.0),
                float(os.environ["RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION"]),
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            and math.isclose(
                float(robot_mounted_mesh_shell.get("proxy_physics_dynamic_friction") or 0.0),
                float(os.environ["RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION"]),
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            and robot_mounted_mesh_shell.get("proxy_physics_friction_combine_mode")
            == os.environ["RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE"]
        )
        if args.physx_food_visuals:
            checks["physx_food_visual_bridge"] = food_visual_state is not None
        visual_physx_error = float(mounted_ladle_rendering.get("visual_to_physx_position_error_m", float("nan")))
        visual_physx_orientation_error = float(
            mounted_ladle_rendering.get("visual_to_physx_orientation_error_rad", float("nan"))
        )
        visual_source_error = float(mounted_ladle_rendering.get("visual_to_source_position_error_m", float("nan")))
        visual_source_orientation_error = float(
            mounted_ladle_rendering.get("visual_to_source_orientation_error_rad", float("nan"))
        )
        collision_visual_error = float(
            mounted_ladle_rendering.get("collision_proxy_to_visual_position_error_m", float("nan"))
        )
        collision_visual_orientation_error = float(
            mounted_ladle_rendering.get("collision_proxy_to_visual_orientation_error_rad", float("nan"))
        )
        bridge_parent_paths = list(mounted_ladle_rendering.get("bridge_parent_paths", []))
        expected_bridge_root = (
            f"{bridge_parent_paths[0]}/MountedLadleVisualBridge"
            if bridge_parent_paths
            else f"{uenv.scene.env_prim_paths[0]}/Robot/spoon_tip/MountedLadleVisualBridge"
        )
        expected_visual_asset = str((ROOT / MOUNTED_LADLE_VISUAL_ASSET).resolve())
        bridge_root_paths = list(mounted_ladle_rendering.get("bridge_root_paths", []))
        expected_bridge_roots = [
            f"{parent}/MountedLadleVisualBridge" for parent in bridge_parent_paths
        ]
        checks["mounted_ladle_visual_binding"] = bool(
            mounted_ladle_rendering.get("renderable")
            and mounted_ladle_rendering.get("bridge_attached_to_robot")
            and mounted_ladle_rendering.get("bridge_parent_is_robot_visual_bridge")
            and mounted_ladle_rendering.get("bridge_parent_child_valid")
            and (bridge_root_paths[0] if bridge_root_paths else None) == expected_bridge_root
            and bridge_root_paths == expected_bridge_roots
            and len(bridge_root_paths) == int(args.num_envs)
            and mounted_ladle_rendering.get("asset_path") == expected_visual_asset
            and mounted_ladle_rendering.get("bridge_visible")
            and int(mounted_ladle_rendering.get("bridge_mesh_count", 0)) > 0
            and int(mounted_ladle_rendering.get("bridge_mesh_visibility_verified_count", 0))
            == int(mounted_ladle_rendering.get("bridge_mesh_count", 0))
            and int(mounted_ladle_rendering.get("bridge_mesh_purpose_verified_count", 0))
            == int(mounted_ladle_rendering.get("bridge_mesh_count", 0))
            and mounted_ladle_rendering.get("visual_mount_local_matrices")
            and int(mounted_ladle_rendering.get("sync_count", 0)) > 0
            and math.isfinite(visual_physx_error)
            and visual_physx_error <= 1.0e-3
            and math.isfinite(visual_physx_orientation_error)
            and visual_physx_orientation_error <= 1.0e-3
            and math.isfinite(visual_source_error)
            and visual_source_error <= 1.0e-3
            and math.isfinite(visual_source_orientation_error)
            and visual_source_orientation_error <= 1.0e-3
        )
        checks["robot_visual_bridge_binding"] = bool(
            isinstance(robot_visual_bridge, dict)
            and robot_visual_bridge.get("renderable")
            and int(robot_visual_bridge.get("source_hidden_final_count", 0))
            == len(RM65_RENDER_LINK_NAMES) * int(args.num_envs)
            and int(robot_visual_bridge.get("source_visibility_verified_final_count", 0))
            == len(RM65_RENDER_LINK_NAMES) * int(args.num_envs)
            and len(robot_visual_bridge.get("bridge_root_paths", [])) == int(args.num_envs)
            and len(robot_visual_bridge.get("bridge_mesh_paths", [])) > 0
            and int(robot_visual_bridge.get("source_visibility_verified_count", 0))
            == int(robot_visual_bridge.get("source_hidden_count", 0))
            and int(robot_visual_bridge.get("bridge_gprim_count", 0)) > 0
            and int(robot_visual_bridge.get("bridge_gprim_visibility_verified_count", 0))
            == int(robot_visual_bridge.get("bridge_gprim_count", 0))
            and int(robot_visual_bridge.get("bridge_gprim_purpose_verified_count", 0))
            == int(robot_visual_bridge.get("bridge_gprim_count", 0))
        )
        checks["mounted_ladle_collision_visual_alignment"] = bool(
            mounted_ladle_rendering.get("collision_alignment_ready")
            and math.isfinite(collision_visual_error)
            and collision_visual_error <= 1.0e-3
            and math.isfinite(collision_visual_orientation_error)
            and collision_visual_orientation_error <= 1.0e-3
        )
        checks["mounted_ladle_render_sync"] = bool(
            isinstance(render_sync_status, dict)
            and render_sync_status.get("registered")
            and (int(args.steps) <= 0 or int(render_sync_status.get("callback_ticks", 0)) > 0)
            and (int(args.steps) <= 0 or int(render_sync_status.get("sync_count", 0)) > 0)
            and int(render_sync_status.get("error_count", 0)) == 0
            and (
                not bool(args.video)
                or not bool(render_sync_status.get("post_step_wrapper_required"))
                or int(args.steps) <= 0
                or int(render_sync_status.get("post_step_wrapper_sync_count", 0)) > 0
            )
        )
        # A successful physical rollout is not enough for the requested
        # recording: every projected point in the overview checkpoints must
        # remain inside the configured safe border.  Non-visual metric runs
        # intentionally skip this camera-only requirement.
        checks["camera_projection_framing"] = (
            _camera_projection_coverage_ready(uenv)
            if (args.video or args.keyframes)
            else True
        )
        expected_render_links = set(RM65_RENDER_LINK_NAMES)
        tracked_render_links = set(robot_visual_sync.get("tracked_link_names", []))
        missing_render_links = list(robot_visual_sync.get("missing_link_paths", []))
        visual_position_error = float(robot_visual_sync.get("last_max_position_error_m", float("nan")))
        visual_orientation_error = float(
            robot_visual_sync.get("last_max_orientation_error_rad", float("nan"))
        )
        visual_sync_method = str(robot_visual_sync.get("last_method", ""))
        render_sync_robot_error = str(render_sync_status.get("robot_visual_last_error", ""))
        physx_link_motion = {
            str(name): float(value)
            for name, value in dict(robot_visual_sync.get("max_physx_link_motion_by_name_m", {})).items()
        }
        usd_link_motion = {
            str(name): float(value)
            for name, value in dict(robot_visual_sync.get("max_usd_link_motion_by_name_m", {})).items()
        }
        # A moving spoon_tip alone is not evidence that the arm is rendered.
        # Require motion on at least two non-terminal links as well as the
        # terminal link; this catches the original frozen-arm video.
        moving_chain_links = [
            name
            for name in expected_render_links
            if name != "spoon_tip" and usd_link_motion.get(name, 0.0) > 1.0e-4
        ]
        checks["robot_visual_transform_sync"] = bool(
            robot_visual_sync.get("registered")
            and int(robot_visual_sync.get("sync_count", 0)) > 0
            and int(robot_visual_sync.get("usd_sync_count", 0)) > 0
            and expected_render_links.issubset(tracked_render_links)
            and not missing_render_links
            and math.isfinite(visual_position_error)
            and visual_position_error <= 1.0e-3
            and math.isfinite(visual_orientation_error)
            and visual_orientation_error <= 1.0e-3
            and not render_sync_robot_error
            and (
                int(args.steps) <= 0
                or float(robot_visual_sync.get("max_physx_link_motion_m", 0.0)) > 1.0e-4
            )
            and (
                int(args.steps) <= 0
                or float(robot_visual_sync.get("max_usd_link_motion_m", 0.0)) > 1.0e-4
            )
            and (
                int(args.steps) <= 0
                or usd_link_motion.get("spoon_tip", 0.0) > 1.0e-4
            )
            and (int(args.steps) <= 0 or len(moving_chain_links) >= 2)
        )
        if args.keyframes:
            checks["lifted_visual_keyframe"] = bool(
                "lifted" in keyframe_paths
                and all(
                    f"lifted_cavity_{view_name}" in keyframe_paths
                    for view_name in ("top", "front", "left", "right", "front_left", "front_right")
            )
        )
        checks["mounted_ladle_source_hidden"] = bool(
            mounted_ladle_rendering.get("source_hidden_verified")
            and int(mounted_ladle_rendering.get("source_hidden_final_count", 0))
            == int(args.num_envs)
            and not robot_mounted_mesh_shell.get("source_visible", True)
        )
        if scheduled_path is not None:
            checks["terminal_pose_tracking"] = bool(terminal_target_pos_error <= float(args.max_terminal_pos_error))
        if joint_path is not None:
            checks["terminal_orientation_tracking"] = bool(
                math.isfinite(final_runtime_pose_orientation_error)
                and final_runtime_pose_orientation_error
                <= float(args.joint_ik_runtime_max_orientation_error)
            )
        failure_reasons = [name for name, passed in checks.items() if not passed]
        payload = {
            "task": args.task,
            "steps_requested": int(args.steps),
            "steps_executed": int(step_done + 1) if step_done is not None else int(args.steps),
            "path_mode": args.path_mode,
            "trajectory_mode": args.trajectory_mode,
            "direct_ik_mode": args.direct_ik_mode,
            "action_mode": args.action_mode,
            "arm_action_type": arm_action_type,
            "ik_target": args.ik_target,
            "ik_dls_lambda": float(args.ik_dls_lambda),
            "joint_ik_runtime_max_delta_rad": float(args.joint_ik_runtime_max_delta_rad),
            "joint_ik_runtime_max_orientation_error": float(args.joint_ik_runtime_max_orientation_error),
            "lock_waypoint_idx": int(args.lock_waypoint_idx),
            "objects_per_env": int(rigid_count),
            "link6_to_spoon_tip": {
                "position_m": list(link6_to_spoon_tip_pos),
                "quaternion_wxyz": list(link6_to_spoon_tip_quat_wxyz),
            },
            "joint_ik_diagnostics": joint_ik_diagnostics,
            "joint_ik_runtime_pose_telemetry": pose_telemetry,
            "effective_env": effective_env,
            "visualization": {
                "visible_spoon_source": (
                    mounted_ladle_rendering.get("bridge_mesh_paths", [None])[0]
                    if mounted_ladle_rendering.get("bridge_mesh_paths")
                    else robot_mounted_mesh_shell.get("source_mesh_path")
                ),
                "mounted_ladle_source_mesh": robot_mounted_mesh_shell.get("source_mesh_path"),
                "mounted_ladle_rendering": _mounted_ladle_rendering_metrics(mounted_ladle_rendering),
                "robot_mounted_ladle_usd": str(args.robot_usd),
                "collision_shell": robot_mounted_mesh_shell,
                "cavity_counting": "spoon_cavity_sdf_r128 in the visual ladle mesh frame (counting only)",
                "camera_eye_world_m": [float(value) for value in camera_eye],
                "camera_target_world_m": [float(value) for value in camera_target],
                "camera_projection_coverage": getattr(
                    uenv,
                    "_scripted_rigid_camera_coverage",
                    {"safe_margin": float(SCRIPTED_CAMERA_SAFE_MARGIN), "frames": {}, "errors": []},
                ),
                "capture_assist_enabled": bool(args.capture_assist),
                "physical_state_source": "RigidObjectCollection.root_physx_view",
                "physical_stats_region": {
                    "mode": str(spoon_box.get("mode", "box")) if isinstance(spoon_box, dict) else "box",
                    "sdf_path": str(spoon_box.get("sdf_path", "")) if isinstance(spoon_box, dict) else None,
                    "offset_m": [float(v) for v in spoon_box.get("offset", ())]
                    if isinstance(spoon_box, dict)
                    else None,
                    "rot_wxyz": [float(v) for v in spoon_box.get("rot_wxyz", ())]
                    if isinstance(spoon_box, dict)
                    else None,
                },
                "physx_food_visuals_enabled": bool(args.physx_food_visuals),
                "physx_food_visual_paths": [] if food_visual_state is None else food_visual_state.get("paths", []),
                "stale_food_visuals_hidden": (
                    0 if food_visual_state is None else food_visual_state.get("source_hidden", 0)
                ),
                "render_sync": render_sync_status,
                "robot_visual_bridge": {
                    key: value
                    for key, value in robot_visual_bridge.items()
                    if key not in {"link_transform_attrs_by_env"}
                }
                if isinstance(robot_visual_bridge, dict)
                else {},
                "robot_visual_sync": robot_visual_sync,
                "robot_visual_sync_method": visual_sync_method,
                "robot_visual_link_motion_physx_m": physx_link_motion,
                "robot_visual_link_motion_usd_m": usd_link_motion,
                "robot_visual_moving_chain_links": moving_chain_links,
                "robot_visual_sync_position_error_m": visual_position_error,
                "robot_visual_sync_orientation_error_rad": visual_orientation_error,
                "capture_events": capture_events,
                "retention_checkpoints": retention_checkpoints,
                "captured_grains": int(captured_count[0].item()),
                "keyframes": keyframe_paths,
            },
            "summary": {
                "ratio_max": float(max_ratio),
                "ratio_end": float(last_ratio),
                "ratio_above_rim_max": float(max_ratio_above_rim),
                "physx_grains_max": int(max_physical_grain_count),
                "physx_grains_end": int(final_physical_grain_count),
                "captured_above_rim_steps": int(captured_above_rim_steps),
                "rim_clearance_max_m": float(max_rim_clearance),
                "rim_clearance_end_m": float(final_rim_clearance),
                "terminal_target_pos_error_m": float(terminal_target_pos_error),
                "tip_bowl_contact_force_max_n": float(max_tip_bowl_force),
                "link6_bowl_contact_force_max_n": float(max_link6_bowl_force),
                "joint_tracking_error_max_rad": float(max_joint_tracking_error),
                "runtime_pose_position_error_max_m": float(max_runtime_pose_position_error),
                "runtime_pose_orientation_error_max_rad": float(max_runtime_pose_orientation_error),
                "runtime_pose_orientation_error_end_rad": float(final_runtime_pose_orientation_error),
                "scoop_phase_max": float(max_phase),
                "scoop_progress_max": float(max_progress),
                "insert_prog_max": float(max_insert),
                "sweep_prog_max": float(max_sweep),
                "lift_prog_max": float(max_lift),
            },
            "acceptance": {
                "required_ratio": float(required_ratio),
                "min_sweep_progress": float(args.min_sweep_progress),
                "min_lift_progress": float(args.min_lift_progress),
                "checks": checks,
                "success": not failure_reasons,
                "failure_reasons": failure_reasons,
            },
            "video_dir": args.video_dir if args.video else None,
        }
        Path(args.output).write_text(json.dumps(payload, indent=2))
        print(f"[ScriptedRigid] saved metrics to: {args.output}", flush=True)
        print(json.dumps(payload["summary"], indent=2), flush=True)
        print(f"[ScriptedRigid] acceptance={json.dumps(payload['acceptance'], sort_keys=True)}", flush=True)
        render_sync_subscription = getattr(uenv, "_scripted_rigid_render_sync_sub", None)
        if render_sync_subscription is not None and hasattr(render_sync_subscription, "unsubscribe"):
            try:
                render_sync_subscription.unsubscribe()
            except Exception:
                pass
        if render_sync_status.get("registration") == "isaaclab_pre_step":
            try:
                uenv.sim.remove_physics_callback("scripted_rigid_render_sync")
            except Exception:
                pass
        try:
            delattr(uenv, "_scripted_rigid_render_sync_once")
        except Exception:
            pass
        env.close()
        app.close()

    if args.require_success and failure_reasons:
        raise SystemExit(f"Rigid-food scoop did not meet acceptance: {', '.join(failure_reasons)}")


if __name__ == "__main__":
    main()
