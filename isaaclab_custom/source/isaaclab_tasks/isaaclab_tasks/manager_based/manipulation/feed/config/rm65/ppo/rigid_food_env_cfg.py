from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.feed.mdp as feed_mdp

from .food_particles import setup_spoon_mesh_collision
from .joint_pos_env_cfg import REPO_ROOT, RM65WaypointEnvCfg, _env_flag, _env_float
from .rigid_food import (
    reset_rigid_food,
    rigid_food_capture_delta_reward,
    rigid_food_carry_reward,
    rigid_food_centroid_rel_spoon,
    rigid_food_in_spoon_ratio,
    rigid_food_loss_penalty,
    rigid_food_transport_reward,
    rigid_food_transport_success,
    rigid_food_transport_success_bonus,
    spoon_cavity_up_z,
)

ROBOT_MOUNTED_LADLE_USD = "source/isaaclab_assets/data/robots/rm65/rm65_with_ladle_visual_scoop.usda"
ROBOT_MOUNTED_LADLE_MESH_PRIM = "{ENV_REGEX_NS}/Robot/spoon_tip/ladle_visual/geometry/mesh"
RIGID_REACHABLE_SCENE_CFG = (
    "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_rigid_reachable.json"
)
MOUNTED_LADLE_CAVITY_OFFSET_M = (0.019, -0.011, -0.029)
CAD_LINK6_TO_SPOON_TIP_POS = (0.0, 0.003, -0.190)
CAD_LINK6_TO_SPOON_TIP_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)


def _rigid_food_ratio_obs(
    env,
    *,
    asset_name: str,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float] | dict,
):
    return rigid_food_in_spoon_ratio(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
    ).unsqueeze(-1)


def _spoon_box_tuple(value) -> tuple[float, float, float, float, float]:
    if isinstance(value, (tuple, list)) and len(value) == 5:
        return tuple(float(x) for x in value)
    bowl_center_x = _env_float("RM65_RIGID_FOOD_SPOON_BOWL_CENTER_X", 0.025)
    bowl_center_z = _env_float("RM65_RIGID_FOOD_SPOON_BOWL_CENTER_Z", 0.0)
    bowl_len = _env_float("RM65_RIGID_FOOD_SPOON_BOWL_LEN", 0.06)
    bowl_width = _env_float("RM65_RIGID_FOOD_SPOON_BOWL_WIDTH", 0.035)
    bowl_height = _env_float("RM65_RIGID_FOOD_SPOON_BOWL_HEIGHT", 0.025)
    return (
        bowl_center_x - 0.5 * bowl_len,
        bowl_center_x + 0.5 * bowl_len,
        0.5 * bowl_width,
        bowl_center_z - 0.5 * bowl_height,
        bowl_center_z + 0.5 * bowl_height,
    )


def _rigid_food_spoon_box(configured_spoon_box) -> dict | tuple[float, float, float, float, float]:
    """Build the calibrated cavity-SDF descriptor for rigid-food counting (with optional box override)."""
    count_mode = os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "cavity_sdf").strip().lower()
    fallback = _spoon_box_tuple(
        configured_spoon_box.get("fallback") if isinstance(configured_spoon_box, dict) else configured_spoon_box
    )
    if count_mode in ("box", "aabb", "legacy"):
        return fallback
    sdf_path = (
        os.getenv(
            "RM65_FOOD_CAVITY_SDF_PATH",
            "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
        ).strip()
        or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz"
    )
    offset = (
        _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", MOUNTED_LADLE_CAVITY_OFFSET_M[0]),
        _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", MOUNTED_LADLE_CAVITY_OFFSET_M[1]),
        _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", MOUNTED_LADLE_CAVITY_OFFSET_M[2]),
    )
    rot_wxyz = (
        _env_float("RM65_FOOD_CAVITY_SDF_ROT_W", 1.0),
        _env_float("RM65_FOOD_CAVITY_SDF_ROT_X", 0.0),
        _env_float("RM65_FOOD_CAVITY_SDF_ROT_Y", 0.0),
        _env_float("RM65_FOOD_CAVITY_SDF_ROT_Z", 0.0),
    )
    return {
        "mode": "cavity_sdf",
        "sdf_path": sdf_path,
        "strict": _env_flag("RM65_FOOD_CAVITY_SDF_STRICT", False),
        "threshold_start": _env_float("RM65_FOOD_CAVITY_SDF_THRESH_START_M", 0.0),
        "threshold_end": _env_float("RM65_FOOD_CAVITY_SDF_THRESH_END_M", 0.0),
        "threshold_ramp_steps": int(_env_float("RM65_FOOD_CAVITY_SDF_THRESH_RAMP_STEPS", 0)),
        "threshold_margin": _env_float("RM65_FOOD_CAVITY_SDF_MARGIN_M", 0.0),
        "fill_value": _env_float("RM65_FOOD_CAVITY_SDF_FILL_VALUE", 1.0),
        "offset": offset,
        "rot_wxyz": rot_wxyz,
        "fallback": fallback,
    }


def _rigid_food_collection_cfg(
    *,
    count: int,
    radius: float,
    mass: float,
    color: tuple[float, float, float],
    contact_offset: float,
    rest_offset: float,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
    solver_position_iterations: int,
    solver_velocity_iterations: int,
    max_linear_velocity: float,
    max_angular_velocity: float,
    max_depenetration_velocity: float,
) -> RigidObjectCollectionCfg:
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        solver_position_iteration_count=int(solver_position_iterations),
        solver_velocity_iteration_count=int(solver_velocity_iterations),
        max_linear_velocity=float(max_linear_velocity),
        max_angular_velocity=float(max_angular_velocity),
        max_depenetration_velocity=float(max_depenetration_velocity),
    )
    collision_props = sim_utils.CollisionPropertiesCfg(
        collision_enabled=True,
        contact_offset=float(contact_offset),
        rest_offset=float(rest_offset),
    )
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=float(static_friction),
        dynamic_friction=float(dynamic_friction),
        restitution=float(restitution),
    )
    spawn_cfg = sim_utils.SphereCfg(
        radius=float(radius),
        rigid_props=rigid_props,
        mass_props=sim_utils.MassPropertiesCfg(mass=float(mass)),
        collision_props=collision_props,
        physics_material=material_cfg,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            roughness=0.55,
            metallic=0.0,
        ),
    )
    rigid_objects = {
        f"food_{obj_id:03d}": RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/RigidFood_{obj_id:03d}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
            spawn=spawn_cfg,
        )
        for obj_id in range(int(count))
    }
    return RigidObjectCollectionCfg(rigid_objects=rigid_objects)


@configclass
class RM65WaypointRigidFoodEnvCfg(RM65WaypointEnvCfg):
    """RM65 waypoint feed task using rigid spheres instead of PhysX particles."""

    def __post_init__(self):
        # Default to the calibrated mounted-ladle robot USD and watertight kinematic cavity_shell proxy
        # verified on rigid grains, while still honoring any explicit RM65_* overrides from callers/scripts.
        ladle_usd_abs = str((REPO_ROOT / ROBOT_MOUNTED_LADLE_USD).resolve())
        reachable_scene_abs = str((REPO_ROOT / RIGID_REACHABLE_SCENE_CFG).resolve())
        proxy_defaults = {
            "RM65_ROBOT_USD": ladle_usd_abs,
            "RM65_SCENE_CFG": reachable_scene_abs,
            "RM65_SPOON_PARTICLE_PROXY_ENABLE": "1",
            "RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE": "kinematic",
            "RM65_SPOON_PARTICLE_PROXY_MODE": "cavity_shell",
            "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM": ROBOT_MOUNTED_LADLE_MESH_PRIM,
            "RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE": "sdf",
            "RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS": "1",
            "RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE": "1",
            "RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN": "0",
            "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM": "{ENV_REGEX_NS}/Robot/spoon_tip",
            "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY": "spoon_tip",
            "RM65_SPOON_PARTICLE_PROXY_BODY_NAME": "spoon_tip",
            "RM65_SPOON_PARTICLE_PROXY_VISIBLE": "0",
            "RM65_SPOON_PARTICLE_PROXY_FOLLOW_WRITE_USD_XFORM": "0",
            "RM65_SPOON_PARTICLE_PROXY_MAX_CONTACT_IMPULSE": "-1",
            "RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION": "1.20",
            "RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION": "1.00",
            "RM65_SPOON_PARTICLE_PROXY_RESTITUTION": "0.0",
            "RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE": "max",
            "RM65_SPOON_PARTICLE_PROXY_RESTITUTION_COMBINE": "min",
            "RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL": "0",
            "RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION": "1",
            "RM65_SPOON_PARTICLE_PROXY_FILTER_SOURCE_PARTICLE_COLLISIONS": "1",
            "RM65_SPOON_PARTICLE_PROXY_FILTER_ROBOT_COLLISIONS": "1",
            "RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS": "1",
            "RM65_SPOON_SDF_RESOLUTION": "256",
            "RM65_SPOON_SDF_SUBGRID": "6",
            "RM65_SPOON_SDF_BAND": "0.006",
            "RM65_SPOON_SDF_MARGIN": "0.0015",
            # Calibrated bowl-relative scoop trajectory (prevents insert below bowl floor when food_enable=0)
            "RM65_WP_BOTTOM_X": "-0.010",
            "RM65_WP_BOTTOM_Y": "-0.010",
            "RM65_WP_BOTTOM_Z": "0.055",
            "RM65_SCOOP_SEM_ENTRY_HEIGHT_M": "0.12",
            "RM65_SCOOP_SEM_TARGET_Z_M": "0.022",
            "RM65_SCOOP_SEM_SWEEP_LEN_M": "0.045",
            "RM65_SCOOP_SEM_ENTRY_BACK_M": "0.025",
            "RM65_SCOOP_SEM_LIFT_HEIGHT_M": "0.15",
            "RM65_TUNE_TOOL_YAW_DEG": "0.0",
            # Exact world-frame carry orientation (q_z(13.8 deg) * q_y(25 deg) -> up_z=+0.906, matching verified scoop).
            "RM65_TOOL_FRAME_YAW_DEG": "13.8",
            "RM65_TOOL_FRAME_PITCH_DEG": "25.0",
            "RM65_TOOL_FRAME_ROLL_DEG": "0.0",
            "RM65_SCOOP_TILT_ENTRY_DEG": "0.0",
            "RM65_SCOOP_TILT_INSERT_DEG": "5.0",
            "RM65_SCOOP_TILT_SWEEP_DEG": "5.0",
            "RM65_SCOOP_TILT_LIFT_DEG": "0.0",
            "RM65_SCOOP_PHASE0_MIN_PROGRESS": "0.0",
            "RM65_SCOOP_PHASE_END_DIST_M": "0.025",
            "RM65_SCOOP_PHASE_DIST_MAX_START_M": "0.08",
            "RM65_SCOOP_PHASE_DIST_MAX_END_M": "0.05",
            "RM65_WP_POS_START": "0.08",
            "RM65_WP_POS_END": "0.06",
            "RM65_WP2_DIST_REWARD_WEIGHT": "2.0",
        }
        for name, value in proxy_defaults.items():
            os.environ.setdefault(name, value)

        overrides = {
            "RM65_FOOD_ENABLE": "0",
            "RM65_SCOOP_TERM_ENABLE": "0",
        }
        if not os.getenv("RM65_FORCE_LOCK_WAYPOINT", "").strip():
            overrides["RM65_FORCE_LOCK_WAYPOINT"] = "0"
        previous = {name: os.environ.get(name) for name in overrides}
        try:
            for name, value in overrides.items():
                os.environ[name] = value
            super().__post_init__()
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        # Tuned high-density rigid-food preset for RM65:
        # - keeps 220 rigid grains inside the bowl after settling more reliably than the old sparse defaults
        # - training runs can override RM65_RIGID_FOOD_COUNT (e.g., 48-64 with larger radius) for faster throughput
        rigid_count = max(1, int(_env_float("RM65_RIGID_FOOD_COUNT", 220)))
        rigid_radius = _env_float("RM65_RIGID_FOOD_RADIUS_M", 0.0035)
        rigid_mass = _env_float("RM65_RIGID_FOOD_MASS_KG", 0.00035)
        rigid_fill_radius = _env_float(
            "RM65_RIGID_FOOD_FILL_RADIUS_M",
            0.038,
        )
        rigid_fill_z_min = _env_float("RM65_RIGID_FOOD_FILL_Z_MIN", 0.015)
        rigid_fill_z_max = _env_float("RM65_RIGID_FOOD_FILL_Z_MAX", 0.040)
        rigid_spacing_xy = _env_float("RM65_RIGID_FOOD_SPACING_XY_M", 0.0075)
        rigid_spacing_z = _env_float("RM65_RIGID_FOOD_SPACING_Z_M", 0.0070)
        rigid_contact_offset = _env_float("RM65_RIGID_FOOD_CONTACT_OFFSET_M", 0.0019)
        rigid_rest_offset = _env_float("RM65_RIGID_FOOD_REST_OFFSET_M", 0.0)
        rigid_static_friction = _env_float("RM65_RIGID_FOOD_STATIC_FRICTION", 0.95)
        rigid_dynamic_friction = _env_float("RM65_RIGID_FOOD_DYNAMIC_FRICTION", 0.80)
        rigid_restitution = _env_float("RM65_RIGID_FOOD_RESTITUTION", 0.0)
        rigid_solver_pos_iters = max(1, int(_env_float("RM65_RIGID_FOOD_SOLVER_POS_ITERS", 16)))
        rigid_solver_vel_iters = max(0, int(_env_float("RM65_RIGID_FOOD_SOLVER_VEL_ITERS", 4)))
        rigid_max_linear_velocity = _env_float("RM65_RIGID_FOOD_MAX_LINEAR_VEL", 5.0)
        rigid_max_angular_velocity = _env_float("RM65_RIGID_FOOD_MAX_ANGULAR_VEL", 100.0)
        rigid_max_depenetration_velocity = _env_float("RM65_RIGID_FOOD_MAX_DEPEN_VEL", 2.0)

        # Use the calibrated cavity-SDF descriptor directly for rigid-food observations, rewards, and
        # termination so training signals match the physical mounted-ladle collision shell.
        configured_spoon_box = getattr(self, "_food_spoon_box", None)
        spoon_box = _rigid_food_spoon_box(configured_spoon_box)
        self._food_spoon_box = spoon_box
        self._food_cavity_sdf_box = dict(spoon_box) if isinstance(spoon_box, dict) else None
        self._rigid_food_count = int(rigid_count)
        self.scene.food_rigid = _rigid_food_collection_cfg(
            count=rigid_count,
            radius=rigid_radius,
            mass=rigid_mass,
            color=(0.92, 0.68, 0.30),
            contact_offset=rigid_contact_offset,
            rest_offset=rigid_rest_offset,
            static_friction=rigid_static_friction,
            dynamic_friction=rigid_dynamic_friction,
            restitution=rigid_restitution,
            solver_position_iterations=rigid_solver_pos_iters,
            solver_velocity_iterations=rigid_solver_vel_iters,
            max_linear_velocity=rigid_max_linear_velocity,
            max_angular_velocity=rigid_max_angular_velocity,
            max_depenetration_velocity=rigid_max_depenetration_velocity,
        )

        if hasattr(self.commands, "ee_pose") and hasattr(self.commands.ee_pose, "use_world_orientation"):
            self.commands.ee_pose.use_world_orientation = _env_flag("RM65_USE_WORLD_ORIENTATION", True)

        # Honor explicit RM65_LOCK_WAYPOINT_IDX (for Stage-A scoop-only curriculum), default unlocked.
        lock_idx_raw = os.getenv("RM65_LOCK_WAYPOINT_IDX", "").strip()
        if (
            not lock_idx_raw
            and not _env_flag("RM65_FORCE_LOCK_WAYPOINT", False)
            and hasattr(self.commands, "ee_pose")
            and hasattr(self.commands.ee_pose, "lock_waypoint_idx")
        ):
            self.commands.ee_pose.lock_waypoint_idx = None

        self.events.food_particles_spawn = None
        self.events.food_particles_reset = None
        if hasattr(self.events, "food_particles_settle"):
            self.events.food_particles_settle = None

        spoon_collision_mode = os.getenv("RM65_RIGID_FOOD_SPOON_COLLISION_MODE", "").strip().lower()
        if spoon_collision_mode and spoon_collision_mode not in ("none", "off", "disable"):
            self.scene.replicate_physics = False
            is_decomp = spoon_collision_mode in (
                "decomp",
                "decomposition",
                "convexdecomposition",
                "convex_decomposition",
            )
            contact_offset_raw = os.getenv("RM65_SPOON_CONTACT_OFFSET", "").strip()
            rest_offset_raw = os.getenv("RM65_SPOON_REST_OFFSET", "").strip()
            self.events.spoon_mesh_collision = EventTerm(
                func=setup_spoon_mesh_collision,
                mode="prestartup",
                params={
                    "mesh_prim_path": (
                        os.getenv("RM65_SPOON_COLLISION_PRIM", "").strip()
                        or os.getenv("RM65_FOOD_SPOON_AUTO_PRIM", "").strip()
                        or ROBOT_MOUNTED_LADLE_MESH_PRIM
                    ),
                    "mode": spoon_collision_mode,
                    "collision_enabled": True,
                    "force_uninstanceable": _env_flag("RM65_RIGID_FOOD_SPOON_COLLISION_UNINSTANCE", False),
                    "sdf_resolution": int(_env_float("RM65_SPOON_SDF_RESOLUTION", 128)),
                    "sdf_subgrid_resolution": int(_env_float("RM65_SPOON_SDF_SUBGRID", 6)),
                    "sdf_narrow_band_thickness": _env_float("RM65_SPOON_SDF_BAND", 0.02),
                    "sdf_margin": _env_float("RM65_SPOON_SDF_MARGIN", 0.01),
                    "decomp_hull_vertex_limit": int(_env_float("RM65_SPOON_DECOMP_HULL_VERTEX_LIMIT", 64))
                    if is_decomp
                    else None,
                    "decomp_max_convex_hulls": int(_env_float("RM65_SPOON_DECOMP_MAX_HULLS", 64))
                    if is_decomp
                    else None,
                    "decomp_min_thickness": _env_float("RM65_SPOON_DECOMP_MIN_THICKNESS_M", 0.0015)
                    if is_decomp
                    else None,
                    "decomp_voxel_resolution": int(_env_float("RM65_SPOON_DECOMP_VOXEL_RESOLUTION", 800000))
                    if is_decomp
                    else None,
                    "decomp_error_percentage": _env_float("RM65_SPOON_DECOMP_ERROR_PCT", 5.0) if is_decomp else None,
                    "decomp_shrink_wrap": _env_flag("RM65_SPOON_DECOMP_SHRINK_WRAP", True) if is_decomp else None,
                    "contact_offset": float(contact_offset_raw) if contact_offset_raw else None,
                    "rest_offset": float(rest_offset_raw) if rest_offset_raw else None,
                },
            )

        self.events.reset_rigid_food = EventTerm(
            func=reset_rigid_food,
            mode="reset",
            params={
                "bowl_name": "bowl",
                "fill_radius": rigid_fill_radius,
                "fill_z_min": rigid_fill_z_min,
                "fill_z_max": rigid_fill_z_max,
                "spacing_xy": rigid_spacing_xy,
                "spacing_z": rigid_spacing_z,
            },
        )

        if _env_flag("RM65_RIGID_FOOD_OBS", True):
            self.observations.policy.rigid_food_ratio = ObsTerm(
                func=_rigid_food_ratio_obs,
                params={
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                },
            )
            self.observations.policy.food_centroid_rel_spoon = ObsTerm(
                func=rigid_food_centroid_rel_spoon,
                params={
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "scale": 0.25,
                    "clip_max": 2.0,
                },
            )
            self.observations.policy.spoon_cavity_up_z = ObsTerm(
                func=spoon_cavity_up_z,
                params={
                    "tool_body_name": "spoon_tip",
                },
            )

        # Clean up legacy particle rewards, conflicting posture/outside/hover penalties, and
        # per-step in-bowl camping rewards (scoop_enter/depth/insert_progress) so PPO is driven
        # to capture grains, lift above the rim, and transport to the mouth instead of camping in the bowl.
        for legacy_reward in (
            "food_particle_scoop",
            "food_particle_carry",
            "food_particle_retain",
            "food_particle_spill",
            "success_bonus",
            "scoop_success_bonus",
            "scoop_posture_penalty",
            "scoop_posture_reward",
            "scoop_outside_penalty",
            "scoop_hover_penalty",
            "joint2_height_penalty",
            "scoop_enter",
            "scoop_depth",
            "scoop_depth_dense",
            "scoop_insert_progress",
        ):
            if hasattr(self.rewards, legacy_reward):
                setattr(self.rewards, legacy_reward, None)

        if hasattr(self.rewards, "waypoint_advance_bonus") and self.rewards.waypoint_advance_bonus is not None:
            self.rewards.waypoint_advance_bonus.weight = _env_float("RM65_RIGID_FOOD_WP_ADVANCE_WEIGHT", 5.0)

        self.terminations.final_waypoint_reached = None
        if hasattr(self.terminations, "scoop_semantic_success"):
            self.terminations.scoop_semantic_success = None

        rim_height = _env_float("RM65_SCOOP_BOWL_RIM_HEIGHT_M", 0.085)
        lift_margin = _env_float("RM65_RIGID_FOOD_LIFT_MARGIN_M", _env_float("RM65_FOOD_LIFT_MARGIN_M", 0.01))
        lift_band = _env_float("RM65_RIGID_FOOD_LIFT_BAND_M", _env_float("RM65_FOOD_LIFT_BAND_M", 0.03))
        capture_weight = _env_float("RM65_RIGID_FOOD_CAPTURE_WEIGHT", 60.0)
        carry_weight = _env_float("RM65_RIGID_FOOD_CARRY_WEIGHT", 40.0)
        transport_weight = _env_float("RM65_RIGID_FOOD_TRANSPORT_WEIGHT", 80.0)
        loss_weight = _env_float("RM65_RIGID_FOOD_LOSS_WEIGHT", -20.0)
        capture_gate_start = _env_float("RM65_RIGID_FOOD_CAPTURE_PROGRESS_START", 0.05)
        capture_gate_band = _env_float("RM65_RIGID_FOOD_CAPTURE_PROGRESS_BAND", 0.10)
        carry_gate_start = _env_float("RM65_RIGID_FOOD_CARRY_PROGRESS_START", 0.15)
        carry_gate_band = _env_float("RM65_RIGID_FOOD_CARRY_PROGRESS_BAND", 0.15)
        success_ratio = _env_float("RM65_RIGID_FOOD_SUCCESS_RATIO", 0.06)

        if capture_weight != 0.0:
            self.rewards.rigid_food_capture_delta = RewTerm(
                func=rigid_food_capture_delta_reward,
                weight=capture_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "rim_height": rim_height,
                    "lift_margin": lift_margin,
                    "lift_band": lift_band,
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                    "progress_gate_start": capture_gate_start,
                    "progress_gate_band": capture_gate_band,
                    "waypoint_idx": 1,
                },
            )
        if carry_weight != 0.0:
            self.rewards.rigid_food_carry = RewTerm(
                func=rigid_food_carry_reward,
                weight=carry_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "rim_height": rim_height,
                    "lift_margin": lift_margin,
                    "lift_band": lift_band,
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                    "progress_gate_start": carry_gate_start,
                    "progress_gate_band": carry_gate_band,
                    "waypoint_idx": None,
                },
            )
        if transport_weight != 0.0:
            self.rewards.rigid_food_transport = RewTerm(
                func=rigid_food_transport_reward,
                weight=transport_weight,
                params={
                    "command_name": "ee_pose",
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                    "final_gate_scale": 1.0,
                },
            )
        if loss_weight != 0.0:
            self.rewards.rigid_food_loss = RewTerm(
                func=rigid_food_loss_penalty,
                weight=loss_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "rim_height": rim_height,
                    "lift_margin": lift_margin,
                    "lift_band": lift_band,
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                    "progress_gate_start": carry_gate_start,
                    "progress_gate_band": carry_gate_band,
                    "waypoint_idx": None,
                },
            )

        self.terminations.rigid_food_transport_success = DoneTerm(
            func=rigid_food_transport_success,
            params={
                "command_name": "ee_pose",
                "asset_name": "food_rigid",
                "tool_body_name": "spoon_tip",
                "spoon_box": spoon_box,
                "ratio_threshold": success_ratio,
            },
            time_out=False,
        )
        success_bonus_weight = _env_float("RM65_RIGID_FOOD_SUCCESS_BONUS_WEIGHT", 1200.0)
        if success_bonus_weight != 0.0:
            self.rewards.rigid_food_transport_success_bonus = RewTerm(
                func=rigid_food_transport_success_bonus,
                weight=success_bonus_weight,
                params={
                    "command_name": "ee_pose",
                    "asset_name": "food_rigid",
                    "tool_body_name": "spoon_tip",
                    "spoon_box": spoon_box,
                    "ratio_threshold": success_ratio,
                },
            )


@configclass
class RM65WaypointRigidFoodIKResidualEnvCfg(RM65WaypointRigidFoodEnvCfg):
    """Rigid-food variant driven by command-following residual IK."""

    def __post_init__(self):
        super().__post_init__()

        ik_target_spoon_tip = _env_flag("RM65_IK_TARGET_SPOON_TIP", False)
        spoon_tip_offset_pos = (
            _env_float("RM65_IK_SPOON_TIP_OFFSET_X_M", CAD_LINK6_TO_SPOON_TIP_POS[0]),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Y_M", CAD_LINK6_TO_SPOON_TIP_POS[1]),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Z_M", CAD_LINK6_TO_SPOON_TIP_POS[2]),
        )
        spoon_tip_offset_quat_wxyz = CAD_LINK6_TO_SPOON_TIP_QUAT_WXYZ

        ik_dls_lambda = _env_float("RM65_IK_DLS_LAMBDA", 0.02)
        pos_scale = _env_float("RM65_IK_RES_POS_SCALE_M", 0.04)
        rot_scale = _env_float("RM65_IK_RES_ROT_SCALE_RAD", 0.30)
        raw_clip = _env_float("RM65_IK_RES_RAW_ACTION_CLIP", 1.0)
        max_joint_delta = _env_float("RM65_IK_MAX_JOINT_DELTA_RAD", 0.06)
        max_ee_pos_step = _env_float("RM65_IK_MAX_EE_POS_STEP_M", 0.0)
        # Keep full 6-DoF pose IK enabled by default so ladle tilt stays controlled and does not spill grains.
        z_hold_enable = _env_flag("RM65_IK_Z_HOLD_ENABLE", False)
        z_hold_wp_idx = int(_env_float("RM65_IK_Z_HOLD_WAYPOINT_IDX", 1))
        z_hold_phase_max = int(_env_float("RM65_IK_Z_HOLD_PHASE_MAX", 1))
        z_hold_enter_m = _env_float("RM65_IK_Z_HOLD_ENTER_M", 0.02)
        z_hold_exit_m = _env_float("RM65_IK_Z_HOLD_EXIT_M", 0.01)
        ori_relax_use_position_ik = _env_flag("RM65_IK_ORI_RELAX_USE_POSITION_IK", True)
        ori_relax_default = False

        def _env_maybe_float(name: str) -> float | None:
            raw = os.getenv(name, "").strip()
            if not raw:
                return None
            try:
                return float(raw)
            except Exception:
                return None

        joint_clamp_enable = _env_flag("RM65_IK_JOINT_CLAMP_ENABLE", False)
        joint_clamp_wp_idx = int(_env_float("RM65_IK_JOINT_CLAMP_WAYPOINT_IDX", 1))
        joint_clamp_phase_min = int(_env_float("RM65_IK_JOINT_CLAMP_PHASE_MIN", 0))
        joint_clamp_phase_max = int(_env_float("RM65_IK_JOINT_CLAMP_PHASE_MAX", 1))
        j2_min_deg = _env_maybe_float("RM65_IK_CLAMP_J2_MIN_DEG")
        j2_max_deg = _env_maybe_float("RM65_IK_CLAMP_J2_MAX_DEG")
        j3_min_deg = _env_maybe_float("RM65_IK_CLAMP_J3_MIN_DEG")
        j3_max_deg = _env_maybe_float("RM65_IK_CLAMP_J3_MAX_DEG")
        if any(x is not None for x in (j2_min_deg, j2_max_deg, j3_min_deg, j3_max_deg)):
            joint_clamp_enable = True
        joint_pos_clamp = {}
        if joint_clamp_enable:
            if j2_min_deg is not None or j2_max_deg is not None:
                lo = float("-inf") if j2_min_deg is None else float(j2_min_deg) * 3.141592653589793 / 180.0
                hi = float("inf") if j2_max_deg is None else float(j2_max_deg) * 3.141592653589793 / 180.0
                joint_pos_clamp["joint2"] = (float(lo), float(hi))
            if j3_min_deg is not None or j3_max_deg is not None:
                lo = float("-inf") if j3_min_deg is None else float(j3_min_deg) * 3.141592653589793 / 180.0
                hi = float("inf") if j3_max_deg is None else float(j3_max_deg) * 3.141592653589793 / 180.0
                joint_pos_clamp["joint3"] = (float(lo), float(hi))
        joint_pos_clamp = joint_pos_clamp or None
        joint_clamp_cmd_t_min = _env_float("RM65_IK_JOINT_CLAMP_CMD_T_MIN", 0.0)

        action_kwargs = dict(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
                ik_params={"lambda_val": float(ik_dls_lambda)},
            ),
            scale=(
                float(pos_scale),
                float(pos_scale),
                float(pos_scale),
                float(rot_scale),
                float(rot_scale),
                float(rot_scale),
            ),
            command_name="ee_pose",
            raw_action_clip=None if float(raw_clip) <= 0.0 else float(raw_clip),
            ori_relax_enable=_env_flag("RM65_IK_ORI_RELAX_ENABLE", ori_relax_default),
            ori_relax_waypoint_idx=int(_env_float("RM65_IK_ORI_RELAX_WAYPOINT_IDX", 1)),
            ori_relax_insert_start=_env_float("RM65_IK_ORI_RELAX_INSERT_START", 0.50),
            ori_relax_insert_band=_env_float("RM65_IK_ORI_RELAX_INSERT_BAND", 0.25),
            ori_relax_use_position_ik=bool(ori_relax_use_position_ik),
            z_hold_enable=bool(z_hold_enable),
            z_hold_waypoint_idx=int(z_hold_wp_idx),
            z_hold_phase_max=int(z_hold_phase_max),
            z_hold_enter_m=float(z_hold_enter_m),
            z_hold_exit_m=float(z_hold_exit_m),
            joint_pos_clamp_enable=bool(joint_clamp_enable),
            joint_pos_clamp=joint_pos_clamp,
            joint_pos_clamp_waypoint_idx=int(joint_clamp_wp_idx),
            joint_pos_clamp_phase_min=int(joint_clamp_phase_min),
            joint_pos_clamp_phase_max=int(joint_clamp_phase_max),
            joint_pos_clamp_cmd_t_min=float(joint_clamp_cmd_t_min),
            max_joint_delta_rad=None if float(max_joint_delta) <= 0.0 else float(max_joint_delta),
            max_ee_pos_step_m=None if float(max_ee_pos_step) <= 0.0 else float(max_ee_pos_step),
        )
        if bool(ik_target_spoon_tip):
            self.actions.arm_action = feed_mdp.CommandResidualIKActionCfg(
                body_name="spoon_tip",
                **action_kwargs,
            )
        else:
            self.actions.arm_action = feed_mdp.CommandResidualIKActionCfg(
                body_name="Link6",
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=spoon_tip_offset_pos,
                    rot=spoon_tip_offset_quat_wxyz,
                ),
                **action_kwargs,
            )
