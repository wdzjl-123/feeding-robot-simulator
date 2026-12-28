"""Realman 60-degree side-mounted RM65 rigid-food feeding task configuration.

Matches the real hardware T-column stand mounting extracted from `双臂机器人.STEP`:
- Arm base tilted 60.0 deg outward/downward from vertical (`base_Z_w = (+0.866, 0, -0.500)`).
- Tabletop at world Z = 0.0 m; arm base mounted 0.48 m above tabletop on the right face of the T-stand.
- Real robot `ready_joint_positions_deg` used as initial posture.
- Real robot link collisions enabled (`rm65_with_ladle_sidemount_collidable.usda`) against the wooden
  dining table, T-column stand, and bowl.
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from .joint_pos_env_cfg import REPO_ROOT, _env_float
from .rigid_food_env_cfg import RM65WaypointRigidFoodIKResidualEnvCfg
from .scoop_contact_eval_env_cfg import setup_spoon_particle_proxy_filter_bowl_collisions

SIDEMOUNT_COLLIDABLE_LADLE_USD = "source/isaaclab_assets/data/robots/rm65/rm65_with_ladle_sidemount_collidable.usda"
SIDEMOUNT_SCENE_CFG = (
    "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_sidemount_realman.json"
)

# Exact 60.0 deg right-arm side-mount transform from 双臂机器人.STEP (RotY(120 deg) @ RotZ(120 deg)):
# base_Z_w = (+0.8660, 0.0, -0.5000), verified against real robot ready_joint_positions_deg.
SIDEMOUNT_BASE_POS_M = (0.0, 0.0, 0.48)
SIDEMOUNT_BASE_ROT_WXYZ = (0.25, 0.75, 0.4330127, 0.4330127)

# High-wrist, singularity-free ready pose for the 60-deg side-mounted RM65 with real hardware +Z flange
# spoon mounting (Link6 -> spoon_tip = (0, 0, +0.160 m), Rx(180 deg)):
# Keeps Link6 >= 18 cm and Link5 >= 35 cm above the wooden tabletop even at full scoop depth (z=0.025 m),
# with >= 23 deg margin on all 6 joints across bowl (0.40, -0.24, 0.0) and mouth (0.40, -0.43, 0.22).
REALMAN_READY_JOINT_DEG = (
    -92.7,
    106.2,
    -89.0,
    137.1,
    83.7,
    115.3,
)


@configclass
class RM65SideMountRigidFoodIKResidualEnvCfg(RM65WaypointRigidFoodIKResidualEnvCfg):
    """60-deg side-mounted RM65 rigid-food feeding task with T-stand, table, and real link collisions."""

    def __post_init__(self):
        usd_abs = str((REPO_ROOT / SIDEMOUNT_COLLIDABLE_LADLE_USD).resolve())
        scene_abs = str((REPO_ROOT / SIDEMOUNT_SCENE_CFG).resolve())

        # Override defaults for the side-mounted realman geometry before calling parent __post_init__.
        sidemount_defaults = {
            "RM65_ROBOT_USD": usd_abs,
            "RM65_SCENE_CFG": scene_abs,
            # Safe offset reset around real robot ready pose so arms never spawn intersecting the T-stand.
            "RM65_RESET_JOINTS_MODE": "offset",
            "RM65_RESET_JOINTS_RANGE_RAD": "0.05",
            # Bowl-relative scoop trajectory in tabletop frame (bowl at (0.40, -0.24, 0.0), rim at z=0.085).
            # Offset (-0.025, -0.033) compensates the +4.4cm ladle cavity offset at yaw=+60 deg so the cup
            # sweeps dead-center through the grain pile; pitch=+14 deg keeps grains securely cradled on lift/transit.
            "RM65_WP_BOTTOM_X": "-0.025",
            "RM65_WP_BOTTOM_Y": "-0.033",
            "RM65_WP_BOTTOM_Z": "0.055",
            "RM65_SCOOP_SEM_ENTRY_HEIGHT_M": "0.08",
            "RM65_SCOOP_SEM_TARGET_Z_M": "0.024",
            "RM65_SCOOP_SEM_SWEEP_LEN_M": "0.045",
            "RM65_SCOOP_SEM_ENTRY_BACK_M": "0.022",
            "RM65_SCOOP_SEM_LIFT_HEIGHT_M": "0.14",
            # World-frame upright carry orientation aligned with side-mounted +Z flange ready pose.
            "RM65_TUNE_TOOL_YAW_DEG": "0.0",
            "RM65_TOOL_FRAME_YAW_DEG": "60.0",
            "RM65_TOOL_FRAME_PITCH_DEG": "12.0",
            "RM65_TOOL_FRAME_ROLL_DEG": "0.0",
            "RM65_SCOOP_TILT_ENTRY_DEG": "0.0",
            "RM65_SCOOP_TILT_INSERT_DEG": "5.0",
            "RM65_SCOOP_TILT_SWEEP_DEG": "5.0",
            "RM65_SCOOP_TILT_LIFT_DEG": "0.0",
            "RM65_IK_MAX_JOINT_DELTA_RAD": "0.06",
            # Gentle residual action scale so initial Gaussian exploration does not shake grains out of the ladle.
            "RM65_IK_RES_POS_SCALE_M": "0.025",
            "RM65_IK_RES_ROT_SCALE_RAD": "0.15",
            # Strong food delivery rewards so early mouth delivery with a full ladle strictly dominates empty hovering.
            "RM65_RIGID_FOOD_CAPTURE_WEIGHT": "120.0",
            "RM65_RIGID_FOOD_CARRY_WEIGHT": "80.0",
            "RM65_RIGID_FOOD_TRANSPORT_WEIGHT": "160.0",
            "RM65_RIGID_FOOD_LOSS_WEIGHT": "-10.0",
            "RM65_RIGID_FOOD_SUCCESS_BONUS_WEIGHT": "4500.0",
        }
        # Only set defaults not already overridden by caller env vars.
        for key, val in sidemount_defaults.items():
            os.environ.setdefault(key, val)

        super().__post_init__()

        # Mount RM65 on the right 60-deg angled face of the T-column stand above the wooden tabletop.
        self.scene.robot.init_state.pos = (
            _env_float("RM65_SIDEMOUNT_BASE_X_M", SIDEMOUNT_BASE_POS_M[0]),
            _env_float("RM65_SIDEMOUNT_BASE_Y_M", SIDEMOUNT_BASE_POS_M[1]),
            _env_float("RM65_SIDEMOUNT_BASE_Z_M", SIDEMOUNT_BASE_POS_M[2]),
        )
        self.scene.robot.init_state.rot = SIDEMOUNT_BASE_ROT_WXYZ
        self.scene.robot.init_state.joint_pos = {
            f"joint{i + 1}": math.radians(deg) for i, deg in enumerate(REALMAN_READY_JOINT_DEG)
        }

        # Match the real-hardware +Z flange spoon offset authored in rm65_with_ladle_sidemount_collidable.usda.
        if hasattr(self, "actions") and hasattr(self.actions, "arm_action"):
            if getattr(self.actions.arm_action, "body_name", "") == "Link6":
                self.actions.arm_action.body_offset = DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=(0.0, 0.0, 0.160),
                    rot=(0.0, 1.0, 0.0, 0.0),
                )
        if hasattr(self, "commands") and hasattr(self.commands, "ee_pose"):
            self.commands.ee_pose.ik_body_offset_pos = (0.0, 0.0, 0.160)
            self.commands.ee_pose.ik_body_offset_quat_wxyz = (0.0, 1.0, 0.0, 0.0)

        # Replace the default SeattleLabTable with our wooden dining tabletop (top surface at world Z = 0.0 m)
        # with real collision enabled.
        self.scene.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=(1.10, 0.80, 0.04),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.76, 0.60, 0.42),
                    roughness=0.65,
                    metallic=0.0,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, -0.36, -0.02), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # T-column vertical steel stand behind the tabletop edge (matches realman_official hardware).
        # Positioned with clean clearance behind the 60-deg robot base at (0.0, 0.0, 0.48).
        self.scene.stand_column = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StandColumn",
            spawn=sim_utils.CuboidCfg(
                size=(0.10, 0.10, 0.72),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.35, 0.37, 0.40),
                    roughness=0.45,
                    metallic=0.6,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.22, 0.0, 0.24), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # Horizontal T-crossbeam supporting the 60-deg angled RM65 mount plate (x_max=-0.06 clears base_link).
        self.scene.stand_crossbeam = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StandCrossbeam",
            spawn=sim_utils.CuboidCfg(
                size=(0.24, 0.10, 0.09),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.35, 0.37, 0.40),
                    roughness=0.45,
                    metallic=0.6,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.18, 0.0, 0.56), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # Because real robot link collisions are enabled (base_link..Link6), filter the kinematic
        # SpoonParticleProxy against Robot links so the proxy interacts only with rigid food grains
        # and never imparts kinematic impulses onto Link6/Link5.
        if hasattr(self.events, "spoon_particle_proxy_filter_bowl_collisions"):
            self.events.spoon_particle_proxy_filter_robot_collisions = EventTerm(
                func=setup_spoon_particle_proxy_filter_bowl_collisions,
                mode="prestartup",
                params={
                    "proxy_root_prim": "{ENV_REGEX_NS}/SpoonParticleProxy",
                    "bowl_root_prim": "{ENV_REGEX_NS}/Robot",
                    "debug": False,
                },
            )
