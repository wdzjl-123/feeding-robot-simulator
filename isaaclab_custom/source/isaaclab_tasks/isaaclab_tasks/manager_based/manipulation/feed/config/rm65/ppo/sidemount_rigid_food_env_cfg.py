"""1:1 Realman dual-arm platform 60-degree side-mounted RM65 rigid-food feeding task.

Built directly from the real hardware CAD assembly (`/home/ps/下载/realman_official/双臂机器人.STEP`) and photos:
- 1:1 platform stand (`realman_platform_stand.usd`: circular floor base, steel column, 60-deg crossbeam)
  and oak dining tabletop (`realman_platform_table.usd`, top surface at world Z = 0.0 m).
- RM65-6FB mounted flush to the opposite (-X, user's right-hand) 60-deg crossbeam flange matching 2.jpeg:
  `pos = (-0.1378, 0.0, +0.5707) m`, `base_Z_w = (-0.8660, 0.0, -0.5000)`.
- Glossy white 4-cup curved ceramic tray (`realman_ceramic_tray_4grid.usd`, 4.8 cm tall with 4 separate
  tapered oval/teardrop bowls joined by one continuous flat top flange, visual red/black/mung bean mounds in
  Cups 1/2/4 and active dynamic white rice in Cup 3) resting flush on the 1:1 elevated black-walled white-topped
  riser pad (`realman_tray_riser_pad.usd`, 30 x 21 x 7.4 cm) with zero spoon-tray rim clipping.
- Exact CAD end-effector (`rm65_with_realman_spoon.usda`): flange adapter (`NAUO25`), camera bracket (`NAUO28`),
  D455 camera (`NAUO27`), and real stainless-steel spoon (`NAUO26`) — zero reuse of legacy ladle assets.
- Real robot link collisions (`base_link..Link6`), wooden table collision, ceramic tray collision, and stand
  collision enabled; independent rigid grains interact with the watertight kinematic cavity shell.
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .joint_pos_env_cfg import REPO_ROOT, _env_float
from .realman_lab_frames import (
    DECK_Z_M,
    REALMAN_4SLOT_SPECS,
    TRAY_HEIGHT_M,
)
from .rigid_food_env_cfg import RM65WaypointRigidFoodIKResidualEnvCfg
from .scoop_contact_eval_env_cfg import setup_spoon_particle_proxy_filter_bowl_collisions


def setup_active_slot_decor_visibility(
    env,
    env_ids,
    *,
    bowl_root_prim: str = "{ENV_REGEX_NS}/Bowl",
    active_slot: int = 2,
) -> None:
    """Hide static decorative grain mound inside the active dynamic PhysX slot and show the other 3."""
    from pxr import UsdGeom
    import isaaclab.sim as sim_utils

    stage = sim_utils.get_current_stage()
    if stage is None:
        return
    num_envs = int(getattr(env, "num_envs", 1))
    for env_idx in range(num_envs):
        root_path = bowl_root_prim.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_idx}")
        for sid, spec in REALMAN_4SLOT_SPECS.items():
            # Direct child or nested under CeramicTray4Grid
            for cand in (f"{root_path}/{spec.decor_prim_name}", f"{root_path}/CeramicTray4Grid/{spec.decor_prim_name}"):
                prim = stage.GetPrimAtPath(cand)
                if prim.IsValid():
                    img = UsdGeom.Imageable(prim)
                    if sid == int(active_slot):
                        img.MakeInvisible()
                    else:
                        img.MakeVisible()
                    break

REALMAN_SPOON_ROBOT_USD = "source/isaaclab_assets/data/robots/rm65/rm65_with_realman_spoon.usda"
REALMAN_PLATFORM_TABLE_USD = "source/isaaclab_assets/data/props/realman_platform/realman_platform_table.usd"
REALMAN_PLATFORM_STAND_USD = "source/isaaclab_assets/data/props/realman_platform/realman_platform_stand.usd"
REALMAN_CERAMIC_TRAY_USD = "source/isaaclab_assets/data/props/realman_platform/realman_ceramic_tray_4grid.usd"
REALMAN_TRAY_RISER_USD = "source/isaaclab_assets/data/props/realman_platform/realman_tray_riser_pad.usd"
REALMAN_SPOON_CAVITY_VOLUME_USD = (
    "source/isaaclab_assets/data/props/realman_platform/realman_spoon_cavity_volume.usd"
)
REALMAN_SPOON_CAVITY_SDF_NPZ = (
    "source/isaaclab_assets/data/props/realman_platform/realman_spoon_cavity_sdf_r64.npz"
)
SIDEMOUNT_SCENE_CFG = (
    "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_sidemount_realman.json"
)

# Exact -X (user's right-hand) 60.0-deg flange pose from 双臂机器人.STEP matching real hardware photos (2.jpeg):
# Origin (0,0,0) lies directly under the T-column center on the top surface of the oak wooden tabletop.
SIDEMOUNT_BASE_POS_M = (-0.1378, 0.0, 0.5707)
SIDEMOUNT_BASE_ROT_WXYZ = (0.4330127, -0.4330127, -0.75, 0.25)

# Exact Link6 -> spoon_tip transform (origin at real stainless-steel spoon bowl center; +X forward, +Z concave UP).
REALMAN_SPOON_TIP_OFFSET_POS = (0.0, 0.0, 0.1485)
REALMAN_SPOON_TIP_OFFSET_QUAT_WXYZ = (0.5, -0.5, -0.5, -0.5)

# Collision-free ready posture on the -X 60-deg flange hovering cleanly 4.3 cm above Cup 3 (-0.18, 0.36, 0.074)
# of the elevated 4-cup white ceramic tray (rim at z = 0.122 m -> spoon_tip starts at (-0.181, 0.368, 0.165) m
# with zero grain contact at reset) and full steel-column and tabletop clearance.
REALMAN_READY_JOINT_DEG = (
    -73.1,
    52.2,
    111.4,
    -117.9,
    90.3,
    14.7,
)


@configclass
class RM65SideMountRigidFoodIKResidualEnvCfg(RM65WaypointRigidFoodIKResidualEnvCfg):
    """1:1 Realman dual-arm platform side-mounted RM65 rigid-food feeding task."""

    def __post_init__(self):
        usd_abs = str((REPO_ROOT / REALMAN_SPOON_ROBOT_USD).resolve())
        scene_abs = str((REPO_ROOT / SIDEMOUNT_SCENE_CFG).resolve())
        cavity_vol_abs = str((REPO_ROOT / REALMAN_SPOON_CAVITY_VOLUME_USD).resolve())
        cavity_sdf_abs = str((REPO_ROOT / REALMAN_SPOON_CAVITY_SDF_NPZ).resolve())

        # 4-slot multi-food selection (0=Red Beans, 1=Black Beans, 2=White Rice [default], 3=Mung Beans)
        # + optional stress-test / domain-randomization perturbations (tray shift, mouth shift, fill ratio, friction).
        target_slot = int(os.getenv("RM65_TARGET_SLOT", "2").strip() or "2")
        if target_slot not in REALMAN_4SLOT_SPECS:
            target_slot = 2
        slot_spec = REALMAN_4SLOT_SPECS[target_slot]
        self._realman_target_slot = target_slot
        self._realman_slot_spec = slot_spec

        # Slot center offset relative to Slot 2 nominal world XY (-0.18, 0.36)
        slot_dx_w = float(slot_spec.nominal_world_xy_m[0] - (-0.18))
        slot_dy_w = float(slot_spec.nominal_world_xy_m[1] - 0.36)
        # Optional unperceived command offset (simulates slot-center estimation error for robustness ablation)
        unperc_dx = _env_float("RM65_UNPERCEIVED_OFFSET_X_M", 0.0)
        unperc_dy = _env_float("RM65_UNPERCEIVED_OFFSET_Y_M", 0.0)
        tray_shift_x = _env_float("RM65_TRAY_SHIFT_X_M", 0.0)
        tray_shift_y = _env_float("RM65_TRAY_SHIFT_Y_M", 0.0)
        mouth_shift_x = _env_float("RM65_MOUTH_SHIFT_X_M", 0.0)
        mouth_shift_y = _env_float("RM65_MOUTH_SHIFT_Y_M", 0.0)
        mouth_shift_z = _env_float("RM65_MOUTH_SHIFT_Z_M", 0.0)
        fill_ratio = max(0.35, min(1.0, _env_float("RM65_FILL_RATIO", 1.0)))
        friction_scale = max(0.25, _env_float("RM65_FRICTION_SCALE", 1.0))

        base_food_count = max(56, int(round(140 * fill_ratio)))
        fill_z_min = 0.020
        fill_z_max = round(0.027 + 0.014 * fill_ratio, 4)  # 0.041 at full, 0.034 at 50% fill
        target_z_m = round(0.024 + 0.004 * fill_ratio, 4)  # 0.028 at full, 0.026 at 50% fill

        sidemount_defaults = {
            "RM65_ROBOT_USD": usd_abs,
            "RM65_SCENE_CFG": scene_abs,
            # Real stainless-steel spoon cavity shell & SDF (zero offset: authored directly in spoon_tip frame).
            "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM": (
                "{ENV_REGEX_NS}/Robot/spoon_tip/realman_spoon_visual/geometry/mesh"
            ),
            "RM65_SPOON_PARTICLE_PROXY_CAVITY_VOLUME_USD": cavity_vol_abs,
            "RM65_FOOD_CAVITY_SDF_PATH": cavity_sdf_abs,
            "RM65_FOOD_CAVITY_SDF_OFFSET_X_M": "0.0",
            "RM65_FOOD_CAVITY_SDF_OFFSET_Y_M": "0.0",
            "RM65_FOOD_CAVITY_SDF_OFFSET_Z_M": "0.0",
            "RM65_FOOD_CAVITY_SDF_MARGIN_M": "0.0025",
            # Safe offset reset around real-hardware ready posture.
            "RM65_RESET_JOINTS_MODE": "offset",
            "RM65_RESET_JOINTS_RANGE_RAD": "0.04",
            # 1:1 Lab-aligned metrics from rm65_rua/perception.py:
            # deck_z = 0.0799 m, tray_height = 0.0454 m -> rim_z = 0.1253 m, mouth_z = 0.2650 m.
            "RM65_BOWL_RIM_HEIGHT_M": f"{TRAY_HEIGHT_M:.4f}",
            "RM65_WP_ABOVE_Z": "0.145",
            "RM65_WP_BOTTOM_X": f"{(slot_dx_w + unperc_dx):.5f}",
            "RM65_WP_BOTTOM_Y": f"{(slot_dy_w + 0.002 + unperc_dy):.5f}",
            "RM65_WP_BOTTOM_Z": "0.066",
            "RM65_SCOOP_SEM_ENTRY_HEIGHT_M": "0.105",
            "RM65_SCOOP_SEM_TARGET_Z_M": f"{target_z_m:.4f}",
            "RM65_SCOOP_SEM_SWEEP_LEN_M": "0.016",
            "RM65_SCOOP_SEM_ENTRY_BACK_M": "0.009",
            "RM65_SCOOP_SEM_EXIT_BACK_M": "0.0",
            "RM65_SCOOP_SEM_LIFT_HEIGHT_M": "0.185",
            # Tighten phase-end distance to 1.0 cm, disable instant lift-goal teleport above rim, and use
            # smooth 3.5% lookahead so the shallow real spoon lifts vertically with zero lateral whip!
            "RM65_SCOOP_PHASE_END_DIST_M": "0.010",
            "RM65_SCOOP_PATH_LEAD": "0.035",
            "RM65_SCOOP_FORCE_LIFT_GOAL_ABOVE_RIM_GATE": "0",
            # World-frame carry orientation aligned to active slot azimuth; high-altitude pre-pitch (+30 deg)
            # clears the 4.54 cm porcelain rim with strictly positive clearance on insert & sweep.
            "RM65_TUNE_TOOL_YAW_DEG": "0.0",
            "RM65_TOOL_FRAME_YAW_DEG": f"{slot_spec.scoop_yaw_sim_deg:.2f}",
            "RM65_TOOL_FRAME_PITCH_DEG": "-5.0",
            "RM65_TOOL_FRAME_ROLL_DEG": "0.0",
            "RM65_SCOOP_TILT_ENTRY_DEG": "37.0",
            "RM65_SCOOP_TILT_INSERT_DEG": "37.0",
            "RM65_SCOOP_TILT_SWEEP_DEG": "33.0",
            "RM65_SCOOP_TILT_LIFT_DEG": "0.0",
            # Per-slot authentic rigid grain physics (radius, mass, friction, fill height).
            "RM65_RIGID_FOOD_COUNT": str(base_food_count),
            "RM65_RIGID_FOOD_RADIUS_M": f"{slot_spec.grain_radius_m:.4f}",
            "RM65_RIGID_FOOD_MASS_KG": f"{slot_spec.grain_mass_kg:.5f}",
            "RM65_RIGID_FOOD_STATIC_FRICTION": f"{(slot_spec.static_friction * friction_scale):.3f}",
            "RM65_RIGID_FOOD_DYNAMIC_FRICTION": f"{(slot_spec.dynamic_friction * friction_scale):.3f}",
            "RM65_RIGID_FOOD_FILL_RADIUS_M": "0.027",
            "RM65_RIGID_FOOD_FILL_Z_MIN": f"{fill_z_min:.4f}",
            "RM65_RIGID_FOOD_FILL_Z_MAX": f"{fill_z_max:.4f}",
            "RM65_RIGID_FOOD_SPACING_XY_M": f"{(slot_spec.grain_radius_m * 2.10):.4f}",
            "RM65_RIGID_FOOD_SPACING_Z_M": f"{(slot_spec.grain_radius_m * 2.00):.4f}",
            # Gentle proportional per-step joint delta limit + 0.9 cm Cartesian lookahead cap ensures smooth,
            # straight-line, low-jerk transit from bowl to mouth so 12-18 grains stay seated on wp1->wp2!
            "RM65_IK_MAX_JOINT_DELTA_RAD": "0.065",
            "RM65_IK_MAX_EE_POS_STEP_M": "0.009",
            # Real 9mm-deep stainless-steel spoon holds ~12-18 grains (5.0%-7.5% of 240); require >= 4.0% (10+ grains).
            "RM65_RIGID_FOOD_SUCCESS_RATIO": "0.04",
            # Fine-grained residual action scale so exploration refines the real 9mm-deep stainless-steel
            # spoon trajectory without 30 Hz exploration jitter shaking grains out of the shallow bowl.
            "RM65_IK_RES_POS_SCALE_M": "0.012",
            "RM65_IK_RES_ROT_SCALE_RAD": "0.08",
            # Strong food delivery rewards so full-spoon delivery strictly dominates empty hovering.
            "RM65_RIGID_FOOD_CAPTURE_WEIGHT": "120.0",
            "RM65_RIGID_FOOD_CARRY_WEIGHT": "80.0",
            "RM65_RIGID_FOOD_TRANSPORT_WEIGHT": "160.0",
            "RM65_RIGID_FOOD_LOSS_WEIGHT": "-10.0",
            "RM65_RIGID_FOOD_SUCCESS_BONUS_WEIGHT": "4500.0",
        }
        # Never let a caller's legacy ladle SDF default leak into the 1:1 Realman stainless-steel spoon task.
        if "spoon_ladle" in os.environ.get("RM65_FOOD_CAVITY_SDF_PATH", ""):
            os.environ["RM65_FOOD_CAVITY_SDF_PATH"] = cavity_sdf_abs
        for key, val in sidemount_defaults.items():
            os.environ.setdefault(key, val)

        super().__post_init__()

        # Ensure cavity_volume_usd_path is explicitly wired into the prestartup proxy event params.
        if (
            hasattr(self, "events")
            and hasattr(self.events, "spoon_particle_proxy_colliders")
            and self.events.spoon_particle_proxy_colliders is not None
        ):
            self.events.spoon_particle_proxy_colliders.params["cavity_volume_usd_path"] = cavity_vol_abs

        # Mount RM65 flush onto the right 60-deg flange of the 1:1 dual-arm platform crossbeam.
        self.scene.robot.init_state.pos = (
            _env_float("RM65_SIDEMOUNT_BASE_X_M", SIDEMOUNT_BASE_POS_M[0]),
            _env_float("RM65_SIDEMOUNT_BASE_Y_M", SIDEMOUNT_BASE_POS_M[1]),
            _env_float("RM65_SIDEMOUNT_BASE_Z_M", SIDEMOUNT_BASE_POS_M[2]),
        )
        self.scene.robot.init_state.rot = SIDEMOUNT_BASE_ROT_WXYZ
        self.scene.robot.init_state.joint_pos = {
            f"joint{i + 1}": math.radians(deg) for i, deg in enumerate(REALMAN_READY_JOINT_DEG)
        }

        # Match the exact real-hardware Link6 -> spoon_tip transform authored in rm65_with_realman_spoon.usda.
        if hasattr(self, "actions") and hasattr(self.actions, "arm_action"):
            if getattr(self.actions.arm_action, "body_name", "") == "Link6":
                self.actions.arm_action.body_offset = DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=REALMAN_SPOON_TIP_OFFSET_POS,
                    rot=REALMAN_SPOON_TIP_OFFSET_QUAT_WXYZ,
                )
        if hasattr(self, "commands") and hasattr(self.commands, "ee_pose"):
            self.commands.ee_pose.ik_body_offset_pos = REALMAN_SPOON_TIP_OFFSET_POS
            self.commands.ee_pose.ik_body_offset_quat_wxyz = REALMAN_SPOON_TIP_OFFSET_QUAT_WXYZ

        # Replace legacy round bowl with our 1:1 glossy white 4-cup curved ceramic tray sitting on the riser pad!
        tray_usd_abs = str((REPO_ROOT / REALMAN_CERAMIC_TRAY_USD).resolve())
        if hasattr(self.scene, "bowl") and self.scene.bowl is not None:
            self.scene.bowl.spawn = sim_utils.UsdFileCfg(usd_path=tray_usd_abs)
            if abs(tray_shift_x) > 1.0e-9 or abs(tray_shift_y) > 1.0e-9:
                bx, by, bz = self.scene.bowl.init_state.pos
                self.scene.bowl.init_state.pos = (bx + tray_shift_x, by + tray_shift_y, bz)

        # Optional mouth displacement for domain-randomization / stress testing
        if hasattr(self.scene, "face") and self.scene.face is not None and (
            abs(mouth_shift_x) > 1.0e-9 or abs(mouth_shift_y) > 1.0e-9 or abs(mouth_shift_z) > 1.0e-9
        ):
            fx, fy, fz = self.scene.face.init_state.pos
            self.scene.face.init_state.pos = (fx + mouth_shift_x, fy + mouth_shift_y, fz + mouth_shift_z)

        # Match dynamic PhysX rigid grains in active slot to that slot's real food color & route spawn XY into slot.
        if hasattr(self.scene, "food_rigid") and self.scene.food_rigid is not None:
            for obj_cfg in self.scene.food_rigid.rigid_objects.values():
                if getattr(obj_cfg, "spawn", None) is not None and getattr(obj_cfg.spawn, "visual_material", None) is not None:
                    obj_cfg.spawn.visual_material.diffuse_color = slot_spec.color_rgb
                    obj_cfg.spawn.visual_material.roughness = 0.50 if target_slot == 2 else 0.30
        if hasattr(self, "events") and hasattr(self.events, "reset_rigid_food") and self.events.reset_rigid_food is not None:
            self.events.reset_rigid_food.params["local_offset_xy"] = slot_spec.tray_local_xy_m

        # Toggle decorative bean mounds so only the 3 non-active slots show static decor while active slot has live PhysX grains.
        if hasattr(self, "events"):
            self.events.active_slot_decor_visibility = EventTerm(
                func=setup_active_slot_decor_visibility,
                mode="prestartup",
                params={"bowl_root_prim": "{ENV_REGEX_NS}/Bowl", "active_slot": target_slot},
            )

        # 1:1 elevated black-walled white-topped riser pad (30.0 x 21.0 x 7.99 cm) supporting all 4 ceramic bowls
        # cleanly on the oak tabletop with white top paper visible along the concave curve.
        riser_usd_abs = str((REPO_ROOT / REALMAN_TRAY_RISER_USD).resolve())
        self.scene.tray_riser_pad = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TrayRiserPad",
            spawn=sim_utils.UsdFileCfg(usd_path=riser_usd_abs),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(-0.1463 + tray_shift_x, 0.3185 + tray_shift_y, 0.0),
                rot=(0.7771460, 0.0, 0.0, 0.6293204),
            ),
        )

        # Place ground plane directly under the circular floor base of the realman platform (z = -0.66 m).
        if hasattr(self.scene, "ground") and self.scene.ground is not None:
            self.scene.ground.init_state.pos = (0.0, 0.0, -0.66)

        # 1:1 CAD oak wooden dining tabletop from 双臂机器人.STEP (top surface at z = 0.0 m).
        table_usd_abs = str((REPO_ROOT / REALMAN_PLATFORM_TABLE_USD).resolve())
        self.scene.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.UsdFileCfg(usd_path=table_usd_abs),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        )
        # Exact invisible PhysX tabletop collider aligned 1:1 to realman_platform_table.usd (top at z = 0.0 m).
        self.scene.table_collider = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TableCollider",
            spawn=sim_utils.CuboidCfg(
                size=(1.027, 0.584, 0.030),
                visible=False,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.343, -0.015), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # 1:1 CAD dual-arm floor stand + vertical steel column + 60-deg horizontal crossbeam from 双臂机器人.STEP.
        stand_usd_abs = str((REPO_ROOT / REALMAN_PLATFORM_STAND_USD).resolve())
        self.scene.platform_stand = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/PlatformStand",
            spawn=sim_utils.UsdFileCfg(usd_path=stand_usd_abs),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # Fast invisible PhysX collision primitives tightly aligned to the real CAD vertical column & crossbeam
        # (avoids heavy 112k-triangle mesh collision overhead while faithfully preventing arm-stand penetration).
        self.scene.stand_column_collider = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StandColumnCollider",
            spawn=sim_utils.CuboidCfg(
                size=(0.14, 0.08, 1.20),
                visible=False,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.02), rot=(1.0, 0.0, 0.0, 0.0)),
        )
        self.scene.stand_crossbeam_collider = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StandCrossbeamCollider",
            spawn=sim_utils.CuboidCfg(
                size=(0.24, 0.08, 0.08),
                visible=False,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.61), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # Optional native Isaac Lab wrist D455 RGB-D CameraCfg (enable via RM65_ENABLE_D455_CAMERA=1).
        # Mounted at exact CAD optical center of `realman_d455_camera.usd` in Link6 frame looking along +Z_Link6.
        if os.getenv("RM65_ENABLE_D455_CAMERA", "0").strip().lower() in ("1", "true", "yes", "on"):
            self.scene.wrist_d455 = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/Link6/d455_optical_cam",
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=19.3,  # matches Intel RealSense D455 ~86 deg HFOV with 36mm aperture
                    focus_distance=0.40,
                    horizontal_aperture=36.0,
                    clipping_range=(0.05, 5.0),
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=(-0.0754, 0.0746, 0.0110),
                    rot=(0.9880, 0.1100, 0.1050, 0.0100),
                    convention="ros",
                ),
            )

        # Keep PhysX GPU buffer allocations compact so both training and rendering fit comfortably on shared GPUs.
        self.sim.physx.gpu_max_rigid_contact_count = min(int(self.sim.physx.gpu_max_rigid_contact_count), 2**19)
        self.sim.physx.gpu_max_rigid_patch_count = min(int(self.sim.physx.gpu_max_rigid_patch_count), 2**17)
        self.sim.physx.gpu_found_lost_pairs_capacity = min(int(self.sim.physx.gpu_found_lost_pairs_capacity), 2**19)
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(
            int(self.sim.physx.gpu_found_lost_aggregate_pairs_capacity), 2**19
        )
        self.sim.physx.gpu_total_aggregate_pairs_capacity = min(
            int(self.sim.physx.gpu_total_aggregate_pairs_capacity), 2**19
        )
        self.sim.physx.gpu_heap_capacity = min(int(self.sim.physx.gpu_heap_capacity), 2**25)
        self.sim.physx.gpu_temp_buffer_capacity = min(int(self.sim.physx.gpu_temp_buffer_capacity), 2**24)

        # Filter kinematic SpoonParticleProxy against Robot links so proxy interacts only with rigid food grains.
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
