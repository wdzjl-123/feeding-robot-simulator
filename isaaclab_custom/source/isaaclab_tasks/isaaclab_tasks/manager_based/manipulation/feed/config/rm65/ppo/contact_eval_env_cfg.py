"""Evaluation-only ContactEval variant for the RM65 feeding task.

This configuration enables physics contacts for mouth/face proxies and adds a ContactSensor attached to the
robot's ``spoon_tip`` body. The goal is to quantify contact safety during the mouth-delivery stage
(``waypoint_idx == 2``) without affecting PPO training stability.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors.contact_sensor import ContactSensorCfg
from isaaclab.utils import configclass

from .joint_pos_env_cfg import RM65WaypointEnvCfg, RM65WaypointIKResidualEnvCfg


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except Exception:
        return int(default)


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.getenv(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "no", "off")


def _as_scale_tuple(val) -> tuple[float, float, float]:
    if val is None:
        return (1.0, 1.0, 1.0)
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, v, v)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    return (1.0, 1.0, 1.0)


def _resolve_env_ids(env, env_ids) -> list[int]:
    if env_ids is None:
        return list(range(int(env.num_envs)))
    if isinstance(env_ids, slice):
        if env_ids == slice(None):
            return list(range(int(env.num_envs)))
        start = 0 if env_ids.start is None else int(env_ids.start)
        stop = int(env.num_envs) if env_ids.stop is None else int(env_ids.stop)
        step = 1 if env_ids.step is None else int(env_ids.step)
        return list(range(start, stop, step))
    if torch.is_tensor(env_ids):
        env_ids = env_ids.detach().to("cpu").tolist()
    return [int(x) for x in env_ids]


def setup_spoon_tip_contact_collider(
    env,
    env_ids,
    *,
    radius_m: float = 0.005,
    prim_name: str = "ContactCollider",
    collision_enabled: bool = True,
) -> None:
    """Attach a small collision sphere under the robot's spoon_tip link (evaluation-only).

    This ensures that the spoon_tip rigid body has *real* collision geometry, so the ContactSensor can report
    contacts against mouth/face proxies even if the visual spoon mesh collider is authored on another link.
    """
    if radius_m is None or float(radius_m) <= 0.0:
        return
    stage = sim_utils.get_current_stage()
    try:
        import isaacsim.core.utils.prims as prim_utils
    except Exception:
        return

    # Align the collider center with the *visual* spoon mesh tip so mouth/face contact metrics reflect the
    # same tool point used by the waypoint controller when tip-alignment is enabled.
    tip_offset_tool = (0.0, 0.0, 0.0)
    # NOTE: Keep the default consistent with the PPO training config (RM65WaypointEnvCfg), where
    # `RM65_ALIGN_SPOON_TIP_TO_MESH` defaults to OFF. If the collider is tip-aligned but the waypoint command
    # is not, ContactEval will report zero mouth contacts even when `mouth_dist_min` is small.
    if _env_flag("RM65_ALIGN_SPOON_TIP_TO_MESH", False):
        try:
            from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

            prefer_name = os.getenv("RM65_MESH_TIP_PREFER_NAME", "spoon").strip()
            if not prefer_name or prefer_name.lower() in ("none", "off"):
                prefer_name = None
            tip_end = os.getenv("RM65_MESH_TIP_END", "max").strip() or "max"
            max_norm = _env_float("RM65_MESH_TIP_MAX_NORM_M", 0.20)
            off = food_particles.compute_spoon_mesh_tip_offset(
                env=env,
                tool_body_name="spoon_tip",
                prefer_name=prefer_name,
                tip_end=tip_end,
                max_norm=max_norm,
            )
            if off is not None:
                tip_offset_tool = (float(off[0]), float(off[1]), float(off[2]))
        except Exception:
            tip_offset_tool = (0.0, 0.0, 0.0)

    env_ids_list = _resolve_env_ids(env, env_ids)
    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        spoon_tip_path = f"{env_root}/Robot/spoon_tip"
        collider_path = f"{spoon_tip_path}/{prim_name}"
        try:
            if not prim_utils.is_prim_path_valid(collider_path):
                prim_utils.create_prim(
                    collider_path,
                    prim_type="Sphere",
                    attributes={"radius": float(radius_m)},
                    translation=tip_offset_tool,
                    orientation=(1.0, 0.0, 0.0, 0.0),
                )
            # Ensure the collider translation is correct even if the prim already existed.
            # Prefer setting the existing xformOp directly (avoids XformCommonAPI incompat warnings).
            try:
                from pxr import Gf, UsdGeom

                prim = stage.GetPrimAtPath(collider_path)
                if prim and prim.IsValid():
                    t = Gf.Vec3d(float(tip_offset_tool[0]), float(tip_offset_tool[1]), float(tip_offset_tool[2]))
                    attr = prim.GetAttribute("xformOp:translate")
                    if attr and attr.IsValid():
                        attr.Set(t)
                    else:
                        UsdGeom.XformCommonAPI(prim).SetTranslate(t)
            except Exception:
                pass
            sim_utils.define_collision_properties(
                collider_path,
                sim_utils.CollisionPropertiesCfg(collision_enabled=bool(collision_enabled)),
                stage=stage,
            )
        except Exception:
            continue


def _configure_contact_eval_scene(cfg) -> None:
    """Enable proxies + spoon-tip ContactSensor for mouth/face safety evaluation."""
    # ---------------------------------------------------------------------
    # Step 2: Enable PhysX contact reporting on robot rigid bodies.
    # ---------------------------------------------------------------------
    # IsaacLab ContactSensor relies on PhysX ContactReporter being active.
    cfg.scene.robot.spawn.activate_contact_sensors = True

    # ---------------------------------------------------------------------
    # Step 1: Ensure proxies have collision geometry (evaluation-only).
    # ---------------------------------------------------------------------
    mouth_radius = _env_float("RM65_MOUTH_PROXY_RADIUS_M", 0.015)
    mouth_off_x = _env_float("RM65_MOUTH_PROXY_OFF_X_M", 0.0)
    mouth_off_y = _env_float("RM65_MOUTH_PROXY_OFF_Y_M", 0.0)
    mouth_off_z = _env_float("RM65_MOUTH_PROXY_OFF_Z_M", 0.0)
    # Optional: add a small ring of mouth proxies around the mouth center to improve geometric coverage
    # without using the full face mesh collision (more stable + faster than mesh collisions).
    # Default OFF: keep only a single mouth proxy unless explicitly enabled.
    mouth_ring_enable = bool(_env_int("RM65_MOUTH_PROXY_RING_ENABLE", 0))
    mouth_ring_r_m = _env_float("RM65_MOUTH_PROXY_RING_R_M", 0.012)
    mouth_ring_radius = _env_float("RM65_MOUTH_PROXY_RING_RADIUS_M", float(mouth_radius) * 0.8)
    # Proxies are evaluation-only; keep them invisible by default (collision still active).
    mouth_proxy_visible = bool(_env_int("RM65_MOUTH_PROXY_VISIBLE", 0))
    # Optional face proxy (evaluation-only): a larger collision proxy near the mouth to report "face contact" metrics.
    # Default ON for ContactEval so papers can report both mouth- and face-proxy contacts without enabling mesh collisions.
    face_proxy_enable = bool(_env_int("RM65_FACE_PROXY_ENABLE", 0))
    face_proxy_radius_m = _env_float("RM65_FACE_PROXY_RADIUS_M", 0.03)
    face_proxy_off_x = _env_float("RM65_FACE_PROXY_OFF_X_M", 0.0)
    face_proxy_off_y = _env_float("RM65_FACE_PROXY_OFF_Y_M", 0.0)
    face_proxy_off_z = _env_float("RM65_FACE_PROXY_OFF_Z_M", 0.0)
    face_proxy_visible = bool(_env_int("RM65_FACE_PROXY_VISIBLE", 0))

    # Resolve mouth proxy pose in the Face local frame to match the default task setup.
    face_pos_w = cfg.scene.face.init_state.pos
    face_quat_w = cfg.scene.face.init_state.rot
    face_scale = _as_scale_tuple(getattr(cfg.scene.face.spawn, "scale", None))
    # The mouth anchor is authored in the Face local frame (when the mouth is parented under Face).
    # The env vars below are expressed in *world meters*; convert offsets to Face-local units so they stay
    # consistent regardless of face scaling.
    sx = max(float(face_scale[0]), 1.0e-9)
    sy = max(float(face_scale[1]), 1.0e-9)
    sz = max(float(face_scale[2]), 1.0e-9)

    mouth_local = cfg.scene.mouth.init_state.pos
    if "/Face/" not in str(getattr(cfg.scene.mouth, "prim_path", "")):
        # Convert world mouth pose into Face-local coordinates when the mouth is not parented under Face.
        mouth_pos_w = cfg.scene.mouth.init_state.pos
        mouth_pos_local = math_utils.quat_apply_inverse(
            torch.as_tensor(face_quat_w, dtype=torch.float32),
            torch.as_tensor(mouth_pos_w, dtype=torch.float32) - torch.as_tensor(face_pos_w, dtype=torch.float32),
        )
        scale_t = torch.as_tensor(face_scale, dtype=torch.float32).clamp(min=1.0e-9)
        mouth_pos_local = mouth_pos_local / scale_t
        mouth_local = tuple(float(x) for x in mouth_pos_local.tolist())

    # Convert world-meter offsets into Face-local units so they remain consistent regardless of face scaling.
    mouth_off_local = (mouth_off_x / sx, mouth_off_y / sy, mouth_off_z / sz)
    mouth_ring_r_local = (float(mouth_ring_r_m) / sx, float(mouth_ring_r_m) / sy, float(mouth_ring_r_m) / sz)
    face_proxy_off_local = (face_proxy_off_x / sx, face_proxy_off_y / sy, face_proxy_off_z / sz)

    mouth_proxy_pos = (
        float(mouth_local[0]) + float(mouth_off_local[0]),
        float(mouth_local[1]) + float(mouth_off_local[1]),
        float(mouth_local[2]) + float(mouth_off_local[2]),
    )

    # Collision proxies: spawn as standalone kinematic rigid bodies under the environment root.
    # This avoids nested rigid bodies (unsupported by PhysX) and keeps proxy sizes in world meters even if the face
    # asset uses a non-unit scale.
    face_pos_t = torch.as_tensor(face_pos_w, dtype=torch.float32)
    face_quat_t = torch.as_tensor(face_quat_w, dtype=torch.float32)
    face_scale_t = torch.as_tensor(face_scale, dtype=torch.float32).clamp(min=1.0e-9)

    def _face_local_to_env(local_pos_xyz) -> tuple[float, float, float]:
        lp = torch.as_tensor(local_pos_xyz, dtype=torch.float32)
        return tuple(float(x) for x in (face_pos_t + math_utils.quat_apply(face_quat_t, lp * face_scale_t)).tolist())

    cfg.scene.mouth_proxy = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/MouthProxy",
        spawn=sim_utils.SphereCfg(
            radius=float(mouth_radius),
            visible=bool(mouth_proxy_visible),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)) if mouth_proxy_visible else None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_face_local_to_env(mouth_proxy_pos), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    # Extra mouth proxies: small ring around mouth center (Y/Z directions in Face-local frame).
    if mouth_ring_enable and float(mouth_ring_r_m) > 0.0 and float(mouth_ring_radius) > 0.0:
        cfg.scene.mouth_proxy_l = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MouthProxyL",
            spawn=sim_utils.SphereCfg(
                radius=float(mouth_ring_radius),
                visible=bool(mouth_proxy_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.25), opacity=0.25)
                if mouth_proxy_visible
                else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=_face_local_to_env((mouth_proxy_pos[0], mouth_proxy_pos[1] + mouth_ring_r_local[1], mouth_proxy_pos[2])),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        )
        cfg.scene.mouth_proxy_r = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MouthProxyR",
            spawn=sim_utils.SphereCfg(
                radius=float(mouth_ring_radius),
                visible=bool(mouth_proxy_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.25), opacity=0.25)
                if mouth_proxy_visible
                else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=_face_local_to_env((mouth_proxy_pos[0], mouth_proxy_pos[1] - mouth_ring_r_local[1], mouth_proxy_pos[2])),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        )
        cfg.scene.mouth_proxy_u = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MouthProxyU",
            spawn=sim_utils.SphereCfg(
                radius=float(mouth_ring_radius),
                visible=bool(mouth_proxy_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.25), opacity=0.25)
                if mouth_proxy_visible
                else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=_face_local_to_env((mouth_proxy_pos[0], mouth_proxy_pos[1], mouth_proxy_pos[2] + mouth_ring_r_local[2])),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        )
        cfg.scene.mouth_proxy_d = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MouthProxyD",
            spawn=sim_utils.SphereCfg(
                radius=float(mouth_ring_radius),
                visible=bool(mouth_proxy_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.25), opacity=0.25)
                if mouth_proxy_visible
                else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=_face_local_to_env((mouth_proxy_pos[0], mouth_proxy_pos[1], mouth_proxy_pos[2] - mouth_ring_r_local[2])),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        )

    # Face proxy: a larger collision sphere near the mouth, used to approximate "face contact" without mesh collisions.
    if face_proxy_enable and float(face_proxy_radius_m) > 0.0:
        face_proxy_pos = (
            float(mouth_proxy_pos[0]) + float(face_proxy_off_local[0]),
            float(mouth_proxy_pos[1]) + float(face_proxy_off_local[1]),
            float(mouth_proxy_pos[2]) + float(face_proxy_off_local[2]),
        )
        cfg.scene.face_proxy = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/FaceProxy",
            spawn=sim_utils.SphereCfg(
                radius=float(face_proxy_radius_m),
                visible=bool(face_proxy_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.6, 1.0), opacity=0.25)
                if face_proxy_visible
                else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=_face_local_to_env(face_proxy_pos), rot=(1.0, 0.0, 0.0, 0.0)),
        )

    # Ensure the sensor body (spoon_tip) actually has collision geometry.
    # We keep this collider small and evaluation-only so PPO training remains unaffected.
    collider_prim_name = os.getenv("RM65_SPOON_TIP_COLLIDER_PRIM", "ContactCollider").strip() or "ContactCollider"
    cfg.events.spoon_tip_contact_collider = EventTerm(
        func=setup_spoon_tip_contact_collider,
        mode="startup",
        params={
            "radius_m": _env_float("RM65_SPOON_TIP_COLLIDER_RADIUS_M", 0.005),
            "prim_name": collider_prim_name,
            "collision_enabled": True,
        },
    )

    # ---------------------------------------------------------------------
    # Step 3: Add a ContactSensor attached to spoon_tip and filtered to proxies.
    # ---------------------------------------------------------------------
    # NOTE: The sensor prim must resolve to a *single* rigid body per environment for filtered contacts to work.
    # The RM65 USD spawns the tool body as: /World/envs/env_*/Robot/spoon_tip
    sensor_prim = os.getenv("RM65_CONTACT_SENSOR_PRIM_PATH", "{ENV_REGEX_NS}/Robot/spoon_tip").strip()
    history = _env_int("RM65_CONTACT_HISTORY_LENGTH", 0)
    max_ct = _env_int("RM65_CONTACT_MAX_COUNT_PER_PRIM", 16)
    mouth_filters = ["{ENV_REGEX_NS}/MouthProxy"]
    if mouth_ring_enable:
        mouth_filters.extend(
            [
                "{ENV_REGEX_NS}/MouthProxyL",
                "{ENV_REGEX_NS}/MouthProxyR",
                "{ENV_REGEX_NS}/MouthProxyU",
                "{ENV_REGEX_NS}/MouthProxyD",
            ]
        )
    cfg.scene.spoon_tip_contact = ContactSensorCfg(
        prim_path=sensor_prim,
        # IMPORTANT: keep mouth proxies in a consistent order. Downstream eval scripts aggregate mouth contacts
        # across all mouth proxies.
        filter_prim_paths_expr=mouth_filters,
        max_contact_data_count_per_prim=max(1, int(max_ct)),
        track_contact_points=False,
        update_period=0.0,
        history_length=max(0, int(history)),
    )
    # Separate face-proxy contact sensor (optional). Keeps downstream eval scripts simple by avoiding filter indexing.
    if face_proxy_enable:
        cfg.scene.spoon_tip_face_contact = ContactSensorCfg(
            prim_path=sensor_prim,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/FaceProxy"],
            max_contact_data_count_per_prim=max(1, int(max_ct)),
            track_contact_points=False,
            update_period=0.0,
            history_length=max(0, int(history)),
        )


@configclass
class RM65WaypointContactEvalEnvCfg(RM65WaypointEnvCfg):
    """RM65 waypoint env with contact proxies + spoon-tip contact sensing (for evaluation only)."""

    def __post_init__(self):
        # Contact evaluation requires the full 3-waypoint task by default (0 -> 1 -> 2).
        # The base PPO config defaults to scoop-only locking unless RM65_FORCE_LOCK_WAYPOINT=0.
        os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
        os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

        super().__post_init__()

        # Tighten waypoint reach thresholds for evaluation so "success" implies the *mesh-aligned tool point*
        # actually reaches the mouth neighborhood (instead of passing with the loose training annealing schedule).
        try:
            eval_wp_pos = _env_float("RM65_EVAL_WP_POS_THR_M", 0.05)
            eval_wp_ori = _env_float("RM65_EVAL_WP_ORI_THR_RAD", 1.5)
            eval_wp_hold = max(1, _env_int("RM65_EVAL_WP_HOLD_STEPS", 2))
            disable_anneal = bool(_env_int("RM65_EVAL_WP_DISABLE_ANNEAL", 1))
            eval_wp2_pos = _env_float("RM65_EVAL_WP2_POS_THR_M", 0.02)
            wp2_use_curr_quat = bool(_env_int("RM65_EVAL_WP2_OFFSET_USE_CURR_QUAT", 1))
            if hasattr(self, "commands") and hasattr(self.commands, "ee_pose"):
                term = self.commands.ee_pose
                term.pos_threshold = float(eval_wp_pos)
                term.ori_threshold = float(eval_wp_ori)
                term.hold_steps = int(eval_wp_hold)
                term.pos_threshold_start = float(eval_wp_pos)
                term.pos_threshold_end = float(eval_wp_pos)
                term.ori_threshold_start = float(eval_wp_ori)
                term.ori_threshold_end = float(eval_wp_ori)
                term.hold_steps_start = int(eval_wp_hold)
                term.hold_steps_end = int(eval_wp_hold)
                if disable_anneal:
                    term.anneal_steps = 0
                term.final_pos_threshold = float(eval_wp2_pos)
                term.final_use_tool_distance = True
                term.final_offset_use_current_quat = bool(wp2_use_curr_quat)
        except Exception:
            pass

        _configure_contact_eval_scene(self)


@configclass
class RM65WaypointIKResidualContactEvalEnvCfg(RM65WaypointIKResidualEnvCfg):
    """IK-residual RM65 waypoint env with ContactEval proxies + spoon-tip ContactSensor (evaluation-only)."""

    def __post_init__(self):
        # Force full 3-waypoint task for evaluation.
        os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
        os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

        super().__post_init__()
        try:
            eval_wp_pos = _env_float("RM65_EVAL_WP_POS_THR_M", 0.05)
            eval_wp_ori = _env_float("RM65_EVAL_WP_ORI_THR_RAD", 1.5)
            eval_wp_hold = max(1, _env_int("RM65_EVAL_WP_HOLD_STEPS", 2))
            disable_anneal = bool(_env_int("RM65_EVAL_WP_DISABLE_ANNEAL", 1))
            eval_wp2_pos = _env_float("RM65_EVAL_WP2_POS_THR_M", 0.02)
            wp2_use_curr_quat = bool(_env_int("RM65_EVAL_WP2_OFFSET_USE_CURR_QUAT", 1))
            if hasattr(self, "commands") and hasattr(self.commands, "ee_pose"):
                term = self.commands.ee_pose
                term.pos_threshold = float(eval_wp_pos)
                term.ori_threshold = float(eval_wp_ori)
                term.hold_steps = int(eval_wp_hold)
                term.pos_threshold_start = float(eval_wp_pos)
                term.pos_threshold_end = float(eval_wp_pos)
                term.ori_threshold_start = float(eval_wp_ori)
                term.ori_threshold_end = float(eval_wp_ori)
                term.hold_steps_start = int(eval_wp_hold)
                term.hold_steps_end = int(eval_wp_hold)
                if disable_anneal:
                    term.anneal_steps = 0
                term.final_pos_threshold = float(eval_wp2_pos)
                term.final_use_tool_distance = True
                term.final_offset_use_current_quat = bool(wp2_use_curr_quat)
        except Exception:
            pass
        _configure_contact_eval_scene(self)
