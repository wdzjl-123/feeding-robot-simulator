# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Waypoint pose command term for the feeding task.

The command outputs an end-effector pose in the robot root frame (``pose_command_b``) and advances through a
fixed waypoint sequence when the current end-effector pose tracks the desired pose within given thresholds for
``hold_steps`` consecutive environment steps.
"""

from __future__ import annotations

from dataclasses import MISSING
import math
import os

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_error_magnitude, quat_mul

try:
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles as food_utils
except Exception:  # pragma: no cover - optional dependency for auto calibration
    food_utils = None


class WaypointPoseCommand(CommandTerm):
    """Waypoint pose command generator for feeding.

    The command is authored in robot root frame (b). The three waypoints are:
    0) above bowl
    1) scoop point (slightly below bowl rim)
    2) mouth
    """

    cfg: WaypointPoseCommandCfg

    def __init__(self, cfg: WaypointPoseCommandCfg, env):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        # Prefer the configured body, but fall back to common tool names to ensure we target the spoon tip.
        body_candidates = [cfg.body_name, "spoon_tip", "spoon", "tool", "tool0", "joint6_flange", "Link6"]
        self.body_idx = None
        self.body_name = None
        for name in body_candidates:
            try:
                self.body_idx = self.robot.find_bodies(name)[0][0]
                self.body_name = name
                break
            except Exception:
                continue
        if self.body_idx is None:
            raise RuntimeError(f"Could not resolve end-effector body from candidates: {body_candidates}")

        # output buffers: (x,y,z,qw,qx,qy,qz) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 3] = 1.0
        self.pose_command_w = torch.zeros_like(self.pose_command_b)

        # per-env waypoint state
        self.waypoint_idx = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.final_reached = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # action/motion debug state (per-episode running means stored in metrics; these buffers track temporal state)
        self._dbg_step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._prev_joint_pos = self.robot.data.joint_pos.clone()
        self._dist_step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # fixed spoon offset compensation (flange -> spoon tool frame)
        # If we are targeting the actual spoon body, no extra offset is needed; otherwise keep flange->spoon offset.
        if self.body_name in ("spoon", "spoon_tip"):
            self._spoon_offset_pos = torch.zeros(3, device=self.device)
            self._spoon_offset_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)  # identity
        else:
            self._spoon_offset_pos = torch.tensor([0.0, 0.0, 0.15], device=self.device)
            self._spoon_offset_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], device=self.device)  # wxyz

        # Optional explicit override for the flange->tool offset (advanced/debug).
        override_pos = getattr(cfg, "spoon_offset_pos", None)
        if override_pos is not None:
            self._spoon_offset_pos = torch.tensor(override_pos, device=self.device, dtype=torch.float32)
        override_quat = getattr(cfg, "spoon_offset_quat_wxyz", None)
        if override_quat is not None:
            self._spoon_offset_quat = torch.tensor(override_quat, device=self.device, dtype=torch.float32)

        # Optional: align the commanded tool point with the *visual* spoon mesh tip.
        # This helps when the named tool body (e.g., spoon_tip) is not exactly at the mesh tip.
        #
        # NOTE: We defer the actual calibration until the simulation is running (after a few steps),
        # because some USD transforms and PhysX body poses are not reliable during environment construction.
        self._mesh_tip_offset_tool = None
        self._mesh_tip_align_enable = bool(getattr(cfg, "align_tip_to_mesh", False)) and food_utils is not None
        self._mesh_tip_prefer_name = getattr(cfg, "mesh_tip_prefer_name", None)
        self._mesh_tip_end = getattr(cfg, "mesh_tip_end", "max")
        self._mesh_tip_max_norm = getattr(cfg, "mesh_tip_max_norm", None)
        self._mesh_tip_last_try_step = -10_000
        debug_tip_align = os.getenv("RM65_DEBUG_TIP_ALIGN", "0") == "1"
        if debug_tip_align:
            try:
                link_paths = getattr(getattr(self.robot, "root_physx_view", None), "link_paths", None)
                body_names = list(getattr(self.robot, "body_names", []))
                if link_paths is not None and len(link_paths) > 0:
                    lp0 = [str(p) for p in link_paths[0]]
                    if len(body_names) == len(lp0):
                        print("[WaypointPoseCommand] articulation bodies:", flush=True)
                        for i, (bn, bp) in enumerate(zip(body_names, lp0)):
                            print(f"  - body[{i}]: {bn}  prim={bp}", flush=True)
            except Exception as exc:
                print(f"[WaypointPoseCommand] debug body list failed: {exc}", flush=True)
            print(
                f"[WaypointPoseCommand] tip-align scheduled (enable={self._mesh_tip_align_enable}, body_name_resolved={self.body_name})",
                flush=True,
            )

        # scene anchor offsets (env_origin + init_state.pos)
        self._bowl_offset_w = torch.tensor(env.cfg.scene.bowl.init_state.pos, device=self.device)
        mouth_prim_path = str(getattr(env.cfg.scene.mouth, "prim_path", ""))
        if "/Face/" in mouth_prim_path:
            face_pos_w = torch.tensor(env.cfg.scene.face.init_state.pos, device=self.device)
            face_rot_w = torch.tensor(env.cfg.scene.face.init_state.rot, device=self.device)
            face_scale_cfg = getattr(env.cfg.scene.face.spawn, "scale", None)
            if face_scale_cfg is None:
                face_scale = torch.ones(3, device=self.device)
            elif isinstance(face_scale_cfg, (int, float)):
                face_scale = torch.tensor([face_scale_cfg] * 3, device=self.device)
            else:
                face_scale = torch.tensor(face_scale_cfg, device=self.device)
            mouth_local = torch.tensor(env.cfg.scene.mouth.init_state.pos, device=self.device)
            self._mouth_offset_w = face_pos_w + quat_apply(face_rot_w, mouth_local * face_scale)
        else:
            self._mouth_offset_w = torch.tensor(env.cfg.scene.mouth.init_state.pos, device=self.device)

        # waypoint position offsets relative to bowl/mouth anchors in world
        # Slightly reduce vertical excursion to ease wrist pitch at the bowl.
        wp_offset_above = cfg.wp_offset_above if cfg.wp_offset_above is not None else (0.0, 0.0, 0.15)
        wp_offset_bottom = cfg.wp_offset_bottom if cfg.wp_offset_bottom is not None else (0.0, 0.0, 0.03)
        self._wp_offset_above = torch.tensor(wp_offset_above, device=self.device)
        self._wp_offset_bottom = torch.tensor(wp_offset_bottom, device=self.device)

        # explicit scoop trajectory (line sweep inside the bowl)
        self._scoop_path_enable = bool(cfg.scoop_path_enable)
        self._scoop_path_mode = str(getattr(cfg, "scoop_path_mode", "line")).lower()
        self._scoop_path_length = float(cfg.scoop_path_length)
        self._scoop_path_radius = float(cfg.scoop_path_radius)
        self._scoop_path_lead = float(cfg.scoop_path_lead)
        # In semantic scooping, applying a fixed path lead too early can command the "insert" segment (down into the
        # bowl) before the tool is laterally aligned with the insert line, which often causes wrist/link collisions
        # and stalls the phase state machine. Gate the lead in near-field only (env-var controllable for ablations).
        self._scoop_lead_nearfield_only = (
            os.getenv("RM65_SCOOP_LEAD_NEARFIELD_ONLY", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        self._scoop_command_mode = str(getattr(cfg, "scoop_command_mode", "path")).lower()
        self._scoop_command_gate_dist = float(getattr(cfg, "scoop_command_gate_dist", 0.25))
        self._scoop_command_gate_band = float(getattr(cfg, "scoop_command_gate_band", 0.10))
        self._scoop_sem_entry_height = float(getattr(cfg, "scoop_sem_entry_height", 0.06))
        self._scoop_sem_insert_depth = float(getattr(cfg, "scoop_sem_insert_depth", 0.035))
        self._scoop_sem_sweep_length = float(getattr(cfg, "scoop_sem_sweep_length", 0.08))
        self._scoop_sem_lift_height = float(getattr(cfg, "scoop_sem_lift_height", 0.05))
        self._scoop_sem_entry_back = float(getattr(cfg, "scoop_sem_entry_back", 0.04))
        self._scoop_sem_exit_back = float(getattr(cfg, "scoop_sem_exit_back", 0.02))
        self._scoop_auto_calibrate = bool(getattr(cfg, "scoop_auto_calibrate", False))
        self._scoop_auto_calib_every = max(1, int(getattr(cfg, "scoop_auto_calib_every", 10)))
        self._scoop_auto_entry_margin = float(getattr(cfg, "scoop_auto_entry_margin", 0.01))
        self._scoop_auto_insert_margin = float(getattr(cfg, "scoop_auto_insert_margin", 0.005))
        # Optional Z bias applied to the *semantic scoop trajectory* generated from particle z-stats.
        # This does not alter particle spawning; it shifts the commanded entry/insert/sweep/lift positions
        # up/down relative to the detected particle volume.
        try:
            self._scoop_auto_z_offset_m = float(os.getenv("RM65_SCOOP_AUTO_Z_OFFSET_M", "0.0"))
        except Exception:
            self._scoop_auto_z_offset_m = 0.0
        if not math.isfinite(self._scoop_auto_z_offset_m):
            self._scoop_auto_z_offset_m = 0.0
        self._scoop_auto_lift_margin = float(getattr(cfg, "scoop_auto_lift_margin", 0.01))
        self._scoop_auto_min_insert = float(getattr(cfg, "scoop_auto_min_insert", 0.01))
        self._scoop_auto_max_insert = float(getattr(cfg, "scoop_auto_max_insert", 0.08))
        self._scoop_auto_bowl_name = str(getattr(cfg, "bowl_name", "bowl"))
        self._scoop_arc_start = math.radians(float(cfg.scoop_arc_start_deg))
        self._scoop_arc_end = math.radians(float(cfg.scoop_arc_end_deg))
        self._scoop_inout_height = float(cfg.scoop_inout_height)
        self._scoop_inout_fraction = float(cfg.scoop_inout_fraction)
        self._scoop_insert_depth = float(cfg.scoop_insert_depth)
        self._scoop_insert_drop = float(cfg.scoop_insert_drop)
        self._scoop_progress = torch.zeros(self.num_envs, device=self.device)
        self._scoop_progress_delta = torch.zeros(self.num_envs, device=self.device)
        # Semantic scooping phase state machine:
        #   0: insert, 1: sweep, 2: lift, 3: done
        self._scoop_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # Only advance phase when the tool is sufficiently close to the corresponding segment end.
        self._scoop_phase_end_dist = float(getattr(cfg, "scoop_phase_end_dist", 0.03))
        # Also allow phase transitions based on segment-local progress (more robust than an absolute Euclidean
        # end-distance when the tool is slightly offset from the segment line).
        self._scoop_phase_end_progress = float(getattr(cfg, "scoop_phase_end_progress", 0.85))
        if not math.isfinite(self._scoop_phase_end_progress):
            self._scoop_phase_end_progress = 0.85
        self._scoop_phase_end_progress = float(min(max(self._scoop_phase_end_progress, 0.0), 1.0))
        # Only update phase progress when the tool is reasonably close to the active segment.
        self._scoop_phase_dist_max = float(getattr(cfg, "scoop_phase_dist_max", 0.10))
        if not math.isfinite(self._scoop_phase_dist_max):
            self._scoop_phase_dist_max = 0.10
        self._scoop_phase_dist_max = float(max(self._scoop_phase_dist_max, 0.0))
        # Optional curriculum: start with a wider "progress update tube" to avoid phase0 dead zones, then tighten.
        phase_dist_start = getattr(cfg, "scoop_phase_dist_max_start", None)
        phase_dist_end = getattr(cfg, "scoop_phase_dist_max_end", None)
        self._scoop_phase_dist_max_start = (
            float(phase_dist_start) if phase_dist_start is not None else float(self._scoop_phase_dist_max)
        )
        self._scoop_phase_dist_max_end = float(phase_dist_end) if phase_dist_end is not None else float(self._scoop_phase_dist_max)
        if not math.isfinite(self._scoop_phase_dist_max_start):
            self._scoop_phase_dist_max_start = float(self._scoop_phase_dist_max)
        if not math.isfinite(self._scoop_phase_dist_max_end):
            self._scoop_phase_dist_max_end = float(self._scoop_phase_dist_max)
        self._scoop_phase_dist_max_start = float(max(self._scoop_phase_dist_max_start, 0.0))
        self._scoop_phase_dist_max_end = float(max(self._scoop_phase_dist_max_end, 0.0))
        try:
            self._scoop_phase_dist_max_ramp_steps = max(0, int(getattr(cfg, "scoop_phase_dist_max_ramp_steps", 0)))
        except Exception:
            self._scoop_phase_dist_max_ramp_steps = 0
        # Insert phase completion Z tolerance (along bowl +Z). This prevents prematurely switching to sweep/lift
        # while still hovering above the intended insertion depth.
        self._scoop_insert_z_tol = float(getattr(cfg, "scoop_insert_z_tol", 0.015))
        if not math.isfinite(self._scoop_insert_z_tol):
            self._scoop_insert_z_tol = 0.0
        self._scoop_insert_z_tol = float(max(self._scoop_insert_z_tol, 0.0))
        # Optional: keep a higher Z "hover" entry command while far from the insert line.
        # This reduces wrist/link collisions with the bowl rim during lateral alignment.
        try:
            self._scoop_entry_hover_m = float(os.getenv("RM65_SCOOP_ENTRY_HOVER_M", "0.06"))
        except Exception:
            self._scoop_entry_hover_m = 0.06
        if not math.isfinite(self._scoop_entry_hover_m):
            self._scoop_entry_hover_m = 0.0
        self._scoop_entry_hover_m = float(max(self._scoop_entry_hover_m, 0.0))
        # Optional: keep the IK body (typically Link6) above the bowl rim by projecting the commanded tool pose
        # through the configured IK `body_offset` (IK-body -> tool). This helps avoid Link6-rim collisions when the
        # tool tip is above the rim but the wrist dips below due to orientation.
        try:
            self._scoop_rim_height_m = float(os.getenv("RM65_SCOOP_RIM_HEIGHT_M", "0.085"))
        except Exception:
            self._scoop_rim_height_m = 0.085
        try:
            rew_cfg = getattr(env.cfg, "rewards", None)
            depth_term = getattr(rew_cfg, "scoop_depth", None) if rew_cfg is not None else None
            params = getattr(depth_term, "params", None) if depth_term is not None else None
            if isinstance(params, dict):
                self._scoop_rim_height_m = float(params.get("rim_height", self._scoop_rim_height_m))
        except Exception:
            pass
        if not math.isfinite(self._scoop_rim_height_m):
            self._scoop_rim_height_m = 0.085
        self._scoop_rim_height_m = float(max(self._scoop_rim_height_m, 0.0))

        # Rim gate margins used by lift/retain rewards (for debug metrics and trajectory alignment).
        # Prefer reading from reward params to stay in sync with the active task config.
        self._scoop_lift_margin_m = float(os.getenv("RM65_SCOOP_LIFT_MARGIN_M", "0.01"))
        self._food_lift_margin_m = float(os.getenv("RM65_FOOD_LIFT_MARGIN_M", "0.01"))
        # Sweep gate used by lift/carry rewards (latched using max sweep progress).
        self._scoop_sweep_done_gate_start = float(os.getenv("RM65_SCOOP_LIFT_SWEEP_GATE_START", "0.8"))
        self._scoop_sweep_done_gate_band = float(os.getenv("RM65_SCOOP_LIFT_SWEEP_GATE_BAND", "0.15"))
        # Particle-in-spoon gating for waypoint advancement / final success (prevents "empty spoon" solutions).
        self._wp1_advance_particle_ratio_min = float(os.getenv("RM65_WP1_ADVANCE_PARTICLE_RATIO_MIN", "0.0"))
        self._final_success_particle_ratio_min = float(os.getenv("RM65_FINAL_SUCCESS_PARTICLE_RATIO_MIN", "0.0"))
        self._particle_gate_use_yield_metric = (
            os.getenv("RM65_PARTICLE_GATE_USE_YIELD_METRIC", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        try:
            rew_cfg = getattr(env.cfg, "rewards", None)
            lift_term = getattr(rew_cfg, "scoop_lift_above_rim", None) if rew_cfg is not None else None
            lift_params = getattr(lift_term, "params", None) if lift_term is not None else None
            if isinstance(lift_params, dict):
                if "lift_margin" in lift_params:
                    self._scoop_lift_margin_m = float(lift_params["lift_margin"])
                if "sweep_gate_start" in lift_params:
                    self._scoop_sweep_done_gate_start = float(lift_params["sweep_gate_start"])
                if "sweep_gate_band" in lift_params:
                    self._scoop_sweep_done_gate_band = float(lift_params["sweep_gate_band"])
        except Exception:
            pass
        try:
            rew_cfg = getattr(env.cfg, "rewards", None)
            retain_term = getattr(rew_cfg, "food_particle_retain", None) if rew_cfg is not None else None
            retain_params = getattr(retain_term, "params", None) if retain_term is not None else None
            if isinstance(retain_params, dict) and "lift_margin" in retain_params:
                self._food_lift_margin_m = float(retain_params["lift_margin"])
        except Exception:
            pass
        if not math.isfinite(self._scoop_lift_margin_m):
            self._scoop_lift_margin_m = 0.01
        if not math.isfinite(self._food_lift_margin_m):
            self._food_lift_margin_m = 0.01
        if not math.isfinite(self._scoop_sweep_done_gate_start):
            self._scoop_sweep_done_gate_start = 0.8
        if not math.isfinite(self._scoop_sweep_done_gate_band):
            self._scoop_sweep_done_gate_band = 0.15
        if not math.isfinite(self._wp1_advance_particle_ratio_min):
            self._wp1_advance_particle_ratio_min = 0.0
        if not math.isfinite(self._final_success_particle_ratio_min):
            self._final_success_particle_ratio_min = 0.0
        self._scoop_lift_margin_m = float(max(self._scoop_lift_margin_m, 0.0))
        self._food_lift_margin_m = float(max(self._food_lift_margin_m, 0.0))
        self._scoop_sweep_done_gate_start = float(min(max(self._scoop_sweep_done_gate_start, 0.0), 1.0))
        self._scoop_sweep_done_gate_band = float(max(self._scoop_sweep_done_gate_band, 0.0))
        self._wp1_advance_particle_ratio_min = float(min(max(self._wp1_advance_particle_ratio_min, 0.0), 1.0))
        self._final_success_particle_ratio_min = float(min(max(self._final_success_particle_ratio_min, 0.0), 1.0))
        self._rim_gate_margin_m = float(max(self._scoop_lift_margin_m, self._food_lift_margin_m))
        # If enabled, once the semantic phase machine enters lift (phase>=2), clamp the commanded goal so it clears
        # the rim gate. This makes rim-gated objectives (lift/retain/carry) learnable even when lift progress is small.
        self._scoop_force_lift_goal_above_rim_gate = (
            os.getenv("RM65_SCOOP_FORCE_LIFT_GOAL_ABOVE_RIM_GATE", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )

        # Cache the spoon tip body id used by reward gates (best-effort).
        self._spoon_tip_body_idx = self.body_idx
        try:
            self._spoon_tip_body_idx = self.robot.find_bodies("spoon_tip")[0][0]
        except Exception:
            self._spoon_tip_body_idx = self.body_idx

        self._scoop_clearance_enable_link6 = (
            os.getenv("RM65_SCOOP_CLEARANCE_ENABLE_LINK6", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        try:
            self._scoop_clearance_rim_m = float(os.getenv("RM65_SCOOP_CLEARANCE_RIM_M", "0.01"))
        except Exception:
            self._scoop_clearance_rim_m = 0.01
        if not math.isfinite(self._scoop_clearance_rim_m):
            self._scoop_clearance_rim_m = 0.0
        self._scoop_clearance_rim_m = float(max(self._scoop_clearance_rim_m, 0.0))
        self._ik_body_offset_pos = None
        self._ik_body_offset_quat = None
        self._link6_body_idx = None
        self._scoop_clearance_use_actual_link6 = (
            os.getenv("RM65_SCOOP_CLEARANCE_USE_ACTUAL_LINK6", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if self._scoop_clearance_enable_link6:
            try:
                arm_cfg = getattr(getattr(env.cfg, "actions", None), "arm_action", None)
                body_name = getattr(arm_cfg, "body_name", None) if arm_cfg is not None else None
                offset_cfg = getattr(arm_cfg, "body_offset", None) if arm_cfg is not None else None
                if offset_cfg is not None and body_name is not None and str(body_name) == "Link6":
                    pos = getattr(offset_cfg, "pos", None)
                    rot = getattr(offset_cfg, "rot", None)
                    if pos is not None and rot is not None:
                        self._ik_body_offset_pos = torch.tensor(pos, device=self.device, dtype=torch.float32)
                        self._ik_body_offset_quat = torch.tensor(rot, device=self.device, dtype=torch.float32)
            except Exception:
                pass
            if self._scoop_clearance_use_actual_link6:
                try:
                    self._link6_body_idx = self.robot.find_bodies("Link6")[0][0]
                except Exception:
                    self._link6_body_idx = None
            if self.body_name not in ("spoon_tip", "spoon"):
                # Rim-clearance assumes the commanded tool point is on/near the spoon (so Link6 height is meaningful).
                self._scoop_clearance_enable_link6 = False
            elif self._scoop_clearance_use_actual_link6:
                # We can apply clearance using the *actual* Link6 pose without needing a configured IK body_offset.
                if self._link6_body_idx is None:
                    self._scoop_clearance_enable_link6 = False
                    self._scoop_clearance_use_actual_link6 = False
            else:
                # Otherwise, we need a known Link6->tool offset to project the command into Link6 space.
                if self._ik_body_offset_pos is None or self._ik_body_offset_quat is None:
                    self._scoop_clearance_enable_link6 = False
        # Max lateral distance (meters) to allow applying the semantic lead point during insert (phase 0).
        # Default ties to the phase distance gate but is capped to avoid early "down" commands.
        lead_xy_default = min(self._scoop_phase_dist_max, 0.05)
        try:
            self._scoop_lead_xy_max = float(os.getenv("RM65_SCOOP_LEAD_XY_MAX_M", str(lead_xy_default)))
        except Exception:
            self._scoop_lead_xy_max = lead_xy_default
        if not math.isfinite(self._scoop_lead_xy_max):
            self._scoop_lead_xy_max = lead_xy_default
        self._scoop_lead_xy_max = float(max(self._scoop_lead_xy_max, 0.0))
        # Optional escape hatch to avoid early-training deadlocks: allow 0->1 transition once insert progress reaches
        # a minimum value, even if the tool never gets within `scoop_phase_end_dist` of `insert_end`.
        self._scoop_phase0_min_progress = float(getattr(cfg, "scoop_phase0_min_progress", 0.0))
        # Optional escape hatch for semantic sweep/lift deadlocks: after a timeout, force the next phase so the
        # commanded goal can lift out of the bowl and downstream rewards (retain/spill) become learnable.
        self._scoop_phase1_timeout_steps = max(0, int(getattr(cfg, "scoop_phase1_timeout_steps", 0)))
        self._scoop_phase1_timeout_min_progress = float(getattr(cfg, "scoop_phase1_timeout_min_progress", 0.0))
        if not math.isfinite(self._scoop_phase1_timeout_min_progress):
            self._scoop_phase1_timeout_min_progress = 0.0
        self._scoop_phase1_timeout_min_progress = float(
            min(max(self._scoop_phase1_timeout_min_progress, 0.0), 1.0)
        )
        self._scoop_phase2_timeout_steps = max(0, int(getattr(cfg, "scoop_phase2_timeout_steps", 0)))
        self._scoop_phase2_timeout_min_progress = float(getattr(cfg, "scoop_phase2_timeout_min_progress", 0.0))
        if not math.isfinite(self._scoop_phase2_timeout_min_progress):
            self._scoop_phase2_timeout_min_progress = 0.0
        self._scoop_phase2_timeout_min_progress = float(
            min(max(self._scoop_phase2_timeout_min_progress, 0.0), 1.0)
        )
        # Optional Z-alignment gate for sweep progress updates (semantic modes). When enabled, sweep progress only
        # increases if the tool is within this (absolute) Z distance of the sweep segment. This prevents the policy
        # from "hover sweeping" above the target depth due to projection along the sweep direction.
        self._scoop_sweep_z_gate = float(getattr(cfg, "scoop_sweep_z_gate", 0.0))
        if not math.isfinite(self._scoop_sweep_z_gate):
            self._scoop_sweep_z_gate = 0.0
        self._scoop_sweep_z_gate = float(max(self._scoop_sweep_z_gate, 0.0))
        # Optional curriculum: keep the sweep Z gate loose/disabled early, then ramp up to prevent hover-sweeping.
        z_gate_start = getattr(cfg, "scoop_sweep_z_gate_start", None)
        z_gate_end = getattr(cfg, "scoop_sweep_z_gate_end", None)
        self._scoop_sweep_z_gate_start = float(z_gate_start) if z_gate_start is not None else float(self._scoop_sweep_z_gate)
        self._scoop_sweep_z_gate_end = float(z_gate_end) if z_gate_end is not None else float(self._scoop_sweep_z_gate)
        if not math.isfinite(self._scoop_sweep_z_gate_start):
            self._scoop_sweep_z_gate_start = float(self._scoop_sweep_z_gate)
        if not math.isfinite(self._scoop_sweep_z_gate_end):
            self._scoop_sweep_z_gate_end = float(self._scoop_sweep_z_gate)
        self._scoop_sweep_z_gate_start = float(max(self._scoop_sweep_z_gate_start, 0.0))
        self._scoop_sweep_z_gate_end = float(max(self._scoop_sweep_z_gate_end, 0.0))
        try:
            self._scoop_sweep_z_gate_ramp_steps = max(0, int(getattr(cfg, "scoop_sweep_z_gate_ramp_steps", 0)))
        except Exception:
            self._scoop_sweep_z_gate_ramp_steps = 0
        self._scoop_path_dist = torch.zeros(self.num_envs, device=self.device)
        # Semantic scoop decomposition (meaningful for semantic_v1/semantic path modes).
        self._scoop_insert_prog = torch.zeros(self.num_envs, device=self.device)
        self._scoop_sweep_prog = torch.zeros(self.num_envs, device=self.device)
        # Ungated geometric sweep progress (projection along the sweep segment), not forced to 1.0 on timeouts.
        # This is useful to strictly gate particle rewards on *actual* sweep motion, even if the phase machine
        # force-advances to lift.
        self._scoop_sweep_prog_raw = torch.zeros(self.num_envs, device=self.device)
        self._scoop_lift_prog = torch.zeros(self.num_envs, device=self.device)
        self._scoop_seg1_frac = torch.zeros(self.num_envs, device=self.device)
        self._scoop_seg2_frac = torch.zeros(self.num_envs, device=self.device)
        # Per-env phase step counters for semantic mode timeouts.
        self._scoop_phase_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # Scoop command gating diagnostics (useful for debugging why semantic phases stall).
        #   - fixed_goal_dist: distance from tool_pos_w to the far-field "fixed" goal used in blend mode
        #   - cmd_t: blend factor in [0,1] (0=fixed_goal, 1=path), or a proxy in fixed/path modes
        self._scoop_fixed_goal_dist = torch.zeros(self.num_envs, device=self.device)
        self._scoop_cmd_t = torch.zeros(self.num_envs, device=self.device)
        # Scripted (time-based) scoop schedule state (used by `scoop_path_mode="scripted_baseline"`).
        # We store a per-env global-step index when the scripted scoop starts; a value <0 means "not started".
        # Using the env's common_step_counter makes this robust to extra internal calls to `_set_pose_command_from_waypoints`.
        self._scoop_script_start_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._debug_waypoint = os.getenv("RM65_WP_DEBUG", "0").strip().lower() not in ("0", "false", "no", "off")
        try:
            self._debug_every = max(1, int(os.getenv("RM65_WP_DEBUG_EVERY", "300")))
        except Exception:
            self._debug_every = 300
        self._debug_counter = 0
        if self._scoop_path_mode not in (
            "line",
            "arc",
            "inout",
            "insert_out",
            "semantic_v1",
            "semantic",
            "scripted_baseline",
        ):
            self._scoop_path_mode = "line"
        if self._scoop_command_mode not in ("path", "fixed", "blend"):
            self._scoop_command_mode = "path"
        if self._scoop_path_enable:
            if self._scoop_path_mode in ("line", "inout") and self._scoop_path_length <= 0.0:
                self._scoop_path_enable = False
            if self._scoop_path_mode == "arc":
                if self._scoop_path_radius <= 0.0 or abs(self._scoop_arc_end - self._scoop_arc_start) < 1.0e-4:
                    self._scoop_path_enable = False
            if self._scoop_path_mode == "insert_out":
                if self._scoop_path_length <= 0.0 or self._scoop_insert_depth <= 0.0:
                    self._scoop_path_enable = False
            if self._scoop_path_mode in ("semantic_v1", "semantic"):
                if (
                    self._scoop_sem_sweep_length <= 0.0
                    or self._scoop_sem_entry_height <= 0.0
                    or self._scoop_sem_insert_depth <= 0.0
                ):
                    self._scoop_path_enable = False
        bowl_rot = getattr(env.cfg.scene.bowl.init_state, "rot", (1.0, 0.0, 0.0, 0.0))
        bowl_rot_w = torch.tensor(bowl_rot, device=self.device)
        x_axis = quat_apply(bowl_rot_w, torch.tensor([1.0, 0.0, 0.0], device=self.device))
        y_axis = quat_apply(bowl_rot_w, torch.tensor([0.0, 1.0, 0.0], device=self.device))
        z_axis = quat_apply(bowl_rot_w, torch.tensor([0.0, 0.0, 1.0], device=self.device))
        def _norm_axis(axis: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
            n = float(torch.linalg.norm(axis))
            if math.isfinite(n) and n > 1.0e-6:
                return axis / n
            return fallback
        self._bowl_x_axis_w = _norm_axis(x_axis, torch.tensor([1.0, 0.0, 0.0], device=self.device))
        self._bowl_y_axis_w = _norm_axis(y_axis, torch.tensor([0.0, 1.0, 0.0], device=self.device))
        self._bowl_z_axis_w = _norm_axis(z_axis, torch.tensor([0.0, 0.0, 1.0], device=self.device))
        self._scoop_dir_w = self._bowl_x_axis_w

        # waypoint-dependent tool orientations (wxyz) in the tool's local frame:
        # tool yaw -> yaw + +Y tilt -> tool yaw (applied on top of a per-env "home" tool orientation).
        tool_yaw_rad = math.radians(float(cfg.tool_yaw_deg))
        tool_frame_yaw_rad = math.radians(float(getattr(cfg, "tool_frame_yaw_deg", 0.0)))
        tool_frame_pitch_rad = math.radians(float(getattr(cfg, "tool_frame_pitch_deg", 0.0)))
        tool_frame_roll_rad = math.radians(float(getattr(cfg, "tool_frame_roll_deg", 0.0)))
        scoop_tilt_rad = math.radians(float(cfg.scoop_tilt_deg))
        yaw_half = torch.tensor(tool_yaw_rad / 2.0, device=self.device)
        tilt_half = torch.tensor(scoop_tilt_rad / 2.0, device=self.device)
        sin_yaw = torch.sin(yaw_half)
        cos_yaw = torch.cos(yaw_half)
        frame_yaw_half = torch.tensor(tool_frame_yaw_rad / 2.0, device=self.device)
        frame_pitch_half = torch.tensor(tool_frame_pitch_rad / 2.0, device=self.device)
        frame_roll_half = torch.tensor(tool_frame_roll_rad / 2.0, device=self.device)
        sin_frame = torch.sin(frame_yaw_half)
        cos_frame = torch.cos(frame_yaw_half)
        sin_pitch = torch.sin(frame_pitch_half)
        cos_pitch = torch.cos(frame_pitch_half)
        sin_roll = torch.sin(frame_roll_half)
        cos_roll = torch.cos(frame_roll_half)
        sin_tilt = torch.sin(tilt_half)
        cos_tilt = torch.cos(tilt_half)
        zero = torch.zeros_like(cos_yaw)
        q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=cos_yaw.dtype)
        q_tool_yaw = torch.stack([cos_yaw, zero, zero, sin_yaw])
        q_tool_frame_yaw = torch.stack([cos_frame, zero, zero, sin_frame])
        q_tool_frame_pitch = torch.stack([cos_pitch, zero, sin_pitch, zero])
        q_tool_frame_roll = torch.stack([cos_roll, sin_roll, zero, zero])
        q_tilt_y = torch.stack([cos_tilt, zero, sin_tilt, zero])
        q_tool_yaw_tilt = quat_mul(q_tool_yaw, q_tilt_y)
        self._tool_yaw_quat_local = q_tool_yaw
        self._tool_frame_quat_local = q_id
        self._wp_tool_quat_local = torch.stack([q_tool_yaw, q_tool_yaw_tilt, q_tool_yaw], dim=0)
        if any(
            float(getattr(cfg, name, 0.0)) != 0.0
            for name in ("tool_frame_yaw_deg", "tool_frame_pitch_deg", "tool_frame_roll_deg")
        ):
            frame_quat = quat_mul(q_tool_frame_yaw, quat_mul(q_tool_frame_pitch, q_tool_frame_roll))
            if frame_quat.dim() == 1:
                frame_quat = frame_quat.unsqueeze(0).expand_as(self._wp_tool_quat_local)
            self._tool_frame_quat_local = frame_quat[0].clone()
            self._wp_tool_quat_local = quat_mul(frame_quat, self._wp_tool_quat_local)
        self._last_wp = self._wp_tool_quat_local.shape[0] - 1
        self._use_world_orientation = bool(getattr(cfg, "use_world_orientation", False))
        # Cache the current tool orientation as "home" to reduce wrist twist (ignored when use_world_orientation=True).
        self._home_tool_quat_w = self.robot.data.body_quat_w[:, self.body_idx].clone()

        # Optional per-segment tilt profile for semantic scooping (deg about +Y).
        # Defaults to "off" unless any profile value is provided.
        self._scoop_tilt_entry_deg = getattr(cfg, "scoop_tilt_entry_deg", None)
        self._scoop_tilt_insert_deg = getattr(cfg, "scoop_tilt_insert_deg", None)
        self._scoop_tilt_sweep_deg = getattr(cfg, "scoop_tilt_sweep_deg", None)
        self._scoop_tilt_lift_deg = getattr(cfg, "scoop_tilt_lift_deg", None)
        self._use_semantic_tilt_profile = any(
            v is not None
            for v in (
                self._scoop_tilt_entry_deg,
                self._scoop_tilt_insert_deg,
                self._scoop_tilt_sweep_deg,
                self._scoop_tilt_lift_deg,
            )
        )

        lock_idx = cfg.lock_waypoint_idx
        if lock_idx is not None:
            try:
                lock_idx = int(lock_idx)
            except Exception:
                lock_idx = None
        if lock_idx is not None and lock_idx < 0:
            lock_idx = None
        if lock_idx is not None:
            lock_idx = max(0, min(lock_idx, self._last_wp))
        self._lock_waypoint_idx = lock_idx
        if self._lock_waypoint_idx is not None:
            self.waypoint_idx[:] = self._lock_waypoint_idx

        # ---- threshold annealing setup ----
        pos_start = cfg.pos_threshold_start if cfg.pos_threshold_start is not None else cfg.pos_threshold
        pos_end = cfg.pos_threshold_end if cfg.pos_threshold_end is not None else cfg.pos_threshold
        ori_start = cfg.ori_threshold_start if cfg.ori_threshold_start is not None else cfg.ori_threshold
        ori_end = cfg.ori_threshold_end if cfg.ori_threshold_end is not None else cfg.ori_threshold
        hold_start = cfg.hold_steps_start if cfg.hold_steps_start is not None else cfg.hold_steps
        hold_end = cfg.hold_steps_end if cfg.hold_steps_end is not None else cfg.hold_steps
        self._anneal_steps = int(cfg.anneal_steps) if cfg.anneal_steps is not None else 0

        self._pos_threshold_start = torch.tensor(float(pos_start), device=self.device)
        self._pos_threshold_end = torch.tensor(float(pos_end), device=self.device)
        self._ori_threshold_start = torch.tensor(float(ori_start), device=self.device)
        self._ori_threshold_end = torch.tensor(float(ori_end), device=self.device)
        self._hold_steps_start = torch.tensor(float(hold_start), device=self.device)
        self._hold_steps_end = torch.tensor(float(hold_end), device=self.device)

        # One-time debug dump of critical parameters to help catch unit/body issues.
        mesh_tip_dbg = self._mesh_tip_offset_tool.tolist() if self._mesh_tip_offset_tool is not None else None
        print(
            "[WaypointPoseCommand] body_name="
            f"{cfg.body_name}, pos_threshold={cfg.pos_threshold}, "
            f"ori_threshold={cfg.ori_threshold}, hold_steps={cfg.hold_steps}, "
            f"tool_yaw_deg={cfg.tool_yaw_deg}, tool_frame_yaw_deg={getattr(cfg, 'tool_frame_yaw_deg', 0.0)}, "
            f"tool_frame_pitch_deg={getattr(cfg, 'tool_frame_pitch_deg', 0.0)}, "
            f"tool_frame_roll_deg={getattr(cfg, 'tool_frame_roll_deg', 0.0)}, "
            f"scoop_tilt_deg={cfg.scoop_tilt_deg}, "
            f"spoon_offset_pos(m)={self._spoon_offset_pos.tolist()}, "
            f"spoon_offset_quat(wxyz)={self._spoon_offset_quat.tolist()}, "
            f"mesh_tip_offset_tool(m)={mesh_tip_dbg}",
            flush=True,
        )

        # metrics (for logging / debugging)
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["waypoint_idx"] = torch.zeros(self.num_envs, device=self.device)
        # action/motion sanity metrics (per-episode running mean; used to detect "actions not driving")
        self.metrics["action_norm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["joint_pos_delta_norm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["joint_vel_norm"] = torch.zeros(self.num_envs, device=self.device)
        # per-step pose diagnostics (snapshot values at last step before reset; logged as mean over reset envs)
        self.metrics["ee_pos_w_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ee_pos_w_y"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ee_pos_w_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["des_pos_w_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["des_pos_w_y"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["des_pos_w_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["pos_err_vec_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["pos_err_vec_y"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["pos_err_vec_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["dist_to_wp"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_dist_to_wp"] = torch.zeros(self.num_envs, device=self.device)
        # Rim-gate diagnostics (for debugging why lift_above_rim/retain stay at 0).
        self.metrics["rim_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["goal_tool_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_z_minus_rim"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_z_minus_rim_gate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["goal_tool_z_minus_rim_gate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_z_minus_rim_gate_max"] = torch.full(
            (self.num_envs,), float("-inf"), device=self.device
        )
        self.metrics["goal_tool_z_minus_rim_gate_max"] = torch.full(
            (self.num_envs,), float("-inf"), device=self.device
        )
        self.metrics["min_dist_to_wp"] = torch.full(
            (self.num_envs,), float("inf"), device=self.device
        )
        self.metrics["mean_dist_to_wp"] = torch.zeros(self.num_envs, device=self.device)
        # waypoint progression debug metrics (written into extras["log"] on episode reset)
        # NOTE: these are lightweight scalars; means in train_log are interpretable as averages across reset envs.
        self.metrics["pos_ok"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ori_ok"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["within_threshold"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_counter"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_reached"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["within_threshold_steps"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["final_hit_step"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["advance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["advance_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["advance_01_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["advance_12_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["final_reached"] = torch.zeros(self.num_envs, device=self.device)
        # mutually exclusive "why not final success?" reason flags (mean = fraction of envs in that bucket)
        self.metrics["reason_success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["reason_not_last"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["reason_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["reason_ori"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["reason_hold"] = torch.zeros(self.num_envs, device=self.device)
        # current thresholds (for logging / sanity)
        self.metrics["pos_threshold_now"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ori_threshold_now"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_steps_now"] = torch.zeros(self.num_envs, device=self.device)
        # scoop trajectory metrics
        self.metrics["scoop_progress"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_progress_delta"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_path_dist"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_fixed_goal_dist"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_cmd_t"] = torch.zeros(self.num_envs, device=self.device)
        # Semantic scoop phase progress (normalized to [0,1] per segment in semantic modes).
        self.metrics["scoop_phase"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_insert_prog"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_sweep_prog"] = torch.zeros(self.num_envs, device=self.device)
        # Ungated geometric sweep progress (for strict reward gating / diagnostics).
        self.metrics["scoop_sweep_prog_raw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_lift_prog"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_sweep_prog_max"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_sweep_prog_raw_max"] = torch.zeros(self.num_envs, device=self.device)
        # Latched sweep gate (used by lift reward; monotonic over the episode).
        self.metrics["scoop_sweep_done"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_lift_prog_max"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_seg1_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_seg2_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_progress_max"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_progress_delta_sum"] = torch.zeros(self.num_envs, device=self.device)
        # Waypoint-advance particle gates (diagnostics; see _update_command).
        self.metrics["particle_gate_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["particle_gate_wp1_ok"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["particle_gate_final_ok"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_x_dot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_y_dot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_z_dot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["tool_yaw_err"] = torch.zeros(self.num_envs, device=self.device)
        self._axis_x = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        self._axis_y = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        self._axis_z = torch.tensor([0.0, 0.0, 1.0], device=self.device)

        # initialize command from waypoint 0
        self._set_pose_command_from_waypoints()

    def _get_anneal_progress(self) -> torch.Tensor:
        if self._anneal_steps <= 0:
            return torch.tensor(1.0, device=self.device)
        step_counter = getattr(self._env, "common_step_counter", 0)
        # Treat common_step_counter as global steps; for env-interaction scaling, pass total_env_steps via runner/wrapper.
        total_steps = torch.as_tensor(step_counter, device=self.device, dtype=torch.float32)
        denom = torch.as_tensor(float(self._anneal_steps), device=self.device, dtype=torch.float32)
        return torch.clamp(total_steps / denom, 0.0, 1.0)

    def _get_global_step(self) -> int:
        try:
            return int(getattr(self._env, "common_step_counter", 0))
        except Exception:
            return 0

    def _linear_ramp(self, start: float, end: float, ramp_steps: int) -> float:
        """Linear ramp using env.common_step_counter (0..ramp_steps) -> (start..end)."""
        if ramp_steps <= 0:
            return float(end)
        step_now = self._get_global_step()
        t = min(max(float(step_now) / float(max(int(ramp_steps), 1)), 0.0), 1.0)
        return float(start + (end - start) * t)

    def _get_scoop_phase_dist_max(self) -> float:
        steps = int(getattr(self, "_scoop_phase_dist_max_ramp_steps", 0))
        if steps <= 0:
            return float(self._scoop_phase_dist_max)
        return self._linear_ramp(
            float(self._scoop_phase_dist_max_start),
            float(self._scoop_phase_dist_max_end),
            int(steps),
        )

    def _get_scoop_sweep_z_gate(self) -> float:
        steps = int(getattr(self, "_scoop_sweep_z_gate_ramp_steps", 0))
        if steps <= 0:
            return float(self._scoop_sweep_z_gate)
        return self._linear_ramp(
            float(self._scoop_sweep_z_gate_start),
            float(self._scoop_sweep_z_gate_end),
            int(steps),
        )

    def _get_current_thresholds(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self._get_anneal_progress()
        pos_thr = self._pos_threshold_start + (self._pos_threshold_end - self._pos_threshold_start) * t
        ori_thr = self._ori_threshold_start + (self._ori_threshold_end - self._ori_threshold_start) * t
        hold_steps = self._hold_steps_start + (self._hold_steps_end - self._hold_steps_start) * t
        hold_steps = torch.clamp(torch.round(hold_steps), min=1.0).to(dtype=self._hold_counter.dtype)
        return pos_thr, ori_thr, hold_steps

    def __str__(self) -> str:
        msg = "WaypointPoseCommand:\n"
        msg += f"\tWaypoints: {self._last_wp + 1}\n"
        msg += f"\tpos_threshold: {self.cfg.pos_threshold}\n"
        msg += f"\tori_threshold: {self.cfg.ori_threshold}\n"
        msg += f"\thold_steps: {self.cfg.hold_steps}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """Desired pose command in root frame. Shape is (num_envs, 7)."""
        return self.pose_command_b

    def _update_metrics(self):
        # Lazy tip-alignment calibration (see __init__ note).
        if (
            getattr(self, "_mesh_tip_align_enable", False)
            and self._mesh_tip_offset_tool is None
            and food_utils is not None
            and self.body_name in ("spoon", "spoon_tip")
        ):
            step = int(getattr(self._env, "common_step_counter", 0))
            # Try every few steps until it succeeds.
            if step - int(getattr(self, "_mesh_tip_last_try_step", -10_000)) >= 5:
                self._mesh_tip_last_try_step = step
                tool_prim_path = None
                try:
                    link_paths = getattr(getattr(self.robot, "root_physx_view", None), "link_paths", None)
                    if link_paths is not None and len(link_paths) > 0:
                        tool_prim_path = str(link_paths[0][int(self.body_idx)])
                except Exception:
                    tool_prim_path = None
                try:
                    mesh_tip_offset_tool = food_utils.compute_spoon_mesh_tip_offset(
                        env=self._env,
                        tool_body_name=self.body_name,
                        tool_prim_path=tool_prim_path,
                        prefer_name=getattr(self, "_mesh_tip_prefer_name", None),
                        tip_end=getattr(self, "_mesh_tip_end", "max"),
                        max_norm=getattr(self, "_mesh_tip_max_norm", None),
                    )
                except Exception as exc:
                    if os.getenv("RM65_DEBUG_TIP_ALIGN", "0") == "1":
                        print(f"[WaypointPoseCommand] tip-align attempt failed at step={step}: {exc}", flush=True)
                    mesh_tip_offset_tool = None
                if mesh_tip_offset_tool is not None:
                    tip_offset_tool = torch.tensor(mesh_tip_offset_tool, device=self.device, dtype=torch.float32)
                    self._mesh_tip_offset_tool = tip_offset_tool
                    tip_in_body = quat_apply(self._spoon_offset_quat.unsqueeze(0), tip_offset_tool.unsqueeze(0)).squeeze(0)
                    self._spoon_offset_pos = self._spoon_offset_pos + tip_in_body
                    if os.getenv("RM65_DEBUG_TIP_ALIGN", "0") == "1":
                        print(
                            f"[WaypointPoseCommand] tip-align applied at step={step}: mesh_tip_offset_tool(m)={mesh_tip_offset_tool}",
                            flush=True,
                        )

        # Convert command from root frame -> world, then compute tracking error for the commanded body.
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w
        self.pose_command_w[:, :3] = root_pos_w + quat_apply(root_quat_w, self.pose_command_b[:, :3])
        self.pose_command_w[:, 3:] = quat_mul(root_quat_w, self.pose_command_b[:, 3:7])

        curr_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
        curr_quat_w = self.robot.data.body_quat_w[:, self.body_idx]

        self.metrics["position_error"] = torch.norm(curr_pos_w - self.pose_command_w[:, :3], dim=-1)
        self.metrics["orientation_error"] = quat_error_magnitude(curr_quat_w, self.pose_command_w[:, 3:7])
        axis_x = self._axis_x.expand_as(curr_pos_w)
        axis_y = self._axis_y.expand_as(curr_pos_w)
        axis_z = self._axis_z.expand_as(curr_pos_w)
        curr_x = quat_apply(curr_quat_w, axis_x)
        curr_y = quat_apply(curr_quat_w, axis_y)
        curr_z = quat_apply(curr_quat_w, axis_z)
        des_x = quat_apply(self.pose_command_w[:, 3:7], axis_x)
        des_y = quat_apply(self.pose_command_w[:, 3:7], axis_y)
        des_z = quat_apply(self.pose_command_w[:, 3:7], axis_z)
        self.metrics["tool_x_dot"] = torch.sum(curr_x * des_x, dim=-1).clamp(-1.0, 1.0)
        self.metrics["tool_y_dot"] = torch.sum(curr_y * des_y, dim=-1).clamp(-1.0, 1.0)
        self.metrics["tool_z_dot"] = torch.sum(curr_z * des_z, dim=-1).clamp(-1.0, 1.0)
        # signed yaw error around the desired Z axis (radians)
        z_axis = des_z
        proj_curr = curr_x - torch.sum(curr_x * z_axis, dim=-1, keepdim=True) * z_axis
        proj_des = des_x - torch.sum(des_x * z_axis, dim=-1, keepdim=True) * z_axis
        proj_curr = proj_curr / torch.linalg.norm(proj_curr, dim=-1, keepdim=True).clamp(min=1.0e-6)
        proj_des = proj_des / torch.linalg.norm(proj_des, dim=-1, keepdim=True).clamp(min=1.0e-6)
        dot = torch.sum(proj_curr * proj_des, dim=-1).clamp(-1.0, 1.0)
        cross = torch.cross(proj_curr, proj_des, dim=-1)
        sign = torch.sum(cross * z_axis, dim=-1)
        self.metrics["tool_yaw_err"] = torch.atan2(sign, dot)
        self.metrics["waypoint_idx"] = self.waypoint_idx.float()
        # pose diagnostics (store snapshots for logging)
        pos_err_vec = self.pose_command_w[:, :3] - curr_pos_w
        self.metrics["ee_pos_w_x"][:] = curr_pos_w[:, 0]
        self.metrics["ee_pos_w_y"][:] = curr_pos_w[:, 1]
        self.metrics["ee_pos_w_z"][:] = curr_pos_w[:, 2]
        self.metrics["des_pos_w_x"][:] = self.pose_command_w[:, 0]
        self.metrics["des_pos_w_y"][:] = self.pose_command_w[:, 1]
        self.metrics["des_pos_w_z"][:] = self.pose_command_w[:, 2]
        self.metrics["pos_err_vec_x"][:] = pos_err_vec[:, 0]
        self.metrics["pos_err_vec_y"][:] = pos_err_vec[:, 1]
        self.metrics["pos_err_vec_z"][:] = pos_err_vec[:, 2]
        dist = torch.norm(pos_err_vec, dim=-1)
        self.metrics["dist_to_wp"][:] = dist
        # tool-space distance (spoon tip) for diagnosing frame/offset mismatches
        offset_w = self._spoon_offset_pos
        if offset_w.dim() == 1:
            offset_w = offset_w.unsqueeze(0)
        offset_w = offset_w.expand_as(curr_pos_w)
        curr_tool_pos_w = curr_pos_w + quat_apply(curr_quat_w, offset_w)
        goal_tool_pos_w = self.pose_command_w[:, :3] + quat_apply(self.pose_command_w[:, 3:7], offset_w)
        tool_dist = torch.norm(curr_tool_pos_w - goal_tool_pos_w, dim=-1)
        self.metrics["tool_dist_to_wp"][:] = tool_dist

        # Rim-gate diagnostics.
        # NOTE: use the same bowl pose convention as reward terms: env_origin + cfg init_state.pos.
        env_origins = getattr(getattr(self._env, "scene", None), "env_origins", None)
        if env_origins is not None:
            bowl_pos_w = torch.as_tensor(env_origins, device=self.device, dtype=curr_pos_w.dtype) + self._bowl_offset_w.to(
                dtype=curr_pos_w.dtype
            )
            rim_z = bowl_pos_w[:, 2] + float(self._scoop_rim_height_m)
            tool_z = self.robot.data.body_pos_w[:, self._spoon_tip_body_idx][:, 2].to(dtype=curr_pos_w.dtype)
            goal_tool_z = goal_tool_pos_w[:, 2].to(dtype=curr_pos_w.dtype)
            gate_z = rim_z + float(self._rim_gate_margin_m)
            dz_tool_gate = tool_z - gate_z
            dz_goal_gate = goal_tool_z - gate_z

            self.metrics["rim_z"][:] = rim_z
            self.metrics["tool_z"][:] = tool_z
            self.metrics["goal_tool_z"][:] = goal_tool_z
            self.metrics["tool_z_minus_rim"][:] = tool_z - rim_z
            self.metrics["tool_z_minus_rim_gate"][:] = dz_tool_gate
            self.metrics["goal_tool_z_minus_rim_gate"][:] = dz_goal_gate
            self.metrics["tool_z_minus_rim_gate_max"] = torch.maximum(
                self.metrics["tool_z_minus_rim_gate_max"], dz_tool_gate
            )
            self.metrics["goal_tool_z_minus_rim_gate_max"] = torch.maximum(
                self.metrics["goal_tool_z_minus_rim_gate_max"], dz_goal_gate
            )
        # running min / mean over the episode
        min_prev = self.metrics["min_dist_to_wp"]
        min_prev = torch.where(torch.isinf(min_prev), dist, min_prev)
        self.metrics["min_dist_to_wp"] = torch.minimum(min_prev, dist)
        self._dist_step_count += 1
        n_dist = self._dist_step_count.to(dtype=dist.dtype)
        self.metrics["mean_dist_to_wp"].add_((dist - self.metrics["mean_dist_to_wp"]) / n_dist)

        # ---- action/motion sanity stats (running mean over the episode) ----
        # actions: raw actions passed to env (before action-term scaling); if unavailable, default to zeros.
        if hasattr(self._env, "action_manager") and hasattr(self._env.action_manager, "action"):
            action = self._env.action_manager.action
            action_norm = torch.norm(action, dim=-1)
        else:
            action_norm = torch.zeros(self.num_envs, device=self.device)

        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel
        joint_pos_delta = joint_pos - self._prev_joint_pos
        joint_pos_delta_norm = torch.norm(joint_pos_delta, dim=-1)
        joint_vel_norm = torch.norm(joint_vel, dim=-1)
        self._prev_joint_pos.copy_(joint_pos)

        self._dbg_step_count += 1
        n = self._dbg_step_count.to(dtype=joint_pos.dtype)
        self.metrics["action_norm"].add_((action_norm - self.metrics["action_norm"]) / n)
        self.metrics["joint_pos_delta_norm"].add_((joint_pos_delta_norm - self.metrics["joint_pos_delta_norm"]) / n)
        self.metrics["joint_vel_norm"].add_((joint_vel_norm - self.metrics["joint_vel_norm"]) / n)

    def _resample_command(self, env_ids):
        # Reset per-env waypoint state.
        if self._lock_waypoint_idx is None:
            self.waypoint_idx[env_ids] = 0
        else:
            self.waypoint_idx[env_ids] = self._lock_waypoint_idx
        self.final_reached[env_ids] = False
        self._hold_counter[env_ids] = 0
        # Refresh per-env "home" tool orientation on reset to keep wrist neutral.
        self._home_tool_quat_w[env_ids] = self.robot.data.body_quat_w[env_ids, self.body_idx]
        # Reset action/motion debug state.
        self._dbg_step_count[env_ids] = 0
        self._dist_step_count[env_ids] = 0
        self._prev_joint_pos[env_ids] = self.robot.data.joint_pos[env_ids]
        self.metrics["min_dist_to_wp"][env_ids] = float("inf")
        self.metrics["mean_dist_to_wp"][env_ids] = 0.0
        self.metrics["tool_z_minus_rim_gate_max"][env_ids] = float("-inf")
        self.metrics["goal_tool_z_minus_rim_gate_max"][env_ids] = float("-inf")
        self.metrics["final_hit_step"][env_ids] = 0.0
        self.metrics["advance"][env_ids] = 0.0
        self._scoop_progress[env_ids] = 0.0
        self._scoop_progress_delta[env_ids] = 0.0
        self._scoop_phase[env_ids] = 0
        self._scoop_path_dist[env_ids] = 0.0
        self._scoop_insert_prog[env_ids] = 0.0
        self._scoop_sweep_prog[env_ids] = 0.0
        self._scoop_sweep_prog_raw[env_ids] = 0.0
        self._scoop_lift_prog[env_ids] = 0.0
        self._scoop_seg1_frac[env_ids] = 0.0
        self._scoop_seg2_frac[env_ids] = 0.0
        self._scoop_fixed_goal_dist[env_ids] = 0.0
        self._scoop_cmd_t[env_ids] = 0.0
        self._scoop_script_start_step[env_ids] = -1
        self._scoop_phase_steps[env_ids] = 0
        self.metrics["scoop_sweep_prog_max"][env_ids] = 0.0
        self.metrics["scoop_sweep_prog_raw_max"][env_ids] = 0.0
        self.metrics["scoop_sweep_done"][env_ids] = 0.0
        self.metrics["scoop_lift_prog_max"][env_ids] = 0.0
        self.metrics["particle_gate_ratio"][env_ids] = 0.0
        self.metrics["particle_gate_wp1_ok"][env_ids] = 0.0
        self.metrics["particle_gate_final_ok"][env_ids] = 0.0
        # Update desired pose for those envs.
        self._set_pose_command_from_waypoints(env_ids=env_ids)

    def _update_command(self):
        # Advance waypoint on sustained success.
        pos_thr, ori_thr, hold_steps_now = self._get_current_thresholds()
        pos_err = self.metrics["position_error"]
        ori_err = self.metrics["orientation_error"]
        if self._lock_waypoint_idx is not None:
            self.waypoint_idx[:] = self._lock_waypoint_idx
        wp_idx_before = self.waypoint_idx.clone()

        pos_ok = pos_err < pos_thr
        ori_ok = ori_err < ori_thr
        # Optional: enforce a stricter position threshold only at the final waypoint.
        # This is useful for ContactEval-style evaluations where we want the *mesh-aligned tool point*
        # to truly reach the mouth neighborhood (e.g., < 2 cm), instead of passing with a loose annealed threshold.
        final_pos_thr = getattr(self.cfg, "final_pos_threshold", None)
        if final_pos_thr is not None:
            try:
                final_pos_thr_f = float(final_pos_thr)
            except Exception:
                final_pos_thr_f = None
            if final_pos_thr_f is not None and math.isfinite(final_pos_thr_f) and final_pos_thr_f > 0.0:
                final_mask = wp_idx_before >= self._last_wp
                use_tool = bool(getattr(self.cfg, "final_use_tool_distance", True))
                dist_metric = None
                if use_tool:
                    # If we used the "current quaternion" offset trick when generating the final pose command,
                    # the command-space tool point is no longer guaranteed to equal the mouth waypoint anchor.
                    # In that case, compute the *actual* tool-point distance to the mouth target directly.
                    if bool(getattr(self.cfg, "final_offset_use_current_quat", False)):
                        env_origins = self._env.scene.env_origins
                        mouth_pos_w = env_origins + self._mouth_offset_w
                        curr_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
                        curr_quat_w = self.robot.data.body_quat_w[:, self.body_idx]
                        offset_w = self._spoon_offset_pos
                        if offset_w.dim() == 1:
                            offset_w = offset_w.unsqueeze(0)
                        offset_w = offset_w.expand_as(curr_pos_w)
                        curr_tool_pos_w = curr_pos_w + quat_apply(curr_quat_w, offset_w)
                        dist_metric = torch.linalg.vector_norm(curr_tool_pos_w - mouth_pos_w, dim=-1)
                    else:
                        dist_metric = self.metrics.get("tool_dist_to_wp", None)
                    if dist_metric is not None and not torch.is_tensor(dist_metric):
                        dist_metric = torch.as_tensor(dist_metric, device=self.device)
                if dist_metric is None or not torch.is_tensor(dist_metric):
                    dist_metric = pos_err
                pos_ok = torch.where(final_mask, dist_metric < final_pos_thr_f, pos_ok)
        within = pos_ok & ori_ok
        # IMPORTANT: for the scoop waypoint (idx==1) in semantic scoop modes, do not allow advancing to the next
        # high-level waypoint just because we're close to the *current* sub-goal. Require the semantic scoop
        # state machine to reach "done" (phase==3) so wp1 cannot be skipped in full-task runs.
        if self._lock_waypoint_idx is None and self._scoop_path_mode in ("semantic_v1", "semantic", "scripted_baseline"):
            scoop_wp = wp_idx_before == 1
            # Default behavior: require the semantic scoop phase machine to finish (phase>=3).
            phase_done = self._scoop_phase.to(dtype=torch.long) >= 3
            scoop_done = phase_done
            # Optional relaxation (paper/tuning knob):
            # Allow advancing from wp1->wp2 once the sweep gate is satisfied, even if the lift phase has not fully
            # cleared the rim gate. This prevents policies from getting stuck at wp1 when they have already swept
            # enough food into the spoon but struggle to satisfy the strict lift completion conditions.
            #
            # This is OFF by default; enable explicitly via:
            #   RM65_WP1_ADVANCE_ALLOW_SWEEP_DONE=1
            if os.getenv("RM65_WP1_ADVANCE_ALLOW_SWEEP_DONE", "0").strip().lower() not in ("0", "false", "no", "off"):
                sweep_done_metric = self.metrics.get("scoop_sweep_done", None)
                if torch.is_tensor(sweep_done_metric) and sweep_done_metric.shape == (self.num_envs,):
                    try:
                        sweep_min = float(os.getenv("RM65_WP1_ADVANCE_SWEEP_DONE_MIN", "0.90").strip() or "0.90")
                    except Exception:
                        sweep_min = 0.90
                    sweep_min = float(min(max(sweep_min, 0.0), 1.0))
                    sweep_done = sweep_done_metric.to(dtype=torch.float32) >= sweep_min
                    scoop_done = phase_done | sweep_done
            # Optional relaxation (paper/tuning knob):
            # Allow advancing from wp1->wp2 once the semantic scoop has made sufficient progress, even if the
            # phase machine has not reached "done" (phase>=3). This is useful when contacts/IK noise prevent
            # the strict phase completion condition from ever triggering, causing policies to get stuck at wp1.
            #
            # This is OFF by default; enable explicitly via:
            #   RM65_WP1_ADVANCE_ALLOW_SCOOP_PROGRESS=1
            if os.getenv("RM65_WP1_ADVANCE_ALLOW_SCOOP_PROGRESS", "0").strip().lower() not in ("0", "false", "no", "off"):
                prog_metric = self.metrics.get("scoop_progress_max", None)
                if torch.is_tensor(prog_metric) and prog_metric.shape == (self.num_envs,):
                    try:
                        prog_min = float(os.getenv("RM65_WP1_ADVANCE_SCOOP_PROGRESS_MIN", "0.85").strip() or "0.85")
                    except Exception:
                        prog_min = 0.85
                    prog_min = float(min(max(prog_min, 0.0), 1.0))
                    prog_done = prog_metric.to(dtype=torch.float32) >= prog_min
                    scoop_done = scoop_done | prog_done
            within = within & (~scoop_wp | scoop_done)

        # Optional particle-in-spoon gates for advancing from wp1->wp2 and/or counting final success at wp2.
        # This prevents the common local optimum where the policy reaches wp2 quickly with an empty spoon.
        if (
            self._lock_waypoint_idx is None
            and (self._wp1_advance_particle_ratio_min > 0.0 or self._final_success_particle_ratio_min > 0.0)
        ):
            particle_ratio = None
            if self._particle_gate_use_yield_metric:
                particle_ratio = self.metrics.get("scoop_yield_end", None)
                if (not torch.is_tensor(particle_ratio)) or particle_ratio.shape != (self.num_envs,):
                    particle_ratio = None
                else:
                    particle_ratio = particle_ratio.to(dtype=torch.float32).clamp(0.0, 1.0)

            if particle_ratio is None:
                particle_ratio = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
                try:
                    cfg = getattr(self._env, "cfg", None)
                    food_enable = bool(getattr(cfg, "_food_enable", False)) if cfg is not None else False
                    if food_enable and food_utils is not None:
                        particle_ratio = food_utils.food_particle_in_spoon_ratio_scaled(
                            env=self._env,
                            bowl_name="bowl",
                            tool_body_name="spoon_tip",
                            particle_count=int(getattr(cfg, "_food_particle_count", 0)),
                            spoon_box=getattr(cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03)),
                            bowl_radius=float(getattr(cfg, "_scoop_bowl_radius", 0.06)),
                            reward_every=int(getattr(cfg, "_food_reward_every", 1)),
                            reward_norm_count=int(getattr(cfg, "_food_reward_norm_count", 0)),
                            box_scale_start=1.0,
                            box_scale_end=1.0,
                            box_scale_ramp_steps=0,
                        )
                except Exception:
                    particle_ratio = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
                particle_ratio = particle_ratio.to(dtype=torch.float32).clamp(0.0, 1.0)

            # Gate wp1->wp2 advance.
            wp1_mask = wp_idx_before == 1
            wp1_ok = particle_ratio >= float(self._wp1_advance_particle_ratio_min)
            if self._wp1_advance_particle_ratio_min > 0.0:
                within = within & (~wp1_mask | wp1_ok)

            # Gate final success at wp2.
            final_mask = wp_idx_before >= self._last_wp
            final_ok = particle_ratio >= float(self._final_success_particle_ratio_min)
            if self._final_success_particle_ratio_min > 0.0:
                within = within & (~final_mask | final_ok)

            # Debug metrics (mean over steps / reset envs).
            self.metrics["particle_gate_ratio"][:] = particle_ratio
            self.metrics["particle_gate_wp1_ok"][:] = torch.where(
                wp1_mask, wp1_ok.to(dtype=torch.float32), torch.zeros_like(particle_ratio)
            )
            self.metrics["particle_gate_final_ok"][:] = torch.where(
                final_mask, final_ok.to(dtype=torch.float32), torch.zeros_like(particle_ratio)
            )

        # compute "next" hold counter (includes current step)
        hold_next = torch.where(within, self._hold_counter + 1, torch.zeros_like(self._hold_counter))
        reached = hold_next >= hold_steps_now

        at_last_before = wp_idx_before >= self._last_wp
        final_hit = reached & at_last_before

        # ---- debug metrics (logged via extras at episode reset) ----
        # threshold satisfaction
        self.metrics["pos_ok"][:] = pos_ok
        self.metrics["ori_ok"][:] = ori_ok
        self.metrics["within_threshold"][:] = within
        # hold/progression
        self.metrics["hold_counter"][:] = hold_next
        self.metrics["hold_reached"][:] = reached
        self.metrics["within_threshold_steps"] += within
        # current thresholds (for logging / sanity)
        self.metrics["pos_threshold_now"][:] = pos_thr.to(dtype=self.metrics["pos_threshold_now"].dtype)
        self.metrics["ori_threshold_now"][:] = ori_thr.to(dtype=self.metrics["ori_threshold_now"].dtype)
        self.metrics["hold_steps_now"][:] = hold_steps_now.to(dtype=self.metrics["hold_steps_now"].dtype)

        # advance statistics (per-episode counts)
        advance = reached & ~at_last_before
        advance_raw = advance
        final_hit_raw = final_hit
        if self._lock_waypoint_idx is not None:
            advance = torch.zeros_like(advance)
            final_hit = torch.zeros_like(final_hit)
            at_last_before = torch.zeros_like(at_last_before)
        self.metrics["final_hit_step"][:] = final_hit.to(dtype=self.metrics["final_hit_step"].dtype)
        self.metrics["advance"][:] = advance.to(dtype=self.metrics["advance"].dtype)
        self.metrics["advance_count"] += advance
        self.metrics["advance_01_count"] += advance & (wp_idx_before == 0)
        self.metrics["advance_12_count"] += advance & (wp_idx_before == 1)

        # final success flag (per-step snapshot; mean at reset ~= success rate)
        success_final = self.final_reached | final_hit
        self.metrics["final_reached"][:] = success_final

        # mutually exclusive failure reasons (based on current waypoint + thresholds)
        reason_success = success_final
        reason_not_last = (~success_final) & (wp_idx_before < self._last_wp)
        reason_pos = (~success_final) & at_last_before & (~pos_ok)
        reason_ori = (~success_final) & at_last_before & pos_ok & (~ori_ok)
        reason_hold = (~success_final) & at_last_before & within & (~final_hit)
        self.metrics["reason_success"][:] = reason_success
        self.metrics["reason_not_last"][:] = reason_not_last
        self.metrics["reason_pos"][:] = reason_pos
        self.metrics["reason_ori"][:] = reason_ori
        self.metrics["reason_hold"][:] = reason_hold

        # ---- state update ----
        # mark final reached if holding success at last waypoint
        self.final_reached |= final_hit
        # advance non-final waypoints
        self.waypoint_idx = torch.where(advance, wp_idx_before + 1, wp_idx_before)
        self.waypoint_idx.clamp_(min=0, max=self._last_wp)

        # reset hold counter once a waypoint is considered reached (avoid runaway growth)
        self._hold_counter = torch.where(reached, torch.zeros_like(self._hold_counter), hold_next)

        # update command for next step based on updated waypoint indices
        self._set_pose_command_from_waypoints()

        # expose scoop trajectory progress for reward shaping/logging
        idx = self.waypoint_idx
        scoop_mask = idx == 1
        self.metrics["scoop_progress"][:] = torch.where(
            scoop_mask, self._scoop_progress, torch.zeros_like(self._scoop_progress)
        )
        self.metrics["scoop_progress_delta"][:] = torch.where(
            scoop_mask, self._scoop_progress_delta, torch.zeros_like(self._scoop_progress_delta)
        )
        self.metrics["scoop_path_dist"][:] = torch.where(
            scoop_mask, self._scoop_path_dist, torch.zeros_like(self._scoop_path_dist)
        )
        self.metrics["scoop_fixed_goal_dist"][:] = torch.where(
            scoop_mask, self._scoop_fixed_goal_dist, torch.zeros_like(self._scoop_fixed_goal_dist)
        )
        self.metrics["scoop_cmd_t"][:] = torch.where(
            scoop_mask, self._scoop_cmd_t, torch.zeros_like(self._scoop_cmd_t)
        )
        self.metrics["scoop_phase"][:] = torch.where(
            scoop_mask,
            self._scoop_phase.to(dtype=self.metrics["scoop_phase"].dtype),
            torch.zeros_like(self.metrics["scoop_phase"]),
        )
        self.metrics["scoop_insert_prog"][:] = torch.where(
            scoop_mask, self._scoop_insert_prog, torch.zeros_like(self._scoop_insert_prog)
        )
        self.metrics["scoop_sweep_prog"][:] = torch.where(
            scoop_mask, self._scoop_sweep_prog, torch.zeros_like(self._scoop_sweep_prog)
        )
        self.metrics["scoop_sweep_prog_raw"][:] = torch.where(
            scoop_mask, self._scoop_sweep_prog_raw, torch.zeros_like(self._scoop_sweep_prog_raw)
        )
        self.metrics["scoop_lift_prog"][:] = torch.where(
            scoop_mask, self._scoop_lift_prog, torch.zeros_like(self._scoop_lift_prog)
        )
        self.metrics["scoop_seg1_frac"][:] = torch.where(
            scoop_mask, self._scoop_seg1_frac, torch.zeros_like(self._scoop_seg1_frac)
        )
        self.metrics["scoop_seg2_frac"][:] = torch.where(
            scoop_mask, self._scoop_seg2_frac, torch.zeros_like(self._scoop_seg2_frac)
        )
        self.metrics["scoop_progress_max"] = torch.maximum(
            self.metrics["scoop_progress_max"], self.metrics["scoop_progress"]
        )
        self.metrics["scoop_sweep_prog_max"] = torch.maximum(
            self.metrics["scoop_sweep_prog_max"], self.metrics["scoop_sweep_prog"]
        )
        self.metrics["scoop_sweep_prog_raw_max"] = torch.maximum(
            self.metrics["scoop_sweep_prog_raw_max"], self.metrics["scoop_sweep_prog_raw"]
        )
        # Latched sweep gate for reward shaping (prefer ungated geometric sweep progress in semantic modes).
        sweep_prog = self.metrics["scoop_sweep_prog_raw_max"]
        if self._scoop_path_mode not in ("semantic_v1", "semantic", "scripted_baseline"):
            sweep_prog = self.metrics["scoop_progress_max"]
        start = float(self._scoop_sweep_done_gate_start)
        band = float(self._scoop_sweep_done_gate_band)
        if band <= 0.0:
            sweep_done = (sweep_prog.to(dtype=torch.float32) >= start).to(dtype=torch.float32)
        else:
            x = (sweep_prog.to(dtype=torch.float32) - start) / max(band, 1.0e-6)
            x = torch.clamp(x, 0.0, 1.0)
            sweep_done = x * x * (3.0 - 2.0 * x)
        self.metrics["scoop_sweep_done"][:] = torch.where(
            scoop_mask, sweep_done, torch.zeros_like(self.metrics["scoop_sweep_done"])
        )
        self.metrics["scoop_lift_prog_max"] = torch.maximum(
            self.metrics["scoop_lift_prog_max"], self.metrics["scoop_lift_prog"]
        )
        self.metrics["scoop_progress_delta_sum"] += self.metrics["scoop_progress_delta"]

        if self._debug_waypoint:
            self._debug_counter += 1
            if self._debug_counter % self._debug_every == 0 or torch.any(advance_raw):
                idx_cpu = self.waypoint_idx.detach().to("cpu")
                counts = torch.bincount(idx_cpu, minlength=self._last_wp + 1).tolist()
                step = int(getattr(self._env, "common_step_counter", 0))
                adv_raw = int(advance_raw.sum().item())
                adv = int(advance.sum().item())
                pos_ok = float(self.metrics["pos_ok"].mean().item())
                ori_ok = float(self.metrics["ori_ok"].mean().item())
                within = float(self.metrics["within_threshold"].mean().item())
                hold = float(self.metrics["hold_reached"].mean().item())
                scoop_prog = float(self.metrics["scoop_progress"].mean().item())
                scoop_delta = float(self.metrics["scoop_progress_delta"].mean().item())
                scoop_delta_sum = float(self.metrics["scoop_progress_delta_sum"].mean().item())
                scoop_dist = float(self.metrics["scoop_path_dist"].mean().item())
                tool_z_dot = float(self.metrics["tool_z_dot"].mean().item())
                tool_x_dot = float(self.metrics["tool_x_dot"].mean().item())
                yaw_err_deg = float(self.metrics["tool_yaw_err"].mean().item()) * 180.0 / math.pi
                ee_pos = self.robot.data.body_pos_w[:, self.body_idx]
                ee_pos = ee_pos.reshape(-1, ee_pos.shape[-1]).mean(dim=0)
                des_pos = self.pose_command_w[:, :3]
                des_pos = des_pos.reshape(-1, des_pos.shape[-1]).mean(dim=0)
                bowl_pos = self._env.scene.env_origins + self._bowl_offset_w
                bowl_pos = bowl_pos.reshape(-1, bowl_pos.shape[-1]).mean(dim=0)
                mouth_pos = self._env.scene.env_origins + self._mouth_offset_w
                mouth_pos = mouth_pos.reshape(-1, mouth_pos.shape[-1]).mean(dim=0)
                ee_pos_s = [float(x) for x in ee_pos.tolist()]
                des_pos_s = [float(x) for x in des_pos.tolist()]
                bowl_pos_s = [float(x) for x in bowl_pos.tolist()]
                mouth_pos_s = [float(x) for x in mouth_pos.tolist()]
                print(
                    "[WaypointPoseDebug] "
                    f"step={step} advance_raw={adv_raw} advance={adv} "
                    f"idx_hist={counts} pos_ok={pos_ok:.3f} ori_ok={ori_ok:.3f} "
                    f"within={within:.3f} hold={hold:.3f} "
                    f"scoop_prog={scoop_prog:.3f} scoop_delta={scoop_delta:.4f} "
                    f"scoop_delta_sum={scoop_delta_sum:.3f} scoop_dist={scoop_dist:.3f} "
                    f"tool_z_dot={tool_z_dot:.3f} tool_x_dot={tool_x_dot:.3f} "
                    f"tool_yaw_err_deg={yaw_err_deg:.1f} "
                    f"ee_pos_w={ee_pos_s} des_pos_w={des_pos_s} "
                    f"bowl_pos_w={bowl_pos_s} mouth_pos_w={mouth_pos_s}",
                    flush=True,
                )

    def _set_pose_command_from_waypoints(self, env_ids=None):
        """Compute pose_command_b for the current waypoint indices.

        Waypoints are authored in world (using env origins) as spoon tip targets, then converted into a flange command
        with spoon-offset compensation, and finally transformed into root frame (b).
        """
        if env_ids is None:
            env_ids = slice(None)

        scripted_tilt_deg = None

        env_origins = self._env.scene.env_origins
        bowl_pos_w = (env_origins + self._bowl_offset_w)[env_ids]
        mouth_pos_w = (env_origins + self._mouth_offset_w)[env_ids]

        wp_above = bowl_pos_w + self._wp_offset_above
        wp_bottom = bowl_pos_w + self._wp_offset_bottom
        wp_mouth = mouth_pos_w

        idx = self.waypoint_idx[env_ids]
        goal_pos_w = torch.where(idx[:, None] == 0, wp_above, torch.where(idx[:, None] == 1, wp_bottom, wp_mouth))
        if self._scoop_path_enable:
            tool_pos_w = self.robot.data.body_pos_w[env_ids, self.body_idx]
            # For semantic scooping, use the "entry" pose as the far-field fixed goal (stable and reachable),
            # and blend into the moving scoop-path lead point only in near-field.
            fixed_goal = wp_bottom
            if self._scoop_path_mode in ("semantic_v1", "semantic"):
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                z_axis = self._bowl_z_axis_w
                if z_axis.dim() == 1:
                    z_axis = z_axis.unsqueeze(0)
                z_axis = z_axis.expand_as(wp_bottom)
                fixed_goal = wp_bottom - scoop_dir * self._scoop_sem_entry_back + z_axis * self._scoop_sem_entry_height
            elif self._scoop_path_mode == "scripted_baseline":
                # Scripted baseline uses a time schedule, but we still want a stable far-field entry pose for
                # command blending and for scheduling the scripted start.
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                z_axis = self._bowl_z_axis_w
                if z_axis.dim() == 1:
                    z_axis = z_axis.unsqueeze(0)
                z_axis = z_axis.expand_as(wp_bottom)
                fixed_goal = wp_bottom - scoop_dir * self._scoop_sem_entry_back + z_axis * self._scoop_sem_entry_height
            cmd_mode = getattr(self, "_scoop_command_mode", "path")
            # Diagnostics for command gating/blending.
            # Note: We track these only at the scoop waypoint. For other waypoints they are zeroed.
            d_fixed = torch.linalg.norm(tool_pos_w - fixed_goal, dim=1)
            cmd_t_val = torch.zeros_like(d_fixed)

            cmd_t = None
            if cmd_mode == "blend":
                gate_dist = float(getattr(self, "_scoop_command_gate_dist", 0.25))
                band = max(float(getattr(self, "_scoop_command_gate_band", 0.10)), 1.0e-6)
                cmd_t = torch.clamp((gate_dist - d_fixed) / band, 0.0, 1.0)
                cmd_t = cmd_t * cmd_t * (3.0 - 2.0 * cmd_t)  # smoothstep
                # Latch `cmd_t` (monotonic) so we don't "unblend" back toward the far-field fixed goal when the
                # tool moves away from the entry pose during insertion. Without this, semantic insertion can stall
                # at `insert_prog≈cmd_t<1` and never reach phase1.
                prev_cmd_t = self._scoop_cmd_t[env_ids].clone()
                cmd_t = torch.maximum(prev_cmd_t, cmd_t)
                cmd_t_val = cmd_t
            elif cmd_mode == "path":
                cmd_t_val = torch.ones_like(d_fixed)

            scoop_wp = idx == 1
            self._scoop_fixed_goal_dist[env_ids] = torch.where(scoop_wp, d_fixed, torch.zeros_like(d_fixed))
            self._scoop_cmd_t[env_ids] = torch.where(scoop_wp, cmd_t_val, torch.zeros_like(cmd_t_val))
            prev = self._scoop_progress[env_ids].clone()
            progress = prev
            scoop_goal = wp_bottom
            path_dist = torch.zeros_like(prev)
            if self._scoop_path_mode in ("line", "inout"):
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                half_len = 0.5 * self._scoop_path_length
                start = wp_bottom - scoop_dir * half_len
                end = wp_bottom + scoop_dir * half_len
                d = end - start
                d_norm_sq = torch.sum(d * d, dim=1).clamp(min=1.0e-6)
                proj = torch.sum((tool_pos_w - start) * d, dim=1) / d_norm_sq
                proj = torch.clamp(proj, 0.0, 1.0)
                progress = torch.maximum(prev, proj)
                if cmd_t is not None:
                    progress = prev + (progress - prev) * cmd_t
                target_t = torch.clamp(progress + self._scoop_path_lead, 0.0, 1.0)
                scoop_goal = start + d * target_t.unsqueeze(1)
                closest = start + d * proj.unsqueeze(1)
                path_dist = torch.linalg.norm(tool_pos_w - closest, dim=1)
                if self._scoop_path_mode == "inout":
                    frac = torch.tensor(self._scoop_inout_fraction, device=self.device).clamp(0.0, 0.49)
                    t = target_t
                    entry = torch.where(frac > 0, t / frac, torch.zeros_like(t))
                    entry = torch.clamp(entry, 0.0, 1.0)
                    exit_t = torch.where(frac > 0, (t - (1.0 - frac)) / frac, torch.zeros_like(t))
                    exit_t = torch.clamp(exit_t, 0.0, 1.0)
                    z_offset = self._scoop_inout_height * (1.0 - entry)
                    z_offset = torch.where(t > 1.0 - frac, self._scoop_inout_height * exit_t, z_offset)
                    z_axis = self._bowl_z_axis_w.unsqueeze(0).expand_as(scoop_goal)
                    scoop_goal = scoop_goal + z_axis * z_offset.unsqueeze(1)
            elif self._scoop_path_mode == "arc":
                center = wp_bottom
                x_axis = self._bowl_x_axis_w.unsqueeze(0).expand_as(center)
                y_axis = self._bowl_y_axis_w.unsqueeze(0).expand_as(center)
                rel = tool_pos_w - center
                x = torch.sum(rel * x_axis, dim=1)
                y = torch.sum(rel * y_axis, dim=1)
                theta = torch.atan2(y, x)
                sweep = self._scoop_arc_end - self._scoop_arc_start
                if abs(sweep) < 1.0e-6:
                    sweep = 1.0e-6
                proj = (theta - self._scoop_arc_start) / sweep
                proj = torch.clamp(proj, 0.0, 1.0)
                progress = torch.maximum(prev, proj)
                if cmd_t is not None:
                    progress = prev + (progress - prev) * cmd_t
                target_t = torch.clamp(progress + self._scoop_path_lead, 0.0, 1.0)
                theta_t = self._scoop_arc_start + target_t * sweep
                cos_t = torch.cos(theta_t)
                sin_t = torch.sin(theta_t)
                scoop_goal = center + self._scoop_path_radius * (x_axis * cos_t.unsqueeze(1) + y_axis * sin_t.unsqueeze(1))
                theta_c = self._scoop_arc_start + proj * sweep
                cos_c = torch.cos(theta_c)
                sin_c = torch.sin(theta_c)
                closest = center + self._scoop_path_radius * (x_axis * cos_c.unsqueeze(1) + y_axis * sin_c.unsqueeze(1))
                path_dist = torch.linalg.norm(tool_pos_w - closest, dim=1)
            elif self._scoop_path_mode == "insert_out":
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                z_axis = self._bowl_z_axis_w.unsqueeze(0).expand_as(wp_bottom)
                half_len = 0.5 * self._scoop_path_length
                sweep_start = wp_bottom - scoop_dir * half_len
                sweep_end = wp_bottom + scoop_dir * half_len
                entry_start = sweep_start - scoop_dir * self._scoop_insert_depth + z_axis * self._scoop_insert_drop
                entry_end = sweep_start
                seg1 = entry_end - entry_start
                seg2 = sweep_end - entry_end
                seg1_len_sq = torch.sum(seg1 * seg1, dim=1).clamp(min=1.0e-6)
                seg2_len_sq = torch.sum(seg2 * seg2, dim=1).clamp(min=1.0e-6)
                seg1_len = torch.sqrt(seg1_len_sq)
                seg2_len = torch.sqrt(seg2_len_sq)
                total_len = torch.clamp(seg1_len + seg2_len, min=1.0e-6)

                t1 = torch.sum((tool_pos_w - entry_start) * seg1, dim=1) / seg1_len_sq
                t1 = torch.clamp(t1, 0.0, 1.0)
                proj1 = entry_start + seg1 * t1.unsqueeze(1)
                dist1 = torch.linalg.norm(tool_pos_w - proj1, dim=1)

                t2 = torch.sum((tool_pos_w - entry_end) * seg2, dim=1) / seg2_len_sq
                t2 = torch.clamp(t2, 0.0, 1.0)
                proj2 = entry_end + seg2 * t2.unsqueeze(1)
                dist2 = torch.linalg.norm(tool_pos_w - proj2, dim=1)

                use_seg1 = dist1 <= dist2
                prog1 = (t1 * seg1_len) / total_len
                prog2 = (seg1_len + t2 * seg2_len) / total_len
                progress = torch.maximum(prev, torch.where(use_seg1, prog1, prog2))
                if cmd_t is not None:
                    progress = prev + (progress - prev) * cmd_t
                path_dist = torch.minimum(dist1, dist2)

                target_s = torch.clamp(progress + self._scoop_path_lead, 0.0, 1.0)
                target_len = target_s * total_len
                t_seg1 = torch.clamp(target_len / seg1_len, 0.0, 1.0)
                t_seg2 = torch.clamp((target_len - seg1_len) / seg2_len, 0.0, 1.0)
                goal_seg1 = entry_start + seg1 * t_seg1.unsqueeze(1)
                goal_seg2 = entry_end + seg2 * t_seg2.unsqueeze(1)
                scoop_goal = torch.where((target_len <= seg1_len).unsqueeze(1), goal_seg1, goal_seg2)
            elif self._scoop_path_mode == "scripted_baseline":
                # Scripted bowl-frame keypoint baseline (time-scheduled command, but progress/phase still computed from
                # actual tool tracking for rewards/termination).
                #
                # Unlike the legacy baseline (hard-coded keypoints around the bowl origin), we align the scripted
                # keypoints with:
                #   - the configured WP1 offsets (`wp_bottom` includes bowl-frame XY nudges for the current spoon), and
                #   - the particle Z distribution (auto-calibration) so the insert segment actually enters the food.
                #
                # Segment durations (seconds) match the scripted evaluation baseline:
                #   entry->insert: 0.6, insert->sweep: 0.6, sweep->lift: 1.4 (then hold at lift pose)
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                z_axis = self._bowl_z_axis_w.unsqueeze(0).expand_as(wp_bottom)

                entry_height = self._scoop_sem_entry_height
                insert_depth = self._scoop_sem_insert_depth
                lift_height = self._scoop_sem_lift_height
                wp_bottom_sem = wp_bottom
                if self._scoop_auto_calibrate and food_utils is not None:
                    stats = food_utils.food_particle_z_stats(
                        env=self._env,
                        bowl_name=self._scoop_auto_bowl_name,
                        stats_every=self._scoop_auto_calib_every,
                    )
                    stats = stats[env_ids]
                    z_min = stats[:, 0]
                    z_mean = stats[:, 1]
                    z_max = stats[:, 2]
                    valid = torch.isfinite(z_mean)
                    n = wp_bottom.shape[0]
                    entry_height_t = torch.full((n,), entry_height, device=self.device, dtype=wp_bottom.dtype)
                    insert_depth_t = torch.full((n,), insert_depth, device=self.device, dtype=wp_bottom.dtype)
                    lift_height_t = torch.full((n,), lift_height, device=self.device, dtype=wp_bottom.dtype)
                    if valid.any():
                        target_z = torch.clamp(z_mean, z_min, z_max)
                        entry_height_t = torch.where(
                            valid,
                            torch.clamp(z_max + self._scoop_auto_entry_margin - target_z, min=0.01),
                            entry_height_t,
                        )
                        insert_depth_t = torch.where(
                            valid,
                            torch.clamp(
                                target_z - (z_min + self._scoop_auto_insert_margin),
                                min=self._scoop_auto_min_insert,
                                max=self._scoop_auto_max_insert,
                            ),
                            insert_depth_t,
                        )
                        insert_end_z = target_z - insert_depth_t
                        lift_target_z = z_max + self._scoop_auto_lift_margin

                        # Align the scripted lift target with rim-gated objectives (same logic as semantic_v1):
                        # keep the hold pose above rim + lift margins so retain/spill rewards can activate.
                        req_margin = 0.0
                        try:
                            req_margin = max(
                                float(os.getenv("RM65_SCOOP_LIFT_MARGIN_M", "0.01")),
                                float(os.getenv("RM65_FOOD_LIFT_MARGIN_M", "0.01")),
                            )
                        except Exception:
                            req_margin = 0.01
                        if not math.isfinite(req_margin):
                            req_margin = 0.01
                        req_margin = float(max(req_margin, 0.0))

                        try:
                            extra = float(os.getenv("RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M", "0.02"))
                        except Exception:
                            extra = 0.02
                        if not math.isfinite(extra):
                            extra = 0.0
                        extra = float(max(extra, 0.0))

                        rim_h = float(getattr(self, "_scoop_rim_height_m", 0.085))
                        if not math.isfinite(rim_h):
                            rim_h = 0.085
                        rim_h = float(max(rim_h, 0.0))

                        min_lift_target_z = torch.full_like(lift_target_z, rim_h + req_margin + extra)
                        lift_target_z = torch.maximum(lift_target_z, min_lift_target_z)
                        lift_height_t = torch.where(
                            valid,
                            torch.clamp(lift_target_z - insert_end_z, min=0.01),
                            lift_height_t,
                        )
                        wp_bottom_sem = wp_bottom.clone()
                        wp_bottom_sem[valid, 2] = bowl_pos_w[:, 2][valid] + target_z[valid] + float(self._scoop_auto_z_offset_m)
                    entry_height = entry_height_t
                    insert_depth = insert_depth_t
                    lift_height = lift_height_t

                if not torch.is_tensor(entry_height):
                    entry_height = torch.full((wp_bottom.shape[0],), entry_height, device=self.device)
                if not torch.is_tensor(insert_depth):
                    insert_depth = torch.full((wp_bottom.shape[0],), insert_depth, device=self.device)
                if not torch.is_tensor(lift_height):
                    lift_height = torch.full((wp_bottom.shape[0],), lift_height, device=self.device)

                entry_start = (
                    wp_bottom_sem
                    - scoop_dir * self._scoop_sem_entry_back
                    + z_axis * entry_height.unsqueeze(1)
                )
                insert_end = (
                    wp_bottom_sem
                    - scoop_dir * self._scoop_sem_entry_back
                    - z_axis * insert_depth.unsqueeze(1)
                )
                sweep_end = insert_end + scoop_dir * self._scoop_sem_sweep_length
                # Ensure the scripted hold pose can satisfy rim-gated rewards with a small buffer.
                try:
                    extra = float(os.getenv("RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M", "0.02"))
                except Exception:
                    extra = 0.02
                if not math.isfinite(extra):
                    extra = 0.0
                extra = float(max(extra, 0.0))
                required_world_z = bowl_pos_w[:, 2] + float(self._scoop_rim_height_m + self._rim_gate_margin_m + extra)
                z_axis_z = z_axis[:, 2].to(dtype=lift_height.dtype).clamp(min=1.0e-6)
                min_lift_h = ((required_world_z - sweep_end[:, 2]) / z_axis_z).to(dtype=lift_height.dtype)
                min_lift_h = torch.clamp(min_lift_h, min=0.01)
                lift_height = torch.maximum(lift_height, min_lift_h)
                lift_end = sweep_end + z_axis * lift_height.unsqueeze(1) - scoop_dir * self._scoop_sem_exit_back

                seg1 = insert_end - entry_start
                seg2 = sweep_end - insert_end
                seg3 = lift_end - sweep_end
                seg1_len_sq = torch.sum(seg1 * seg1, dim=1).clamp(min=1.0e-6)
                seg2_len_sq = torch.sum(seg2 * seg2, dim=1).clamp(min=1.0e-6)
                seg3_len_sq = torch.sum(seg3 * seg3, dim=1).clamp(min=1.0e-6)
                seg1_len = torch.sqrt(seg1_len_sq)
                seg2_len = torch.sqrt(seg2_len_sq)
                seg3_len = torch.sqrt(seg3_len_sq)
                total_len = torch.clamp(seg1_len + seg2_len + seg3_len, min=1.0e-6)

                t1 = torch.sum((tool_pos_w - entry_start) * seg1, dim=1) / seg1_len_sq
                t1 = torch.clamp(t1, 0.0, 1.0)
                proj1 = entry_start + seg1 * t1.unsqueeze(1)
                dist1 = torch.linalg.norm(tool_pos_w - proj1, dim=1)
                dist1_xy = torch.linalg.norm(tool_pos_w[:, :2] - proj1[:, :2], dim=1)

                t2 = torch.sum((tool_pos_w - insert_end) * seg2, dim=1) / seg2_len_sq
                t2 = torch.clamp(t2, 0.0, 1.0)
                proj2 = insert_end + seg2 * t2.unsqueeze(1)
                dist2 = torch.linalg.norm(tool_pos_w - proj2, dim=1)
                z_gate = float(self._get_scoop_sweep_z_gate())
                if z_gate > 0.0:
                    z_err2 = torch.abs(tool_pos_w[:, 2] - proj2[:, 2])
                    z_ok2 = z_err2 <= z_gate
                else:
                    z_ok2 = torch.ones_like(dist2, dtype=torch.bool)

                t3 = torch.sum((tool_pos_w - sweep_end) * seg3, dim=1) / seg3_len_sq
                t3 = torch.clamp(t3, 0.0, 1.0)
                proj3 = sweep_end + seg3 * t3.unsqueeze(1)
                dist3 = torch.linalg.norm(tool_pos_w - proj3, dim=1)

                # -------------------------
                # Phase state machine (no skipping):
                #   0: insert (entry_start -> insert_end)
                #   1: sweep  (insert_end  -> sweep_end)
                #   2: lift   (sweep_end   -> lift_end)
                #   3: done
                # -------------------------
                phase = self._scoop_phase[env_ids].clone()
                insert_prog = self._scoop_insert_prog[env_ids].clone()
                sweep_prog = self._scoop_sweep_prog[env_ids].clone()
                sweep_prog_raw = self._scoop_sweep_prog_raw[env_ids].clone()
                lift_prog = self._scoop_lift_prog[env_ids].clone()
                phase_steps = self._scoop_phase_steps[env_ids].clone()
                scoop_wp = idx == 1

                # Reset phase state when not at the scoop waypoint.
                phase = torch.where(scoop_wp, phase, torch.zeros_like(phase))
                insert_prog = torch.where(scoop_wp, insert_prog, torch.zeros_like(insert_prog))
                sweep_prog = torch.where(scoop_wp, sweep_prog, torch.zeros_like(sweep_prog))
                sweep_prog_raw = torch.where(scoop_wp, sweep_prog_raw, torch.zeros_like(sweep_prog_raw))
                lift_prog = torch.where(scoop_wp, lift_prog, torch.zeros_like(lift_prog))
                phase_steps = torch.where(scoop_wp, phase_steps, torch.zeros_like(phase_steps))
                phase_start = phase.clone()

                # Segment fractions (for logging / diagnostics).
                seg1_frac = (seg1_len / total_len).clamp(0.0, 1.0)
                seg2_frac = ((seg1_len + seg2_len) / total_len).clamp(0.0, 1.0)

                # Update progress only when close to the active segment (prevents jump-to-lift exploits).
                dist_max = float(self._get_scoop_phase_dist_max())
                end_dist = float(self._scoop_phase_end_dist)
                end_prog = float(self._scoop_phase_end_progress)
                end1_dist = torch.linalg.norm(tool_pos_w - insert_end, dim=1)
                end2_dist = torch.linalg.norm(tool_pos_w - sweep_end, dim=1)
                end3_dist = torch.linalg.norm(tool_pos_w - lift_end, dim=1)
                insert_z_tol = float(getattr(self, "_scoop_insert_z_tol", 0.0))
                if insert_z_tol > 0.0:
                    z_err0 = torch.abs(torch.sum((tool_pos_w - insert_end) * z_axis, dim=1))
                    z_ok0 = z_err0 <= insert_z_tol
                else:
                    z_ok0 = torch.ones_like(end1_dist, dtype=torch.bool)

                # Insert phase (0)
                in0 = (phase == 0) & scoop_wp
                cand1 = t1
                if cmd_t is not None:
                    cand1 = insert_prog + (cand1 - insert_prog) * cmd_t
                cand1 = torch.clamp(cand1, 0.0, 1.0)
                if dist_max > 0.0:
                    cand1 = torch.where(dist1 <= dist_max, cand1, insert_prog)
                # If we are still far from lateral alignment, do not allow phase0 progress to start.
                # This keeps the commanded goal in an "entry hover" pose and avoids driving the wrist/link into the rim
                # while trying to insert from an offset XY.
                if self._scoop_lead_nearfield_only and self._scoop_lead_xy_max > 0.0:
                    # Only gate the *start* of insertion on XY alignment. Once phase0 progress has begun, allow it to
                    # continue even if XY drifts slightly (prevents deadlocks from threshold-chatter).
                    start_gate = insert_prog <= 1.0e-3
                    cand1 = torch.where(start_gate & (dist1_xy > self._scoop_lead_xy_max), insert_prog, cand1)
                insert_prog = torch.where(in0, torch.maximum(insert_prog, cand1), insert_prog)
                done0_by_t = in0 & (t1 >= end_prog)
                if dist_max > 0.0:
                    done0_by_t = done0_by_t & (dist1 <= dist_max)
                if self._scoop_lead_nearfield_only and self._scoop_lead_xy_max > 0.0:
                    done0_by_t = done0_by_t & (dist1_xy <= self._scoop_lead_xy_max)
                phase0_min_t = float(getattr(self, "_scoop_phase0_min_progress", 0.0))
                if phase0_min_t > 0.0:
                    done0 = in0 & ((end1_dist <= end_dist) | done0_by_t | (insert_prog >= phase0_min_t))
                else:
                    done0 = in0 & ((end1_dist <= end_dist) | done0_by_t)
                done0 = done0 & z_ok0
                insert_prog = torch.where(done0, torch.ones_like(insert_prog), insert_prog)
                phase = torch.where(done0, torch.ones_like(phase), phase)

                # Sweep phase (1)
                in1 = (phase == 1) & scoop_wp
                cand2 = t2
                # Track ungated geometric sweep progress for strict reward gating and diagnostics.
                sweep_prog_raw = torch.where(in1, torch.maximum(sweep_prog_raw, t2), sweep_prog_raw)
                if cmd_t is not None:
                    cand2 = sweep_prog + (cand2 - sweep_prog) * cmd_t
                cand2 = torch.clamp(cand2, 0.0, 1.0)
                if dist_max > 0.0:
                    cand2 = torch.where((dist2 <= dist_max) & z_ok2, cand2, sweep_prog)
                elif z_gate > 0.0:
                    cand2 = torch.where(z_ok2, cand2, sweep_prog)
                sweep_prog = torch.where(in1, torch.maximum(sweep_prog, cand2), sweep_prog)
                done1_by_t = in1 & (t2 >= end_prog)
                if dist_max > 0.0:
                    done1_by_t = done1_by_t & (dist2 <= dist_max)
                done1 = in1 & (end2_dist <= end_dist)
                if z_gate > 0.0:
                    done1 = done1 & z_ok2
                    done1_by_t = done1_by_t & z_ok2
                done1 = done1 | done1_by_t
                if self._scoop_phase1_timeout_steps > 0:
                    done1_timeout = in1 & (phase_steps >= int(self._scoop_phase1_timeout_steps))
                    if self._scoop_phase1_timeout_min_progress > 0.0:
                        done1_timeout = done1_timeout & (
                            sweep_prog.to(dtype=torch.float32) >= float(self._scoop_phase1_timeout_min_progress)
                        )
                    done1 = done1 | done1_timeout
                sweep_prog = torch.where(done1, torch.ones_like(sweep_prog), sweep_prog)
                phase = torch.where(done1, torch.full_like(phase, 2), phase)

                # Lift phase (2)
                in2 = (phase == 2) & scoop_wp
                cand3 = t3
                if cmd_t is not None:
                    cand3 = lift_prog + (cand3 - lift_prog) * cmd_t
                cand3 = torch.clamp(cand3, 0.0, 1.0)
                if dist_max > 0.0:
                    cand3 = torch.where(dist3 <= dist_max, cand3, lift_prog)
                lift_prog = torch.where(in2, torch.maximum(lift_prog, cand3), lift_prog)
                done2_by_t = in2 & (t3 >= end_prog)
                if dist_max > 0.0:
                    done2_by_t = done2_by_t & (dist3 <= dist_max)
                done2 = in2 & (end3_dist <= end_dist)
                done2 = done2 | done2_by_t
                # Do not allow completing the lift phase unless the *actual tool* clears the rim gate.
                # This aligns the semantic phase machine with rim-gated rewards (lift_above_rim/retain).
                rim_z = bowl_pos_w[:, 2] + float(self._scoop_rim_height_m)
                gate_z = rim_z + float(self._rim_gate_margin_m)
                rim_ok = tool_pos_w[:, 2] > gate_z
                done2 = done2 & rim_ok
                if self._scoop_phase2_timeout_steps > 0:
                    done2_timeout = in2 & (phase_steps >= int(self._scoop_phase2_timeout_steps))
                    if self._scoop_phase2_timeout_min_progress > 0.0:
                        done2_timeout = done2_timeout & (
                            lift_prog.to(dtype=torch.float32) >= float(self._scoop_phase2_timeout_min_progress)
                        )
                    # Timeout may advance to "done" only if the rim gate is satisfied.
                    done2 = done2 | (done2_timeout & rim_ok)
                lift_prog = torch.where(done2, torch.ones_like(lift_prog), lift_prog)
                phase = torch.where(done2, torch.full_like(phase, 3), phase)

                # Enforce segment-completion invariants for subsequent phases.
                insert_prog = torch.where(phase >= 1, torch.ones_like(insert_prog), insert_prog)
                sweep_prog = torch.where(phase < 1, torch.zeros_like(sweep_prog), sweep_prog)
                sweep_prog = torch.where(phase >= 2, torch.ones_like(sweep_prog), sweep_prog)
                lift_prog = torch.where(phase < 2, torch.zeros_like(lift_prog), lift_prog)
                lift_prog = torch.where(phase >= 3, torch.ones_like(lift_prog), lift_prog)

                # Overall progress along the 3-segment trajectory (monotonic, no skipping).
                progress = (insert_prog * seg1_len + sweep_prog * seg2_len + lift_prog * seg3_len) / total_len
                progress = torch.clamp(progress, 0.0, 1.0)

                # Active-segment distance (for shaping / termination).
                path_dist = torch.where(phase == 0, dist1, torch.where(phase == 1, dist2, dist3))

                # ---- scripted goal generation (time-based) ----
                step_now = int(getattr(self._env, "common_step_counter", 0))
                step_dt = float(getattr(self._env, "step_dt", 0.03333333333333333))
                if not (step_dt > 0.0):
                    step_dt = 0.03333333333333333
                seg0_steps = max(1, int(round(0.6 / step_dt)))
                seg1_steps = max(1, int(round(0.6 / step_dt)))
                seg2_steps = max(1, int(round(1.4 / step_dt)))
                s0 = int(seg0_steps)
                s1 = int(seg0_steps + seg1_steps)

                start_step = self._scoop_script_start_step[env_ids].clone()
                start_step = torch.where(scoop_wp, start_step, torch.full_like(start_step, -1))
                now_t = torch.full_like(start_step, int(step_now))
                gate_dist = float(getattr(self, "_scoop_command_gate_dist", 0.25))
                start_now = scoop_wp & (start_step < 0) & (d_fixed <= gate_dist)
                start_step = torch.where(start_now, now_t, start_step)
                self._scoop_script_start_step[env_ids] = start_step

                elapsed = torch.where(start_step >= 0, now_t - start_step, torch.zeros_like(start_step))
                elapsed_f = elapsed.to(dtype=wp_bottom.dtype)

                in_seg0 = elapsed < s0
                in_seg1 = (elapsed >= s0) & (elapsed < s1)
                in_seg2 = elapsed >= s1

                tau = torch.zeros_like(elapsed_f)
                tau = torch.where(in_seg0, elapsed_f / float(s0), tau)
                tau = torch.where(in_seg1, (elapsed_f - float(s0)) / float(max(seg1_steps, 1)), tau)
                tau = torch.where(in_seg2, (elapsed_f - float(s1)) / float(max(seg2_steps, 1)), tau)
                tau = torch.clamp(tau, 0.0, 1.0)

                pos0 = torch.where(
                    in_seg0.unsqueeze(1),
                    entry_start,
                    torch.where(in_seg1.unsqueeze(1), insert_end, sweep_end),
                )
                pos1 = torch.where(
                    in_seg0.unsqueeze(1),
                    insert_end,
                    torch.where(in_seg1.unsqueeze(1), sweep_end, lift_end),
                )
                scoop_goal = pos0 + (pos1 - pos0) * tau.unsqueeze(1)

                # Scripted tilt profile for this mode (applied later in the orientation block).
                base = float(getattr(self.cfg, "scoop_tilt_deg", 0.0))
                tilt_entry = float(base if self._scoop_tilt_entry_deg is None else self._scoop_tilt_entry_deg)
                tilt_insert = float(base if self._scoop_tilt_insert_deg is None else self._scoop_tilt_insert_deg)
                tilt_sweep = float(base if self._scoop_tilt_sweep_deg is None else self._scoop_tilt_sweep_deg)
                tilt_lift = float(base if self._scoop_tilt_lift_deg is None else self._scoop_tilt_lift_deg)
                tilt01 = tilt_entry + (tilt_insert - tilt_entry) * tau
                tilt12 = tilt_insert + (tilt_sweep - tilt_insert) * tau
                tilt23 = tilt_sweep + (tilt_lift - tilt_sweep) * tau
                scripted_tilt_deg = torch.where(in_seg0, tilt01, torch.where(in_seg1, tilt12, tilt23))

                # Persist phase state.
                self._scoop_phase[env_ids] = torch.where(idx == 1, phase, torch.zeros_like(phase))
                # Update semantic phase step counters.
                phase_steps_next = phase_steps + 1
                phase_steps_next = torch.where(phase != phase_start, torch.zeros_like(phase_steps_next), phase_steps_next)
                phase_steps_next = torch.where(scoop_wp, phase_steps_next, torch.zeros_like(phase_steps_next))
                self._scoop_phase_steps[env_ids] = torch.where(
                    idx == 1, phase_steps_next, torch.zeros_like(phase_steps_next)
                )
            elif self._scoop_path_mode in ("semantic_v1", "semantic"):
                scoop_dir = self._scoop_dir_w
                if scoop_dir.dim() == 1:
                    scoop_dir = scoop_dir.unsqueeze(0)
                scoop_dir = scoop_dir.expand_as(wp_bottom)
                z_axis = self._bowl_z_axis_w.unsqueeze(0).expand_as(wp_bottom)

                entry_height = self._scoop_sem_entry_height
                insert_depth = self._scoop_sem_insert_depth
                lift_height = self._scoop_sem_lift_height
                wp_bottom_sem = wp_bottom
                if self._scoop_auto_calibrate and food_utils is not None:
                    stats = food_utils.food_particle_z_stats(
                        env=self._env,
                        bowl_name=self._scoop_auto_bowl_name,
                        stats_every=self._scoop_auto_calib_every,
                    )
                    stats = stats[env_ids]
                    z_min = stats[:, 0]
                    z_mean = stats[:, 1]
                    z_max = stats[:, 2]
                    valid = torch.isfinite(z_mean)
                    n = wp_bottom.shape[0]
                    entry_height_t = torch.full((n,), entry_height, device=self.device, dtype=wp_bottom.dtype)
                    insert_depth_t = torch.full((n,), insert_depth, device=self.device, dtype=wp_bottom.dtype)
                    lift_height_t = torch.full((n,), lift_height, device=self.device, dtype=wp_bottom.dtype)
                    if valid.any():
                        target_z = torch.clamp(z_mean, z_min, z_max)
                        entry_height_t = torch.where(
                            valid,
                            torch.clamp(z_max + self._scoop_auto_entry_margin - target_z, min=0.01),
                            entry_height_t,
                        )
                        insert_depth_t = torch.where(
                            valid,
                            torch.clamp(
                                target_z - (z_min + self._scoop_auto_insert_margin),
                                min=self._scoop_auto_min_insert,
                                max=self._scoop_auto_max_insert,
                            ),
                            insert_depth_t,
                        )
                        insert_end_z = target_z - insert_depth_t
                        # Base lift target: above the particle top surface.
                        lift_target_z = z_max + self._scoop_auto_lift_margin

                        # Align semantic lift target with reward gates:
                        # - `scoop_lift_above_rim` and `food_particle_retain/spill` require `tool_z > rim_z + lift_margin`.
                        # - When auto-calibration targets only `z_max + auto_lift_margin`, it can be *below* the rim gate,
                        #   making these rewards impossible to obtain (always 0), even if scooping succeeds.
                        #
                        # We enforce a minimum lift target above the rim by taking:
                        #   lift_target_z = max(lift_target_z, rim_height + max(lift_margins) + extra)
                        #
                        # `RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M` provides a small buffer above the gate to reduce
                        # threshold-chatter. Keep it small to avoid excessive lift excursions.
                        req_margin = 0.0
                        try:
                            req_margin = max(
                                float(os.getenv("RM65_SCOOP_LIFT_MARGIN_M", "0.01")),
                                float(os.getenv("RM65_FOOD_LIFT_MARGIN_M", "0.01")),
                            )
                        except Exception:
                            req_margin = 0.01
                        if not math.isfinite(req_margin):
                            req_margin = 0.01
                        req_margin = float(max(req_margin, 0.0))

                        try:
                            extra = float(os.getenv("RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M", "0.02"))
                        except Exception:
                            extra = 0.02
                        if not math.isfinite(extra):
                            extra = 0.0
                        extra = float(max(extra, 0.0))

                        rim_h = float(getattr(self, "_scoop_rim_height_m", 0.085))
                        if not math.isfinite(rim_h):
                            rim_h = 0.085
                        rim_h = float(max(rim_h, 0.0))

                        min_lift_target_z = torch.full_like(lift_target_z, rim_h + req_margin + extra)
                        lift_target_z = torch.maximum(lift_target_z, min_lift_target_z)
                        lift_height_t = torch.where(
                            valid,
                            torch.clamp(lift_target_z - insert_end_z, min=0.01),
                            lift_height_t,
                        )
                        wp_bottom_sem = wp_bottom.clone()
                        wp_bottom_sem[valid, 2] = bowl_pos_w[:, 2][valid] + target_z[valid] + float(self._scoop_auto_z_offset_m)
                    entry_height = entry_height_t
                    insert_depth = insert_depth_t
                    lift_height = lift_height_t

                if not torch.is_tensor(entry_height):
                    entry_height = torch.full((wp_bottom.shape[0],), entry_height, device=self.device)
                if not torch.is_tensor(insert_depth):
                    insert_depth = torch.full((wp_bottom.shape[0],), insert_depth, device=self.device)
                if not torch.is_tensor(lift_height):
                    lift_height = torch.full((wp_bottom.shape[0],), lift_height, device=self.device)

                entry_start = (
                    wp_bottom_sem
                    - scoop_dir * self._scoop_sem_entry_back
                    + z_axis * entry_height.unsqueeze(1)
                )
                insert_end = (
                    wp_bottom_sem
                    - scoop_dir * self._scoop_sem_entry_back
                    - z_axis * insert_depth.unsqueeze(1)
                )
                sweep_end = insert_end + scoop_dir * self._scoop_sem_sweep_length
                # Align the commanded lift height with rim-gated rewards: ensure the *lift end* pose
                # can satisfy `tool_z > rim_z + lift_margin` with a small buffer.
                try:
                    extra = float(os.getenv("RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M", "0.02"))
                except Exception:
                    extra = 0.02
                if not math.isfinite(extra):
                    extra = 0.0
                extra = float(max(extra, 0.0))
                required_world_z = bowl_pos_w[:, 2] + float(self._scoop_rim_height_m + self._rim_gate_margin_m + extra)
                z_axis_z = z_axis[:, 2].to(dtype=lift_height.dtype).clamp(min=1.0e-6)
                min_lift_h = ((required_world_z - sweep_end[:, 2]) / z_axis_z).to(dtype=lift_height.dtype)
                min_lift_h = torch.clamp(min_lift_h, min=0.01)
                lift_height = torch.maximum(lift_height, min_lift_h)
                lift_end = sweep_end + z_axis * lift_height.unsqueeze(1) - scoop_dir * self._scoop_sem_exit_back

                seg1 = insert_end - entry_start
                seg2 = sweep_end - insert_end
                seg3 = lift_end - sweep_end
                seg1_len_sq = torch.sum(seg1 * seg1, dim=1).clamp(min=1.0e-6)
                seg2_len_sq = torch.sum(seg2 * seg2, dim=1).clamp(min=1.0e-6)
                seg3_len_sq = torch.sum(seg3 * seg3, dim=1).clamp(min=1.0e-6)
                seg1_len = torch.sqrt(seg1_len_sq)
                seg2_len = torch.sqrt(seg2_len_sq)
                seg3_len = torch.sqrt(seg3_len_sq)
                total_len = torch.clamp(seg1_len + seg2_len + seg3_len, min=1.0e-6)

                t1 = torch.sum((tool_pos_w - entry_start) * seg1, dim=1) / seg1_len_sq
                t1 = torch.clamp(t1, 0.0, 1.0)
                proj1 = entry_start + seg1 * t1.unsqueeze(1)
                dist1 = torch.linalg.norm(tool_pos_w - proj1, dim=1)
                prog1 = (t1 * seg1_len) / total_len
                dist1_xy = torch.linalg.norm(tool_pos_w[:, :2] - proj1[:, :2], dim=1)

                t2 = torch.sum((tool_pos_w - insert_end) * seg2, dim=1) / seg2_len_sq
                t2 = torch.clamp(t2, 0.0, 1.0)
                proj2 = insert_end + seg2 * t2.unsqueeze(1)
                dist2 = torch.linalg.norm(tool_pos_w - proj2, dim=1)
                z_gate = float(self._get_scoop_sweep_z_gate())
                if z_gate > 0.0:
                    z_err2 = torch.abs(tool_pos_w[:, 2] - proj2[:, 2])
                    z_ok2 = z_err2 <= z_gate
                else:
                    z_ok2 = torch.ones_like(dist2, dtype=torch.bool)

                t3 = torch.sum((tool_pos_w - sweep_end) * seg3, dim=1) / seg3_len_sq
                t3 = torch.clamp(t3, 0.0, 1.0)
                proj3 = sweep_end + seg3 * t3.unsqueeze(1)
                dist3 = torch.linalg.norm(tool_pos_w - proj3, dim=1)

                # -------------------------
                # Phase state machine (no skipping):
                #   0: insert (entry_start -> insert_end)
                #   1: sweep  (insert_end  -> sweep_end)
                #   2: lift   (sweep_end   -> lift_end)
                #   3: done
                # -------------------------
                phase = self._scoop_phase[env_ids].clone()
                insert_prog = self._scoop_insert_prog[env_ids].clone()
                sweep_prog = self._scoop_sweep_prog[env_ids].clone()
                sweep_prog_raw = self._scoop_sweep_prog_raw[env_ids].clone()
                lift_prog = self._scoop_lift_prog[env_ids].clone()
                phase_steps = self._scoop_phase_steps[env_ids].clone()
                scoop_wp = idx == 1

                # Reset phase state when not at the scoop waypoint.
                phase = torch.where(scoop_wp, phase, torch.zeros_like(phase))
                insert_prog = torch.where(scoop_wp, insert_prog, torch.zeros_like(insert_prog))
                sweep_prog = torch.where(scoop_wp, sweep_prog, torch.zeros_like(sweep_prog))
                sweep_prog_raw = torch.where(scoop_wp, sweep_prog_raw, torch.zeros_like(sweep_prog_raw))
                lift_prog = torch.where(scoop_wp, lift_prog, torch.zeros_like(lift_prog))
                phase_steps = torch.where(scoop_wp, phase_steps, torch.zeros_like(phase_steps))
                phase_start = phase.clone()

                # Segment fractions (for logging / tilt profile).
                seg1_frac = (seg1_len / total_len).clamp(0.0, 1.0)
                seg2_frac = ((seg1_len + seg2_len) / total_len).clamp(0.0, 1.0)

                # Update progress only when close to the active segment (prevents jump-to-lift exploits).
                dist_max = float(self._get_scoop_phase_dist_max())
                end_dist = float(self._scoop_phase_end_dist)
                end_prog = float(self._scoop_phase_end_progress)
                end1_dist = torch.linalg.norm(tool_pos_w - insert_end, dim=1)
                end2_dist = torch.linalg.norm(tool_pos_w - sweep_end, dim=1)
                end3_dist = torch.linalg.norm(tool_pos_w - lift_end, dim=1)
                insert_z_tol = float(getattr(self, "_scoop_insert_z_tol", 0.0))
                if insert_z_tol > 0.0:
                    z_err0 = torch.abs(torch.sum((tool_pos_w - insert_end) * z_axis, dim=1))
                    z_ok0 = z_err0 <= insert_z_tol
                else:
                    z_ok0 = torch.ones_like(end1_dist, dtype=torch.bool)

                # Insert phase (0)
                in0 = (phase == 0) & scoop_wp
                cand1 = t1
                if cmd_t is not None:
                    cand1 = insert_prog + (cand1 - insert_prog) * cmd_t
                cand1 = torch.clamp(cand1, 0.0, 1.0)
                if dist_max > 0.0:
                    cand1 = torch.where(dist1 <= dist_max, cand1, insert_prog)
                # If we are still far from lateral alignment, do not allow phase0 progress to start.
                # This keeps the commanded goal in an "entry hover" pose and avoids driving the wrist/link into the rim
                # while trying to insert from an offset XY.
                if self._scoop_lead_nearfield_only and self._scoop_lead_xy_max > 0.0:
                    # Only gate the *start* of insertion on XY alignment. Once phase0 progress has begun, allow it to
                    # continue even if XY drifts slightly (prevents deadlocks from threshold-chatter).
                    start_gate = insert_prog <= 1.0e-3
                    cand1 = torch.where(start_gate & (dist1_xy > self._scoop_lead_xy_max), insert_prog, cand1)
                insert_prog = torch.where(in0, torch.maximum(insert_prog, cand1), insert_prog)
                done0_by_t = in0 & (t1 >= end_prog)
                if dist_max > 0.0:
                    done0_by_t = done0_by_t & (dist1 <= dist_max)
                if self._scoop_lead_nearfield_only and self._scoop_lead_xy_max > 0.0:
                    done0_by_t = done0_by_t & (dist1_xy <= self._scoop_lead_xy_max)
                phase0_min_t = float(getattr(self, "_scoop_phase0_min_progress", 0.0))
                if phase0_min_t > 0.0:
                    done0 = in0 & ((end1_dist <= end_dist) | done0_by_t | (insert_prog >= phase0_min_t))
                else:
                    done0 = in0 & ((end1_dist <= end_dist) | done0_by_t)
                done0 = done0 & z_ok0
                insert_prog = torch.where(done0, torch.ones_like(insert_prog), insert_prog)
                phase = torch.where(done0, torch.ones_like(phase), phase)

                # Sweep phase (1)
                in1 = (phase == 1) & scoop_wp
                cand2 = t2
                # Track ungated geometric sweep progress for strict reward gating and diagnostics.
                sweep_prog_raw = torch.where(in1, torch.maximum(sweep_prog_raw, t2), sweep_prog_raw)
                if cmd_t is not None:
                    cand2 = sweep_prog + (cand2 - sweep_prog) * cmd_t
                cand2 = torch.clamp(cand2, 0.0, 1.0)
                if dist_max > 0.0:
                    cand2 = torch.where((dist2 <= dist_max) & z_ok2, cand2, sweep_prog)
                elif z_gate > 0.0:
                    cand2 = torch.where(z_ok2, cand2, sweep_prog)
                sweep_prog = torch.where(in1, torch.maximum(sweep_prog, cand2), sweep_prog)
                done1_by_t = in1 & (t2 >= end_prog)
                if dist_max > 0.0:
                    done1_by_t = done1_by_t & (dist2 <= dist_max)
                done1 = in1 & (end2_dist <= end_dist)
                if z_gate > 0.0:
                    done1 = done1 & z_ok2
                    done1_by_t = done1_by_t & z_ok2
                done1 = done1 | done1_by_t
                if self._scoop_phase1_timeout_steps > 0:
                    done1_timeout = in1 & (phase_steps >= int(self._scoop_phase1_timeout_steps))
                    if self._scoop_phase1_timeout_min_progress > 0.0:
                        done1_timeout = done1_timeout & (
                            sweep_prog.to(dtype=torch.float32) >= float(self._scoop_phase1_timeout_min_progress)
                        )
                    done1 = done1 | done1_timeout
                sweep_prog = torch.where(done1, torch.ones_like(sweep_prog), sweep_prog)
                phase = torch.where(done1, torch.full_like(phase, 2), phase)

                # Lift phase (2)
                in2 = (phase == 2) & scoop_wp
                cand3 = t3
                if cmd_t is not None:
                    cand3 = lift_prog + (cand3 - lift_prog) * cmd_t
                cand3 = torch.clamp(cand3, 0.0, 1.0)
                if dist_max > 0.0:
                    cand3 = torch.where(dist3 <= dist_max, cand3, lift_prog)
                lift_prog = torch.where(in2, torch.maximum(lift_prog, cand3), lift_prog)
                done2_by_t = in2 & (t3 >= end_prog)
                if dist_max > 0.0:
                    done2_by_t = done2_by_t & (dist3 <= dist_max)
                done2 = in2 & (end3_dist <= end_dist)
                done2 = done2 | done2_by_t
                if self._scoop_phase2_timeout_steps > 0:
                    done2_timeout = in2 & (phase_steps >= int(self._scoop_phase2_timeout_steps))
                    if self._scoop_phase2_timeout_min_progress > 0.0:
                        done2_timeout = done2_timeout & (
                            lift_prog.to(dtype=torch.float32) >= float(self._scoop_phase2_timeout_min_progress)
                        )
                    done2 = done2 | done2_timeout
                lift_prog = torch.where(done2, torch.ones_like(lift_prog), lift_prog)
                phase = torch.where(done2, torch.full_like(phase, 3), phase)

                # Enforce segment-completion invariants for subsequent phases.
                insert_prog = torch.where(phase >= 1, torch.ones_like(insert_prog), insert_prog)
                sweep_prog = torch.where(phase < 1, torch.zeros_like(sweep_prog), sweep_prog)
                sweep_prog = torch.where(phase >= 2, torch.ones_like(sweep_prog), sweep_prog)
                lift_prog = torch.where(phase < 2, torch.zeros_like(lift_prog), lift_prog)
                lift_prog = torch.where(phase >= 3, torch.ones_like(lift_prog), lift_prog)

                # Overall progress along the 3-segment trajectory (monotonic, no skipping).
                progress = (insert_prog * seg1_len + sweep_prog * seg2_len + lift_prog * seg3_len) / total_len
                progress = torch.clamp(progress, 0.0, 1.0)

                # Active-segment distance (for shaping / termination).
                path_dist = torch.where(phase == 0, dist1, torch.where(phase == 1, dist2, dist3))

                # Phase-local lead point (keeps the commanded goal on the current segment; avoids cross-segment jumps).
                lead_dist = float(self._scoop_path_lead) * total_len
                lead1 = torch.clamp(lead_dist / seg1_len.clamp(min=1.0e-6), 0.0, 1.0)
                lead2 = torch.clamp(lead_dist / seg2_len.clamp(min=1.0e-6), 0.0, 1.0)
                lead3 = torch.clamp(lead_dist / seg3_len.clamp(min=1.0e-6), 0.0, 1.0)
                if self._scoop_lead_nearfield_only and self._scoop_lead_xy_max > 0.0:
                    # Gate "insert" lead on lateral alignment with the insert line. This prevents the command from
                    # moving down into the bowl while the tool is still far in XY (which tends to create link/wrist
                    # collisions and stalls insert progress updates).
                    lead1 = torch.where(dist1_xy <= self._scoop_lead_xy_max, lead1, torch.zeros_like(lead1))
                goal1 = entry_start + seg1 * torch.clamp(insert_prog + lead1, 0.0, 1.0).unsqueeze(1)
                goal2 = insert_end + seg2 * torch.clamp(sweep_prog + lead2, 0.0, 1.0).unsqueeze(1)

                # Lift goal: in practice the policy can get "stuck" with a lift goal still below the rim gate
                # (small `lift_prog` + limited look-ahead), which makes rim-gated objectives (lift/retain/carry)
                # effectively unlearnable. Once the phase machine enters lift (phase>=2), enforce that the *commanded*
                # goal clears the rim gate so the policy receives a consistent lift signal.
                lift_goal_t = torch.clamp(lift_prog + lead3, 0.0, 1.0)
                if getattr(self, "_scoop_force_lift_goal_above_rim_gate", True):
                    try:
                        gate_z = bowl_pos_w[:, 2] + float(self._scoop_rim_height_m + self._rim_gate_margin_m)
                        seg3_z = seg3[:, 2].to(dtype=lift_goal_t.dtype)
                        seg3_z = torch.where(seg3_z.abs() < 1.0e-6, torch.full_like(seg3_z, 1.0e-6), seg3_z)
                        t_gate = (gate_z.to(dtype=lift_goal_t.dtype) - sweep_end[:, 2].to(dtype=lift_goal_t.dtype)) / seg3_z
                        t_gate = torch.clamp(t_gate, 0.0, 1.0)
                        lift_goal_t = torch.where(phase >= 2, torch.maximum(lift_goal_t, t_gate), lift_goal_t)
                    except Exception:
                        pass
                goal3 = sweep_end + seg3 * lift_goal_t.unsqueeze(1)
                scoop_goal = torch.where(
                    (phase == 0).unsqueeze(1),
                    goal1,
                    torch.where((phase == 1).unsqueeze(1), goal2, goal3),
                )
                # While still far from the insert line, keep the commanded goal at a higher Z to avoid the wrist
                # clipping the bowl rim during lateral alignment.
                if self._scoop_entry_hover_m > 0.0:
                    hover_on = (phase == 0) & (insert_prog <= 1.0e-3) & (dist1_xy > self._scoop_lead_xy_max)
                    scoop_goal = torch.where(
                        hover_on.unsqueeze(1),
                        scoop_goal + z_axis * float(self._scoop_entry_hover_m),
                        scoop_goal,
                    )

                # Persist phase state.
                self._scoop_phase[env_ids] = torch.where(idx == 1, phase, torch.zeros_like(phase))
                # Update semantic phase step counters.
                phase_steps_next = phase_steps + 1
                phase_steps_next = torch.where(phase != phase_start, torch.zeros_like(phase_steps_next), phase_steps_next)
                phase_steps_next = torch.where(scoop_wp, phase_steps_next, torch.zeros_like(phase_steps_next))
                self._scoop_phase_steps[env_ids] = torch.where(
                    idx == 1, phase_steps_next, torch.zeros_like(phase_steps_next)
                )
            progress = torch.where(idx == 1, progress, torch.zeros_like(progress))
            self._scoop_progress[env_ids] = progress
            delta = torch.clamp(progress - prev, min=0.0)
            self._scoop_progress_delta[env_ids] = torch.where(idx == 1, delta, torch.zeros_like(delta))
            self._scoop_path_dist[env_ids] = torch.where(idx == 1, path_dist, torch.zeros_like(path_dist))
            if self._scoop_path_mode in ("semantic_v1", "semantic", "scripted_baseline"):
                self._scoop_insert_prog[env_ids] = torch.where(idx == 1, insert_prog, torch.zeros_like(insert_prog))
                self._scoop_sweep_prog[env_ids] = torch.where(idx == 1, sweep_prog, torch.zeros_like(sweep_prog))
                self._scoop_sweep_prog_raw[env_ids] = torch.where(
                    idx == 1, sweep_prog_raw, torch.zeros_like(sweep_prog_raw)
                )
                self._scoop_lift_prog[env_ids] = torch.where(idx == 1, lift_prog, torch.zeros_like(lift_prog))
                self._scoop_seg1_frac[env_ids] = torch.where(idx == 1, seg1_frac, torch.zeros_like(seg1_frac))
                self._scoop_seg2_frac[env_ids] = torch.where(idx == 1, seg2_frac, torch.zeros_like(seg2_frac))
            else:
                self._scoop_insert_prog[env_ids] = 0.0
                self._scoop_sweep_prog[env_ids] = 0.0
                self._scoop_sweep_prog_raw[env_ids] = 0.0
                self._scoop_lift_prog[env_ids] = 0.0
                self._scoop_seg1_frac[env_ids] = 0.0
                self._scoop_seg2_frac[env_ids] = 0.0
            cmd_goal = scoop_goal
            if cmd_mode == "fixed":
                cmd_goal = fixed_goal
            elif cmd_mode == "blend" and cmd_t is not None:
                cmd_goal = fixed_goal * (1.0 - cmd_t).unsqueeze(1) + scoop_goal * cmd_t.unsqueeze(1)
            goal_pos_w = torch.where(idx[:, None] == 1, cmd_goal, goal_pos_w)
        else:
            self._scoop_progress[env_ids] = 0.0
            self._scoop_progress_delta[env_ids] = 0.0
            self._scoop_phase[env_ids] = 0
            self._scoop_phase_steps[env_ids] = 0
            self._scoop_path_dist[env_ids] = 0.0
            self._scoop_insert_prog[env_ids] = 0.0
            self._scoop_sweep_prog[env_ids] = 0.0
            self._scoop_sweep_prog_raw[env_ids] = 0.0
            self._scoop_lift_prog[env_ids] = 0.0
            self._scoop_seg1_frac[env_ids] = 0.0
            self._scoop_seg2_frac[env_ids] = 0.0
            self._scoop_fixed_goal_dist[env_ids] = 0.0
            self._scoop_cmd_t[env_ids] = 0.0
            self._scoop_script_start_step[env_ids] = -1

        # tool orientation in world, per waypoint (home orientation + local tilt)
        wp_quat_local = self._wp_tool_quat_local[idx]
        if self._scoop_path_enable and self._scoop_path_mode == "scripted_baseline" and scripted_tilt_deg is not None:
            scoop_mask = idx == 1
            if torch.any(scoop_mask):
                tilt_rad = scripted_tilt_deg.to(dtype=torch.float32) * (math.pi / 180.0)
                half = 0.5 * tilt_rad
                q_tilt_y = torch.stack(
                    [torch.cos(half), torch.zeros_like(half), torch.sin(half), torch.zeros_like(half)], dim=1
                )
                q_yaw = self._tool_yaw_quat_local.unsqueeze(0).expand_as(q_tilt_y)
                q_local = quat_mul(q_yaw, q_tilt_y)
                q_frame = self._tool_frame_quat_local.unsqueeze(0).expand_as(q_local)
                q_local = quat_mul(q_frame, q_local)
                wp_quat_local = torch.where(scoop_mask.unsqueeze(1), q_local, wp_quat_local)
        if (
            self._use_semantic_tilt_profile
            and self._scoop_path_enable
            and self._scoop_path_mode in ("semantic_v1", "semantic")
        ):
            scoop_mask = idx == 1
            if torch.any(scoop_mask):
                entry = self._scoop_tilt_entry_deg
                insert = self._scoop_tilt_insert_deg
                sweep = self._scoop_tilt_sweep_deg
                lift = self._scoop_tilt_lift_deg
                base = float(getattr(self.cfg, "scoop_tilt_deg", 0.0))
                entry = float(base if entry is None else entry)
                insert = float(base if insert is None else insert)
                sweep = float(base if sweep is None else sweep)
                lift = float(base if lift is None else lift)

                progress = self._scoop_progress[env_ids].to(dtype=torch.float32)
                seg1 = seg1_frac.to(dtype=torch.float32)
                seg2 = seg2_frac.to(dtype=torch.float32)
                t1 = insert_prog.to(dtype=torch.float32)
                t2 = sweep_prog.to(dtype=torch.float32)
                t3 = lift_prog.to(dtype=torch.float32)

                tilt12 = entry + (insert - entry) * t1
                tilt23 = insert + (sweep - insert) * t2
                tilt34 = sweep + (lift - sweep) * t3
                in_seg1 = progress <= seg1
                in_seg2 = (progress > seg1) & (progress <= seg2)
                tilt_deg = torch.where(in_seg1, tilt12, torch.where(in_seg2, tilt23, tilt34))
                tilt_rad = tilt_deg * (math.pi / 180.0)
                half = 0.5 * tilt_rad
                q_tilt_y = torch.stack(
                    [torch.cos(half), torch.zeros_like(half), torch.sin(half), torch.zeros_like(half)], dim=1
                )
                q_yaw = self._tool_yaw_quat_local.unsqueeze(0).expand_as(q_tilt_y)
                q_local = quat_mul(q_yaw, q_tilt_y)
                q_frame = self._tool_frame_quat_local.unsqueeze(0).expand_as(q_local)
                q_local = quat_mul(q_frame, q_local)
                wp_quat_local = torch.where(scoop_mask.unsqueeze(1), q_local, wp_quat_local)
        if self._use_world_orientation:
            tool_quat_w = wp_quat_local
        else:
            tool_quat_w = quat_mul(self._home_tool_quat_w[env_ids], wp_quat_local)

        # Optional: enforce rim clearance on the IK body (Link6) by lifting the commanded tool position.
        # This is applied only at the bowl waypoint (idx==1).
        if self._scoop_clearance_enable_link6:
            scoop_mask = idx == 1
            if torch.any(scoop_mask):
                z_axis = self._bowl_z_axis_w
                if z_axis.dim() == 1:
                    z_axis = z_axis.unsqueeze(0)
                z_axis = z_axis.expand_as(goal_pos_w)

                link6_pos_w = None
                if self._scoop_clearance_use_actual_link6 and self._link6_body_idx is not None:
                    link6_pos_w = self.robot.data.body_pos_w[env_ids, self._link6_body_idx]
                elif self._ik_body_offset_pos is not None and self._ik_body_offset_quat is not None:
                    inv_offset_quat = quat_conjugate(self._ik_body_offset_quat).unsqueeze(0).expand_as(tool_quat_w)
                    link6_quat_w = quat_mul(tool_quat_w, inv_offset_quat)
                    offset_pos = self._ik_body_offset_pos
                    if offset_pos.dim() == 1:
                        offset_pos = offset_pos.unsqueeze(0)
                    offset_pos = offset_pos.expand_as(goal_pos_w)
                    offset_pos_w = quat_apply(link6_quat_w, offset_pos)
                    link6_pos_w = goal_pos_w - offset_pos_w

                if link6_pos_w is not None:
                    # Apply clearance only during the approach/entry (phase 0) *and* only while the goal is above
                    # the rim. This avoids fighting the insertion motion once the command intentionally goes below
                    # the rim to scoop.
                    phase_now = self._scoop_phase[env_ids]
                    apply_mask = scoop_mask & (phase_now == 0)
                    goal_h = torch.sum((goal_pos_w - bowl_pos_w) * z_axis, dim=1)
                    apply_mask = apply_mask & (goal_h >= float(self._scoop_rim_height_m - 1.0e-6))
                    if torch.any(apply_mask):
                        link6_h = torch.sum((link6_pos_w - bowl_pos_w) * z_axis, dim=1)
                        target_h = float(self._scoop_rim_height_m + self._scoop_clearance_rim_m)
                        lift = torch.clamp(target_h - link6_h, min=0.0)
                        goal_pos_w = torch.where(
                            apply_mask.unsqueeze(1),
                            goal_pos_w + z_axis * lift.unsqueeze(1),
                            goal_pos_w,
                        )

        # convert spoon goal -> flange goal (world)
        inv_offset_quat = quat_conjugate(self._spoon_offset_quat).unsqueeze(0).expand_as(tool_quat_w)
        flange_quat_w = quat_mul(tool_quat_w, inv_offset_quat)
        offset_pos = self._spoon_offset_pos
        if offset_pos.dim() == 1:
            offset_pos = offset_pos.unsqueeze(0)
        offset_pos = offset_pos.expand_as(goal_pos_w)
        offset_quat_w = flange_quat_w
        # Optional: for the final waypoint, compute the offset translation using the *current* body quaternion.
        # This helps the tool-point reach the target even if the body orientation is slightly off (point control).
        if bool(getattr(self.cfg, "final_offset_use_current_quat", False)):
            final_mask = idx >= self._last_wp
            if torch.any(final_mask):
                curr_quat_w = self.robot.data.body_quat_w[env_ids, self.body_idx]
                offset_quat_w = torch.where(final_mask.unsqueeze(-1), curr_quat_w, offset_quat_w)
        offset_pos_w = quat_apply(offset_quat_w, offset_pos)
        flange_pos_w = goal_pos_w - offset_pos_w

        # world -> root frame (b) for command output
        root_pos_w = self.robot.data.root_pos_w[env_ids]
        root_quat_w = self.robot.data.root_quat_w[env_ids]
        root_quat_conj = quat_conjugate(root_quat_w)
        flange_pos_b = quat_apply(root_quat_conj, flange_pos_w - root_pos_w)
        flange_quat_b = quat_mul(root_quat_conj, flange_quat_w)

        self.pose_command_b[env_ids, :3] = flange_pos_b
        self.pose_command_b[env_ids, 3:7] = flange_quat_b


@configclass
class WaypointPoseCommandCfg(CommandTermCfg):
    """Configuration for :class:`WaypointPoseCommand`."""

    class_type: type = WaypointPoseCommand
    # Disable random resampling (we advance deterministically via waypoint logic).
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    asset_name: str = MISSING
    """Name of the robot asset in the scene."""

    body_name: str = MISSING
    """Name of the body to command (end-effector link)."""

    # Optional override for the internal flange->tool offset.
    spoon_offset_pos: tuple[float, float, float] | None = None
    """Override translation (m) from commanded body to tool point, expressed in the commanded body frame."""

    spoon_offset_quat_wxyz: tuple[float, float, float, float] | None = None
    """Override rotation (wxyz) from tool frame to commanded body frame."""

    # Optional auto-alignment of the commanded tool point to the visual mesh tip.
    align_tip_to_mesh: bool = False
    """If True, estimate spoon mesh tip offset and align the commanded tool point accordingly."""

    mesh_tip_prefer_name: str | None = None
    """Optional prim name/path to prefer when searching for spoon meshes (auto alignment)."""

    mesh_tip_end: str = "max"
    """Which extreme to use as the tip: 'max', 'min', or 'auto' (auto picks the extreme closest to origin)."""

    mesh_tip_max_norm: float | None = 0.20
    """Reject the computed mesh-tip offset if its norm exceeds this value (meters)."""

    pos_threshold: float = 0.08
    """Position success threshold in meters."""

    final_pos_threshold: float | None = None
    """Optional stricter position threshold (m) enforced only at the final waypoint.

    If set, this can prevent "false successes" where the task reports reaching the mouth waypoint
    while the actual tool point (e.g., mesh-aligned tip) is still far away.
    """

    final_use_tool_distance: bool = True
    """If True, `final_pos_threshold` compares the tool-point distance (includes spoon tip offset).

    If False, it compares the commanded-body position distance.
    """

    final_offset_use_current_quat: bool = False
    """If True, compute the tool->body position offset at the final waypoint using the *current* body quaternion.

    This can reduce tool-point position error when orientation tracking is imperfect, by making the commanded
    body position compensate for the current orientation (point-control behavior).
    """

    ori_threshold: float = 0.5
    """Orientation success threshold in radians (quat shortest-path error)."""

    hold_steps: int = 5
    """Number of consecutive env steps to hold success before advancing waypoint."""

    tool_yaw_deg: float = 0.0
    """Tool yaw (deg) about +Z, applied on top of the home tool orientation."""

    tool_frame_yaw_deg: float = 0.0
    """Additional yaw offset (deg) applied to the tool frame before waypoint yaw/tilt."""

    tool_frame_pitch_deg: float = 0.0
    """Additional pitch offset (deg) applied to the tool frame before waypoint yaw/tilt."""

    tool_frame_roll_deg: float = 0.0
    """Additional roll offset (deg) applied to the tool frame before waypoint yaw/tilt."""

    use_world_orientation: bool = False
    """If True, interpret composed tool frame + yaw/tilt quaternion directly in world frame instead of multiplying by reset-time home orientation."""

    scoop_tilt_deg: float = 10.0
    """Scoop tilt (deg) about +Y at the scoop waypoint."""

    scoop_tilt_entry_deg: float | None = None
    """Optional entry tilt (deg) about +Y for semantic scooping."""

    scoop_tilt_insert_deg: float | None = None
    """Optional insert tilt (deg) about +Y for semantic scooping."""

    scoop_tilt_sweep_deg: float | None = None
    """Optional sweep tilt (deg) about +Y for semantic scooping."""

    scoop_tilt_lift_deg: float | None = None
    """Optional lift tilt (deg) about +Y for semantic scooping."""

    lock_waypoint_idx: int | None = None
    """Lock the command to a fixed waypoint index (e.g., 1 for scoop-only training)."""

    wp_offset_above: tuple[float, float, float] | None = None
    """World offset from bowl position for the 'above' waypoint."""

    wp_offset_bottom: tuple[float, float, float] | None = None
    """World offset from bowl position for the 'scoop' waypoint."""

    scoop_path_enable: bool = False
    """Enable explicit scoop trajectory inside the bowl."""

    scoop_path_mode: str = "line"
    """Scoop trajectory mode: line, arc, inout, insert_out, or semantic_v1."""

    scoop_path_length: float = 0.08
    """Length of the scoop sweep segment in meters."""

    scoop_path_radius: float = 0.05
    """Radius of the arc sweep (arc mode)."""

    scoop_insert_depth: float = 0.04
    """Insertion distance along the sweep direction (insert_out mode)."""

    scoop_insert_drop: float = 0.04
    """Insertion drop height (insert_out mode)."""

    scoop_arc_start_deg: float = -60.0
    """Arc sweep start angle in degrees (arc mode)."""

    scoop_arc_end_deg: float = 60.0
    """Arc sweep end angle in degrees (arc mode)."""

    scoop_inout_height: float = 0.04
    """Vertical in/out height in meters (inout mode)."""

    scoop_inout_fraction: float = 0.2
    """Fraction of the sweep used for entry/exit in inout mode."""

    scoop_path_lead: float = 0.1
    """Lead fraction along the scoop path to pull the tool forward."""

    scoop_command_mode: str = "path"
    """WP1 command source when scoop path is enabled: 'path', 'fixed', or 'blend'."""

    scoop_command_gate_dist: float = 0.25
    """Distance-to-wp_bottom (m) at which 'blend' begins following the scoop path."""

    scoop_command_gate_band: float = 0.10
    """Blend transition width (m) for 'blend' mode (smoothstep)."""

    scoop_phase_end_dist: float = 0.03
    """Phase transition distance (m) to the current segment end (semantic modes)."""

    scoop_phase_end_progress: float = 0.85
    """Phase transition threshold (0..1) on segment-local progress (semantic modes)."""

    scoop_phase_dist_max: float = 0.10
    """Max allowed distance (m) to the active segment for phase progress updates (semantic modes)."""

    scoop_phase_dist_max_start: float | None = None
    """Optional curriculum start value (m) for `scoop_phase_dist_max` (semantic modes)."""

    scoop_phase_dist_max_end: float | None = None
    """Optional curriculum end value (m) for `scoop_phase_dist_max` (semantic modes)."""

    scoop_phase_dist_max_ramp_steps: int = 0
    """Ramp steps for `scoop_phase_dist_max` curriculum (uses env.common_step_counter; 0 disables)."""

    scoop_phase0_min_progress: float = 0.0
    """Optional minimum progress (0..1) for 0->1 phase transition (semantic modes)."""

    scoop_phase1_timeout_steps: int = 0
    """Optional timeout (steps) to force 1->2 transition in semantic modes (0 disables)."""

    scoop_phase1_timeout_min_progress: float = 0.0
    """Minimum sweep progress (0..1) required before phase1 timeout triggers."""

    scoop_phase2_timeout_steps: int = 0
    """Optional timeout (steps) to force 2->3 transition in semantic modes (0 disables)."""

    scoop_phase2_timeout_min_progress: float = 0.0
    """Minimum lift progress (0..1) required before phase2 timeout triggers."""

    scoop_sweep_z_gate: float = 0.0
    """Optional Z-alignment gate (m) for sweep progress updates (semantic modes).

    When enabled (> 0), sweep progress only updates if the tool is within this absolute Z distance of the sweep
    segment projection. This prevents "hover sweeping" above the intended depth.
    """

    scoop_sweep_z_gate_start: float | None = None
    """Optional curriculum start value (m) for `scoop_sweep_z_gate` (semantic modes)."""

    scoop_sweep_z_gate_end: float | None = None
    """Optional curriculum end value (m) for `scoop_sweep_z_gate` (semantic modes)."""

    scoop_sweep_z_gate_ramp_steps: int = 0
    """Ramp steps for `scoop_sweep_z_gate` curriculum (uses env.common_step_counter; 0 disables)."""

    scoop_insert_z_tol: float = 0.015
    """Insertion end Z tolerance (meters) for 0->1 transition in semantic modes.

    This is measured along the bowl +Z axis. Set to 0 to disable. Smaller values enforce a deeper, more
    precise insertion before allowing the sweep phase.
    """

    scoop_sem_entry_height: float = 0.06
    """Entry height above the bowl center (semantic_v1 mode)."""

    scoop_sem_insert_depth: float = 0.035
    """Insertion depth below the bowl center (semantic_v1 mode)."""

    scoop_sem_sweep_length: float = 0.08
    """Sweep length along the bowl tangent (semantic_v1 mode)."""

    scoop_sem_lift_height: float = 0.05
    """Lift height after sweep (semantic_v1 mode)."""

    scoop_sem_entry_back: float = 0.04
    """Back-off distance before inserting (semantic_v1 mode)."""

    scoop_sem_exit_back: float = 0.02
    """Retreat distance during lift-out (semantic_v1 mode)."""

    scoop_auto_calibrate: bool = False
    """Enable auto-calibration using particle Z distribution (semantic_v1 mode)."""

    scoop_auto_calib_every: int = 10
    """Update auto-calibration stats every N steps."""

    scoop_auto_entry_margin: float = 0.01
    """Extra height above particle max Z for entry (meters)."""

    scoop_auto_insert_margin: float = 0.005
    """Margin above particle min Z for insert (meters)."""

    scoop_auto_lift_margin: float = 0.01
    """Extra height above particle max Z for lift (meters)."""

    scoop_auto_min_insert: float = 0.01
    """Minimum insert depth when auto-calibrating (meters)."""

    scoop_auto_max_insert: float = 0.08
    """Maximum insert depth when auto-calibrating (meters)."""

    bowl_name: str = "bowl"
    """Scene entity name for the bowl (used by auto-calibration)."""

    # Optional linear annealing for thresholds (None -> use fixed values above).
    pos_threshold_start: float | None = None
    pos_threshold_end: float | None = None
    ori_threshold_start: float | None = None
    ori_threshold_end: float | None = None
    hold_steps_start: int | None = None
    hold_steps_end: int | None = None
    anneal_steps: int | None = None


def waypoint_index(env, command_name: str = "ee_pose", num_waypoints: int = 3) -> torch.Tensor:
    """Observation term: normalized waypoint index in [0, 1]. Shape (num_envs, 1)."""
    term = env.command_manager.get_term(command_name)
    idx = getattr(term, "waypoint_idx", None)
    if idx is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    denom = max(int(num_waypoints) - 1, 1)
    return (idx.float() / float(denom)).unsqueeze(-1)


def _command_metric_1d(env, command_name: str, key: str, default: float = 0.0) -> torch.Tensor:
    """Fetch a per-env command metric as a 1D tensor with shape (num_envs,)."""
    term = env.command_manager.get_term(command_name)
    metrics = getattr(term, "metrics", None)
    if isinstance(metrics, dict) and key in metrics:
        v = metrics[key]
        if not torch.is_tensor(v):
            try:
                v = torch.as_tensor(v, device=env.device)
            except Exception:
                v = None
        if torch.is_tensor(v):
            v = v.to(device=env.device)
            if v.ndim == 0:
                v = v.expand(env.num_envs)
            elif v.ndim > 1:
                v = v.reshape(v.shape[0], -1)[:, 0]
            if v.shape[0] != env.num_envs:
                v = v.expand(env.num_envs)
            return v.to(dtype=torch.float32)
    return torch.full((env.num_envs,), float(default), device=env.device, dtype=torch.float32)


def scoop_path_dist(env, command_name: str = "ee_pose", scale: float = 1.0, clip_max: float | None = None) -> torch.Tensor:
    """Observation term: semantic scoop active-segment distance (meters). Shape (num_envs, 1)."""
    v = _command_metric_1d(env, command_name, "scoop_path_dist", default=0.0)
    s = float(scale) if float(scale) != 0.0 else 1.0
    v = v / s
    if clip_max is not None and float(clip_max) > 0.0:
        v = torch.clamp(v, -float(clip_max), float(clip_max))
    return v.unsqueeze(-1)


def tool_z_minus_rim(env, command_name: str = "ee_pose", scale: float = 1.0, clip_max: float | None = None) -> torch.Tensor:
    """Observation term: tool_z - rim_z (meters). Shape (num_envs, 1)."""
    v = _command_metric_1d(env, command_name, "tool_z_minus_rim", default=0.0)
    s = float(scale) if float(scale) != 0.0 else 1.0
    v = v / s
    if clip_max is not None and float(clip_max) > 0.0:
        v = torch.clamp(v, -float(clip_max), float(clip_max))
    return v.unsqueeze(-1)


def pos_err_vec(env, command_name: str = "ee_pose", scale: float = 1.0, clip_max: float | None = None) -> torch.Tensor:
    """Observation term: position error vector (meters). Shape (num_envs, 3)."""
    term = env.command_manager.get_term(command_name)
    metrics = getattr(term, "metrics", None)
    if isinstance(metrics, dict):
        v = metrics.get("pos_err_vec", None)
        if v is not None:
            if not torch.is_tensor(v):
                try:
                    v = torch.as_tensor(v, device=env.device)
                except Exception:
                    v = None
            if torch.is_tensor(v):
                v = v.to(device=env.device, dtype=torch.float32)
                if v.ndim == 1:
                    v = v.unsqueeze(-1)
                if v.ndim >= 2 and v.shape[-1] >= 3:
                    v = v.reshape(v.shape[0], -1)[:, :3]
                    if v.shape[0] == env.num_envs:
                        s = float(scale) if float(scale) != 0.0 else 1.0
                        v = v / s
                        if clip_max is not None and float(clip_max) > 0.0:
                            v = torch.clamp(v, -float(clip_max), float(clip_max))
                        return v

        x = metrics.get("pos_err_vec_x", None)
        y = metrics.get("pos_err_vec_y", None)
        z = metrics.get("pos_err_vec_z", None)
        if x is not None and y is not None and z is not None:
            vx = _command_metric_1d(env, command_name, "pos_err_vec_x", default=0.0)
            vy = _command_metric_1d(env, command_name, "pos_err_vec_y", default=0.0)
            vz = _command_metric_1d(env, command_name, "pos_err_vec_z", default=0.0)
            v3 = torch.stack((vx, vy, vz), dim=-1)
            s = float(scale) if float(scale) != 0.0 else 1.0
            v3 = v3 / s
            if clip_max is not None and float(clip_max) > 0.0:
                v3 = torch.clamp(v3, -float(clip_max), float(clip_max))
            return v3

    return torch.zeros(env.num_envs, 3, device=env.device, dtype=torch.float32)


def scoop_phase(env, command_name: str = "ee_pose", max_phase: int = 3) -> torch.Tensor:
    """Observation term: normalized semantic scoop phase in [0, 1]. Shape (num_envs, 1)."""
    v = _command_metric_1d(env, command_name, "scoop_phase", default=0.0)
    denom = float(max(int(max_phase), 1))
    v = torch.clamp(v / denom, 0.0, 1.0)
    return v.unsqueeze(-1)


def scoop_progress(env, command_name: str = "ee_pose") -> torch.Tensor:
    """Observation term: semantic scoop progress in [0, 1]. Shape (num_envs, 1)."""
    v = _command_metric_1d(env, command_name, "scoop_progress", default=0.0)
    v = torch.clamp(v, 0.0, 1.0)
    return v.unsqueeze(-1)


def final_waypoint_reached(env, command_name: str = "ee_pose") -> torch.Tensor:
    """Termination term: True when the final waypoint has been reached (per-env)."""
    term = env.command_manager.get_term(command_name)
    metrics = getattr(term, "metrics", None)
    if isinstance(metrics, dict):
        final_reached = metrics.get("final_reached", None)
        if final_reached is not None:
            if not torch.is_tensor(final_reached):
                final_reached = torch.as_tensor(final_reached, device=env.device)
            return final_reached if final_reached.dtype == torch.bool else final_reached > 0.5

    final_reached = getattr(term, "final_reached", None)
    if final_reached is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    if not torch.is_tensor(final_reached):
        final_reached = torch.as_tensor(final_reached, device=env.device)
    return final_reached if final_reached.dtype == torch.bool else final_reached > 0.5
