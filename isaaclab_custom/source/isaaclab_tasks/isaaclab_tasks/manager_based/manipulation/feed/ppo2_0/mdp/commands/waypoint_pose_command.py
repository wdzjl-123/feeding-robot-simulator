# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Waypoint pose command term for the feeding task (PPO 2.0).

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
    from isaaclab_tasks.manager_based.manipulation.feed.ppo2_0.config.rm65.ppo import food_particles as food_utils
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
        self._scoop_path_dist = torch.zeros(self.num_envs, device=self.device)
        self._debug_waypoint = os.getenv("RM65_WP_DEBUG", "0").strip().lower() not in ("0", "false", "no", "off")
        try:
            self._debug_every = max(1, int(os.getenv("RM65_WP_DEBUG_EVERY", "300")))
        except Exception:
            self._debug_every = 300
        self._debug_counter = 0
        if self._scoop_path_mode not in ("line", "arc", "inout", "insert_out", "semantic_v1", "semantic"):
            self._scoop_path_mode = "line"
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
        self._wp_tool_quat_local = torch.stack([q_tool_yaw, q_tool_yaw_tilt, q_tool_yaw], dim=0)
        if any(
            float(getattr(cfg, name, 0.0)) != 0.0
            for name in ("tool_frame_yaw_deg", "tool_frame_pitch_deg", "tool_frame_roll_deg")
        ):
            frame_quat = quat_mul(q_tool_frame_yaw, quat_mul(q_tool_frame_pitch, q_tool_frame_roll))
            if frame_quat.dim() == 1:
                frame_quat = frame_quat.unsqueeze(0).expand_as(self._wp_tool_quat_local)
            self._wp_tool_quat_local = quat_mul(frame_quat, self._wp_tool_quat_local)
        self._last_wp = self._wp_tool_quat_local.shape[0] - 1
        # Cache the current tool orientation as "home" to reduce wrist twist.
        self._home_tool_quat_w = self.robot.data.body_quat_w[:, self.body_idx].clone()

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
        print(
            "[WaypointPoseCommand] body_name="
            f"{cfg.body_name}, pos_threshold={cfg.pos_threshold}, "
            f"ori_threshold={cfg.ori_threshold}, hold_steps={cfg.hold_steps}, "
            f"tool_yaw_deg={cfg.tool_yaw_deg}, tool_frame_yaw_deg={getattr(cfg, 'tool_frame_yaw_deg', 0.0)}, "
            f"tool_frame_pitch_deg={getattr(cfg, 'tool_frame_pitch_deg', 0.0)}, "
            f"tool_frame_roll_deg={getattr(cfg, 'tool_frame_roll_deg', 0.0)}, "
            f"scoop_tilt_deg={cfg.scoop_tilt_deg}, "
            f"spoon_offset_pos(m)={self._spoon_offset_pos.tolist()}, "
            f"spoon_offset_quat(wxyz)={self._spoon_offset_quat.tolist()}",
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
        self.metrics["min_dist_to_wp"] = torch.full(
            (self.num_envs,),
            float("inf"),
            device=self.device,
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
        self.metrics["scoop_progress_max"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["scoop_progress_delta_sum"] = torch.zeros(self.num_envs, device=self.device)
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
        self.metrics["final_hit_step"][env_ids] = 0.0
        self.metrics["advance"][env_ids] = 0.0
        self._scoop_progress[env_ids] = 0.0
        self._scoop_progress_delta[env_ids] = 0.0
        self._scoop_path_dist[env_ids] = 0.0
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
        within = pos_ok & ori_ok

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
            scoop_mask,
            self._scoop_progress,
            torch.zeros_like(self._scoop_progress),
        )
        self.metrics["scoop_progress_delta"][:] = torch.where(
            scoop_mask,
            self._scoop_progress_delta,
            torch.zeros_like(self._scoop_progress_delta),
        )
        self.metrics["scoop_path_dist"][:] = torch.where(
            scoop_mask,
            self._scoop_path_dist,
            torch.zeros_like(self._scoop_path_dist),
        )
        self.metrics["scoop_progress_max"] = torch.maximum(
            self.metrics["scoop_progress_max"],
            self.metrics["scoop_progress"],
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
                path_dist = torch.minimum(dist1, dist2)

                target_s = torch.clamp(progress + self._scoop_path_lead, 0.0, 1.0)
                target_len = target_s * total_len
                t_seg1 = torch.clamp(target_len / seg1_len, 0.0, 1.0)
                t_seg2 = torch.clamp((target_len - seg1_len) / seg2_len, 0.0, 1.0)
                goal_seg1 = entry_start + seg1 * t_seg1.unsqueeze(1)
                goal_seg2 = entry_end + seg2 * t_seg2.unsqueeze(1)
                scoop_goal = torch.where((target_len <= seg1_len).unsqueeze(1), goal_seg1, goal_seg2)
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
                        lift_height_t = torch.where(
                            valid,
                            torch.clamp(z_max + self._scoop_auto_lift_margin - insert_end_z, min=0.01),
                            lift_height_t,
                        )
                        wp_bottom_sem = wp_bottom.clone()
                        wp_bottom_sem[valid, 2] = bowl_pos_w[:, 2][valid] + target_z[valid]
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

                t2 = torch.sum((tool_pos_w - insert_end) * seg2, dim=1) / seg2_len_sq
                t2 = torch.clamp(t2, 0.0, 1.0)
                proj2 = insert_end + seg2 * t2.unsqueeze(1)
                dist2 = torch.linalg.norm(tool_pos_w - proj2, dim=1)
                prog2 = (seg1_len + t2 * seg2_len) / total_len

                t3 = torch.sum((tool_pos_w - sweep_end) * seg3, dim=1) / seg3_len_sq
                t3 = torch.clamp(t3, 0.0, 1.0)
                proj3 = sweep_end + seg3 * t3.unsqueeze(1)
                dist3 = torch.linalg.norm(tool_pos_w - proj3, dim=1)
                prog3 = (seg1_len + seg2_len + t3 * seg3_len) / total_len

                use12 = dist1 <= dist2
                best_dist12 = torch.where(use12, dist1, dist2)
                best_prog12 = torch.where(use12, prog1, prog2)
                use123 = best_dist12 <= dist3
                path_dist = torch.where(use123, best_dist12, dist3)
                progress = torch.maximum(prev, torch.where(use123, best_prog12, prog3))

                target_s = torch.clamp(progress + self._scoop_path_lead, 0.0, 1.0)
                target_len = target_s * total_len
                t_seg1 = torch.clamp(target_len / seg1_len, 0.0, 1.0)
                t_seg2 = torch.clamp((target_len - seg1_len) / seg2_len, 0.0, 1.0)
                t_seg3 = torch.clamp((target_len - seg1_len - seg2_len) / seg3_len, 0.0, 1.0)
                goal_seg1 = entry_start + seg1 * t_seg1.unsqueeze(1)
                goal_seg2 = insert_end + seg2 * t_seg2.unsqueeze(1)
                goal_seg3 = sweep_end + seg3 * t_seg3.unsqueeze(1)
                scoop_goal = torch.where(
                    (target_len <= seg1_len).unsqueeze(1),
                    goal_seg1,
                    torch.where((target_len <= (seg1_len + seg2_len)).unsqueeze(1), goal_seg2, goal_seg3),
                )
            progress = torch.where(idx == 1, progress, torch.zeros_like(progress))
            self._scoop_progress[env_ids] = progress
            delta = torch.clamp(progress - prev, min=0.0)
            self._scoop_progress_delta[env_ids] = torch.where(idx == 1, delta, torch.zeros_like(delta))
            self._scoop_path_dist[env_ids] = torch.where(idx == 1, path_dist, torch.zeros_like(path_dist))
            goal_pos_w = torch.where(idx[:, None] == 1, scoop_goal, goal_pos_w)
        else:
            self._scoop_path_dist[env_ids] = 0.0

        # tool orientation in world, per waypoint (home orientation + local tilt)
        tool_quat_w = quat_mul(self._home_tool_quat_w[env_ids], self._wp_tool_quat_local[idx])

        # convert spoon goal -> flange goal (world)
        inv_offset_quat = quat_conjugate(self._spoon_offset_quat).unsqueeze(0).expand_as(tool_quat_w)
        flange_quat_w = quat_mul(tool_quat_w, inv_offset_quat)
        offset_pos = self._spoon_offset_pos
        if offset_pos.dim() == 1:
            offset_pos = offset_pos.unsqueeze(0)
        offset_pos = offset_pos.expand_as(goal_pos_w)
        offset_pos_w = quat_apply(flange_quat_w, offset_pos)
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
    """Configuration for :class:`WaypointPoseCommand`. """

    class_type: type = WaypointPoseCommand
    # Disable random resampling (we advance deterministically via waypoint logic).
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    asset_name: str = MISSING
    """Name of the robot asset in the scene."""

    body_name: str = MISSING
    """Name of the body to command (end-effector link)."""

    pos_threshold: float = 0.08
    """Position success threshold in meters."""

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

    scoop_tilt_deg: float = 10.0
    """Scoop tilt (deg) about +Y at the scoop waypoint."""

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
