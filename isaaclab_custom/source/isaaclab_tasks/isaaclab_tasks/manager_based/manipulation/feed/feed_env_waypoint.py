"""Waypoint-based feed environment with spoon-level reward shaping."""

from __future__ import annotations

import math
import os
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import math as math_utils
from isaaclab.utils.math import quat_apply


class MyCobotReachWaypointEnv(ManagerBasedRLEnv):
    """Adds waypoint command switching and spoon-level constraint reward."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        # Preserve food-region descriptors on the runtime environment.  The
        # rigid-food config keeps a tuple for legacy reward APIs while also
        # carrying the exact cavity-SDF descriptor used by physical viewers.
        self._food_spoon_box = getattr(cfg, "_food_spoon_box", None)
        cavity_sdf_box = getattr(cfg, "_food_cavity_sdf_box", None)
        self._food_cavity_sdf_box = dict(cavity_sdf_box) if isinstance(cavity_sdf_box, dict) else None
        self.ee_body_name = cfg.commands.ee_pose.body_name
        self._ee_body_idx = None
        # Fixed flange->spoon transform (Link6 to spoon frame): +Z 0.04m, +90deg about X.
        # We apply its inverse to goal poses so commanding Link6 aligns the spoon.
        # Offset from flange to spoon tip (meters). Adjusted to 0.15 to account for flange thickness + spoon length.
        self._spoon_offset_pos = torch.tensor([0.0, 0.0, 0.15], device=self.device)
        # quat for +90deg about X: [cos(45), sin(45),0,0] in wxyz order
        self._spoon_offset_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], device=self.device)
        if self.ee_body_name in ("spoon", "spoon_tip"):
            self._spoon_offset_pos.zero_()
            self._spoon_offset_quat[:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        # Per-env static offsets for bowl/mouth in world = env_origin + offset
        self._bowl_offset_w = torch.tensor(cfg.scene.bowl.init_state.pos, device=self.device)
        mouth_prim_path = str(getattr(cfg.scene.mouth, "prim_path", ""))
        if "/Face/" in mouth_prim_path:
            face_pos_w = torch.tensor(cfg.scene.face.init_state.pos, device=self.device)
            face_rot_w = torch.tensor(cfg.scene.face.init_state.rot, device=self.device)
            face_scale_cfg = getattr(cfg.scene.face.spawn, "scale", None)
            if face_scale_cfg is None:
                face_scale = torch.ones(3, device=self.device)
            elif isinstance(face_scale_cfg, (int, float)):
                face_scale = torch.tensor([face_scale_cfg] * 3, device=self.device)
            else:
                face_scale = torch.tensor(face_scale_cfg, device=self.device)
            mouth_local = torch.tensor(cfg.scene.mouth.init_state.pos, device=self.device)
            self._mouth_offset_w = face_pos_w + quat_apply(face_rot_w, mouth_local * face_scale)
        else:
            self._mouth_offset_w = torch.tensor(cfg.scene.mouth.init_state.pos, device=self.device)
        # three-phase waypoints: above bowl, scoop point, mouth
        wp_above_z = float(os.getenv("RM65_WP_ABOVE_Z", "0.15"))
        wp_bottom_z = float(os.getenv("RM65_WP_BOTTOM_Z", "0.03"))
        self._wp_offset_above = torch.tensor([0.0, 0.0, wp_above_z], device=self.device)
        self._wp_offset_bottom = torch.tensor([0.0, 0.0, wp_bottom_z], device=self.device)
        self._phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # phase-dependent spoon orientations: tool yaw on approach, yaw + tilt while scooping, yaw to feed
        cmd_cfg = cfg.commands.ee_pose
        tool_yaw_deg = float(getattr(cmd_cfg, "tool_yaw_deg", 0.0))
        scoop_tilt_deg = float(getattr(cmd_cfg, "scoop_tilt_deg", 10.0))
        tool_yaw_rad = math.radians(tool_yaw_deg)
        scoop_tilt_rad = math.radians(scoop_tilt_deg)
        yaw_half = torch.tensor(tool_yaw_rad / 2.0, device=self.device)
        tilt_half = torch.tensor(scoop_tilt_rad / 2.0, device=self.device)
        sin_yaw = torch.sin(yaw_half)
        cos_yaw = torch.cos(yaw_half)
        sin_tilt = torch.sin(tilt_half)
        cos_tilt = torch.cos(tilt_half)
        # All quaternions are wxyz. +Z yaw is [cos/2, 0, 0, sin/2]; +Y tilt is [cos/2, 0, sin/2, 0].
        zero = torch.zeros_like(cos_yaw)
        q_tool_yaw = torch.stack([cos_yaw, zero, zero, sin_yaw])
        q_tilt_y = torch.stack([cos_tilt, zero, sin_tilt, zero])
        q_tool_yaw_tilt = math_utils.quat_mul(q_tool_yaw, q_tilt_y)
        self._phase_target_quat = torch.stack([q_tool_yaw, q_tool_yaw_tilt, q_tool_yaw], dim=0)

    def step(self, actions):
        # If ee_pose is still UniformPoseCommand, we overwrite its pose_command_b each step using waypoint targets.
        # If the task uses WaypointPoseCommand (has per-env waypoint_idx), do not interfere.
        cmd_term = self.command_manager.get_term("ee_pose")
        using_waypoint_term = hasattr(cmd_term, "waypoint_idx")
        if using_waypoint_term:
            # keep env-side phase in sync for reward shaping/debug
            self._phase = cmd_term.waypoint_idx.to(self._phase.device)
        else:
            self._update_waypoint_command()

        out = super().step(actions)

        # Sync phase again after the base step (command_manager.compute runs at the end of ManagerBasedRLEnv.step).
        if using_waypoint_term:
            cmd_term = self.command_manager.get_term("ee_pose")
            if hasattr(cmd_term, "waypoint_idx"):
                self._phase = cmd_term.waypoint_idx.to(self._phase.device)

        return out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # reset phase to 0 on episode reset
        if env_ids is None:
            self._phase.zero_()
        else:
            self._phase[env_ids] = 0
        return super()._reset_idx(env_ids)

    def _update_rewards(self):
        super()._update_rewards()
        # spoon-level constraint: align EE z-axis with world z
        ee_q = self.scene["robot"].data.body_state_w[self.ee_body_name, "q"]
        ee_z = quat_apply(ee_q, torch.tensor([0.0, 0.0, 1.0], device=self.device))
        cos_err = 1.0 - torch.sum(ee_z * torch.tensor([0.0, 0.0, 1.0], device=self.device), dim=-1).clamp(-1, 1)
        # weaker level penalty during scoop (phase 1), stronger during feed (phase 2)
        level_weight = torch.where(self._phase == 1, 0.05, 0.2)
        spoon_level_penalty = -level_weight * cos_err.pow(2)
        self._reward_buf += spoon_level_penalty

    def _update_waypoint_command(self):
        # resolve body index once
        if self._ee_body_idx is None:
            self._ee_body_idx = self.scene["robot"].find_bodies(self.ee_body_name)[0][0]
        # current EE world position
        ee_pos = self.scene["robot"].data.body_pos_w[:, self._ee_body_idx]
        # choose current waypoint
        env_origins = self.scene.env_origins
        bowl_pos_w = env_origins + self._bowl_offset_w
        mouth_pos_w = env_origins + self._mouth_offset_w
        wp_above = bowl_pos_w + self._wp_offset_above
        wp_bottom = bowl_pos_w + self._wp_offset_bottom
        wp_mouth = mouth_pos_w
        goal_pos = torch.where(self._phase[:, None] == 0, wp_above, torch.where(self._phase[:, None] == 1, wp_bottom, wp_mouth))
        # phase transitions
        dist = torch.norm(ee_pos - goal_pos, dim=-1)
        self._phase = torch.where((self._phase == 0) & (dist < 0.05), 1, self._phase)
        self._phase = torch.where((self._phase == 1) & (dist < 0.05), 2, self._phase)
        # update command buffer
        cmd = self.command_manager.get_term("ee_pose")
        tool_quat_w = self._phase_target_quat[self._phase]
        offset_quat = self._spoon_offset_quat.unsqueeze(0).expand_as(tool_quat_w)
        inv_offset_quat = math_utils.quat_conjugate(offset_quat)
        flange_quat_w = math_utils.quat_mul(tool_quat_w, inv_offset_quat)
        offset_pos_world = quat_apply(flange_quat_w, self._spoon_offset_pos.expand_as(goal_pos))
        target_pos_world = goal_pos - offset_pos_world

        # transform world target -> robot root frame before writing pose_command_b
        root_pos_w = self.scene["robot"].data.root_pos_w
        root_quat_w = self.scene["robot"].data.root_quat_w
        root_quat_conj = math_utils.quat_conjugate(root_quat_w)
        target_pos_b = quat_apply(root_quat_conj, target_pos_world - root_pos_w)
        flange_quat_b = math_utils.quat_mul(root_quat_conj, flange_quat_w)

        cmd.pose_command_b[:, :3] = target_pos_b
        cmd.pose_command_b[:, 3:] = flange_quat_b


class RM65ReachWaypointEnv(MyCobotReachWaypointEnv):
    """RM65 waypoint feed env (alias of MyCobotReachWaypointEnv for clarity)."""

    pass
