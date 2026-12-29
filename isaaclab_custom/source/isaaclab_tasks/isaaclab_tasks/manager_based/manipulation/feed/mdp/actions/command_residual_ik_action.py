# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Residual IK action around the feed command.

The policy outputs a 6D delta pose ``(dx, dy, dz, droll, dpitch, dyaw)`` that is applied on top of the
current pose command provided by the command manager (typically :class:`WaypointPoseCommand`).

This makes "follow the semantic command" the default behavior (zero action), and lets PPO learn small
task-specific corrections to maximize particle scooping/retention.
"""

from __future__ import annotations

import math
import torch

from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import ActionTerm
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.utils import configclass
import isaaclab.utils.math as math_utils


class CommandResidualIKAction(DifferentialInverseKinematicsAction):
    """Differential IK action term with residual pose deltas on top of the current command pose."""

    cfg: CommandResidualIKActionCfg

    def _compute_frame_jacobian(self) -> torch.Tensor:
        """Compute Jacobian of the target frame in the robot root frame.

        We override IsaacLab's default body-offset Jacobian adjustment here because our RM65 tasks commonly
        use a `body_offset` (Link6 -> spoon_tip). The pose composition uses the offset expressed in the *body*
        frame, therefore the translational Jacobian correction must use the rotated offset vector expressed in
        the *root* frame (i.e., `r = R_body * offset_pos`). Without this, differential IK can exhibit a
        systematic steady-state tracking error when targeting an offset tool point.
        """

        jacobian = self.jacobian_b
        if self.cfg.body_offset is None:
            return jacobian

        # Parent body pose in root frame (b), without the tool offset applied.
        ee_pos_w = self._asset.data.body_pos_w[:, self._body_idx]
        ee_quat_w = self._asset.data.body_quat_w[:, self._body_idx]
        root_pos_w = self._asset.data.root_pos_w
        root_quat_w = self._asset.data.root_quat_w
        ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

        # Offset vector expressed in the root frame.
        r_b = math_utils.quat_apply(ee_quat_b, self._offset_pos)
        jacobian[:, 0:3, :] += torch.bmm(-math_utils.skew_symmetric_matrix(r_b), jacobian[:, 3:, :])
        # NOTE: Angular velocity expressed in the root frame is identical for a rigidly attached offset frame.
        # Do not rotate the angular part of the Jacobian by `body_offset.rot` here.
        return jacobian

    def __init__(self, cfg: CommandResidualIKActionCfg, env):
        super().__init__(cfg, env)

        # Optional position-only IK controller used during the "orientation relaxed" insert phase.
        # This avoids the unintended side-effect of "zero rotation error" pose-IK, which constrains the solver
        # to keep the end-effector orientation fixed (can make the commanded position unreachable).
        pos_cfg = DifferentialIKControllerCfg(
            command_type="position",
            use_relative_mode=True,
            ik_method=str(self.cfg.controller.ik_method),
            ik_params=dict(self.cfg.controller.ik_params) if self.cfg.controller.ik_params is not None else None,
        )
        self._ik_controller_pos = DifferentialIKController(cfg=pos_cfg, num_envs=self.num_envs, device=self.device)
        self._use_position_ik = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        # Hysteresis state for depth-hold (prevents flip-flopping between pose IK and position-only IK).
        self._z_hold_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Optional joint clamp (used to keep shoulder/elbow "up" during scooping so the wrist joints do the insertion).
        self._joint_clamp_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._joint_clamp_indices: torch.Tensor | None = None
        self._joint_clamp_lower: torch.Tensor | None = None
        self._joint_clamp_upper: torch.Tensor | None = None
        clamp_map = getattr(self.cfg, "joint_pos_clamp", None) or {}
        if bool(getattr(self.cfg, "joint_pos_clamp_enable", False)) and clamp_map:
            indices: list[int] = []
            lower: list[float] = []
            upper: list[float] = []
            for name, bounds in clamp_map.items():
                if name not in self._joint_names:
                    continue
                if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                    continue
                lo, hi = float(bounds[0]), float(bounds[1])
                if not math.isfinite(lo):
                    lo = -1.0e9
                if not math.isfinite(hi):
                    hi = 1.0e9
                if hi < lo:
                    lo, hi = hi, lo
                indices.append(int(self._joint_names.index(name)))
                lower.append(lo)
                upper.append(hi)
            if indices:
                self._joint_clamp_indices = torch.as_tensor(indices, device=self.device, dtype=torch.long)
                self._joint_clamp_lower = torch.as_tensor(lower, device=self.device, dtype=torch.float32)
                self._joint_clamp_upper = torch.as_tensor(upper, device=self.device, dtype=torch.float32)

    def process_actions(self, actions: torch.Tensor):
        # store (optionally clipped) raw actions
        raw = actions
        if self.cfg.raw_action_clip is not None and float(self.cfg.raw_action_clip) > 0.0:
            raw = torch.clamp(raw, -float(self.cfg.raw_action_clip), float(self.cfg.raw_action_clip))
        self._raw_actions[:] = raw

        # scale + optional clip in action-space
        self._processed_actions[:] = self.raw_actions * self._scale
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )

        # base pose = command pose in robot root frame (b)
        cmd_term = self._env.command_manager.get_term(self.cfg.command_name)
        cmd_pose_b = getattr(cmd_term, "pose_command_b", None)
        if cmd_pose_b is None:
            cmd_pose_b = getattr(cmd_term, "command", None)
        if cmd_pose_b is None:
            raise AttributeError(
                f"Command term '{self.cfg.command_name}' does not expose 'pose_command_b'/'command' for residual IK."
            )
        cmd_pos_b = cmd_pose_b[:, 0:3]
        cmd_quat_b = cmd_pose_b[:, 3:7]
        # Desired position (b) used by IK after applying residual translation.
        des_pos_b = cmd_pos_b + self._processed_actions[:, 0:3]

        # Current end-effector pose (b) used for depth-hold gating and (optionally) legacy ori relax.
        ee_pos_b, ee_quat_b = self._compute_frame_pose()

        # ------------------------------------------------------------
        # Phase-conditioned orientation relaxation (B3)
        # ------------------------------------------------------------
        # Root cause being addressed:
        #   In pose-IK, large orientation error can dominate the 6D error vector and prevent the solver from
        #   driving the end-effector down to the commanded insertion depth. We relax the commanded orientation
        #   during the early insert phase so IK prioritizes position (especially Z). Once insertion progresses,
        #   we gradually restore the commanded orientation for sweeping/lifting.
        self._use_position_ik[:] = False
        if bool(getattr(self.cfg, "ori_relax_enable", False)):
            metrics = getattr(cmd_term, "metrics", None)
            waypoint_idx = getattr(cmd_term, "waypoint_idx", None)
            if isinstance(metrics, dict) and torch.is_tensor(waypoint_idx):
                phase = metrics.get("scoop_phase", None)
                insert_prog = metrics.get("scoop_insert_prog", None)
                if torch.is_tensor(phase) and torch.is_tensor(insert_prog):
                    wp_target = int(getattr(self.cfg, "ori_relax_waypoint_idx", 1))
                    wp_mask = waypoint_idx == wp_target
                    if torch.any(wp_mask):
                        start = float(getattr(self.cfg, "ori_relax_insert_start", 0.50))
                        band = max(float(getattr(self.cfg, "ori_relax_insert_band", 0.25)), 1.0e-6)
                        # Use position-only IK (recommended) while insert progress is below the start threshold.
                        if bool(getattr(self.cfg, "ori_relax_use_position_ik", True)):
                            relax = insert_prog < start
                            relax = torch.where(wp_mask, relax, torch.zeros_like(relax))
                            # Once sweep begins, fall back to pose-IK (track orientation).
                            relax = torch.where(phase.to(dtype=torch.int64) >= 1, torch.zeros_like(relax), relax)
                            self._use_position_ik[:] = relax
                        else:
                            # Legacy mode: blend commanded orientation toward current orientation.
                            # NOTE: This can unintentionally constrain rotation (axis-angle error -> 0) and make the
                            # commanded position unreachable for pose-IK. Prefer `ori_relax_use_position_ik=True`.
                            alpha = torch.clamp((insert_prog - start) / band, 0.0, 1.0)
                            alpha = torch.where(phase.to(dtype=torch.int64) >= 1, torch.ones_like(alpha), alpha)
                            alpha = torch.where(wp_mask, alpha, torch.ones_like(alpha))

                            _, axis_angle_err = math_utils.compute_pose_error(
                                ee_pos_b, ee_quat_b, ee_pos_b, cmd_quat_b, rot_error_type="axis_angle"
                            )
                            axis_angle_err = axis_angle_err * alpha.unsqueeze(1)
                            delta_pose = torch.cat((torch.zeros_like(ee_pos_b), axis_angle_err), dim=1)
                            _, cmd_quat_b_blend = math_utils.apply_delta_pose(ee_pos_b, ee_quat_b, delta_pose)
                            cmd_quat_b = cmd_quat_b_blend

        # ------------------------------------------------------------
        # Depth-hold: keep using position-only IK until Z is reached (B4)
        # ------------------------------------------------------------
        # When pose-IK is asked to satisfy a strict orientation, it may sacrifice position (especially Z) and
        # "hover" above the commanded insertion depth. This gate forces position-only IK while the tool is still
        # above the desired depth by a configurable margin, with hysteresis to avoid chatter.
        if bool(getattr(self.cfg, "z_hold_enable", True)):
            metrics = getattr(cmd_term, "metrics", None)
            waypoint_idx = getattr(cmd_term, "waypoint_idx", None)
            if isinstance(metrics, dict) and torch.is_tensor(waypoint_idx):
                phase = metrics.get("scoop_phase", None)
                if torch.is_tensor(phase):
                    # Only apply at the scoop waypoint and during insert/sweep (phase <= phase_max).
                    wp_target = int(getattr(self.cfg, "z_hold_waypoint_idx", 1))
                    phase_max = int(getattr(self.cfg, "z_hold_phase_max", 1))
                    wp_mask = waypoint_idx == wp_target
                    phase_mask = phase.to(dtype=torch.int64) <= phase_max
                    active_mask = wp_mask & phase_mask

                    # Compute world-frame Z error (tool_z - desired_z) to match eval/debug metrics.
                    root_pos_w = self._asset.data.root_pos_w
                    root_quat_w = self._asset.data.root_quat_w
                    ee_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, ee_pos_b)
                    des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, des_pos_b)
                    z_err = ee_pos_w[:, 2] - des_pos_w[:, 2]

                    enter = float(getattr(self.cfg, "z_hold_enter_m", 0.02))
                    exit = float(getattr(self.cfg, "z_hold_exit_m", 0.01))
                    if exit > enter:
                        exit = enter

                    # Reset state outside the active region.
                    self._z_hold_active = torch.where(active_mask, self._z_hold_active, torch.zeros_like(self._z_hold_active))
                    # Enter when hovering above desired depth.
                    enter_mask = active_mask & (~self._z_hold_active) & (z_err > enter)
                    self._z_hold_active = torch.where(enter_mask, torch.ones_like(self._z_hold_active), self._z_hold_active)
                    # Exit once close enough (or below) desired depth.
                    exit_mask = active_mask & self._z_hold_active & (z_err < exit)
                    self._z_hold_active = torch.where(exit_mask, torch.zeros_like(self._z_hold_active), self._z_hold_active)

                    self._use_position_ik |= self._z_hold_active

        # ------------------------------------------------------------
        # Optional joint clamp during scooping (user-tunable)
        # ------------------------------------------------------------
        self._joint_clamp_active[:] = False
        if self._joint_clamp_indices is not None:
            metrics = getattr(cmd_term, "metrics", None)
            waypoint_idx = getattr(cmd_term, "waypoint_idx", None)
            if isinstance(metrics, dict) and torch.is_tensor(waypoint_idx):
                phase = metrics.get("scoop_phase", None)
                if torch.is_tensor(phase):
                    wp_idx = int(getattr(self.cfg, "joint_pos_clamp_waypoint_idx", 1))
                    phase_min = int(getattr(self.cfg, "joint_pos_clamp_phase_min", 0))
                    phase_max = int(getattr(self.cfg, "joint_pos_clamp_phase_max", 1))
                    phase_i = phase.to(dtype=torch.int64)
                    active = (waypoint_idx == wp_idx) & (phase_i >= phase_min) & (phase_i <= phase_max)

                    # Optional gating by command blend progress (helps avoid "stuck before entry" when tight clamps
                    # prevent the arm from reaching the near-field insertion segment).
                    cmd_t_min = float(getattr(self.cfg, "joint_pos_clamp_cmd_t_min", 0.0))
                    if cmd_t_min > 0.0:
                        cmd_t = metrics.get("scoop_cmd_t", None)
                        if torch.is_tensor(cmd_t):
                            active = active & (cmd_t >= cmd_t_min)

                    self._joint_clamp_active[:] = active

        # Optional smooth Cartesian lookahead cap: prevents large waypoint transitions (e.g. lift -> mouth)
        # from commanding a 15+ cm single-step jump that generates high horizontal acceleration and spills
        # grains out of a shallow real stainless-steel spoon.
        max_ee_pos_step = getattr(self.cfg, "max_ee_pos_step_m", None)
        if max_ee_pos_step is not None and float(max_ee_pos_step) > 0.0:
            ee_pos_b, _ = self._compute_frame_pose()
            des_pos_b = cmd_pos_b + self._processed_actions[:, 0:3]
            delta_p = des_pos_b - ee_pos_b
            dist_p = torch.linalg.norm(delta_p, dim=-1, keepdim=True)
            scale_p = torch.clamp(float(max_ee_pos_step) / torch.clamp(dist_p, min=1.0e-8), max=1.0)
            cmd_pos_b = ee_pos_b + delta_p * scale_p - self._processed_actions[:, 0:3]

        # set IK desired pose = command_pose (+ residual delta pose)
        self._ik_controller.set_command(self._processed_actions, cmd_pos_b, cmd_quat_b)
        # set position-only IK desired (uses only dpos; rotation is unconstrained)
        if torch.any(self._use_position_ik):
            self._ik_controller_pos.set_command(self._processed_actions[:, 0:3], cmd_pos_b, cmd_quat_b)

    def apply_actions(self):
        # obtain quantities from simulation
        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
        joint_pos = self._asset.data.joint_pos[:, self._joint_ids]
        # compute the delta in joint-space
        if ee_quat_curr.norm() != 0:
            jacobian = self._compute_frame_jacobian()
            if torch.any(self._use_position_ik):
                # Mix position-only IK for relaxed envs and pose-IK for others.
                mask = self._use_position_ik
                if torch.all(mask):
                    joint_pos_des = self._ik_controller_pos.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
                else:
                    joint_pos_des_pos = self._ik_controller_pos.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
                    joint_pos_des_pose = self._ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
                    joint_pos_des = torch.where(mask.unsqueeze(1), joint_pos_des_pos, joint_pos_des_pose)
            else:
                joint_pos_des = self._ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
        else:
            joint_pos_des = joint_pos.clone()

        # Apply optional joint clamp (per-env mask).
        if self._joint_clamp_indices is not None and torch.any(self._joint_clamp_active):
            idxs = self._joint_clamp_indices
            lower = self._joint_clamp_lower
            upper = self._joint_clamp_upper
            # clamp only the configured joints; mask keeps other envs untouched
            clamped = torch.clamp(joint_pos_des[:, idxs], lower, upper)
            joint_pos_des[:, idxs] = torch.where(self._joint_clamp_active.unsqueeze(1), clamped, joint_pos_des[:, idxs])

        # Smooth per-step joint increment cap prevents sudden waypoint jumps from flinging food out of the spoon.
        # Scale all joints uniformly by `max_dq / max(|dq|)` so `J @ dq` preserves the exact Cartesian direction
        # and level spoon orientation instead of warping laterally under per-joint clamping.
        max_dq = getattr(self.cfg, "max_joint_delta_rad", None)
        if max_dq is not None and float(max_dq) > 0.0:
            dq_raw = joint_pos_des - joint_pos
            max_abs = torch.amax(torch.abs(dq_raw), dim=-1, keepdim=True)
            scale = torch.clamp(float(max_dq) / torch.clamp(max_abs, min=1.0e-8), max=1.0)
            joint_pos_des = joint_pos + dq_raw * scale

        # set the joint position command
        self._asset.set_joint_position_target(joint_pos_des, self._joint_ids)


@configclass
class CommandResidualIKActionCfg(DifferentialInverseKinematicsActionCfg):
    """Configuration for residual IK action term."""

    class_type: type[ActionTerm] = CommandResidualIKAction

    command_name: str = "ee_pose"
    """Name of the command term providing the base pose."""

    raw_action_clip: float | None = 1.0
    """Clips raw actions (pre-scale) to [-raw_action_clip, raw_action_clip]. Set <=0 or None to disable."""

    # --- Phase-conditioned orientation relaxation (optional) ---
    ori_relax_enable: bool = False
    """Whether to relax commanded orientation during the insert phase to prioritize reaching depth."""

    ori_relax_waypoint_idx: int = 1
    """Waypoint index at which orientation relaxation is active (default: 1, the scoop waypoint)."""

    ori_relax_insert_start: float = 0.50
    """Insert progress at which we start restoring commanded orientation."""

    ori_relax_insert_band: float = 0.25
    """Progress band over which orientation tracking ramps from 0 -> 1."""

    ori_relax_use_position_ik: bool = True
    """If True, use position-only IK during the relaxed insert phase (recommended).

    This avoids unintentionally constraining rotation when axis-angle error is driven to ~0 in pose-IK.
    """

    # --- Z depth-hold (optional but recommended) ---
    z_hold_enable: bool = True
    """Whether to force position-only IK when the tool is still above the commanded depth during scooping."""

    z_hold_waypoint_idx: int = 1
    """Waypoint index at which Z depth-hold is active (default: 1, the scoop waypoint)."""

    z_hold_phase_max: int = 1
    """Maximum scoop phase index (inclusive) where Z depth-hold is applied (default: 1 = insert+sweep)."""

    z_hold_enter_m: float = 0.02
    """Enter depth-hold when (tool_z - desired_z) exceeds this threshold (meters)."""

    z_hold_exit_m: float = 0.01
    """Exit depth-hold when (tool_z - desired_z) falls below this threshold (meters)."""

    # --- Joint pose clamp (optional) ---
    joint_pos_clamp_enable: bool = False
    """Whether to clamp selected joint angles during scooping (e.g., keep shoulder/elbow 'up')."""

    joint_pos_clamp: dict[str, tuple[float, float]] | None = None
    """Joint angle clamp map (radians): {joint_name: (lower, upper)}."""

    joint_pos_clamp_waypoint_idx: int = 1
    """Waypoint index at which joint clamping is active."""

    joint_pos_clamp_phase_min: int = 0
    """Minimum scoop phase index (inclusive) where joint clamping is applied."""

    joint_pos_clamp_phase_max: int = 1
    """Maximum scoop phase index (inclusive) where joint clamping is applied."""

    joint_pos_clamp_cmd_t_min: float = 0.0
    """Minimum ``scoop_cmd_t`` required to enable joint clamping (0 disables this gate)."""

    max_joint_delta_rad: float | None = None
    """Optional per-step joint position delta cap (radians) for smooth, spill-free transport."""

    max_ee_pos_step_m: float | None = None
    """Optional Cartesian lookahead cap (m) on desired EE position relative to current EE position."""
