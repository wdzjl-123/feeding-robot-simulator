"""Park-style rule-based FSM waypoint command for the RM65 feeding task.

High-level: 3-stage waypoint FSM (above bowl -> scoop -> mouth) using *only* rule triggers:
  - position/orientation threshold (with hold steps)
  - particle-in-spoon ratio threshold (for scoop -> mouth transition)

Low-level is handled separately via IK/PD action terms (e.g., Differential IK tracking).

Safety tools (hard constraints):
  - Near-mouth speed limit (caps commanded cartesian step size / angular step)
  - Out-of-bounds clamp (keeps commanded target within a corridor between bowl and mouth)
"""

from __future__ import annotations

import math
import sys
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_euler_xyz, quat_mul

from isaaclab_tasks.manager_based.manipulation.feed.mdp.commands.waypoint_pose_command import (
    WaypointPoseCommand,
    WaypointPoseCommandCfg,
)

try:
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles as food_utils
except Exception:  # pragma: no cover - optional dependency when running without food particles
    food_utils = None


def _clamp_pose_rate_near_target(
    curr_pos_w: torch.Tensor,
    curr_quat_w: torch.Tensor,
    des_pos_w: torch.Tensor,
    des_quat_w: torch.Tensor,
    max_lin_step: float,
    max_ang_step: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamp desired pose change from current pose by max step sizes (vectorized).

    Returns:
        (pos_w, quat_w, lin_scale) where lin_scale is the per-env scaling applied to translation (1.0 means no clamp).
    """
    # ---- translation clamp (cartesian) ----
    delta = des_pos_w - curr_pos_w
    dist = torch.linalg.norm(delta, dim=-1).clamp(min=1.0e-9)
    max_step_t = torch.as_tensor(max_lin_step, device=dist.device, dtype=dist.dtype)
    lin_scale = torch.minimum(torch.ones_like(dist), max_step_t / dist)
    pos_w = curr_pos_w + delta * lin_scale.unsqueeze(-1)

    # ---- orientation clamp (axis-angle on shortest path) ----
    if max_ang_step <= 0.0:
        return pos_w, des_quat_w, lin_scale

    # relative rotation from current -> desired (q_rel = q_des * conj(q_curr))
    q_rel = quat_mul(des_quat_w, quat_conjugate(curr_quat_w))
    # shortest path: ensure w >= 0
    flip = q_rel[:, 0] < 0.0
    q_rel = torch.where(flip.unsqueeze(-1), -q_rel, q_rel)

    qw = q_rel[:, 0].clamp(-1.0, 1.0)
    half_angle = torch.acos(qw)
    angle = 2.0 * half_angle

    max_ang_t = torch.as_tensor(max_ang_step, device=angle.device, dtype=angle.dtype)
    over = angle > max_ang_t
    if not torch.any(over):
        return pos_w, des_quat_w, lin_scale

    # axis from q_rel.xyz / sin(angle/2)
    sin_half = torch.sin(half_angle).clamp(min=1.0e-9)
    axis = q_rel[:, 1:4] / sin_half.unsqueeze(-1)
    axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp(min=1.0e-9)

    new_half = 0.5 * max_ang_t
    q_delta = torch.zeros_like(q_rel)
    q_delta[:, 0] = torch.cos(new_half)
    q_delta[:, 1:4] = axis * torch.sin(new_half)
    quat_w_limited = quat_mul(q_delta, curr_quat_w)
    quat_w = torch.where(over.unsqueeze(-1), quat_w_limited, des_quat_w)
    return pos_w, quat_w, lin_scale


class ParkFsmWaypointPoseCommand(WaypointPoseCommand):
    """Rule-based FSM variant of :class:`WaypointPoseCommand`."""

    cfg: "ParkFsmWaypointPoseCommandCfg"

    def __init__(self, cfg: "ParkFsmWaypointPoseCommandCfg", env):
        super().__init__(cfg, env)

        self._fsm_particle_ratio_threshold = float(cfg.fsm_particle_ratio_threshold)
        thr_end = getattr(cfg, "fsm_particle_ratio_threshold_end", None)
        if thr_end is None:
            self._fsm_particle_ratio_threshold_end = float(self._fsm_particle_ratio_threshold)
        else:
            self._fsm_particle_ratio_threshold_end = float(thr_end)
        self._fsm_particle_gate_enable = bool(cfg.fsm_particle_gate_enable)
        self._fsm_ratio_hold_steps = int(getattr(cfg, "fsm_ratio_hold_steps", 1))
        self._ratio_hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Closed-loop scoop exit controls (wp1 -> wp2):
        #  - Require clearing the bowl rim (tool_z > rim_z + margin) and settling for a few steps.
        #  - Optionally retry the scoop if end-of-scoop retention is below a threshold.
        self._fsm_scoop_exit_require_rim_gate = bool(getattr(cfg, "fsm_scoop_exit_require_rim_gate", True))
        self._fsm_scoop_exit_require_within = bool(getattr(cfg, "fsm_scoop_exit_require_within", False))
        self._fsm_scoop_exit_rim_dz_min = float(getattr(cfg, "fsm_scoop_exit_rim_dz_min", 0.0))
        self._fsm_scoop_exit_settle_steps_min = int(max(0, getattr(cfg, "fsm_scoop_exit_settle_steps_min", 10)))
        self._fsm_scoop_exit_settle_steps_max = int(max(0, getattr(cfg, "fsm_scoop_exit_settle_steps_max", 120)))
        self._fsm_retain_hold_steps = int(max(1, getattr(cfg, "fsm_retain_hold_steps", 5)))
        self._fsm_scoop_max_retries = int(max(0, getattr(cfg, "fsm_scoop_max_retries", 2)))
        self._fsm_scoop_timeout_steps = int(max(0, getattr(cfg, "fsm_scoop_timeout_steps", 0)))

        # Closed-loop retain pose override:
        # Freeze pose near/above the rim and smoothly rotate into a "retain" orientation to reduce spillage.
        self._fsm_retain_pose_enable = bool(getattr(cfg, "fsm_retain_pose_enable", True))
        self._fsm_retain_pose_start_dz = float(getattr(cfg, "fsm_retain_pose_start_dz", 0.0))
        self._fsm_retain_pose_ramp_steps = int(max(0, getattr(cfg, "fsm_retain_pose_ramp_steps", 30)))
        self._fsm_retain_pose_z_extra = float(getattr(cfg, "fsm_retain_pose_z_extra", 0.0))
        self._fsm_retain_pose_min_scoop_steps = int(max(0, getattr(cfg, "fsm_retain_pose_min_scoop_steps", 60)))
        retain_rpy_deg = getattr(cfg, "fsm_retain_pose_rpy_deg", (180.0, 0.0, 0.0))
        try:
            rr, rp, ry = retain_rpy_deg
        except Exception:
            rr, rp, ry = (180.0, 0.0, 0.0)
        r = torch.tensor(math.radians(float(rr)), device=self.device, dtype=torch.float32)
        p = torch.tensor(math.radians(float(rp)), device=self.device, dtype=torch.float32)
        y = torch.tensor(math.radians(float(ry)), device=self.device, dtype=torch.float32)
        self._retain_offset_quat_local = quat_from_euler_xyz(r, p, y).to(device=self.device, dtype=torch.float32)

        self._scoop_acquired = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._scoop_settle_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._retain_hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._scoop_retry_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._scoop_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._retain_pose_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._retain_pose_pos_b = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self._retain_pose_quat_b0 = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self._retain_pose_quat_b0[:, 0] = 1.0
        self._retain_pose_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self._safety_enable = bool(cfg.safety_enable)
        self._safety_corridor_xy_margin = float(cfg.safety_corridor_xy_margin)
        self._safety_corridor_z_margin = float(cfg.safety_corridor_z_margin)
        self._safety_mouth_near_dist = float(cfg.safety_mouth_near_dist)
        self._safety_mouth_min_dist = float(cfg.safety_mouth_min_dist)
        self._safety_mouth_max_lin_speed = float(cfg.safety_mouth_max_lin_speed)
        self._safety_mouth_max_ang_speed = float(cfg.safety_mouth_max_ang_speed)

        self._last_dt = float(getattr(env, "step_dt", 0.0))

        # FSM/safety debug metrics (kept as tensors so CommandTerm.reset can average/reset them)
        self.metrics.setdefault("fsm_particle_ratio", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_particle_ok", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_particle_hold", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_stage", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_acquired", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_rim_ok", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_settle", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_retain_ok", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_retain_hold", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_retry", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_retry_count", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_scoop_steps", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("fsm_retain_pose_active", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("safety_near_mouth", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("safety_lin_scale", torch.ones(self.num_envs, device=self.device))
        self.metrics.setdefault("safety_oob_clamp", torch.zeros(self.num_envs, device=self.device))

    def compute(self, dt: float):  # noqa: D102
        self._last_dt = float(dt)
        return super().compute(dt)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Force FSM to start from "above bowl" on every reset.
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        if not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.waypoint_idx[env_ids] = 0
        self.final_reached[env_ids] = False
        self._hold_counter[env_ids] = 0
        self._ratio_hold_counter[env_ids] = 0
        self._scoop_acquired[env_ids] = False
        self._scoop_settle_counter[env_ids] = 0
        self._retain_hold_counter[env_ids] = 0
        self._scoop_retry_count[env_ids] = 0
        self._scoop_steps[env_ids] = 0
        self._retain_pose_active[env_ids] = False
        self._retain_pose_pos_b[env_ids, :] = 0.0
        self._retain_pose_quat_b0[env_ids, :] = 0.0
        self._retain_pose_quat_b0[env_ids, 0] = 1.0
        self._retain_pose_step[env_ids] = 0
        self._set_pose_command_from_waypoints(env_ids=env_ids)

    def _food_particle_ratio(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (ratio, ok_mask, gate_active_mask).

        Notes:
        - If particle gating is disabled or unavailable, gate_active_mask is False and ok_mask is True
          so the FSM does not block on particle signals.
        """
        ratio = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        ok = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if not self._fsm_particle_gate_enable:
            return ratio, ok, active
        if food_utils is None:
            return ratio, ok, active
        if not bool(getattr(self._env.cfg, "_food_enable", False)):
            return ratio, ok, active

        particle_count = int(getattr(self._env.cfg, "_food_particle_count", 0))
        spoon_box = getattr(self._env.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
        bowl_radius = float(getattr(self._env.cfg, "_scoop_bowl_radius", 0.06))
        reward_every = int(getattr(self._env.cfg, "_food_reward_every", 1))
        reward_norm_count = int(getattr(self._env.cfg, "_food_reward_norm_count", 0))

        ratio = food_utils.food_particle_in_spoon_ratio(
            env=self._env,
            bowl_name=str(getattr(self.cfg, "bowl_name", "bowl")),
            tool_body_name=str(self.body_name),
            particle_count=particle_count,
            spoon_box=spoon_box,
            bowl_radius=bowl_radius,
            reward_every=reward_every,
            reward_norm_count=reward_norm_count,
        ).to(device=self.device, dtype=torch.float32)
        ok = ratio >= float(self._fsm_particle_ratio_threshold)
        active = torch.ones_like(ok)
        return ratio, ok, active

    def _apply_safety_filters(self):
        if not self._safety_enable:
            self.metrics["safety_near_mouth"].zero_()
            self.metrics["safety_lin_scale"].fill_(1.0)
            self.metrics["safety_oob_clamp"].zero_()
            return

        dt = float(self._last_dt)
        # desired pose in world (for the commanded body)
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w
        des_pos_w = root_pos_w + quat_apply(root_quat_w, self.pose_command_b[:, :3])
        des_quat_w = quat_mul(root_quat_w, self.pose_command_b[:, 3:7])

        # anchors (world)
        env_origins = self._env.scene.env_origins
        bowl_pos_w = env_origins + self._bowl_offset_w
        mouth_pos_w = env_origins + self._mouth_offset_w

        # out-of-bounds corridor clamp (hard constraint)
        xy_m = torch.as_tensor(self._safety_corridor_xy_margin, device=self.device, dtype=des_pos_w.dtype)
        z_m = torch.as_tensor(self._safety_corridor_z_margin, device=self.device, dtype=des_pos_w.dtype)
        margin = torch.stack([xy_m, xy_m, z_m])
        lower = torch.minimum(bowl_pos_w, mouth_pos_w) - margin
        upper = torch.maximum(bowl_pos_w, mouth_pos_w) + margin
        pos_corr = torch.clamp(des_pos_w, min=lower, max=upper)
        oob = torch.any(torch.abs(pos_corr - des_pos_w) > 1.0e-6, dim=-1)

        # near-mouth speed clamp (hard constraint)
        curr_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
        curr_quat_w = self.robot.data.body_quat_w[:, self.body_idx]
        dist_to_mouth = torch.linalg.norm(curr_pos_w - mouth_pos_w, dim=-1)
        near_mouth = (self.waypoint_idx >= self._last_wp) & (dist_to_mouth <= float(self._safety_mouth_near_dist))
        max_lin_step = max(0.0, float(self._safety_mouth_max_lin_speed) * dt)
        max_ang_step = max(0.0, float(self._safety_mouth_max_ang_speed) * dt)
        pos_limited, quat_limited, lin_scale = _clamp_pose_rate_near_target(
            curr_pos_w=curr_pos_w,
            curr_quat_w=curr_quat_w,
            des_pos_w=pos_corr,
            des_quat_w=des_quat_w,
            max_lin_step=max_lin_step,
            max_ang_step=max_ang_step,
        )
        pos_safe = torch.where(near_mouth.unsqueeze(-1), pos_limited, pos_corr)
        quat_safe = torch.where(near_mouth.unsqueeze(-1), quat_limited, des_quat_w)
        lin_scale = torch.where(near_mouth, lin_scale, torch.ones_like(lin_scale))

        # keep a minimum distance to mouth center (optional hard constraint)
        min_dist = float(self._safety_mouth_min_dist)
        if min_dist > 0.0:
            vec = pos_safe - mouth_pos_w
            d = torch.linalg.norm(vec, dim=-1).clamp(min=1.0e-9)
            too_close = (self.waypoint_idx >= self._last_wp) & (d < min_dist)
            if torch.any(too_close):
                # direction fallback: use current position direction if vec ~ 0
                fallback = curr_pos_w - mouth_pos_w
                fallback_n = torch.linalg.norm(fallback, dim=-1).clamp(min=1.0e-9)
                dir_vec = torch.where((d > 1.0e-6).unsqueeze(-1), vec / d.unsqueeze(-1), fallback / fallback_n.unsqueeze(-1))
                pushed = mouth_pos_w + dir_vec * float(min_dist)
                pos_safe = torch.where(too_close.unsqueeze(-1), pushed, pos_safe)

        # re-apply corridor clamp to be safe
        pos_safe = torch.clamp(pos_safe, min=lower, max=upper)

        # world -> root frame for command output
        root_quat_conj = quat_conjugate(root_quat_w)
        pos_b = quat_apply(root_quat_conj, pos_safe - root_pos_w)
        quat_b = quat_mul(root_quat_conj, quat_safe)
        self.pose_command_b[:, :3] = pos_b
        self.pose_command_b[:, 3:7] = quat_b

        # metrics
        self.metrics["safety_near_mouth"][:] = near_mouth.to(dtype=self.metrics["safety_near_mouth"].dtype)
        self.metrics["safety_lin_scale"][:] = lin_scale.to(dtype=self.metrics["safety_lin_scale"].dtype)
        self.metrics["safety_oob_clamp"][:] = oob.to(dtype=self.metrics["safety_oob_clamp"].dtype)

    def _update_command(self):
        # identical structure to WaypointPoseCommand, but with a rule gate on (1 -> 2) transition.
        pos_thr, ori_thr, hold_steps_now = self._get_current_thresholds()
        pos_err = self.metrics["position_error"]
        ori_err = self.metrics["orientation_error"]
        wp_idx_before = self.waypoint_idx.clone()

        pos_ok = pos_err < pos_thr
        ori_ok = ori_err < ori_thr
        # Optional: enforce a stricter position threshold only at the final waypoint (matches WaypointPoseCommand).
        final_pos_thr = getattr(self.cfg, "final_pos_threshold", None)
        if final_pos_thr is not None:
            try:
                final_pos_thr_f = float(final_pos_thr)
            except Exception:
                final_pos_thr_f = None
            if final_pos_thr_f is not None and torch.isfinite(torch.tensor(final_pos_thr_f)) and final_pos_thr_f > 0.0:
                final_mask = wp_idx_before >= self._last_wp
                use_tool = bool(getattr(self.cfg, "final_use_tool_distance", True))
                dist_metric = None
                if use_tool:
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

        hold_next = torch.where(within, self._hold_counter + 1, torch.zeros_like(self._hold_counter))
        reached = hold_next >= hold_steps_now

        at_last_before = wp_idx_before >= self._last_wp
        final_hit = reached & at_last_before

        # particle ratio gate (only for scoop -> mouth)
        ratio, ratio_ok_raw, gate_active = self._food_particle_ratio()
        in_scoop = wp_idx_before == 1
        ratio_ok = torch.where(gate_active, ratio_ok_raw, torch.ones_like(ratio_ok_raw))
        # hold particle gate for a few steps to reduce flicker
        ratio_hold_next = torch.where(in_scoop & ratio_ok, self._ratio_hold_counter + 1, torch.zeros_like(self._ratio_hold_counter))
        self._ratio_hold_counter = ratio_hold_next
        ratio_hold_reached = ratio_hold_next >= max(1, int(self._fsm_ratio_hold_steps))

        # Closed-loop scoop bookkeeping.
        # 1) Latch whether we've *ever* met the ratio threshold in this scoop attempt.
        scoop_acquired_next = torch.where(in_scoop, self._scoop_acquired | ratio_hold_reached, torch.zeros_like(self._scoop_acquired))
        # 1.5) Retry budget (used to relax hard gates after repeated failures).
        max_retries = int(self._fsm_scoop_max_retries)
        retry_allowed = in_scoop & (self._scoop_retry_count < max_retries) if max_retries > 0 else torch.zeros_like(in_scoop)
        # 2) Rim-gate + settle counter (consecutive steps above rim and within thresholds).
        dz_gate = self.metrics.get("tool_z_minus_rim_gate", torch.zeros(self.num_envs, device=self.device))
        dz_min = torch.as_tensor(self._fsm_scoop_exit_rim_dz_min, device=self.device, dtype=dz_gate.dtype)
        rim_ok_raw = dz_gate >= dz_min
        enforce_rim_gate = in_scoop & self._fsm_scoop_exit_require_rim_gate
        # Deadlock escape: if we keep failing the scoop, do not block forever on the rim gate.
        # - If retries are enabled (max_retries>0), enforce rim-gate only while we still have retries left.
        # - If retries are disabled, preserve the strict behavior (caller can set fsm_scoop_exit_require_rim_gate=False).
        if max_retries > 0:
            enforce_rim_gate = enforce_rim_gate & retry_allowed
        rim_ok = torch.where(enforce_rim_gate, rim_ok_raw, torch.ones_like(rim_ok_raw, dtype=torch.bool))
        settle_cond = in_scoop & rim_ok
        if self._fsm_scoop_exit_require_within:
            settle_cond = settle_cond & within
        settle_next = torch.where(settle_cond, self._scoop_settle_counter + 1, torch.zeros_like(self._scoop_settle_counter))
        settle_min = int(self._fsm_scoop_exit_settle_steps_min)
        settle_min_reached = settle_cond & (settle_next >= max(0, settle_min))
        settle_max = int(self._fsm_scoop_exit_settle_steps_max)
        settle_timeout_hit = settle_cond & (settle_next >= settle_max) if settle_max > 0 else torch.zeros_like(settle_cond)

        # 3) Retention check (end-of-scoop): optionally require ratio_end >= threshold_end for a few steps.
        ratio_end_thr = float(self._fsm_particle_ratio_threshold_end)
        retain_ok_raw = ratio >= ratio_end_thr
        retain_ok = torch.where(gate_active, retain_ok_raw, torch.ones_like(retain_ok_raw))
        retain_hold_next = torch.where(
            settle_min_reached & retain_ok,
            self._retain_hold_counter + 1,
            torch.zeros_like(self._retain_hold_counter),
        )
        retain_hold_reached = retain_hold_next >= max(1, int(self._fsm_retain_hold_steps))

        # 4) Scoop timeouts (optional): if we spend too long in wp1, force a retry or progress.
        scoop_steps_next = torch.where(in_scoop, self._scoop_steps + 1, torch.zeros_like(self._scoop_steps))
        timeout_steps = int(self._fsm_scoop_timeout_steps)
        scoop_timeout_hit = in_scoop & (scoop_steps_next >= timeout_steps) if timeout_steps > 0 else torch.zeros_like(in_scoop)

        # 5) Decide: advance to mouth (wp2) or retry scoop (back to wp0).
        want_advance = in_scoop & scoop_acquired_next & settle_min_reached & retain_hold_reached
        rim_bad = enforce_rim_gate & ~rim_ok_raw
        # Retry only when we are failing to clear the rim gate (a recoverable geometric failure).
        # If we're already above the rim but retention is low, proceed to wp2 after the settle timeout rather than
        # burning time on retries (improves reach/success metrics and avoids episode-length deadlocks).
        want_retry = in_scoop & retry_allowed & scoop_timeout_hit & rim_bad
        # If retention is still low after settling above the rim for too long, proceed anyway.
        # If retries are exhausted, also proceed once we are settled (even if the rim gate was relaxed).
        force_advance = in_scoop & (settle_timeout_hit | ((~retry_allowed) & settle_min_reached))
        advance_scoop = (want_advance | force_advance) & ~want_retry & ~at_last_before

        # debug metrics (keep parity with upstream keys where possible)
        self.metrics["pos_ok"][:] = pos_ok
        self.metrics["ori_ok"][:] = ori_ok
        self.metrics["within_threshold"][:] = within
        self.metrics["hold_counter"][:] = hold_next
        self.metrics["hold_reached"][:] = reached
        self.metrics["within_threshold_steps"] += within
        self.metrics["pos_threshold_now"][:] = pos_thr.to(dtype=self.metrics["pos_threshold_now"].dtype)
        self.metrics["ori_threshold_now"][:] = ori_thr.to(dtype=self.metrics["ori_threshold_now"].dtype)
        self.metrics["hold_steps_now"][:] = hold_steps_now.to(dtype=self.metrics["hold_steps_now"].dtype)

        # expose FSM gate metrics
        self.metrics["fsm_particle_ratio"][:] = ratio.to(dtype=self.metrics["fsm_particle_ratio"].dtype)
        self.metrics["fsm_particle_ok"][:] = ratio_ok.to(dtype=self.metrics["fsm_particle_ok"].dtype)
        self.metrics["fsm_particle_hold"][:] = ratio_hold_reached.to(dtype=self.metrics["fsm_particle_hold"].dtype)
        self.metrics["fsm_stage"][:] = wp_idx_before.to(dtype=self.metrics["fsm_stage"].dtype)
        self.metrics["fsm_scoop_acquired"][:] = scoop_acquired_next.to(dtype=self.metrics["fsm_scoop_acquired"].dtype)
        self.metrics["fsm_scoop_rim_ok"][:] = rim_ok.to(dtype=self.metrics["fsm_scoop_rim_ok"].dtype)
        self.metrics["fsm_scoop_settle"][:] = settle_next.to(dtype=self.metrics["fsm_scoop_settle"].dtype)
        self.metrics["fsm_retain_ok"][:] = retain_ok.to(dtype=self.metrics["fsm_retain_ok"].dtype)
        self.metrics["fsm_retain_hold"][:] = retain_hold_next.to(dtype=self.metrics["fsm_retain_hold"].dtype)
        self.metrics["fsm_scoop_retry"][:] = want_retry.to(dtype=self.metrics["fsm_scoop_retry"].dtype)
        self.metrics["fsm_scoop_retry_count"][:] = torch.where(
            want_retry, self._scoop_retry_count + 1, self._scoop_retry_count
        ).to(dtype=self.metrics["fsm_scoop_retry_count"].dtype)
        self.metrics["fsm_scoop_steps"][:] = scoop_steps_next.to(dtype=self.metrics["fsm_scoop_steps"].dtype)

        # advance statistics
        advance_pose = reached & ~at_last_before & (wp_idx_before == 0)
        advance = advance_pose | advance_scoop
        final_hit_raw = final_hit
        advance_raw = advance
        self.metrics["final_hit_step"][:] = final_hit.to(dtype=self.metrics["final_hit_step"].dtype)
        self.metrics["advance"][:] = advance.to(dtype=self.metrics["advance"].dtype)
        self.metrics["advance_count"] += advance
        self.metrics["advance_01_count"] += advance & (wp_idx_before == 0)
        self.metrics["advance_12_count"] += advance & (wp_idx_before == 1)

        success_final = self.final_reached | final_hit
        self.metrics["final_reached"][:] = success_final
        self.final_reached |= final_hit

        # state update
        # Retry sends the FSM back to waypoint 0 (above bowl) to re-attempt the scoop.
        wp_after = torch.where(want_retry, torch.zeros_like(wp_idx_before), wp_idx_before)
        wp_after = torch.where(advance, wp_idx_before + 1, wp_after)
        self.waypoint_idx = wp_after
        self.waypoint_idx.clamp_(min=0, max=self._last_wp)
        self._hold_counter = torch.where(reached | want_retry, torch.zeros_like(self._hold_counter), hold_next)

        # Update scoop-loop states after stage change decisions.
        self._scoop_acquired = torch.where(want_retry | advance_scoop, torch.zeros_like(scoop_acquired_next), scoop_acquired_next)
        self._scoop_settle_counter = torch.where(want_retry | advance_scoop, torch.zeros_like(settle_next), settle_next)
        self._retain_hold_counter = torch.where(want_retry | advance_scoop, torch.zeros_like(retain_hold_next), retain_hold_next)
        self._scoop_steps = torch.where(want_retry | advance_scoop, torch.zeros_like(scoop_steps_next), scoop_steps_next)
        self._scoop_retry_count = torch.where(
            want_retry,
            self._scoop_retry_count + 1,
            torch.where(advance_scoop, torch.zeros_like(self._scoop_retry_count), self._scoop_retry_count),
        )

        # update command for next step
        self._set_pose_command_from_waypoints()

        # Closed-loop: freeze pose near/above the rim and curl to a retention orientation.
        if self._fsm_retain_pose_enable:
            in_scoop_next = self.waypoint_idx == 1
            dz_start = torch.as_tensor(self._fsm_retain_pose_start_dz, device=self.device, dtype=dz_gate.dtype)
            min_steps = int(self._fsm_retain_pose_min_scoop_steps)
            # Start the retain-pose override:
            # - Normal path: once we have acquired particles and are near/above the rim gate (dz>=start_dz).
            # - Deadlock escape: if the scoop stage times out, still start retain-pose to lift out of the bowl and
            #   allow the FSM to proceed to wp2 (otherwise we can get stuck at wp1 forever when yield is low).
            trigger = (self._scoop_acquired & (dz_gate >= dz_start)) | scoop_timeout_hit
            retain_start = in_scoop_next & trigger & ~self._retain_pose_active & (self._scoop_steps >= min_steps)
            retain_stop = ~in_scoop_next
            retain_active_next = torch.where(
                retain_stop, torch.zeros_like(self._retain_pose_active), self._retain_pose_active
            )
            retain_active_next = torch.where(retain_start, torch.ones_like(retain_active_next), retain_active_next)

            if torch.any(retain_start):
                # Latch the *current* tool pose (root frame) to avoid a discontinuity when we start overriding.
                root_pos_w = self.robot.data.root_pos_w
                root_quat_w = self.robot.data.root_quat_w
                root_quat_conj = quat_conjugate(root_quat_w)
                curr_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
                curr_quat_w = self.robot.data.body_quat_w[:, self.body_idx]
                # Lift target: keep XY, but snap Z to (rim_gate_z + z_extra) for guaranteed clearance.
                tool_z = self.metrics.get("tool_z", curr_pos_w[:, 2])
                if not torch.is_tensor(tool_z):
                    tool_z = curr_pos_w[:, 2]
                gate_z = tool_z.to(dtype=dz_gate.dtype) - dz_gate
                pos_w = curr_pos_w.clone()
                z_target = gate_z.to(dtype=pos_w.dtype) + float(self._fsm_retain_pose_z_extra)
                pos_w[:, 2] = torch.maximum(curr_pos_w[:, 2], z_target)
                pos_b = quat_apply(root_quat_conj, pos_w - root_pos_w)
                quat_b = quat_mul(root_quat_conj, curr_quat_w)
                self._retain_pose_pos_b = torch.where(
                    retain_start.unsqueeze(-1), pos_b.to(dtype=self._retain_pose_pos_b.dtype), self._retain_pose_pos_b
                )
                self._retain_pose_quat_b0 = torch.where(
                    retain_start.unsqueeze(-1),
                    quat_b.to(dtype=self._retain_pose_quat_b0.dtype),
                    self._retain_pose_quat_b0,
                )
                self._retain_pose_step = torch.where(retain_start, torch.zeros_like(self._retain_pose_step), self._retain_pose_step)

            retain_step_next = torch.where(
                retain_active_next, self._retain_pose_step + 1, torch.zeros_like(self._retain_pose_step)
            )
            retain_step_next = torch.where(retain_start, torch.zeros_like(retain_step_next), retain_step_next)
            self._retain_pose_step = retain_step_next
            self._retain_pose_active = retain_active_next

            if torch.any(retain_active_next):
                pos_override = self._retain_pose_pos_b.clone()

                q0 = self._retain_pose_quat_b0
                off = self._retain_offset_quat_local.unsqueeze(0).expand_as(q0)
                q1 = quat_mul(q0, off)

                ramp_steps = int(self._fsm_retain_pose_ramp_steps)
                if ramp_steps <= 0:
                    tau = torch.ones_like(retain_step_next, dtype=torch.float32)
                else:
                    tau = (retain_step_next.to(dtype=torch.float32) / float(ramp_steps)).clamp(0.0, 1.0)

                # Vectorized nlerp (with shortest-path flip).
                dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
                q1 = torch.where(dot < 0.0, -q1, q1)
                q = (1.0 - tau.unsqueeze(-1)) * q0 + tau.unsqueeze(-1) * q1
                q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1.0e-9)

                active = retain_active_next
                self.pose_command_b[active, :3] = pos_override[active]
                self.pose_command_b[active, 3:7] = q[active]

            self.metrics["fsm_retain_pose_active"][:] = retain_active_next.to(dtype=self.metrics["fsm_retain_pose_active"].dtype)
        else:
            self._retain_pose_active[:] = False
            self._retain_pose_step.zero_()
            self.metrics["fsm_retain_pose_active"].zero_()

        # expose scoop trajectory progress for reward shaping/logging (same keys as upstream)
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
        self.metrics["scoop_progress_max"] = torch.maximum(
            self.metrics["scoop_progress_max"], self.metrics["scoop_progress"]
        )
        self.metrics["scoop_progress_delta_sum"] += self.metrics["scoop_progress_delta"]

        if getattr(self, "_debug_waypoint", False):
            self._debug_counter += 1
            if self._debug_counter % self._debug_every == 0 or torch.any(advance_raw) or torch.any(final_hit_raw):
                idx_cpu = self.waypoint_idx.detach().to("cpu")
                counts = torch.bincount(idx_cpu, minlength=self._last_wp + 1).tolist()
                step = int(getattr(self._env, "common_step_counter", 0))
                adv = int(advance_raw.sum().item())
                fin = int(final_hit_raw.sum().item())
                ratio_mean = float(ratio.detach().mean().item())
                rim_mean = float(rim_ok.to(dtype=torch.float32).mean().item())
                settle_mean = float(settle_next.to(dtype=torch.float32).mean().item())
                retry_mean = float(self._scoop_retry_count.to(dtype=torch.float32).mean().item())
                retain_mean = float(retain_ok.to(dtype=torch.float32).mean().item())
                retain_pose_mean = float(self._retain_pose_active.to(dtype=torch.float32).mean().item())
                pos_err_mean = float(pos_err.detach().mean().item()) if torch.is_tensor(pos_err) else 0.0
                ori_err_mean = float(ori_err.detach().mean().item()) if torch.is_tensor(ori_err) else 0.0
                within_mean = float(within.detach().to(dtype=torch.float32).mean().item()) if torch.is_tensor(within) else 0.0
                hold_mean = float(hold_next.detach().to(dtype=torch.float32).mean().item()) if torch.is_tensor(hold_next) else 0.0
                print(
                    f"[ParkFSM] step={step} wp_counts={counts} advance={adv} final_hit={fin} "
                    f"ratio_mean={ratio_mean:.4f} retain_mean={retain_mean:.4f} rim_mean={rim_mean:.3f} "
                    f"settle_mean={settle_mean:.1f} retry_mean={retry_mean:.1f} retain_pose_mean={retain_pose_mean:.3f} "
                    f"pos_err_mean={pos_err_mean:.3f} ori_err_mean={ori_err_mean:.3f} within_mean={within_mean:.3f} hold_mean={hold_mean:.1f}",
                    file=sys.stderr,
                    flush=True,
                )

        # apply safety tools after selecting the next command
        self._apply_safety_filters()


@configclass
class ParkFsmWaypointPoseCommandCfg(WaypointPoseCommandCfg):
    """Configuration for :class:`ParkFsmWaypointPoseCommand`."""

    class_type: type = ParkFsmWaypointPoseCommand

    # --- FSM gate (scoop -> mouth) ---
    fsm_particle_gate_enable: bool = True
    """Whether to gate scoop->mouth transition using particle-in-spoon ratio (if food is enabled)."""

    fsm_particle_ratio_threshold: float = 0.01
    """Minimum particle-in-spoon ratio required to transition from scoop to mouth."""

    fsm_ratio_hold_steps: int = 1
    """Require particle ratio to satisfy threshold for N consecutive env steps before transitioning."""

    # --- Closed-loop scoop exit / retry ---
    fsm_particle_ratio_threshold_end: float | None = None
    """Retention threshold at end-of-scoop (wp1). Defaults to fsm_particle_ratio_threshold when None."""

    fsm_scoop_exit_require_rim_gate: bool = True
    """Require clearing the bowl rim gate before allowing scoop->mouth transition."""

    fsm_scoop_exit_require_within: bool = False
    """Also require within pose thresholds while settling above the rim (disable for external scoop controllers)."""

    fsm_scoop_exit_rim_dz_min: float = 0.0
    """Additional minimum dz (m) above the rim gate when checking rim clearance (>=0 is typical)."""

    fsm_scoop_exit_settle_steps_min: int = 10
    """Require N consecutive settled steps above rim (and within pose thresholds) before evaluating retention."""

    fsm_scoop_exit_settle_steps_max: int = 120
    """If retention is still below threshold after N settled steps, trigger a retry (if enabled)."""

    fsm_retain_hold_steps: int = 5
    """Require retention threshold for N consecutive settled steps before transitioning to mouth."""

    fsm_scoop_max_retries: int = 2
    """Maximum number of scoop retries before allowing the FSM to proceed anyway."""

    fsm_scoop_timeout_steps: int = 0
    """Optional hard timeout (steps) in wp1 to trigger a retry/exit (0 disables)."""

    # --- Retain pose override (closed-loop) ---
    fsm_retain_pose_enable: bool = True
    """Freeze pose near/above the rim and rotate into a retention orientation to reduce spillage."""

    fsm_retain_pose_start_dz: float = 0.0
    """Start retain pose when tool_z_minus_rim_gate >= dz (m). Use a small negative value to start slightly below rim."""

    fsm_retain_pose_ramp_steps: int = 30
    """Number of env steps to interpolate into the retention orientation (0 = immediate)."""

    fsm_retain_pose_z_extra: float = 0.0
    """Optional extra lift (m) applied to the latched retain pose while holding."""

    fsm_retain_pose_min_scoop_steps: int = 60
    """Minimum number of steps in wp1 before enabling the retain-pose override (prevents freezing too early)."""

    fsm_retain_pose_rpy_deg: tuple[float, float, float] = (180.0, 0.0, 0.0)
    """Retention orientation offset (roll,pitch,yaw in degrees) applied in tool-local frame."""

    # --- Safety tools ---
    safety_enable: bool = True
    """Enable hard safety constraints on the generated waypoint pose command."""

    safety_corridor_xy_margin: float = 0.25
    """XY corridor margin (m) around the bowl<->mouth segment for out-of-bounds clamping."""

    safety_corridor_z_margin: float = 0.25
    """Z corridor margin (m) around the bowl<->mouth segment for out-of-bounds clamping."""

    safety_mouth_near_dist: float = 0.12
    """Distance to mouth (m) at which near-mouth speed limits activate."""

    safety_mouth_min_dist: float = 0.0
    """Minimum allowed distance (m) between commanded target and mouth center (0 disables)."""

    safety_mouth_max_lin_speed: float = 0.08
    """Max commanded linear speed (m/s) when near the mouth."""

    safety_mouth_max_ang_speed: float = 2.0
    """Max commanded angular speed (rad/s) when near the mouth."""
