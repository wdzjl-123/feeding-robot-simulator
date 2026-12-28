"""Trajectory-improvement variant of the RM65 feeding waypoint command.

This command term is designed for the Rhodes & Veloso-style baseline:
  - Use an existing "demonstration" trajectory (semantic_v1 scoop path + mouth waypoint).
  - Allow black-box tuning of the semantic scoop parameters without PPO training.

Key difference vs. upstream WaypointPoseCommand:
  - Waypoint 1 -> 2 advance is gated by **scoop path progress** (so the semantic_v1 trajectory actually executes),
    with a deadlock-escape timeout to avoid getting stuck at waypoint 1 under contacts/IK.
  - This differs from upstream which advances purely via pose-error thresholds.
"""

from __future__ import annotations

import math
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_euler_xyz, quat_mul

from isaaclab_tasks.manager_based.manipulation.feed.mdp.commands.waypoint_pose_command import (
    WaypointPoseCommand,
    WaypointPoseCommandCfg,
)

try:
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles as food_utils
except Exception:  # pragma: no cover - optional when running without food particles
    food_utils = None


class TrajImprovWaypointPoseCommand(WaypointPoseCommand):
    """Waypoint pose command with a progress-gated scoop stage."""

    cfg: "TrajImprovWaypointPoseCommandCfg"

    def __init__(self, cfg: "TrajImprovWaypointPoseCommandCfg", env):
        super().__init__(cfg, env)

        self._ti_progress_threshold = float(cfg.scoop_progress_threshold)
        self._ti_progress_hold_steps = int(max(1, cfg.scoop_progress_hold_steps))
        self._ti_progress_hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Optional closed-loop particle gate *after* semantic progress completes (improves yield_end/retention).
        self._ti_particle_gate_enable = bool(getattr(cfg, "fsm_particle_gate_enable", False))
        self._ti_particle_ratio_threshold = float(getattr(cfg, "fsm_particle_ratio_threshold", 0.0))
        self._ti_ratio_hold_steps = int(max(1, getattr(cfg, "fsm_ratio_hold_steps", 1)))
        self._ti_ratio_hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Optional "retain" gate: require being above rim gate (and still meeting particle threshold, if enabled)
        # for N consecutive steps before advancing to waypoint 2. This reduces "advance while still in the bowl"
        # failures that look good under yield_max but collapse at yield_end.
        self._ti_retain_gate_enable = bool(getattr(cfg, "fsm_retain_gate_enable", False))
        self._ti_retain_hold_steps = int(max(1, getattr(cfg, "fsm_retain_hold_steps", 1)))
        self._ti_retain_hold_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Optional retry: restart the semantic scoop trajectory (while staying in waypoint 1) if we get stuck.
        # This is safer than "force advance to wp2" because it preserves the scoop-success semantics and avoids
        # polluting success metrics with low-progress transitions.
        self._ti_retry_enable = bool(getattr(cfg, "scoop_retry_enable", False))
        self._ti_retry_timeout_steps = int(max(0, getattr(cfg, "scoop_retry_timeout_steps", 0)))
        self._ti_max_retries = int(max(0, getattr(cfg, "scoop_max_retries", 0)))
        self._ti_retry_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ti_attempt_step_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # Optionally trigger a retry when semantic progress is complete but particle gate is not met (low-yield loop).
        self._ti_retry_on_low_yield_enable = bool(getattr(cfg, "scoop_retry_on_low_yield_enable", False))
        self._ti_retry_low_yield_wait_steps = int(max(1, getattr(cfg, "scoop_retry_low_yield_wait_steps", 30)))
        self._ti_low_yield_wait_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Deadlock escape: if semantic progress never reaches the threshold (e.g., due to contacts/IK/collisions),
        # force the waypoint 1->2 transition after a fixed number of scoop steps. This keeps the baseline evaluable
        # and allows downstream "near mouth" metrics to be computed.
        self._ti_force_advance_steps = int(max(0, getattr(cfg, "scoop_force_advance_steps", 0)))
        # Total steps spent in waypoint 1 (episode-scoped; not reset by retries).
        self._ti_scoop_step_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Retain-pose override (copy of Park-FSM idea): once semantic progress is complete and we are near/above the
        # rim gate, freeze the current pose and curl into a retention orientation for a few steps. This improves
        # end-of-scoop retention (yield_end) before transitioning to waypoint 2.
        self._ti_retain_pose_enable = bool(getattr(cfg, "fsm_retain_pose_enable", True))
        self._ti_retain_pose_start_dz = float(getattr(cfg, "fsm_retain_pose_start_dz", -0.02))
        self._ti_retain_pose_ramp_steps = int(max(0, getattr(cfg, "fsm_retain_pose_ramp_steps", 30)))
        self._ti_retain_pose_z_extra = float(getattr(cfg, "fsm_retain_pose_z_extra", 0.03))
        self._ti_retain_pose_min_scoop_steps = int(max(0, getattr(cfg, "fsm_retain_pose_min_scoop_steps", 60)))
        retain_rpy_deg = getattr(cfg, "fsm_retain_pose_rpy_deg", (180.0, 0.0, 0.0))
        try:
            rr, rp, ry = retain_rpy_deg
        except Exception:
            rr, rp, ry = (180.0, 0.0, 0.0)
        r = torch.tensor(math.radians(float(rr)), device=self.device, dtype=torch.float32)
        p = torch.tensor(math.radians(float(rp)), device=self.device, dtype=torch.float32)
        y = torch.tensor(math.radians(float(ry)), device=self.device, dtype=torch.float32)
        self._ti_retain_offset_quat_local = quat_from_euler_xyz(r, p, y).to(device=self.device, dtype=torch.float32)
        self._ti_retain_pose_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._ti_retain_pose_pos_b = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self._ti_retain_pose_quat_b0 = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self._ti_retain_pose_quat_b0[:, 0] = 1.0
        self._ti_retain_pose_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.metrics.setdefault("ti_progress_ok", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_progress_hold", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_scoop_steps", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_attempt_steps", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_force_advance", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_particle_ratio", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_particle_ok", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_particle_hold", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_retain_hold", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_retain_pose_active", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_retry_count", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_retry_triggered", torch.zeros(self.num_envs, device=self.device))
        self.metrics.setdefault("ti_low_yield_wait", torch.zeros(self.num_envs, device=self.device))

    def _resample_command(self, env_ids):  # noqa: D102
        super()._resample_command(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        if not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._ti_progress_hold_counter[env_ids] = 0
        self._ti_ratio_hold_counter[env_ids] = 0
        self._ti_scoop_step_counter[env_ids] = 0
        self._ti_attempt_step_counter[env_ids] = 0
        self._ti_retain_hold_counter[env_ids] = 0
        self._ti_retry_counter[env_ids] = 0
        self._ti_low_yield_wait_counter[env_ids] = 0
        self._ti_retain_pose_active[env_ids] = False
        self._ti_retain_pose_step[env_ids] = 0
        self._ti_retain_pose_pos_b[env_ids, :] = 0.0
        self._ti_retain_pose_quat_b0[env_ids, :] = 0.0
        self._ti_retain_pose_quat_b0[env_ids, 0] = 1.0

    def _ti_reset_scoop_state(self, env_mask: torch.Tensor) -> None:
        """Reset semantic scooping state for envs in waypoint 1 (retry), without changing waypoint_idx."""
        if env_mask is None or not torch.is_tensor(env_mask):
            return
        if env_mask.dtype != torch.bool:
            env_mask = env_mask.to(dtype=torch.bool)
        if not bool(torch.any(env_mask)):
            return

        # Mirror WaypointPoseCommand._resample_command() scoop state resets.
        self._scoop_progress = torch.where(env_mask, torch.zeros_like(self._scoop_progress), self._scoop_progress)
        self._scoop_progress_delta = torch.where(
            env_mask, torch.zeros_like(self._scoop_progress_delta), self._scoop_progress_delta
        )
        self._scoop_phase = torch.where(env_mask, torch.zeros_like(self._scoop_phase), self._scoop_phase)
        self._scoop_path_dist = torch.where(env_mask, torch.zeros_like(self._scoop_path_dist), self._scoop_path_dist)
        self._scoop_insert_prog = torch.where(
            env_mask, torch.zeros_like(self._scoop_insert_prog), self._scoop_insert_prog
        )
        self._scoop_sweep_prog = torch.where(env_mask, torch.zeros_like(self._scoop_sweep_prog), self._scoop_sweep_prog)
        self._scoop_sweep_prog_raw = torch.where(
            env_mask, torch.zeros_like(self._scoop_sweep_prog_raw), self._scoop_sweep_prog_raw
        )
        self._scoop_lift_prog = torch.where(env_mask, torch.zeros_like(self._scoop_lift_prog), self._scoop_lift_prog)
        self._scoop_seg1_frac = torch.where(env_mask, torch.zeros_like(self._scoop_seg1_frac), self._scoop_seg1_frac)
        self._scoop_seg2_frac = torch.where(env_mask, torch.zeros_like(self._scoop_seg2_frac), self._scoop_seg2_frac)
        self._scoop_fixed_goal_dist = torch.where(
            env_mask, torch.zeros_like(self._scoop_fixed_goal_dist), self._scoop_fixed_goal_dist
        )
        self._scoop_cmd_t = torch.where(env_mask, torch.zeros_like(self._scoop_cmd_t), self._scoop_cmd_t)
        self._scoop_script_start_step = torch.where(
            env_mask, torch.full_like(self._scoop_script_start_step, -1), self._scoop_script_start_step
        )
        self._scoop_phase_steps = torch.where(
            env_mask, torch.zeros_like(self._scoop_phase_steps), self._scoop_phase_steps
        )
        # Retain-pose state (retry should not keep holding the previous attempt's pose).
        self._ti_retain_pose_active = torch.where(
            env_mask, torch.zeros_like(self._ti_retain_pose_active), self._ti_retain_pose_active
        )
        self._ti_retain_pose_step = torch.where(env_mask, torch.zeros_like(self._ti_retain_pose_step), self._ti_retain_pose_step)

        # Reset "max" trackers for scoop metrics if present (avoid carrying over a bad attempt).
        if isinstance(getattr(self, "metrics", None), dict):
            for key in (
                "scoop_sweep_prog_max",
                "scoop_sweep_prog_raw_max",
                "scoop_sweep_done",
                "scoop_lift_prog_max",
                "scoop_progress_max",
            ):
                if key in self.metrics and torch.is_tensor(self.metrics[key]):
                    self.metrics[key] = torch.where(env_mask, torch.zeros_like(self.metrics[key]), self.metrics[key])

    def _food_particle_ratio(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (ratio, ok_mask, active_mask)."""
        ratio = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        ok = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if not self._ti_particle_gate_enable:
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
        ok = ratio >= float(self._ti_particle_ratio_threshold)
        active = torch.ones_like(ok)
        return ratio, ok, active

    # --- runtime parameter hooks (used by black-box tuning) ---
    def get_semantic_params(self) -> dict[str, float]:
        return {
            "scoop_sem_entry_height": float(self._scoop_sem_entry_height),
            "scoop_sem_insert_depth": float(self._scoop_sem_insert_depth),
            "scoop_sem_sweep_length": float(self._scoop_sem_sweep_length),
            "scoop_sem_lift_height": float(self._scoop_sem_lift_height),
            "scoop_sem_entry_back": float(self._scoop_sem_entry_back),
            "scoop_sem_exit_back": float(self._scoop_sem_exit_back),
            "scoop_path_lead": float(self._scoop_path_lead),
        }

    def set_semantic_params(
        self,
        *,
        scoop_sem_entry_height: float | None = None,
        scoop_sem_insert_depth: float | None = None,
        scoop_sem_sweep_length: float | None = None,
        scoop_sem_lift_height: float | None = None,
        scoop_sem_entry_back: float | None = None,
        scoop_sem_exit_back: float | None = None,
        scoop_path_lead: float | None = None,
    ) -> None:
        if scoop_sem_entry_height is not None:
            self._scoop_sem_entry_height = float(scoop_sem_entry_height)
        if scoop_sem_insert_depth is not None:
            self._scoop_sem_insert_depth = float(scoop_sem_insert_depth)
        if scoop_sem_sweep_length is not None:
            self._scoop_sem_sweep_length = float(scoop_sem_sweep_length)
        if scoop_sem_lift_height is not None:
            self._scoop_sem_lift_height = float(scoop_sem_lift_height)
        if scoop_sem_entry_back is not None:
            self._scoop_sem_entry_back = float(scoop_sem_entry_back)
        if scoop_sem_exit_back is not None:
            self._scoop_sem_exit_back = float(scoop_sem_exit_back)
        if scoop_path_lead is not None:
            self._scoop_path_lead = float(scoop_path_lead)

        # keep the command in a valid state after parameter changes
        self._scoop_path_enable = True
        self._scoop_path_mode = "semantic_v1"

    def _update_command(self):  # noqa: C901
        """Advance waypoint 1->2 using scoop path progress, not threshold holds."""

        pos_thr, ori_thr, hold_steps_now = self._get_current_thresholds()
        pos_err = self.metrics["position_error"]
        ori_err = self.metrics["orientation_error"]
        if self._lock_waypoint_idx is not None:
            self.waypoint_idx[:] = self._lock_waypoint_idx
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

        # waypoint 1 -> 2 is gated by scoop progress reaching the end of the semantic path.
        in_scoop = wp_idx_before == 1

        # Track how long we've been in waypoint 1 this episode (deadlock escape support).
        self._ti_scoop_step_counter = torch.where(
            in_scoop, self._ti_scoop_step_counter + 1, torch.zeros_like(self._ti_scoop_step_counter)
        )
        # Track attempt steps (reset by retry).
        self._ti_attempt_step_counter = torch.where(
            in_scoop, self._ti_attempt_step_counter + 1, torch.zeros_like(self._ti_attempt_step_counter)
        )

        # Force-advance only once retries are exhausted (if enabled).
        force_advance = torch.zeros_like(in_scoop)
        if self._ti_force_advance_steps > 0:
            allow_force = torch.ones_like(in_scoop, dtype=torch.bool)
            if self._ti_retry_enable and self._ti_max_retries > 0:
                allow_force = self._ti_retry_counter >= int(self._ti_max_retries)
            force_advance = in_scoop & allow_force & (self._ti_scoop_step_counter >= int(self._ti_force_advance_steps))

        progress = self._scoop_progress  # updated inside _set_pose_command_from_waypoints (previous step)
        prog_ok = progress >= float(self._ti_progress_threshold)
        prog_hold_next = torch.where(
            in_scoop & prog_ok,
            self._ti_progress_hold_counter + 1,
            torch.zeros_like(self._ti_progress_hold_counter),
        )
        self._ti_progress_hold_counter = prog_hold_next
        prog_hold_reached = prog_hold_next >= int(self._ti_progress_hold_steps)

        # Optional particle gate after semantic completion.
        particle_ratio = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        particle_ok = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        particle_hold_reached = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        if self._ti_particle_gate_enable:
            gate_mask = in_scoop & prog_hold_reached & ~at_last_before
            if torch.any(gate_mask):
                particle_ratio, particle_ok, active = self._food_particle_ratio()
                # If gating is enabled but food is unavailable, do not block.
                particle_ok = torch.where(active, particle_ok, torch.ones_like(particle_ok))
            hold_next_ratio = torch.where(
                gate_mask & particle_ok,
                self._ti_ratio_hold_counter + 1,
                torch.zeros_like(self._ti_ratio_hold_counter),
            )
            self._ti_ratio_hold_counter = hold_next_ratio
            particle_hold_reached = hold_next_ratio >= int(self._ti_ratio_hold_steps)

        # Optional retain gate: require being above rim gate for N consecutive steps (and still meeting particle_ok).
        retain_hold_reached = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        if self._ti_retain_gate_enable:
            dz_tool_gate = self.metrics.get("tool_z_minus_rim_gate", None)
            if dz_tool_gate is None or not torch.is_tensor(dz_tool_gate):
                dz_tool_gate = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            above_rim = dz_tool_gate.to(dtype=torch.float32) > 0.0
            retain_mask = in_scoop & prog_hold_reached & particle_hold_reached & ~at_last_before
            retain_ok = above_rim & particle_ok
            hold_next_retain = torch.where(
                retain_mask & retain_ok,
                self._ti_retain_hold_counter + 1,
                torch.zeros_like(self._ti_retain_hold_counter),
            )
            self._ti_retain_hold_counter = hold_next_retain
            retain_hold_reached = hold_next_retain >= int(self._ti_retain_hold_steps)

        ready_to_advance = prog_hold_reached & particle_hold_reached & retain_hold_reached

        # Retry (restart semantic scoop while staying in waypoint 1) if stuck.
        retry_triggered = torch.zeros_like(in_scoop)
        if self._ti_retry_enable and self._ti_retry_timeout_steps > 0 and self._ti_max_retries > 0:
            can_retry = self._ti_retry_counter < int(self._ti_max_retries)
            retry_timeout = self._ti_attempt_step_counter >= int(self._ti_retry_timeout_steps)
            low_yield_retry = torch.zeros_like(retry_timeout)
            if self._ti_retry_on_low_yield_enable and self._ti_particle_gate_enable:
                low_yield_mask = in_scoop & prog_hold_reached & (~particle_hold_reached) & (~at_last_before)
                low_yield_next = torch.where(
                    low_yield_mask,
                    self._ti_low_yield_wait_counter + 1,
                    torch.zeros_like(self._ti_low_yield_wait_counter),
                )
                self._ti_low_yield_wait_counter = low_yield_next
                low_yield_retry = low_yield_next >= int(self._ti_retry_low_yield_wait_steps)
            else:
                self._ti_low_yield_wait_counter = torch.zeros_like(self._ti_low_yield_wait_counter)

            retry_triggered = in_scoop & can_retry & (~ready_to_advance) & (retry_timeout | low_yield_retry)
            if torch.any(retry_triggered):
                self._ti_retry_counter = torch.where(
                    retry_triggered, self._ti_retry_counter + 1, self._ti_retry_counter
                )
                # Reset semantic state + attempt timers/holds for the next step.
                self._ti_reset_scoop_state(retry_triggered)
                self._ti_progress_hold_counter = torch.where(
                    retry_triggered, torch.zeros_like(self._ti_progress_hold_counter), self._ti_progress_hold_counter
                )
                self._ti_ratio_hold_counter = torch.where(
                    retry_triggered, torch.zeros_like(self._ti_ratio_hold_counter), self._ti_ratio_hold_counter
                )
                self._ti_retain_hold_counter = torch.where(
                    retry_triggered, torch.zeros_like(self._ti_retain_hold_counter), self._ti_retain_hold_counter
                )
                self._ti_attempt_step_counter = torch.where(
                    retry_triggered, torch.zeros_like(self._ti_attempt_step_counter), self._ti_attempt_step_counter
                )
                self._ti_low_yield_wait_counter = torch.where(
                    retry_triggered,
                    torch.zeros_like(self._ti_low_yield_wait_counter),
                    self._ti_low_yield_wait_counter,
                )

        # debug metrics
        self.metrics["pos_ok"][:] = pos_ok
        self.metrics["ori_ok"][:] = ori_ok
        self.metrics["within_threshold"][:] = within
        self.metrics["hold_counter"][:] = hold_next
        self.metrics["hold_reached"][:] = reached
        self.metrics["within_threshold_steps"] += within
        self.metrics["pos_threshold_now"][:] = pos_thr.to(dtype=self.metrics["pos_threshold_now"].dtype)
        self.metrics["ori_threshold_now"][:] = ori_thr.to(dtype=self.metrics["ori_threshold_now"].dtype)
        self.metrics["hold_steps_now"][:] = hold_steps_now.to(dtype=self.metrics["hold_steps_now"].dtype)
        self.metrics["ti_progress_ok"][:] = prog_ok.to(dtype=self.metrics["ti_progress_ok"].dtype)
        self.metrics["ti_progress_hold"][:] = prog_hold_reached.to(dtype=self.metrics["ti_progress_hold"].dtype)
        self.metrics["ti_scoop_steps"][:] = self._ti_scoop_step_counter.to(dtype=self.metrics["ti_scoop_steps"].dtype)
        self.metrics["ti_attempt_steps"][:] = self._ti_attempt_step_counter.to(dtype=self.metrics["ti_attempt_steps"].dtype)
        self.metrics["ti_force_advance"][:] = force_advance.to(dtype=self.metrics["ti_force_advance"].dtype)
        self.metrics["ti_particle_ratio"][:] = particle_ratio.to(dtype=self.metrics["ti_particle_ratio"].dtype)
        self.metrics["ti_particle_ok"][:] = particle_ok.to(dtype=self.metrics["ti_particle_ok"].dtype)
        self.metrics["ti_particle_hold"][:] = particle_hold_reached.to(dtype=self.metrics["ti_particle_hold"].dtype)
        self.metrics["ti_retain_hold"][:] = retain_hold_reached.to(dtype=self.metrics["ti_retain_hold"].dtype)
        self.metrics["ti_retry_count"][:] = self._ti_retry_counter.to(dtype=self.metrics["ti_retry_count"].dtype)
        self.metrics["ti_retry_triggered"][:] = retry_triggered.to(dtype=self.metrics["ti_retry_triggered"].dtype)
        self.metrics["ti_low_yield_wait"][:] = self._ti_low_yield_wait_counter.to(
            dtype=self.metrics["ti_low_yield_wait"].dtype
        )

        # advance logic
        advance_pose = reached & ~at_last_before & (wp_idx_before == 0)
        advance_scoop = in_scoop & ((ready_to_advance & ~retry_triggered) | force_advance) & ~at_last_before
        advance = advance_pose | advance_scoop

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

        success_final = self.final_reached | final_hit
        self.metrics["final_reached"][:] = success_final

        # state update
        self.final_reached |= final_hit
        self.waypoint_idx = torch.where(advance, wp_idx_before + 1, wp_idx_before)
        self.waypoint_idx.clamp_(min=0, max=self._last_wp)
        self._hold_counter = torch.where(reached, torch.zeros_like(self._hold_counter), hold_next)

        # update command for next step
        self._set_pose_command_from_waypoints()

        # Retain-pose override (curl and hold near/above rim after progress completes).
        if self._ti_retain_pose_enable:
            in_scoop_next = self.waypoint_idx == 1
            dz_gate = self.metrics.get("tool_z_minus_rim_gate", torch.zeros(self.num_envs, device=self.device))
            if dz_gate is None or not torch.is_tensor(dz_gate):
                dz_gate = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            dz_start = torch.as_tensor(self._ti_retain_pose_start_dz, device=self.device, dtype=dz_gate.dtype)
            min_steps = int(self._ti_retain_pose_min_scoop_steps)
            # Start only once semantic progress is complete (hold reached), so we don't fight the trajectory.
            progress_done = in_scoop_next & (self._ti_progress_hold_counter >= int(self._ti_progress_hold_steps))
            retain_start = (
                progress_done
                & (dz_gate >= dz_start)
                & ~self._ti_retain_pose_active
                & (self._ti_scoop_step_counter >= min_steps)
            )
            retain_stop = ~in_scoop_next
            retain_active_next = torch.where(
                retain_stop, torch.zeros_like(self._ti_retain_pose_active), self._ti_retain_pose_active
            )
            retain_active_next = torch.where(retain_start, torch.ones_like(retain_active_next), retain_active_next)

            if torch.any(retain_start):
                # Latch current pose (root frame) to avoid discontinuities.
                root_pos_w = self.robot.data.root_pos_w
                root_quat_w = self.robot.data.root_quat_w
                root_quat_conj = quat_conjugate(root_quat_w)
                curr_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
                curr_quat_w = self.robot.data.body_quat_w[:, self.body_idx]
                tool_z = self.metrics.get("tool_z", curr_pos_w[:, 2])
                if tool_z is None or not torch.is_tensor(tool_z):
                    tool_z = curr_pos_w[:, 2]
                gate_z = tool_z.to(dtype=dz_gate.dtype) - dz_gate
                pos_w = curr_pos_w.clone()
                z_target = gate_z.to(dtype=pos_w.dtype) + float(self._ti_retain_pose_z_extra)
                pos_w[:, 2] = torch.maximum(curr_pos_w[:, 2], z_target)
                pos_b = quat_apply(root_quat_conj, pos_w - root_pos_w)
                quat_b = quat_mul(root_quat_conj, curr_quat_w)
                self._ti_retain_pose_pos_b = torch.where(
                    retain_start.unsqueeze(-1),
                    pos_b.to(dtype=self._ti_retain_pose_pos_b.dtype),
                    self._ti_retain_pose_pos_b,
                )
                self._ti_retain_pose_quat_b0 = torch.where(
                    retain_start.unsqueeze(-1),
                    quat_b.to(dtype=self._ti_retain_pose_quat_b0.dtype),
                    self._ti_retain_pose_quat_b0,
                )
                self._ti_retain_pose_step = torch.where(
                    retain_start, torch.zeros_like(self._ti_retain_pose_step), self._ti_retain_pose_step
                )

            retain_step_next = torch.where(
                retain_active_next, self._ti_retain_pose_step + 1, torch.zeros_like(self._ti_retain_pose_step)
            )
            retain_step_next = torch.where(retain_start, torch.zeros_like(retain_step_next), retain_step_next)
            self._ti_retain_pose_step = retain_step_next
            self._ti_retain_pose_active = retain_active_next

            if torch.any(retain_active_next):
                pos_override = self._ti_retain_pose_pos_b.clone()
                q0 = self._ti_retain_pose_quat_b0
                off = self._ti_retain_offset_quat_local.unsqueeze(0).expand_as(q0)
                q1 = quat_mul(q0, off)
                ramp_steps = int(self._ti_retain_pose_ramp_steps)
                if ramp_steps <= 0:
                    tau = torch.ones_like(retain_step_next, dtype=torch.float32)
                else:
                    tau = (retain_step_next.to(dtype=torch.float32) / float(ramp_steps)).clamp(0.0, 1.0)

                dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
                q1 = torch.where(dot < 0.0, -q1, q1)
                q = (1.0 - tau.unsqueeze(-1)) * q0 + tau.unsqueeze(-1) * q1
                q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1.0e-9)

                active = retain_active_next
                self.pose_command_b[active, :3] = pos_override[active]
                self.pose_command_b[active, 3:7] = q[active]

            self.metrics["ti_retain_pose_active"][:] = retain_active_next.to(dtype=self.metrics["ti_retain_pose_active"].dtype)
        else:
            self._ti_retain_pose_active[:] = False
            self._ti_retain_pose_step.zero_()
            self.metrics["ti_retain_pose_active"].zero_()

        # expose scoop trajectory metrics (same keys as upstream)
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
        self.metrics["scoop_progress_max"] = torch.maximum(self.metrics["scoop_progress_max"], self.metrics["scoop_progress"])
        self.metrics["scoop_progress_delta_sum"] += self.metrics["scoop_progress_delta"]

        if getattr(self, "_debug_waypoint", False):
            self._debug_counter += 1
            if self._debug_counter % self._debug_every == 0 or torch.any(advance_raw) or torch.any(final_hit_raw):
                idx_cpu = self.waypoint_idx.detach().to("cpu")
                counts = torch.bincount(idx_cpu, minlength=self._last_wp + 1).tolist()
                step = int(getattr(self._env, "common_step_counter", 0))
                phase = getattr(self, "_scoop_phase", None)
                if torch.is_tensor(phase):
                    phase_mean = float(phase.to(dtype=torch.float32).mean().item())
                else:
                    phase_mean = float("nan")
                ins = getattr(self, "_scoop_insert_prog", None)
                swp = getattr(self, "_scoop_sweep_prog", None)
                lft = getattr(self, "_scoop_lift_prog", None)
                ins_m = float(ins.mean().item()) if torch.is_tensor(ins) else float("nan")
                swp_m = float(swp.mean().item()) if torch.is_tensor(swp) else float("nan")
                lft_m = float(lft.mean().item()) if torch.is_tensor(lft) else float("nan")
                path_dist = getattr(self, "_scoop_path_dist", None)
                path_dist_m = float(path_dist.mean().item()) if torch.is_tensor(path_dist) else float("nan")
                pos_err = self.metrics.get("position_error", None) if isinstance(getattr(self, "metrics", None), dict) else None
                pos_err_m = float(pos_err.mean().item()) if torch.is_tensor(pos_err) else float("nan")
                print(
                    "[TrajImprove] "
                    f"step={step} wp_counts={counts} "
                    f"progress_mean={float(progress.mean().item()):.3f} "
                    f"phase_mean={phase_mean:.2f} "
                    f"ins={ins_m:.3f} swp={swp_m:.3f} lft={lft_m:.3f} "
                    f"path_dist={path_dist_m:.3f} pos_err={pos_err_m:.3f}",
                    flush=True,
                )


@configclass
class TrajImprovWaypointPoseCommandCfg(WaypointPoseCommandCfg):
    """Cfg for :class:`TrajImprovWaypointPoseCommand`."""

    class_type: type = TrajImprovWaypointPoseCommand

    scoop_progress_threshold: float = 0.95
    """Advance waypoint 1->2 when scoop progress exceeds this threshold."""

    scoop_progress_hold_steps: int = 1
    """Require progress threshold for N consecutive steps before advancing."""

    scoop_force_advance_steps: int = 200
    """Force waypoint 1->2 after N scoop steps (0 disables)."""

    scoop_retry_enable: bool = False
    """If True, restart the semantic scoop trajectory (while staying in waypoint 1) when stuck."""

    scoop_retry_timeout_steps: int = 150
    """Trigger a retry after N attempt steps in waypoint 1 without satisfying gates."""

    scoop_max_retries: int = 2
    """Maximum number of retries allowed per episode (0 disables retries)."""

    scoop_retry_on_low_yield_enable: bool = False
    """If True, retry when semantic progress is complete but particle gate is still not met."""

    scoop_retry_low_yield_wait_steps: int = 30
    """Wait N steps in 'progress done but low yield' before retrying."""

    # Optional closed-loop particle gate (only affects waypoint 1->2 transition once semantic progress is complete).
    fsm_particle_gate_enable: bool = False
    """If True, require particle ratio threshold before advancing to waypoint 2."""

    fsm_particle_ratio_threshold: float = 0.08
    """Particle-in-spoon ratio threshold for gating (ratio per N_norm)."""

    fsm_ratio_hold_steps: int = 3
    """Require particle threshold for N consecutive steps before advancing."""

    fsm_retain_gate_enable: bool = False
    """If True, require being above rim-gate (and particle ok) before advancing."""

    fsm_retain_hold_steps: int = 10
    """Require retain condition for N consecutive steps before advancing."""

    # --- Retain pose override (closed-loop, post-progress) ---
    fsm_retain_pose_enable: bool = True
    """Freeze pose near/above the rim and rotate into a retention orientation to reduce spillage."""

    fsm_retain_pose_start_dz: float = -0.02
    """Start retain pose when tool_z_minus_rim_gate >= dz (m). Use a small negative value to start slightly below rim."""

    fsm_retain_pose_ramp_steps: int = 30
    """Number of env steps to interpolate into the retention orientation (0 = immediate)."""

    fsm_retain_pose_z_extra: float = 0.03
    """Extra lift (m) applied to the latched retain pose while holding (ensures rim clearance)."""

    fsm_retain_pose_min_scoop_steps: int = 60
    """Minimum number of steps in wp1 before enabling retain-pose (prevents freezing too early)."""

    fsm_retain_pose_rpy_deg: tuple[float, float, float] = (180.0, 0.0, 0.0)
    """Retention orientation offset (roll,pitch,yaw in degrees) applied in tool-local frame."""
