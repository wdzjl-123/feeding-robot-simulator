#!/usr/bin/env python
"""
Evaluate RM65 scoop-only SCONE-style baseline with pseudo-depth features.

Notes:
  - This script mirrors eval_feed_rm65_scoop_metrics.py output format.
  - Uses a height-map proxy (pseudo-depth) computed from particle points in the bowl frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

def _find_repo_root(path: Path) -> Path:
    for parent in [path] + list(path.parents):
        if (parent / "source").is_dir() and (parent / "isaaclab.sh").is_file():
            return parent
    return path.parent


# Ensure local source packages are importable when running via kit python
ROOT = _find_repo_root(Path(__file__).resolve())
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher
import isaaclab.utils.math as math_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 SCONE-style baseline metrics.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to evaluate.",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--num-episodes", type=int, default=50, help="Total episodes to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--video", action="store_true", help="Record evaluation videos.")
    parser.add_argument("--video-length", type=int, default=400, help="Video length in steps (0 = full episode).")
    parser.add_argument(
        "--video-episodes",
        type=int,
        default=1,
        help="Record the first N episodes (0 = record all episodes).",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default=None,
        help="Optional output directory for evaluation videos.",
    )
    parser.add_argument(
        "--scone-probe-steps",
        type=int,
        default=0,
        help="Number of probe steps before scooping.",
    )
    parser.add_argument(
        "--scone-height-min",
        type=float,
        default=0.01,
        help="Minimum food surface height (bowl-local Z, meters) for normalization.",
    )
    parser.add_argument(
        "--scone-height-max",
        type=float,
        default=0.06,
        help="Maximum food surface height (bowl-local Z, meters) for normalization.",
    )
    parser.add_argument(
        "--scone-grid-size",
        type=int,
        default=16,
        help="Pseudo-depth grid size (height map resolution per side).",
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics.")
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop episodes forever for repeated playback (disables summary output).",
    )
    return parser.parse_args()


def _safe_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def _resolve_baseline_paths() -> tuple[Path, Path]:
    base_dir = Path("logs") / "rsl_rl" / "rm65_feed" / "baselines" / "scone"
    return base_dir, base_dir / "eval_metrics.json"


class _ScriptedBaseline:
    def __init__(self, env, cmd_term):
        self.env = env
        self.cmd_term = cmd_term

    def reset(self, env_ids: torch.Tensor | None = None):
        return

    def act(self) -> torch.Tensor:
        return self.cmd_term.pose_command_b.clone()


class _SconeBaseline(_ScriptedBaseline):
    def __init__(
        self,
        env,
        cmd_term,
        food_particles,
        bowl_name: str,
        probe_steps: int,
        height_min: float,
        height_max: float,
        grid_size: int,
    ):
        super().__init__(env, cmd_term)
        self.food_particles = food_particles
        self.bowl_name = bowl_name
        self.probe_steps = max(0, int(probe_steps))
        self.height_min = float(height_min)
        self.height_max = max(float(height_max), self.height_min + 1.0e-6)
        self.device = env.device
        self.num_envs = env.num_envs
        self.grid_size = max(4, int(grid_size))

        self._base_entry = float(getattr(cmd_term, "_scoop_sem_entry_height", 0.06))
        self._base_insert = float(getattr(cmd_term, "_scoop_sem_insert_depth", 0.035))
        self._base_sweep = float(getattr(cmd_term, "_scoop_sem_sweep_length", 0.08))
        self._base_lift = float(getattr(cmd_term, "_scoop_sem_lift_height", 0.05))
        self._base_entry_back = float(getattr(cmd_term, "_scoop_sem_entry_back", 0.04))
        self._base_exit_back = float(getattr(cmd_term, "_scoop_sem_exit_back", 0.02))
        self._base_lead = float(getattr(cmd_term, "_scoop_path_lead", 0.05))
        self._min_insert = float(getattr(cmd_term, "_scoop_auto_min_insert", 0.01))
        self._max_insert = float(getattr(cmd_term, "_scoop_auto_max_insert", 0.08))

        self._entry = self._base_entry
        self._insert = self._base_insert
        self._sweep = self._base_sweep
        self._lift = self._base_lift
        self._entry_back = self._base_entry_back
        self._exit_back = self._base_exit_back
        self._lead = self._base_lead

        self._probe_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._calibrated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._probe_pose_b = torch.zeros(self.num_envs, 7, device=self.device)
        self._probe_pose_b[:, 3] = 1.0
        self._probe_feat_sum = torch.zeros(self.num_envs, 3, device=self.device)
        self._probe_feat_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self._bowl_offset_w = torch.tensor(env.cfg.scene.bowl.init_state.pos, device=self.device)
        self._bowl_radius = float(getattr(env.cfg, "_scoop_bowl_radius", 0.06))

        cmd_term._scoop_sem_entry_height = self._entry
        cmd_term._scoop_sem_insert_depth = self._insert
        cmd_term._scoop_sem_sweep_length = self._sweep
        cmd_term._scoop_sem_lift_height = self._lift
        cmd_term._scoop_sem_entry_back = self._entry_back
        cmd_term._scoop_sem_exit_back = self._exit_back
        cmd_term._scoop_path_lead = self._lead
        cmd_term._scoop_auto_calibrate = False

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._probe_counter[env_ids] = 0
        self._calibrated[env_ids] = False
        self._probe_feat_sum[env_ids] = 0.0
        self._probe_feat_count[env_ids] = 0
        self._entry = self._base_entry
        self._insert = self._base_insert
        self._sweep = self._base_sweep
        self._lift = self._base_lift
        self._entry_back = self._base_entry_back
        self._exit_back = self._base_exit_back
        self._lead = self._base_lead
        self.cmd_term._scoop_sem_entry_height = self._entry
        self.cmd_term._scoop_sem_insert_depth = self._insert
        self.cmd_term._scoop_sem_sweep_length = self._sweep
        self.cmd_term._scoop_sem_lift_height = self._lift
        self.cmd_term._scoop_sem_entry_back = self._entry_back
        self.cmd_term._scoop_sem_exit_back = self._exit_back
        self.cmd_term._scoop_path_lead = self._lead

        if self.probe_steps <= 0:
            self._apply_calibration(env_ids)
            self._calibrated[env_ids] = True
        self._update_probe_pose(env_ids)

    def _update_probe_pose(self, env_ids: torch.Tensor):
        robot = self.env.scene["robot"]
        env_origins = self.env.scene.env_origins[env_ids]
        bowl_pos_w = env_origins + self._bowl_offset_w
        probe_pos_w = bowl_pos_w + torch.tensor([0.0, 0.0, self._base_entry], device=self.device)

        root_pos_w = robot.data.root_pos_w[env_ids]
        root_quat_w = robot.data.root_quat_w[env_ids]
        root_quat_conj = math_utils.quat_conjugate(root_quat_w)
        probe_pos_b = math_utils.quat_apply(root_quat_conj, probe_pos_w - root_pos_w)
        probe_quat_b = self.cmd_term.pose_command_b[env_ids, 3:7]

        self._probe_pose_b[env_ids, :3] = probe_pos_b
        self._probe_pose_b[env_ids, 3:7] = probe_quat_b

    def _bowl_pose(self):
        bowl = self.env.scene[self.bowl_name]
        bowl_pos = None
        bowl_quat = None
        if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
            bowl_pos = bowl.data.root_pos_w
            bowl_quat = getattr(bowl.data, "root_quat_w", None)
        elif hasattr(bowl, "get_world_poses"):
            bowl_pos, bowl_quat = bowl.get_world_poses()
        elif hasattr(bowl, "get_world_pose"):
            bowl_pos, bowl_quat = bowl.get_world_pose()
        if bowl_pos is None:
            bowl_pos = torch.tensor(self.env.cfg.scene.bowl.init_state.pos, device=self.device).unsqueeze(0)
            bowl_quat = torch.tensor(self.env.cfg.scene.bowl.init_state.rot, device=self.device).unsqueeze(0)
        if not torch.is_tensor(bowl_pos):
            bowl_pos = torch.as_tensor(bowl_pos, device=self.device)
        if bowl_quat is None:
            bowl_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).repeat(bowl_pos.shape[0], 1)
        elif not torch.is_tensor(bowl_quat):
            bowl_quat = torch.as_tensor(bowl_quat, device=self.device)
        if bowl_pos.ndim == 1:
            bowl_pos = bowl_pos.unsqueeze(0)
        if bowl_quat.ndim == 1:
            bowl_quat = bowl_quat.unsqueeze(0)
        if bowl_pos.shape[0] == 1 and self.env.num_envs > 1:
            bowl_pos = bowl_pos.expand(self.env.num_envs, -1)
        if bowl_quat.shape[0] == 1 and self.env.num_envs > 1:
            bowl_quat = bowl_quat.expand(self.env.num_envs, -1)
        return bowl_pos, bowl_quat

    def _depth_features(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Build a pseudo-depth height map from particle points in bowl frame.
        cache = self.food_particles._ensure_cache(self.env)
        stage = self.food_particles._get_stage()
        bowl_pos, bowl_quat = self._bowl_pose()
        grid = self.grid_size
        radius = self._bowl_radius

        height_vals = torch.zeros(len(env_ids), device=self.device)
        cover_vals = torch.zeros(len(env_ids), device=self.device)
        slope_vals = torch.zeros(len(env_ids), device=self.device)
        valid_vals = torch.zeros(len(env_ids), device=self.device, dtype=torch.bool)

        for idx, env_id in enumerate(env_ids.tolist()):
            points_path = cache["points_paths"].get(env_id)
            if not points_path:
                continue
            points_prim = cache["points_prims"].get(env_id)
            if points_prim is None:
                points_prim = self.food_particles._points_prim(stage, points_path)
                cache["points_prims"][env_id] = points_prim
            if points_prim is None:
                continue
            pts = points_prim.GetPointsAttr().Get()
            if not pts:
                continue

            pts_np = np.asarray([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)
            pts_t = torch.as_tensor(pts_np, device=self.device, dtype=bowl_pos.dtype)
            local = math_utils.quat_apply_inverse(bowl_quat[env_id], pts_t - bowl_pos[env_id])
            local_np = local.detach().cpu().numpy()
            x = local_np[:, 0]
            y = local_np[:, 1]
            z = local_np[:, 2]
            mask = (x * x + y * y) <= radius * radius
            if not np.any(mask):
                continue
            x = x[mask]
            y = y[mask]
            z = z[mask]

            grid_map = np.full((grid, grid), np.nan, dtype=np.float32)
            if radius <= 1.0e-6:
                continue
            scale = 1.0 / (2.0 * radius)
            x_idx = np.clip(((x + radius) * scale * grid).astype(np.int32), 0, grid - 1)
            y_idx = np.clip(((y + radius) * scale * grid).astype(np.int32), 0, grid - 1)
            for p_idx in range(z.shape[0]):
                ii = x_idx[p_idx]
                jj = y_idx[p_idx]
                val = z[p_idx]
                if np.isnan(grid_map[ii, jj]) or val > grid_map[ii, jj]:
                    grid_map[ii, jj] = val

            valid = np.isfinite(grid_map)
            if not np.any(valid):
                continue
            h_max = float(np.max(grid_map[valid]))
            h_min = float(np.min(grid_map[valid]))
            height_norm = (h_max - self.height_min) / (self.height_max - self.height_min)
            height_norm = float(np.clip(height_norm, 0.0, 1.0))

            coverage = float(np.sum(valid)) / float(grid * grid)
            coverage = float(np.clip(coverage, 0.0, 1.0))

            # Avoid RuntimeWarning from np.nanmean when an entire column is NaN.
            col_sum = np.nansum(grid_map, axis=1)
            col_count = np.sum(np.isfinite(grid_map), axis=1)
            col_mean = np.divide(col_sum, col_count, out=np.zeros_like(col_sum), where=col_count > 0)
            mid = grid // 2
            front = float(np.mean(col_mean[mid:])) if mid < grid else 0.0
            back = float(np.mean(col_mean[:mid])) if mid > 0 else 0.0
            height_range = max(h_max - h_min, 1.0e-6)
            slope = (front - back) / height_range
            slope = float(np.clip(slope, -1.0, 1.0))

            height_vals[idx] = height_norm
            cover_vals[idx] = coverage
            slope_vals[idx] = slope
            valid_vals[idx] = True

        return height_vals, cover_vals, slope_vals, valid_vals

    def _record_probe_features(self, env_ids: torch.Tensor):
        height_norm, coverage, slope, valid = self._depth_features(env_ids)
        if not valid.any():
            return
        features = torch.stack([height_norm, coverage, slope], dim=-1)
        valid_env_ids = env_ids[valid]
        self._probe_feat_sum[valid_env_ids] += features[valid]
        self._probe_feat_count[valid_env_ids] += 1

    def _apply_calibration(self, env_ids: torch.Tensor):
        features = []
        for env_id in env_ids.tolist():
            count = int(self._probe_feat_count[env_id].item())
            if count > 0:
                features.append(self._probe_feat_sum[env_id] / float(count))
        if features:
            feat_stack = torch.stack(features, dim=0)
            height_norm = float(feat_stack[:, 0].mean().item())
            coverage = float(feat_stack[:, 1].mean().item())
            slope = float(feat_stack[:, 2].mean().item())
        else:
            height_norm_t, coverage_t, slope_t, valid = self._depth_features(env_ids)
            if not valid.any():
                return
            height_norm = float(height_norm_t[valid].mean().item())
            coverage = float(coverage_t[valid].mean().item())
            slope = float(slope_t[valid].mean().item())
        insert_scale = 0.7 + 0.8 * height_norm
        sweep_scale = 0.6 + 0.8 * coverage
        entry_scale = 0.75 + 0.5 * height_norm
        lift_scale = 0.7 + 0.7 * height_norm
        entry_back_scale = 1.0 + 0.4 * max(0.0, -slope)
        exit_back_scale = 1.0 + 0.4 * max(0.0, slope)
        lead_scale = 0.8 + 0.4 * abs(slope)

        def _scale_clamp(val, base, min_scale=0.5, max_scale=1.6):
            if base <= 1.0e-6:
                return 0.0
            return float(np.clip(val, base * min_scale, base * max_scale))

        self._insert = float(np.clip(self._base_insert * insert_scale, self._min_insert, self._max_insert))
        self._sweep = _scale_clamp(self._base_sweep * sweep_scale, self._base_sweep)
        self._entry = _scale_clamp(self._base_entry * entry_scale, self._base_entry)
        self._lift = _scale_clamp(self._base_lift * lift_scale, self._base_lift)
        self._entry_back = _scale_clamp(self._base_entry_back * entry_back_scale, self._base_entry_back, 0.5, 1.8)
        self._exit_back = _scale_clamp(self._base_exit_back * exit_back_scale, self._base_exit_back, 0.5, 1.8)
        self._lead = _scale_clamp(self._base_lead * lead_scale, self._base_lead, 0.5, 1.5)

        self.cmd_term._scoop_sem_entry_height = self._entry
        self.cmd_term._scoop_sem_insert_depth = self._insert
        self.cmd_term._scoop_sem_sweep_length = self._sweep
        self.cmd_term._scoop_sem_lift_height = self._lift
        self.cmd_term._scoop_sem_entry_back = self._entry_back
        self.cmd_term._scoop_sem_exit_back = self._exit_back
        self.cmd_term._scoop_path_lead = self._lead

    def act(self) -> torch.Tensor:
        if self.probe_steps > 0:
            probe_mask = (~self._calibrated) & (self._probe_counter < self.probe_steps)
            if probe_mask.any():
                env_ids = torch.nonzero(probe_mask).flatten()
                self._record_probe_features(env_ids)
                self._probe_counter[probe_mask] += 1
                actions = self.cmd_term.pose_command_b.clone()
                actions[probe_mask] = self._probe_pose_b[probe_mask]
                return actions

            calib_mask = (~self._calibrated) & (self._probe_counter >= self.probe_steps)
            if calib_mask.any():
                env_ids = torch.nonzero(calib_mask).flatten()
                self._apply_calibration(env_ids)
                self._calibrated[env_ids] = True

        return self.cmd_term.pose_command_b.clone()


def main() -> None:
    args = parse_args()

    base_dir, default_output = _resolve_baseline_paths()
    base_dir.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        args.output = str(default_output)
    if args.video_dir is None:
        args.video_dir = str(base_dir / "videos" / "eval")

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=args.video).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        body_name="spoon_tip",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        scale=1.0,
    )
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        if args.video_episodes <= 0:
            episode_trigger = lambda episode_id: True
        else:
            episode_trigger = lambda episode_id: episode_id < args.video_episodes
        video_kwargs = {
            "video_folder": args.video_dir,
            "episode_trigger": episode_trigger,
            "video_length": args.video_length,
            "name_prefix": "eval-scone",
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    # Access unwrapped env for metrics
    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")
    baseline = _SconeBaseline(
        env=uenv,
        cmd_term=cmd_term,
        food_particles=food_particles,
        bowl_name="bowl",
        probe_steps=args.scone_probe_steps,
        height_min=args.scone_height_min,
        height_max=args.scone_height_max,
        grid_size=args.scone_grid_size,
    )

    # Termination term (if available)
    try:
        scoop_term = uenv.termination_manager.get_term("scoop_semantic_success")
    except Exception:
        scoop_term = None

    # Particle metric parameters (prefer termination params if available)
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    particle_count = int(getattr(uenv.cfg, "_food_particle_count", 0))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    reward_norm_count = int(getattr(uenv.cfg, "_food_reward_norm_count", 0))
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"

    if reward_norm_count <= 0:
        reward_norm_count = particle_count
    denom = float(reward_norm_count if reward_norm_count > 0 else max(particle_count, 1))

    # Per-env accumulators
    num_envs = env.num_envs
    step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    sum_path_dist = torch.zeros(num_envs, device=device)
    sum_progress = torch.zeros(num_envs, device=device)
    sum_pos_err = torch.zeros(num_envs, device=device)
    sum_ori_err = torch.zeros(num_envs, device=device)
    sum_yaw_err = torch.zeros(num_envs, device=device)

    max_in_spoon = torch.zeros(num_envs, device=device)
    max_outside = torch.zeros(num_envs, device=device)
    last_in_spoon = torch.zeros(num_envs, device=device)
    last_outside = torch.zeros(num_envs, device=device)

    loop_forever = args.loop
    results: list[dict[str, float]] = []

    obs, _ = env.reset()
    baseline.reset()

    try:
        while loop_forever or len(results) < args.num_episodes:
            # ---- pre-step sampling (state at time t) ----
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                if "scoop_path_dist" in metrics:
                    sum_path_dist += _safe_tensor(metrics["scoop_path_dist"], device)
                if "scoop_progress" in metrics:
                    sum_progress += _safe_tensor(metrics["scoop_progress"], device)
                if "position_error" in metrics:
                    sum_pos_err += _safe_tensor(metrics["position_error"], device)
                if "orientation_error" in metrics:
                    sum_ori_err += _safe_tensor(metrics["orientation_error"], device)
                if "tool_yaw_err" in metrics:
                    sum_yaw_err += _safe_tensor(metrics["tool_yaw_err"], device)

            if particle_count > 0:
                in_spoon, outside = food_particles._compute_particle_counts(
                    env=uenv,
                    bowl_name=bowl_name,
                    tool_body_name=tool_body_name,
                    spoon_box=spoon_box,
                    bowl_radius=bowl_radius,
                    reward_every=reward_every,
                )
                max_in_spoon = torch.maximum(max_in_spoon, in_spoon)
                max_outside = torch.maximum(max_outside, outside)
                last_in_spoon = in_spoon
                last_outside = outside

            step_count += 1

            # ---- step ----
            with torch.no_grad():
                actions = baseline.act()
                obs, _, dones, _ = env.step(actions)

            if torch.any(dones):
                done_ids = torch.nonzero(dones).flatten().tolist()
                # success flags from termination term if available
                success_flags = None
                if scoop_term is not None:
                    success_flags = uenv.termination_manager.get_term("scoop_semantic_success")

                for env_id in done_ids:
                    if not loop_forever:
                        steps = max(int(step_count[env_id].item()), 1)
                        success = (
                            float(success_flags[env_id].item())
                            if success_flags is not None
                            else float(dones[env_id])
                        )

                        max_in = float(max_in_spoon[env_id].item())
                        last_in = float(last_in_spoon[env_id].item())
                        max_out = float(max_outside[env_id].item())
                        last_out = float(last_outside[env_id].item())

                        result = {
                            "success": success,
                            "path_dist_mean": float(sum_path_dist[env_id].item()) / steps,
                            "progress_mean": float(sum_progress[env_id].item()) / steps,
                            "pos_err_mean": float(sum_pos_err[env_id].item()) / steps,
                            "ori_err_mean": float(sum_ori_err[env_id].item()) / steps,
                            "yaw_err_mean": float(sum_yaw_err[env_id].item()) / steps,
                            "scoop_yield_max": max_in / denom,
                            "scoop_yield_end": last_in / denom,
                            "retention_rate": (last_in / max_in) if max_in > 1.0e-6 else 0.0,
                            "spill_rate_max": max_out / denom,
                            "spill_rate_end": last_out / denom,
                            "episode_steps": float(steps),
                        }
                        results.append(result)
                        if len(results) >= args.num_episodes:
                            break

                    # reset per-env accumulators
                    step_count[env_id] = 0
                    sum_path_dist[env_id] = 0.0
                    sum_progress[env_id] = 0.0
                    sum_pos_err[env_id] = 0.0
                    sum_ori_err[env_id] = 0.0
                    sum_yaw_err[env_id] = 0.0
                    max_in_spoon[env_id] = 0.0
                    max_outside[env_id] = 0.0
                    last_in_spoon[env_id] = 0.0
                    last_outside[env_id] = 0.0
                baseline.reset(torch.as_tensor(done_ids, device=device, dtype=torch.long))
                if not loop_forever and len(results) >= args.num_episodes:
                    break
    except KeyboardInterrupt:
        print("[INFO] Stopped by user (KeyboardInterrupt).")
    finally:
        if not loop_forever:
            # Aggregate results
            summary = {
                "episodes": len(results),
                "success_rate": _summary([r["success"] for r in results]),
                "scoop_yield_max": _summary([r["scoop_yield_max"] for r in results]),
                "scoop_yield_end": _summary([r["scoop_yield_end"] for r in results]),
                "retention_rate": _summary([r["retention_rate"] for r in results]),
                "spill_rate_max": _summary([r["spill_rate_max"] for r in results]),
                "spill_rate_end": _summary([r["spill_rate_end"] for r in results]),
                "path_dist_mean": _summary([r["path_dist_mean"] for r in results]),
                "progress_mean": _summary([r["progress_mean"] for r in results]),
                "pos_err_mean": _summary([r["pos_err_mean"] for r in results]),
                "ori_err_mean": _summary([r["ori_err_mean"] for r in results]),
                "yaw_err_mean": _summary([r["yaw_err_mean"] for r in results]),
                "episode_steps": _summary([r["episode_steps"] for r in results]),
            }

            out_payload = {
                "checkpoint": None,
                "baseline": "scone",
                "task": args.task,
                "num_envs": args.num_envs,
                "num_episodes": args.num_episodes,
                "pseudo_depth": {
                    "grid_size": args.scone_grid_size,
                    "height_min": args.scone_height_min,
                    "height_max": args.scone_height_max,
                    "probe_steps": args.scone_probe_steps,
                },
                "summary": summary,
                "per_episode": results,
            }

            Path(args.output).write_text(json.dumps(out_payload, indent=2))
            print(f"[INFO] Saved metrics to: {args.output}")
            print(json.dumps(summary, indent=2))

        env.close()
        app.close()


if __name__ == "__main__":
    main()
