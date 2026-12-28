#!/usr/bin/env python
"""
Evaluate RM65 scoop-only scripted baseline with hard-coded keypoints.

Notes:
  - This baseline follows a fixed trajectory defined by keypoints in the bowl frame.
  - Position and orientation are interpolated over time and tracked via IK.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher
import isaaclab.utils.math as math_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 scripted trajectory baseline metrics.")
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
        "--camera-eye",
        type=str,
        default=None,
        help="Optional camera eye as x,y,z in world coordinates. Defaults to a bowl close-up when --video is set.",
    )
    parser.add_argument(
        "--camera-target",
        type=str,
        default=None,
        help="Optional camera target as x,y,z in world coordinates. Defaults to the bowl center when --video is set.",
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


def _eprint(*args, **kwargs):
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _parse_vec3(raw: str | None) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    vals = [x.strip() for x in str(raw).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {raw}")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _default_bowl_camera(uenv) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    origins = torch.as_tensor(getattr(uenv.scene, "env_origins", [[0.0, 0.0, 0.0]]), device=uenv.device, dtype=torch.float32)
    if origins.ndim == 1:
        origins = origins.unsqueeze(0)
    bowl_cfg = getattr(getattr(getattr(uenv, "cfg", None), "scene", None), "bowl", None)
    init_state = getattr(bowl_cfg, "init_state", None) if bowl_cfg is not None else None
    bowl_pos_local = getattr(init_state, "pos", (0.45, -0.06, 0.18))
    target = origins[0] + torch.as_tensor(bowl_pos_local, device=uenv.device, dtype=torch.float32)
    target = target + torch.tensor([0.00, 0.00, 0.02], device=uenv.device)
    eye = target + torch.tensor([0.16, -0.18, 0.20], device=uenv.device)
    return tuple(float(x) for x in eye.tolist()), tuple(float(x) for x in target.tolist())


def _resolve_baseline_paths() -> tuple[Path, Path]:
    base_dir = Path("logs") / "rsl_rl" / "rm65_feed" / "baselines" / "scripted"
    return base_dir, base_dir / "eval_metrics.json"


def _yaw_error(curr_quat: torch.Tensor, des_quat: torch.Tensor) -> torch.Tensor:
    axis_x = torch.tensor([1.0, 0.0, 0.0], device=curr_quat.device)
    axis_z = torch.tensor([0.0, 0.0, 1.0], device=curr_quat.device)
    curr_x = math_utils.quat_apply(curr_quat, axis_x.expand_as(curr_quat[:, :3]))
    des_x = math_utils.quat_apply(des_quat, axis_x.expand_as(des_quat[:, :3]))
    des_z = math_utils.quat_apply(des_quat, axis_z.expand_as(des_quat[:, :3]))
    proj_curr = curr_x - torch.sum(curr_x * des_z, dim=-1, keepdim=True) * des_z
    proj_des = des_x - torch.sum(des_x * des_z, dim=-1, keepdim=True) * des_z
    proj_curr = proj_curr / torch.linalg.norm(proj_curr, dim=-1, keepdim=True).clamp(min=1.0e-6)
    proj_des = proj_des / torch.linalg.norm(proj_des, dim=-1, keepdim=True).clamp(min=1.0e-6)
    dot = torch.sum(proj_curr * proj_des, dim=-1).clamp(-1.0, 1.0)
    cross = torch.cross(proj_curr, proj_des, dim=-1)
    sign = torch.sum(cross * des_z, dim=-1)
    return torch.atan2(sign, dot)


class _ScriptedTrajectoryBaseline:
    def __init__(self, env, cmd_term, step_dt: float):
        self.env = env
        self.cmd_term = cmd_term
        self.device = env.device
        self.num_envs = env.num_envs
        self.step_dt = float(step_dt)

        self._bowl_name = "bowl"
        self._bowl_radius = float(getattr(env.cfg, "_scoop_bowl_radius", 0.06))

        # Keypoints in bowl frame (meters). Orientation offsets are roll/pitch/yaw (deg)
        # relative to a reference scoop orientation.
        keypoints = [
            {"pos": (-0.04, 0.0, 0.06), "rpy_deg": (0.0, -10.0, 0.0)},  # entry above rim
            {"pos": (-0.04, 0.0, -0.02), "rpy_deg": (0.0, -25.0, 0.0)},  # insert
            {"pos": (0.05, 0.0, -0.02), "rpy_deg": (0.0, -20.0, 0.0)},   # sweep
            {"pos": (0.05, 0.0, 0.05), "rpy_deg": (0.0, -10.0, 0.0)},    # lift
            {"pos": (0.05, 0.0, 0.07), "rpy_deg": (0.0, -5.0, 0.0)},     # hold
        ]
        segment_durations = [0.6, 0.6, 0.8, 0.6]
        self._kp_pos_local = torch.tensor([k["pos"] for k in keypoints], device=self.device)
        rpy = torch.tensor([[math.radians(v) for v in k["rpy_deg"]] for k in keypoints], device=self.device)
        self._kp_offset_quat = math_utils.quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])

        self._segment_steps = torch.tensor(
            [max(1, int(round(d / self.step_dt))) for d in segment_durations],
            device=self.device,
            dtype=torch.long,
        )
        self._num_segments = int(self._kp_pos_local.shape[0] - 1)

        self._segment_idx = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._segment_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ref_quat_local = torch.zeros(self.num_envs, 4, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._segment_idx[env_ids] = 0
        self._segment_step[env_ids] = 0
        self._update_reference_orientation(env_ids)

    def _bowl_pose(self):
        bowl = self.env.scene[self._bowl_name]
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

    def _update_reference_orientation(self, env_ids: torch.Tensor):
        # Use the scoop waypoint orientation as a reference, expressed in the bowl frame.
        self.cmd_term._lock_waypoint_idx = 1
        self.cmd_term.waypoint_idx[env_ids] = 1
        self.cmd_term._set_pose_command_from_waypoints(env_ids=env_ids)
        ref_quat_b = self.cmd_term.pose_command_b[env_ids, 3:7]
        robot = self.env.scene["robot"]
        root_quat_w = robot.data.root_quat_w[env_ids]
        ref_quat_w = math_utils.quat_mul(root_quat_w, ref_quat_b)
        _, bowl_quat_w = self._bowl_pose()
        bowl_quat_w = bowl_quat_w[env_ids]
        ref_quat_local = math_utils.quat_mul(math_utils.quat_conjugate(bowl_quat_w), ref_quat_w)
        self._ref_quat_local[env_ids] = ref_quat_local

    def act(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bowl_pos_w, bowl_quat_w = self._bowl_pose()
        robot = self.env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w

        target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        progress = torch.zeros(self.num_envs, device=self.device)

        for env_id in range(self.num_envs):
            seg = int(self._segment_idx[env_id].item())
            seg = max(0, min(seg, self._num_segments - 1))
            seg_steps = int(self._segment_steps[seg].item())
            step_idx = int(self._segment_step[env_id].item())
            tau = float(step_idx) / float(max(seg_steps, 1))
            tau = max(0.0, min(1.0, tau))

            pos0 = self._kp_pos_local[seg]
            pos1 = self._kp_pos_local[seg + 1]
            pos_local = pos0 + (pos1 - pos0) * tau

            q0 = math_utils.quat_mul(self._ref_quat_local[env_id], self._kp_offset_quat[seg])
            q1 = math_utils.quat_mul(self._ref_quat_local[env_id], self._kp_offset_quat[seg + 1])
            q_local = math_utils.quat_slerp(q0, q1, tau=tau)

            pos_w = bowl_pos_w[env_id] + math_utils.quat_apply(bowl_quat_w[env_id], pos_local)
            quat_w = math_utils.quat_mul(bowl_quat_w[env_id], q_local)

            target_pos_w[env_id] = pos_w
            target_quat_w[env_id] = quat_w
            progress[env_id] = float(seg + tau) / float(max(self._num_segments, 1))

            if seg < self._num_segments - 1:
                if step_idx + 1 >= seg_steps:
                    self._segment_idx[env_id] = seg + 1
                    self._segment_step[env_id] = 0
                else:
                    self._segment_step[env_id] = step_idx + 1
            else:
                self._segment_step[env_id] = min(step_idx + 1, seg_steps)

        target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w, root_quat_w, target_pos_w, target_quat_w
        )
        actions = torch.cat([target_pos_b, target_quat_b], dim=-1)
        return actions, target_pos_w, target_quat_w, progress


def main() -> None:
    args = parse_args()

    # Disable semantic termination to avoid mismatch with scripted tracking.
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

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
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import rigid_food as rigid_food_mod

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
            "name_prefix": "eval-scripted",
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")
    baseline = _ScriptedTrajectoryBaseline(uenv, cmd_term, step_dt=float(uenv.step_dt))

    if args.video:
        try:
            from isaacsim.core.utils.viewports import set_camera_view

            eye = _parse_vec3(args.camera_eye)
            target = _parse_vec3(args.camera_target)
            if eye is None or target is None:
                auto_eye, auto_target = _default_bowl_camera(uenv)
                eye = auto_eye if eye is None else eye
                target = auto_target if target is None else target
            set_camera_view(eye, target)
            _eprint(f"[INFO] Video camera eye={eye} target={target}")
        except Exception as exc:
            _eprint(f"[WARN] Failed to set video camera view: {type(exc).__name__}: {exc}")

    # Success thresholds aligned with default termination settings.
    progress_min = float(os.getenv("RM65_SCOOP_TERM_PROGRESS_MIN", "0.9"))
    path_dist_max = float(os.getenv("RM65_SCOOP_TERM_PATH_DIST_MAX", "0.08"))

    # Food metric parameters
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    reward_norm_count = int(getattr(uenv.cfg, "_food_reward_norm_count", 0))
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"
    use_rigid_food = "food_rigid" in uenv.scene.keys() and uenv.scene["food_rigid"] is not None
    particle_min = (
        float(os.getenv("RM65_RIGID_FOOD_SUCCESS_RATIO", "0.12"))
        if use_rigid_food
        else float(os.getenv("RM65_SCOOP_TERM_PARTICLE_MIN", "0.01"))
    )

    loop_forever = args.loop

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

    hold_counter = torch.zeros(num_envs, device=device, dtype=torch.long)
    success_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)

    results: list[dict[str, float]] = []

    obs, _ = env.reset()
    baseline.reset()

    if use_rigid_food:
        rigid_count = int(getattr(uenv, "_rigid_food_count", 0))
        if rigid_count <= 0:
            try:
                rigid_count = int(uenv.scene["food_rigid"].num_objects)
            except Exception:
                rigid_count = 0
        particle_count = rigid_count
        denom = float(max(rigid_count, 1))
        _eprint(f"[INFO] Using rigid-food scripted metrics with objects_per_env={rigid_count}")
    else:
        particle_count_cfg = int(getattr(uenv.cfg, "_food_particle_count", 0))
        particle_count = particle_count_cfg
        try:
            cache = getattr(uenv, "_food_particles_cache", None)
            if cache is None:
                cache = food_particles._ensure_cache(uenv)  # type: ignore[attr-defined]
            if particle_count <= 0 and isinstance(cache, dict) and "particle_counts" in cache:
                particle_count = int(cache["particle_counts"].max().item())
        except Exception:
            particle_count = particle_count_cfg

        if reward_norm_count <= 0:
            reward_norm_count = particle_count
        denom = float(reward_norm_count if reward_norm_count > 0 else max(particle_count, 1))
        _eprint(f"[INFO] Using particle scripted metrics with particles_per_env={particle_count}")

    robot = uenv.scene["robot"]
    ee_body_id = robot.find_bodies("spoon_tip")[0][0]

    try:
        while loop_forever or len(results) < args.num_episodes:
            # ---- pre-step sampling (state at time t) ----
            actions, target_pos_w, target_quat_w, progress = baseline.act()

            curr_pos_w = robot.data.body_pos_w[:, ee_body_id]
            curr_quat_w = robot.data.body_quat_w[:, ee_body_id]
            pos_err = torch.norm(curr_pos_w - target_pos_w, dim=-1)
            ori_err = math_utils.quat_error_magnitude(curr_quat_w, target_quat_w)
            yaw_err = _yaw_error(curr_quat_w, target_quat_w)

            sum_pos_err += pos_err
            sum_ori_err += ori_err
            sum_yaw_err += yaw_err
            sum_path_dist += pos_err
            sum_progress += progress

            if use_rigid_food:
                ratio = rigid_food_mod.rigid_food_in_spoon_ratio(
                    uenv,
                    asset_name="food_rigid",
                    tool_body_name=tool_body_name,
                    spoon_box=spoon_box,
                )
                in_spoon = ratio * float(max(int(denom), 1))
                outside = torch.zeros_like(in_spoon)
            else:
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

            pos_thr, ori_thr, hold_steps = cmd_term._get_current_thresholds()
            within = (pos_err < pos_thr) & (ori_err < ori_thr)
            hold_next = torch.where(within, hold_counter + 1, torch.zeros_like(hold_counter))
            hold_reached = hold_next >= hold_steps
            hold_counter = hold_next

            if use_rigid_food:
                ratio = rigid_food_mod.rigid_food_in_spoon_ratio(
                    uenv,
                    asset_name="food_rigid",
                    tool_body_name=tool_body_name,
                    spoon_box=spoon_box,
                )
            else:
                ratio = food_particles.food_particle_in_spoon_ratio(
                    env=uenv,
                    bowl_name=bowl_name,
                    tool_body_name=tool_body_name,
                    particle_count=particle_count,
                    spoon_box=spoon_box,
                    bowl_radius=bowl_radius,
                    reward_every=reward_every,
                    reward_norm_count=reward_norm_count,
                )
            ratio_ok = ratio >= float(particle_min)
            path_ok = pos_err <= float(path_dist_max)
            prog_ok = progress >= float(progress_min)
            success_hit |= hold_reached & ratio_ok & path_ok & prog_ok

            step_count += 1

            # ---- step ----
            with torch.no_grad():
                obs, _, dones, _ = env.step(actions)

            if torch.any(dones):
                done_ids = torch.nonzero(dones).flatten().tolist()

                for env_id in done_ids:
                    if not loop_forever:
                        steps = max(int(step_count[env_id].item()), 1)
                        success = float(success_hit[env_id].item())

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
                    hold_counter[env_id] = 0
                    success_hit[env_id] = False

                baseline.reset(torch.as_tensor(done_ids, device=device, dtype=torch.long))
                if not loop_forever and len(results) >= args.num_episodes:
                    break
    except KeyboardInterrupt:
        _eprint("[INFO] Stopped by user (KeyboardInterrupt).")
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
                "baseline": "scripted",
                "task": args.task,
                "num_envs": args.num_envs,
                "num_episodes": args.num_episodes,
                "scripted_keypoints": {
                    "num_keypoints": int(baseline._kp_pos_local.shape[0]),
                    "bowl_radius": float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06)),
                },
                "summary": summary,
                "per_episode": results,
            }

            Path(args.output).write_text(json.dumps(out_payload, indent=2))
            _eprint(f"[INFO] Saved metrics to: {args.output}")
            _eprint(json.dumps(summary, indent=2))

        env.close()
        app.close()


if __name__ == "__main__":
    main()
