#!/usr/bin/env python
"""
Evaluate RM65 scoop-only policy with particle-based metrics.

Notes:
  - Default task uses PPO-specific RM65 config (PBD food + semantic scoop path).
  - For per-episode statistics, run with --num-envs 1 (recommended). With more envs,
    the script still works, but metrics are averaged per env episode and may be less
    precise due to auto-reset behavior.
"""

from __future__ import annotations

import argparse
import json
import re
import time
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


def _resolve_checkpoint(path: Path) -> Path:
    def _step_from_name(p: Path) -> int:
        match = re.search(r"model_(\d+)\.pt$", p.name)
        return int(match.group(1)) if match else -1

    if path.is_file():
        return path
    if path.is_dir():
        ckpts = list(path.glob("model_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No model_*.pt found under directory: {path}")
        ckpts.sort(key=lambda p: (_step_from_name(p), p.stat().st_mtime))
        return ckpts[-1]
    parent = path.parent
    if parent.exists():
        candidate = parent / path.name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _checkpoint_policy_obs_dim(ckpt_path: Path) -> int | None:
    """Infer expected policy obs dim for an rsl_rl ActorCritic checkpoint.

    We use the input feature dimension of the first actor MLP layer (actor.0.weight).
    """
    try:
        payload = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    state = payload.get("model_state_dict", None)
    if not isinstance(state, dict):
        return None
    weight = state.get("actor.0.weight", None)
    if torch.is_tensor(weight) and weight.ndim == 2:
        return int(weight.shape[1])
    # Fallback: handle renamed prefixes.
    for k, v in state.items():
        if isinstance(k, str) and k.endswith("actor.0.weight") and torch.is_tensor(v) and v.ndim == 2:
            return int(v.shape[1])
    return None


def _eprint(*args, **kwargs):
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 scoop-only policy metrics.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint (.pt) or its directory.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to evaluate (PPO config with food particles by default).",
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
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics.")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Print progress every N completed episodes (0 = disable).",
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


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=args.video).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
        RM65ReachPPORunnerCfg,
    )
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles
    import isaaclab.utils.math as math_utils

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    ckpt_obs_dim = _checkpoint_policy_obs_dim(ckpt_path)
    if args.output is None:
        args.output = str(ckpt_path.parent / f"eval_metrics_{ckpt_path.stem}.json")
    _eprint(
        f"[INFO] Evaluating checkpoint: {ckpt_path} (episodes={args.num_episodes}, envs={args.num_envs})",
    )
    if ckpt_obs_dim is not None:
        _eprint(f"[INFO] Checkpoint policy obs dim: {ckpt_obs_dim}")
    _eprint(f"[INFO] Output: {args.output}")

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    # Compatibility: some older checkpoints were trained without the `waypoint_idx` observation term
    # (policy obs dim 25 instead of 26). Disable it for evaluation if needed.
    if ckpt_obs_dim is not None and hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        policy_obs_cfg = env_cfg.observations.policy
        if ckpt_obs_dim == 25 and getattr(policy_obs_cfg, "waypoint_idx", None) is not None:
            _eprint("[INFO] Disabling observation term: observations.policy.waypoint_idx (compat mode).")
            policy_obs_cfg.waypoint_idx = None
        # Newer configs add extra semantic-scoop diagnostics to policy observations. Disable them for legacy
        # checkpoints whose actor input dim does not include these terms.
        if ckpt_obs_dim <= 26:
            for name in ("scoop_path_dist", "tool_z_minus_rim", "pos_err_vec", "scoop_phase", "scoop_progress"):
                if getattr(policy_obs_cfg, name, None) is not None:
                    _eprint(f"[INFO] Disabling observation term: observations.policy.{name} (compat mode).")
                    setattr(policy_obs_cfg, name, None)
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        if args.video_dir is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            args.video_dir = str(ckpt_path.parent / "videos" / "eval" / f"{ckpt_path.stem}_{timestamp}")
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)
        if args.video_episodes <= 0:
            episode_trigger = lambda episode_id: True
        else:
            episode_trigger = lambda episode_id: episode_id < args.video_episodes
        video_kwargs = {
            "video_folder": args.video_dir,
            "episode_trigger": episode_trigger,
            "video_length": args.video_length,
            "name_prefix": f"eval-{ckpt_path.stem}",
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = RM65ReachPPORunnerCfg()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
    runner.load(str(ckpt_path))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # Access unwrapped env for metrics
    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")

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
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"

    # Debug helpers (best-effort; evaluation continues if unavailable).
    robot = None
    tool_id = None
    bowl = None
    rim_height = 0.085
    try:
        robot = uenv.scene["robot"]
        tool_id = robot.find_bodies(tool_body_name)[0][0]
        bowl = uenv.scene[bowl_name]
        rew_cfg = getattr(uenv.cfg, "rewards", None)
        depth_term = getattr(rew_cfg, "scoop_depth", None) if rew_cfg is not None else None
        if depth_term is not None and isinstance(getattr(depth_term, "params", None), dict):
            rim_height = float(depth_term.params.get("rim_height", rim_height))
    except Exception:
        robot = None
        tool_id = None
        bowl = None

    # Yield normalization: intuitive 0~1 ratio (by total particle count).
    denom = float(max(particle_count, 1))

    # Per-env accumulators
    num_envs = env.num_envs
    step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    sum_path_dist = torch.zeros(num_envs, device=device)
    sum_progress = torch.zeros(num_envs, device=device)
    sum_pos_err = torch.zeros(num_envs, device=device)
    sum_ori_err = torch.zeros(num_envs, device=device)
    sum_yaw_err = torch.zeros(num_envs, device=device)
    sum_ee_z_minus_des_z = torch.zeros(num_envs, device=device)
    sum_rim_depth = torch.zeros(num_envs, device=device)
    sum_scoop_phase = torch.zeros(num_envs, device=device)
    max_scoop_phase = torch.zeros(num_envs, device=device)
    max_insert_prog = torch.zeros(num_envs, device=device)
    max_sweep_prog = torch.zeros(num_envs, device=device)
    max_lift_prog = torch.zeros(num_envs, device=device)

    max_in_spoon = torch.zeros(num_envs, device=device)
    max_outside = torch.zeros(num_envs, device=device)
    last_in_spoon = torch.zeros(num_envs, device=device)
    last_outside = torch.zeros(num_envs, device=device)

    results: list[dict[str, float]] = []

    obs, _ = env.reset()

    while len(results) < args.num_episodes:
        # ---- pre-step sampling (state at time t) ----
        # Compute ee_z - des_z and rim depth directly from sim state + command.
        try:
            if robot is None or tool_id is None:
                raise RuntimeError("Debug robot/tool not available.")
            tool_z = robot.data.body_pos_w[:, tool_id][:, 2]

            pose_b = getattr(cmd_term, "pose_command_b", None)
            if pose_b is None:
                pose_b = getattr(cmd_term, "command", None)
            if torch.is_tensor(pose_b):
                root_pos_w = robot.data.root_pos_w
                root_quat_w = robot.data.root_quat_w
                des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, pose_b[:, :3])
                des_z = des_pos_w[:, 2].to(dtype=tool_z.dtype)
                sum_ee_z_minus_des_z += (tool_z - des_z).to(dtype=sum_ee_z_minus_des_z.dtype)

            # Rim depth (positive when tool is below rim).
            if bowl is None:
                raise RuntimeError("Debug bowl not available.")
            bowl_pos_w = None
            if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
                bowl_pos_w = bowl.data.root_pos_w
            elif hasattr(bowl, "get_world_poses"):
                bowl_pos_w, _ = bowl.get_world_poses()
            elif hasattr(bowl, "get_world_pose"):
                bowl_pos_w, _ = bowl.get_world_pose()
            if bowl_pos_w is not None:
                if not torch.is_tensor(bowl_pos_w):
                    bowl_pos_w = torch.as_tensor(bowl_pos_w, device=device, dtype=tool_z.dtype)
                if bowl_pos_w.ndim == 1:
                    bowl_pos_w = bowl_pos_w.unsqueeze(0)
                if bowl_pos_w.shape[0] == 1 and num_envs > 1:
                    bowl_pos_w = bowl_pos_w.expand(num_envs, -1)
                rim_z = bowl_pos_w[:, 2] + float(rim_height)
                sum_rim_depth += (rim_z.to(dtype=tool_z.dtype) - tool_z).to(dtype=sum_rim_depth.dtype)
        except Exception:
            # Best-effort debug metrics; evaluation continues even if some quantities are unavailable.
            pass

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
            if "scoop_phase" in metrics:
                phase = _safe_tensor(metrics["scoop_phase"], device).to(dtype=torch.float32)
                sum_scoop_phase += phase
                max_scoop_phase = torch.maximum(max_scoop_phase, phase)
            if "scoop_insert_prog" in metrics:
                max_insert_prog = torch.maximum(max_insert_prog, _safe_tensor(metrics["scoop_insert_prog"], device))
            if "scoop_sweep_prog" in metrics:
                max_sweep_prog = torch.maximum(max_sweep_prog, _safe_tensor(metrics["scoop_sweep_prog"], device))
            if "scoop_lift_prog" in metrics:
                max_lift_prog = torch.maximum(max_lift_prog, _safe_tensor(metrics["scoop_lift_prog"], device))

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
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

        if torch.any(dones):
            done_ids = torch.nonzero(dones).flatten().tolist()
            # success flags from termination term if available
            success_flags = None
            if scoop_term is not None:
                success_flags = uenv.termination_manager.get_term("scoop_semantic_success")

            for env_id in done_ids:
                steps = max(int(step_count[env_id].item()), 1)
                success = float(success_flags[env_id].item()) if success_flags is not None else float(dones[env_id])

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
                    "ee_z_minus_des_z_mean": float(sum_ee_z_minus_des_z[env_id].item()) / steps,
                    "rim_depth_mean": float(sum_rim_depth[env_id].item()) / steps,
                    "scoop_phase_mean": float(sum_scoop_phase[env_id].item()) / steps,
                    "scoop_phase_max": float(max_scoop_phase[env_id].item()),
                    "scoop_insert_prog_max": float(max_insert_prog[env_id].item()),
                    "scoop_sweep_prog_max": float(max_sweep_prog[env_id].item()),
                    "scoop_lift_prog_max": float(max_lift_prog[env_id].item()),
                    "scoop_yield_max": max_in / denom,
                    "scoop_yield_end": last_in / denom,
                    "retention_rate": (last_in / max_in) if max_in > 1.0e-6 else 0.0,
                    "spill_rate_max": max_out / denom,
                    "spill_rate_end": last_out / denom,
                    "episode_steps": float(steps),
                }
                results.append(result)
                ep_id = len(results)
                if args.progress_every > 0 and (
                    ep_id == 1 or ep_id == args.num_episodes or ep_id % args.progress_every == 0
                ):
                    _eprint(
                        f"[EVAL] episode {ep_id}/{args.num_episodes} "
                        f"success={int(success)} "
                        f"yield_max={result['scoop_yield_max']:.4f} "
                        f"spill_max={result['spill_rate_max']:.4f} "
                        f"pos_err_mean={result['pos_err_mean']:.3f} "
                        f"ori_err_mean={result['ori_err_mean']:.3f} "
                        f"ee_z-des_z_mean={result['ee_z_minus_des_z_mean']:+.4f} "
                        f"rim_depth_mean={result['rim_depth_mean']:+.4f} "
                        f"phase_max={result['scoop_phase_max']:.1f} "
                        f"ins/sweep/lift_max={result['scoop_insert_prog_max']:.3f}/{result['scoop_sweep_prog_max']:.3f}/{result['scoop_lift_prog_max']:.3f}",
                    )
                if len(results) >= args.num_episodes:
                    break

                # reset per-env accumulators
                step_count[env_id] = 0
                sum_path_dist[env_id] = 0.0
                sum_progress[env_id] = 0.0
                sum_pos_err[env_id] = 0.0
                sum_ori_err[env_id] = 0.0
                sum_yaw_err[env_id] = 0.0
                sum_ee_z_minus_des_z[env_id] = 0.0
                sum_rim_depth[env_id] = 0.0
                sum_scoop_phase[env_id] = 0.0
                max_scoop_phase[env_id] = 0.0
                max_insert_prog[env_id] = 0.0
                max_sweep_prog[env_id] = 0.0
                max_lift_prog[env_id] = 0.0
                max_in_spoon[env_id] = 0.0
                max_outside[env_id] = 0.0
                last_in_spoon[env_id] = 0.0
                last_outside[env_id] = 0.0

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
        "ee_z_minus_des_z_mean": _summary([r["ee_z_minus_des_z_mean"] for r in results]),
        "rim_depth_mean": _summary([r["rim_depth_mean"] for r in results]),
        "scoop_phase_max": _summary([r["scoop_phase_max"] for r in results]),
        "scoop_insert_prog_max": _summary([r["scoop_insert_prog_max"] for r in results]),
        "scoop_sweep_prog_max": _summary([r["scoop_sweep_prog_max"] for r in results]),
        "scoop_lift_prog_max": _summary([r["scoop_lift_prog_max"] for r in results]),
        "episode_steps": _summary([r["episode_steps"] for r in results]),
    }

    out_payload = {
        "checkpoint": str(ckpt_path),
        "task": args.task,
        "num_envs": args.num_envs,
        "num_episodes": args.num_episodes,
        "summary": summary,
        "per_episode": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2))
    _eprint(f"[INFO] Saved metrics to: {args.output}")
    _eprint(json.dumps(summary, indent=2))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
