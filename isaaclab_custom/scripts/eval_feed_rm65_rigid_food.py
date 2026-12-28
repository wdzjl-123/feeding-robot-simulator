#!/usr/bin/env python3
"""Evaluate RM65 rigid-food policies with optional video recording."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _checkpoint_policy_obs_dim(ckpt_path: Path) -> int | None:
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
    for k, v in state.items():
        if isinstance(k, str) and k.endswith("actor.0.weight") and torch.is_tensor(v) and v.ndim == 2:
            return int(v.shape[1])
    return None


def _eprint(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 rigid-food checkpoints.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt) or a checkpoint directory.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-v0",
        help="Rigid-food task to evaluate.",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--num-episodes", type=int, default=5, help="Episodes to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N env steps.")
    parser.add_argument("--video", action="store_true", help="Record evaluation video.")
    parser.add_argument("--video-length", type=int, default=400, help="Recorded video length in steps.")
    parser.add_argument("--video-episodes", type=int, default=1, help="Record the first N episodes.")
    parser.add_argument("--video-dir", type=str, default=None, help="Optional output directory for videos.")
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
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    parser.add_argument("--progress-every", type=int, default=1, help="Print progress every N finished episodes.")
    return parser.parse_args()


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
    # Frame the complete feeding scene (arm wrist, bowl, rigid grains, and face/mouth) clearly.
    target = target + torch.tensor([-0.04, 0.04, 0.10], device=uenv.device)
    eye = target + torch.tensor([0.36, -0.44, 0.28], device=uenv.device)
    return tuple(float(x) for x in eye.tolist()), tuple(float(x) for x in target.tolist())


def main() -> None:
    args = parse_args()

    app = AppLauncher(headless=args.headless, enable_cameras=args.video).app

    import importlib
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import rigid_food_in_spoon_ratio
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    ckpt_obs_dim = _checkpoint_policy_obs_dim(ckpt_path)
    if args.output is None:
        args.output = str(ckpt_path.parent / f"eval_rigid_food_{ckpt_path.stem}.json")

    _eprint(f"[INFO] Evaluating rigid-food checkpoint: {ckpt_path}")
    if ckpt_obs_dim is not None:
        _eprint(f"[INFO] Checkpoint policy obs dim: {ckpt_obs_dim}")

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        if args.video_dir is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            args.video_dir = str(ckpt_path.parent / "videos" / "rigid_eval" / f"{ckpt_path.stem}_{timestamp}")
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)
        if args.video_episodes <= 0:
            episode_trigger = lambda episode_id: True
        else:
            episode_trigger = lambda episode_id: episode_id < args.video_episodes
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=args.video_dir,
            episode_trigger=episode_trigger,
            video_length=args.video_length,
            name_prefix=f"rigid-eval-{ckpt_path.stem}",
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env)

    spec = gym.spec(args.task)
    agent_cfg_entry = getattr(spec, "kwargs", {}).get(
        "rsl_rl_cfg_entry_point",
        "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg:RM65RigidFoodPPORunnerCfg",
    )
    mod_path, cls_name = agent_cfg_entry.split(":")
    runner_cfg_cls = getattr(importlib.import_module(mod_path), cls_name)
    runner_cfg = runner_cfg_cls()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
    runner.load(str(ckpt_path))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")
    spoon_box = getattr(uenv, "_food_spoon_box", (-0.005, 0.055, 0.0175, -0.0125, 0.0125))

    try:
        success_term = uenv.termination_manager.get_term("rigid_food_transport_success")
    except Exception:
        success_term = None

    num_envs = env.num_envs
    step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    sum_ratio = torch.zeros(num_envs, device=device)
    max_ratio = torch.zeros(num_envs, device=device)
    last_ratio = torch.zeros(num_envs, device=device)
    max_waypoint_idx = torch.zeros(num_envs, device=device)
    max_progress = torch.zeros(num_envs, device=device)
    max_insert = torch.zeros(num_envs, device=device)
    max_sweep = torch.zeros(num_envs, device=device)
    max_lift = torch.zeros(num_envs, device=device)
    final_reached_last = torch.zeros(num_envs, device=device)

    results: list[dict[str, float]] = []
    obs, _ = env.reset()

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

    while len(results) < args.num_episodes:
        ratio = rigid_food_in_spoon_ratio(
            uenv,
            asset_name="food_rigid",
            tool_body_name="spoon_tip",
            spoon_box=spoon_box,
        )
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            waypoint_idx = metrics.get("waypoint_idx", None)
            scoop_progress = metrics.get("scoop_progress", None)
            insert_prog = metrics.get("scoop_insert_prog", None)
            sweep_prog = metrics.get("scoop_sweep_prog", None)
            lift_prog = metrics.get("scoop_lift_prog", None)
            final_reached = metrics.get("final_reached", None)
            if waypoint_idx is not None:
                max_waypoint_idx = torch.maximum(max_waypoint_idx, torch.as_tensor(waypoint_idx, device=device, dtype=torch.float32))
            if scoop_progress is not None:
                max_progress = torch.maximum(max_progress, torch.as_tensor(scoop_progress, device=device, dtype=torch.float32))
            if insert_prog is not None:
                max_insert = torch.maximum(max_insert, torch.as_tensor(insert_prog, device=device, dtype=torch.float32))
            if sweep_prog is not None:
                max_sweep = torch.maximum(max_sweep, torch.as_tensor(sweep_prog, device=device, dtype=torch.float32))
            if lift_prog is not None:
                max_lift = torch.maximum(max_lift, torch.as_tensor(lift_prog, device=device, dtype=torch.float32))
            if final_reached is not None:
                final_reached_last = torch.as_tensor(final_reached, device=device, dtype=torch.float32)

        step_count += 1
        sum_ratio += ratio
        max_ratio = torch.maximum(max_ratio, ratio)
        last_ratio = ratio

        with torch.no_grad():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

        if torch.any(dones):
            done_ids = torch.nonzero(dones).flatten().tolist()
            success_flags = success_term if success_term is not None else dones
            for env_id in done_ids:
                steps = max(int(step_count[env_id].item()), 1)
                result = {
                    "success": float(success_flags[env_id].item()),
                    "ratio_mean": float(sum_ratio[env_id].item()) / steps,
                    "ratio_max": float(max_ratio[env_id].item()),
                    "ratio_end": float(last_ratio[env_id].item()),
                    "waypoint_idx_max": float(max_waypoint_idx[env_id].item()),
                    "scoop_progress_max": float(max_progress[env_id].item()),
                    "insert_prog_max": float(max_insert[env_id].item()),
                    "sweep_prog_max": float(max_sweep[env_id].item()),
                    "lift_prog_max": float(max_lift[env_id].item()),
                    "final_reached_end": float(final_reached_last[env_id].item()),
                    "episode_steps": float(steps),
                }
                results.append(result)
                ep_id = len(results)
                if args.progress_every > 0 and (
                    ep_id == 1 or ep_id == args.num_episodes or ep_id % args.progress_every == 0
                ):
                    _eprint(
                        f"[RIGID-EVAL] episode {ep_id}/{args.num_episodes} "
                        f"success={int(result['success'])} ratio_max={result['ratio_max']:.4f} "
                        f"ratio_end={result['ratio_end']:.4f} wp_max={result['waypoint_idx_max']:.1f} "
                        f"prog={result['insert_prog_max']:.3f}/{result['sweep_prog_max']:.3f}/{result['lift_prog_max']:.3f} "
                        f"final={result['final_reached_end']:.1f} steps={int(result['episode_steps'])}",
                    )
                if len(results) >= args.num_episodes:
                    break

                step_count[env_id] = 0
                sum_ratio[env_id] = 0.0
                max_ratio[env_id] = 0.0
                last_ratio[env_id] = 0.0
                max_waypoint_idx[env_id] = 0.0
                max_progress[env_id] = 0.0
                max_insert[env_id] = 0.0
                max_sweep[env_id] = 0.0
                max_lift[env_id] = 0.0
                final_reached_last[env_id] = 0.0

    summary = {
        "episodes": len(results),
        "success_rate": _summary([r["success"] for r in results]),
        "ratio_mean": _summary([r["ratio_mean"] for r in results]),
        "ratio_max": _summary([r["ratio_max"] for r in results]),
        "ratio_end": _summary([r["ratio_end"] for r in results]),
        "waypoint_idx_max": _summary([r["waypoint_idx_max"] for r in results]),
        "scoop_progress_max": _summary([r["scoop_progress_max"] for r in results]),
        "insert_prog_max": _summary([r["insert_prog_max"] for r in results]),
        "sweep_prog_max": _summary([r["sweep_prog_max"] for r in results]),
        "lift_prog_max": _summary([r["lift_prog_max"] for r in results]),
        "final_reached_end": _summary([r["final_reached_end"] for r in results]),
        "episode_steps": _summary([r["episode_steps"] for r in results]),
    }

    payload = {
        "checkpoint": str(ckpt_path),
        "task": args.task,
        "num_envs": args.num_envs,
        "num_episodes": args.num_episodes,
        "summary": summary,
        "per_episode": results,
        "video_dir": args.video_dir,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    _eprint(f"[INFO] Saved rigid-food metrics to: {output_path}")
    _eprint(json.dumps(summary, indent=2))

    env.close()
    app.close()


if __name__ == "__main__":
    main()
