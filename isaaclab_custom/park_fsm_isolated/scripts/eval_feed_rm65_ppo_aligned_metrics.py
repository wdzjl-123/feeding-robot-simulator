#!/usr/bin/env python
"""
Evaluate an RM65 feed PPO policy while producing the *same* JSON metrics schema as the Park-FSM baseline.

This exists so PPO results can be compared apples-to-apples with:
  park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py

Output schema (same as baseline):
  {
    "summary": {
      "baseline_name": ...,
      "paper_alias": ...,
      "episodes": ...,
      "success_rate": {"mean": ..., "std": ...},
      "episode_steps": {"mean": ..., "std": ...},
      "particle_ratio_max": {"mean": ..., "std": ...},
      "safety_oob_any": {"mean": ..., "std": ...},
      "safety_lin_scale_min": {"mean": ..., "std": ...}
    },
    "results": [
      {
        "success": 0/1,
        "episode_steps": ...,
        "advance_01_step": ...,
        "advance_12_step": ...,
        "particle_ratio_max": ...,
        "safety_oob_any": 0/1,
        "safety_lin_scale_min": ...
      },
      ...
    ]
  }
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure repo source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
SOURCE_DIR = REPO_ROOT / "source"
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


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 PPO policy with baseline-aligned metrics.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt) or its directory.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to evaluate (should match training task).",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--num-episodes", type=int, default=50, help="Total episodes to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for env and policy (if supported).")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--video", action="store_true", help="Record evaluation videos.")
    parser.add_argument("--video-length", type=int, default=0, help="Max video length in steps (0 = full episode).")
    parser.add_argument("--video-episodes", type=int, default=1, help="Record first N episodes (0 = all).")
    parser.add_argument("--video-dir", type=str, default=None, help="Output dir for videos.")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics.")
    parser.add_argument(
        "--agent-cfg",
        type=str,
        default="isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg",
        help="Runner cfg entrypoint for the checkpoint (module:ClassName).",
    )
    parser.add_argument("--name", type=str, default="PPO policy (aligned-metrics)", help="Label stored in JSON.")
    parser.add_argument("--paper-alias", type=str, default="RSL-RL PPO", help="Alias stored in JSON.")

    # Safety metric definition (measured on *actual* spoon_tip trajectory).
    parser.add_argument("--corridor-xy-margin", type=float, default=0.25, help="XY corridor margin (m).")
    parser.add_argument("--corridor-z-margin", type=float, default=0.25, help="Z corridor margin (m).")
    parser.add_argument("--mouth-vmax", type=float, default=0.08, help="Near-mouth max linear speed (m/s).")
    parser.add_argument("--mouth-near", type=float, default=0.12, help="Near-mouth distance threshold (m).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=args.video).app

    import gymnasium as gym
    import importlib
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles
    import isaaclab.utils.math as math_utils

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    if args.output is None:
        args.output = str(ckpt_path.parent / "eval_aligned_metrics.json")

    # Resolve runner cfg class from entrypoint string.
    module_path, class_name = args.agent_cfg.split(":")
    runner_cfg_cls = getattr(importlib.import_module(module_path), class_name)

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        env_cfg.seed = int(args.seed)
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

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
            "video_length": int(args.video_length) if args.video_length > 0 else 0,
            "name_prefix": f"eval-{ckpt_path.stem}",
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = runner_cfg_cls()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
    runner.load(str(ckpt_path))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # Access unwrapped env for metrics
    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")

    # Particle ratio parameters (match config defaults)
    particle_count = int(getattr(uenv.cfg, "_food_particle_count", 0))
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    reward_norm_count = int(getattr(uenv.cfg, "_food_reward_norm_count", 0))
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"

    # Safety anchors (world): use command-term offsets to stay consistent with the task scene.
    env_origins = uenv.scene.env_origins
    bowl_off = getattr(cmd_term, "_bowl_offset_w", torch.tensor(uenv.cfg.scene.bowl.init_state.pos, device=device))
    mouth_off = getattr(cmd_term, "_mouth_offset_w", torch.tensor(uenv.cfg.scene.mouth.init_state.pos, device=device))
    if not torch.is_tensor(bowl_off):
        bowl_off = torch.as_tensor(bowl_off, device=device)
    if not torch.is_tensor(mouth_off):
        mouth_off = torch.as_tensor(mouth_off, device=device)
    bowl_pos_w = env_origins + bowl_off
    mouth_pos_w = env_origins + mouth_off

    xy_m = torch.as_tensor(float(args.corridor_xy_margin), device=device, dtype=bowl_pos_w.dtype)
    z_m = torch.as_tensor(float(args.corridor_z_margin), device=device, dtype=bowl_pos_w.dtype)
    margin = torch.stack([xy_m, xy_m, z_m])
    lower = torch.minimum(bowl_pos_w, mouth_pos_w) - margin
    upper = torch.maximum(bowl_pos_w, mouth_pos_w) + margin

    # EE pose for safety measurements
    robot = uenv.scene["robot"]
    ee_body_id = robot.find_bodies(tool_body_name)[0][0]
    step_dt = float(getattr(uenv, "step_dt", 0.0))
    max_lin_step = float(max(0.0, float(args.mouth_vmax) * step_dt))
    last_wp = int(getattr(cmd_term, "_last_wp", 2))

    # Per-env episode accumulators.
    num_envs = int(env.num_envs)
    ep_steps = torch.zeros(num_envs, device=device, dtype=torch.long)
    success_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)
    prev_stage = cmd_term.waypoint_idx.clone()
    stage01_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    stage12_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    ratio_max = torch.zeros(num_envs, device=device)
    safety_oob_any = torch.zeros(num_envs, device=device, dtype=torch.bool)
    safety_lin_scale_min = torch.ones(num_envs, device=device)

    results: list[dict[str, float]] = []
    obs, _ = env.reset()
    prev_stage = cmd_term.waypoint_idx.clone()

    try:
        while len(results) < int(args.num_episodes):
            # ---- pre-step sampling (state at time t) ----
            with torch.no_grad():
                # particle ratio (in-spoon / norm_count), clamped to [0, 1]
                if bool(getattr(uenv.cfg, "_food_enable", False)):
                    ratio = food_particles.food_particle_in_spoon_ratio(
                        env=uenv,
                        bowl_name=bowl_name,
                        tool_body_name=tool_body_name,
                        particle_count=particle_count,
                        spoon_box=spoon_box,
                        bowl_radius=bowl_radius,
                        reward_every=reward_every,
                        reward_norm_count=reward_norm_count,
                    ).to(device=device, dtype=ratio_max.dtype)
                else:
                    ratio = torch.zeros(num_envs, device=device, dtype=ratio_max.dtype)
                ratio_max = torch.maximum(ratio_max, ratio)

                # safety: corridor out-of-bounds on *desired command pose* (matches Park-FSM safety semantics)
                root_pos_w = robot.data.root_pos_w
                root_quat_w = robot.data.root_quat_w
                des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, cmd_term.pose_command_b[:, :3])
                pos_corr = torch.clamp(des_pos_w, min=lower, max=upper)
                oob = torch.any(torch.abs(pos_corr - des_pos_w) > 1.0e-6, dim=-1)
                safety_oob_any |= oob

                # safety: near-mouth linear speed scale that *would* be applied (matches Park-FSM safety semantics)
                ee_pos = robot.data.body_pos_w[:, ee_body_id]
                dist_to_mouth = torch.linalg.norm(ee_pos - mouth_pos_w, dim=-1)
                near = (cmd_term.waypoint_idx >= last_wp) & (dist_to_mouth <= float(args.mouth_near))
                delta_cmd = pos_corr - ee_pos
                dist_cmd = torch.linalg.norm(delta_cmd, dim=-1).clamp(min=1.0e-9)
                max_step_t = torch.as_tensor(max_lin_step, device=device, dtype=dist_cmd.dtype)
                scale = torch.minimum(torch.ones_like(dist_cmd), max_step_t / dist_cmd)
                scale = torch.where(near, scale, torch.ones_like(scale))
                safety_lin_scale_min = torch.minimum(safety_lin_scale_min, scale.to(dtype=safety_lin_scale_min.dtype))

            # ---- step ----
            with torch.no_grad():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)

            ep_steps += 1

            # success latch (avoid losing the signal if env auto-resets on done)
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict) and "final_reached" in metrics:
                fr = metrics["final_reached"]
                if torch.is_tensor(fr):
                    success_hit |= fr > 0.5
            else:
                fr = getattr(cmd_term, "final_reached", None)
                if fr is not None:
                    if not torch.is_tensor(fr):
                        fr = torch.as_tensor(fr, device=device)
                    success_hit |= fr > 0.5

            # Stage transition timestamps (based on updated waypoint_idx).
            stage = cmd_term.waypoint_idx
            advanced = stage > prev_stage
            if torch.any(advanced):
                adv_ids = torch.nonzero(advanced).flatten()
                for env_id in adv_ids.tolist():
                    if int(prev_stage[env_id].item()) == 0 and stage01_step[env_id] < 0:
                        stage01_step[env_id] = ep_steps[env_id]
                    if int(prev_stage[env_id].item()) == 1 and stage12_step[env_id] < 0:
                        stage12_step[env_id] = ep_steps[env_id]
            prev_stage = stage.clone()

            # Handle episode completions.
            done_mask = dones > 0
            if torch.any(done_mask):
                done_ids = torch.nonzero(done_mask).flatten().tolist()
                for env_id in done_ids:
                    steps = max(int(ep_steps[env_id].item()), 1)
                    result = {
                        "success": float(success_hit[env_id].item()),
                        "episode_steps": float(steps),
                        "advance_01_step": float(stage01_step[env_id].item()),
                        "advance_12_step": float(stage12_step[env_id].item()),
                        "particle_ratio_max": float(ratio_max[env_id].item()),
                        "safety_oob_any": float(safety_oob_any[env_id].item()),
                        "safety_lin_scale_min": float(safety_lin_scale_min[env_id].item()),
                    }
                    results.append(result)
                    if len(results) >= int(args.num_episodes):
                        break

                    # reset local accumulators for that env (env itself already reset internally)
                    ep_steps[env_id] = 0
                    success_hit[env_id] = False
                    stage01_step[env_id] = -1
                    stage12_step[env_id] = -1
                    ratio_max[env_id] = 0.0
                    safety_oob_any[env_id] = False
                    safety_lin_scale_min[env_id] = 1.0

                # refresh prev_stage for reset envs (avoid spurious "advance" detection)
                prev_stage = cmd_term.waypoint_idx.clone()

    except KeyboardInterrupt:
        print("[INFO] Stopped by user (KeyboardInterrupt).")
    finally:
        summary = {
            "baseline_name": str(args.name),
            "paper_alias": str(args.paper_alias),
            "episodes": len(results),
            "success_rate": _summary([r["success"] for r in results]),
            "episode_steps": _summary([r["episode_steps"] for r in results]),
            "particle_ratio_max": _summary([r["particle_ratio_max"] for r in results]),
            "safety_oob_any": _summary([r["safety_oob_any"] for r in results]),
            "safety_lin_scale_min": _summary([r["safety_lin_scale_min"] for r in results]),
        }

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
        print(f"[INFO] Wrote metrics: {out_path}")
        print(json.dumps(summary, indent=2))

        env.close()
        app.close()


if __name__ == "__main__":
    main()
