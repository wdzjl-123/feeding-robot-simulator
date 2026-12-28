#!/usr/bin/env python
"""
Evaluate PPO policy on RM65 scoop metrics across multiple IID/OOD scenarios.

This is a thin extension of `scripts/eval_feed_rm65_scoop_metrics.py` that adds:
  - Scenario JSON env-var overrides (same format as `bc_avil_isolated/scenarios/*.json`)
  - Optional spoon extrinsic noise injection (position + yaw) by perturbing the ee_pose command term

Output metric keys are aligned with `scripts/eval_feed_rm65_scoop_metrics.py` and
`bc_avil_isolated/scripts/eval_rm65_bc_scoop_metrics.py` for easy comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure isolated + repo source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

# isolated additions
ISOLATED_PKGS = ("isaaclab_bc_avil",)
for pkg_root in ISOLATED_PKGS:
    path = ROOT / "source" / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

# repo packages
SOURCE_DIR = REPO_ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

from isaaclab_bc_avil.scenario import apply_env_overrides, apply_spoon_offset_noise, load_scenario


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PPO policy on RM65 scoop metrics (scenario-aware).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to PPO checkpoint (.pt) or its directory.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-interval", type=int, default=1)
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics.")
    parser.add_argument(
        "--scenario",
        type=str,
        action="append",
        default=[],
        help="Scenario JSON path (repeatable). If omitted, uses current env vars.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress every N completed episodes (0 = disable).",
    )
    # Optional spoon extrinsic noise override (takes precedence over scenario file if provided).
    parser.add_argument("--spoon-offset-pos", type=str, default=None, help="Comma-separated xyz meters, e.g. 0,0,0.01")
    parser.add_argument("--spoon-offset-yaw-deg", type=float, default=None, help="Yaw noise (deg).")
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def _safe_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


def _parse_pos_csv(s: str | None):
    if s is None:
        return None
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--spoon-offset-pos expects 3 comma-separated floats, got: {s}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _build_env(task: str, *, device: str, num_envs: int, headless: bool, render_interval: int):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs)
    desired_render = render_interval if not headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))
    env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    return env


def _eval_one(*, env, policy, num_episodes: int, progress_every: int):
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")

    # Termination term (if available)
    try:
        scoop_term = uenv.termination_manager.get_term("scoop_semantic_success")
    except Exception:
        scoop_term = None

    # Particle metric parameters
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

    results: list[dict[str, float]] = []
    obs, _ = env.reset()

    while len(results) < int(num_episodes):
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
            in_spoon, outside = food_particles._compute_particle_counts(  # noqa: SLF001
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

                results.append(
                    {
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
                )
                if progress_every > 0 and (len(results) % int(progress_every)) == 0:
                    print(f"[EVAL] episodes={len(results)}/{int(num_episodes)}", flush=True)
                if len(results) >= int(num_episodes):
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
    return summary, results


def main() -> None:
    args = parse_args()

    # NOTE: Creating multiple Gym envs sequentially in a single Kit process can hang.
    # Use the multi-process wrapper instead.
    if len(list(args.scenario)) > 1:
        raise SystemExit(
            "Multiple --scenario entries in one run can hang Isaac Sim.\n"
            "Run one scenario per process, or use:\n"
            "  python bc_avil_isolated/scripts/run_rm65_ppo_eval_scenarios.py ..."
        )

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    if args.output is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.output = str(ckpt_path.parent / f"eval_scenarios_{ckpt_path.stem}_{ts}.json")

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: F401
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
        RM65ReachPPORunnerCfg,
    )

    scenario_paths = list(args.scenario)
    scenarios = [load_scenario(p) for p in scenario_paths] if scenario_paths else []
    if not scenarios:
        scenarios = []

    spoon_pos_override = _parse_pos_csv(args.spoon_offset_pos)
    spoon_yaw_override = args.spoon_offset_yaw_deg

    out = {
        "policy_name": "PPO (rsl_rl)",
        "checkpoint": str(ckpt_path.resolve()),
        "task": str(args.task),
        "num_envs": int(args.num_envs),
        "num_episodes": int(args.num_episodes),
        "scenarios": [],
    }

    prev_keys: set[str] = set()
    try:
        scenarios_to_run = [(None, "default")] if not scenarios else [(s, s.name) for s in scenarios]
        for scenario, scenario_name in scenarios_to_run:
            if scenario is not None:
                for k in prev_keys - set(scenario.env.keys()):
                    os.environ.pop(k, None)
                apply_env_overrides(scenario.env)
                prev_keys = set(scenario.env.keys())

            env = _build_env(
                args.task,
                device=args.device,
                num_envs=int(args.num_envs),
                headless=bool(args.headless),
                render_interval=int(args.render_interval),
            )

            runner_cfg = RM65ReachPPORunnerCfg()
            runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
            runner.load(str(ckpt_path))
            policy = runner.get_inference_policy(device=env.unwrapped.device)

            # Apply spoon noise (scenario then CLI override) by perturbing ee_pose command term.
            uenv = env.unwrapped
            cmd_term = uenv.command_manager.get_term("ee_pose")
            pos = scenario.spoon_offset_pos if scenario is not None else None
            yaw = scenario.spoon_offset_yaw_deg if scenario is not None else None
            if spoon_pos_override is not None:
                pos = spoon_pos_override
            if spoon_yaw_override is not None:
                yaw = float(spoon_yaw_override)
            apply_spoon_offset_noise(cmd_term, pos=pos, yaw_deg=yaw)

            print(
                f"[INFO] PPO eval scenario={scenario_name} episodes={int(args.num_episodes)} envs={int(args.num_envs)}",
                flush=True,
            )
            summary, per_ep = _eval_one(
                env=env,
                policy=policy,
                num_episodes=int(args.num_episodes),
                progress_every=int(args.progress_every),
            )
            env.close()

            out["scenarios"].append(
                {
                    "name": scenario_name,
                    "env": {} if scenario is None else dict(scenario.env),
                    "spoon_offset_pos": None if pos is None else list(pos),
                    "spoon_offset_yaw_deg": yaw,
                    "summary": summary,
                    "per_episode": per_ep,
                }
            )

        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"[INFO] Saved metrics to: {args.output}")
        if out["scenarios"]:
            print(json.dumps(out["scenarios"][0]["summary"], indent=2))

    finally:
        app.close()


if __name__ == "__main__":
    main()
