"""Thesis Chapter 3 Quantitative Ablation Benchmark for 1:1 Side-Mounted RM65 Feeding.

Evaluates a policy (`scripted`, `e2e_ppo`, or `residual_ppo`) under a specified test regime
(Nominal, 4-Slot Red/Black/Rice/Mung, Low-Fill, Slippery Beans, Unperceived Slot Offset,
Mouth Perturbation) and writes per-episode + summary metrics (JSON & CSV) including:
  - success_rate
  - ratio_max, ratio_end, retention_rate (ratio_end / ratio_max)
  - min_rim_clearance_mm (3D Euclidean signed clearance to tapered ceramic cup wall/rim)
  - mean_ee_jerk_mps3 (smoothness / anti-spill metric during carry & transport)
  - episode_steps
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run single-regime thesis ablation benchmark.")
    p.add_argument("--method", type=str, required=True, choices=["scripted", "e2e_ppo", "residual_ppo"])
    p.add_argument("--regime", type=str, required=True, help="Regime tag (e.g. R1_nominal, R2_slot0_red, ...)")
    p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint .pt path (for e2e_ppo / residual_ppo)")
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=360)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args()


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(mean(vals)),
        "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def main() -> None:
    args = parse_args()
    app = AppLauncher(headless=True, enable_cameras=False).app

    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
        rigid_food_in_spoon_ratio,
    )
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.realman_lab_frames import (
        DECK_Z_M,
        REALMAN_4SLOT_SPECS,
        compute_spoon_rim_clearance_m,
    )

    task_id = "Isaac-Feed-RM65-SideMount-RigidFood-PPO-IK-Residual-v0"
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=1)
    env_cfg.seed = int(args.seed)
    env = gym.make(task_id, cfg=env_cfg)
    uenv = env.unwrapped

    policy = None
    vec_env = None
    if args.method in ("e2e_ppo", "residual_ppo"):
        assert args.checkpoint and Path(args.checkpoint).is_file(), f"Missing checkpoint: {args.checkpoint}"
        from rsl_rl.runners import OnPolicyRunner

        vec_env = RslRlVecEnvWrapper(env)
        agent_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
        runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=args.device)
        runner.load(str(Path(args.checkpoint).resolve()))
        policy = runner.get_inference_policy(device=args.device)

    robot = uenv.scene["robot"]
    tip_idx = robot.find_bodies("spoon_tip")[0][0]
    spoon_box = uenv.cfg._food_spoon_box
    target_slot = int(getattr(uenv.cfg, "_realman_target_slot", 2))
    slot_spec = REALMAN_4SLOT_SPECS[target_slot]
    tray_shift_x = float(os.getenv("RM65_TRAY_SHIFT_X_M", "0.0") or "0.0")
    tray_shift_y = float(os.getenv("RM65_TRAY_SHIFT_Y_M", "0.0") or "0.0")
    slot_center_w = np.array(
        [slot_spec.nominal_world_xy_m[0] + tray_shift_x, slot_spec.nominal_world_xy_m[1] + tray_shift_y, DECK_Z_M],
        dtype=np.float64,
    )
    dt = float(uenv.step_dt)

    episodes: list[dict] = []
    if vec_env is not None:
        obs = vec_env.get_observations()
    else:
        obs, _ = env.reset()

    zero_act = torch.zeros((1, uenv.action_manager.total_action_dim), device=uenv.device)

    for ep in range(int(args.num_episodes)):
        max_rf = 0.0
        prev_rf = 0.0
        min_clr_m = 0.10
        tip_positions: list[np.ndarray] = []
        ep_success = 0
        ep_steps = int(args.max_steps)

        for step in range(int(args.max_steps)):
            if policy is not None:
                with torch.inference_mode():
                    act = policy(obs)
                obs, _, dones, extras = vec_env.step(act)
                done_flag = bool(dones[0].item())
                # Inspect termination reason from termination manager
                term_succ = bool(uenv.termination_manager.get_term("rigid_food_transport_success")[0].item())
            else:
                obs, _, term, trunc, info = env.step(zero_act)
                done_flag = bool(term[0].item()) or bool(trunc[0].item())
                term_succ = bool(term[0].item())

            rf = float(
                rigid_food_in_spoon_ratio(
                    uenv, asset_name="food_rigid", tool_body_name="spoon_tip", spoon_box=spoon_box
                )[0].item()
            )
            max_rf = max(max_rf, rf)

            pos = robot.data.body_pos_w[0, tip_idx].detach().cpu().numpy().astype(np.float64)
            quat = robot.data.body_quat_w[0, tip_idx].detach().cpu().numpy().astype(np.float64)
            tip_positions.append(pos.copy())
            if pos[2] < DECK_Z_M + 0.065:
                clr = compute_spoon_rim_clearance_m(
                    pos, _quat_wxyz_to_rotmat(quat), slot_center_w, slot_arc_deg=slot_spec.arc_deg
                )
                min_clr_m = min(min_clr_m, clr)

            if done_flag:
                ep_success = 1 if term_succ else 0
                ep_steps = step + 1
                break
            prev_rf = rf

        if not done_flag:
            # Reset cleanly for next episode if truncated by max_steps
            if vec_env is not None:
                obs = vec_env.reset()[0]
            else:
                obs, _ = env.reset()

        # Compute mean Cartesian jerk (m/s^3) across trajectory (third finite difference)
        if len(tip_positions) >= 5:
            p_arr = np.stack(tip_positions, axis=0)
            vel = np.diff(p_arr, axis=0) / dt
            acc = np.diff(vel, axis=0) / dt
            jerk = np.diff(acc, axis=0) / dt
            mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=-1)))
        else:
            mean_jerk = 0.0

        retention = float(prev_rf / max_rf) if max_rf > 1.0e-6 else 0.0
        rec = {
            "episode": ep,
            "method": args.method,
            "regime": args.regime,
            "slot": target_slot,
            "food": slot_spec.name_en,
            "success": ep_success,
            "ratio_max": round(max_rf, 5),
            "ratio_end": round(prev_rf, 5),
            "retention_rate": round(min(1.0, retention), 5),
            "min_rim_clearance_mm": round(min_clr_m * 1000.0, 2),
            "mean_ee_jerk_mps3": round(mean_jerk, 3),
            "episode_steps": ep_steps,
        }
        episodes.append(rec)
        print(
            f"[BENCH {args.method:12s} | {args.regime:18s}] ep {ep+1:2d}/{args.num_episodes} "
            f"succ={ep_success} max={max_rf*100:5.2f}% end={prev_rf*100:5.2f}% "
            f"ret={rec['retention_rate']*100:5.1f}% clr={rec['min_rim_clearance_mm']:+5.1f}mm "
            f"jerk={mean_jerk:6.2f} steps={ep_steps}",
            flush=True,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.method}__{args.regime}"

    summary = {
        "method": args.method,
        "regime": args.regime,
        "slot": target_slot,
        "food_en": slot_spec.name_en,
        "food_zh": slot_spec.name_zh,
        "checkpoint": args.checkpoint,
        "num_episodes": len(episodes),
        "env_overrides": {k: os.environ.get(k, "") for k in sorted(os.environ) if k.startswith("RM65_")},
        "metrics": {
            "success_rate": _stats([float(e["success"]) for e in episodes]),
            "ratio_max": _stats([float(e["ratio_max"]) for e in episodes]),
            "ratio_end": _stats([float(e["ratio_end"]) for e in episodes]),
            "retention_rate": _stats([float(e["retention_rate"]) for e in episodes]),
            "min_rim_clearance_mm": _stats([float(e["min_rim_clearance_mm"]) for e in episodes]),
            "mean_ee_jerk_mps3": _stats([float(e["mean_ee_jerk_mps3"]) for e in episodes]),
            "episode_steps": _stats([float(e["episode_steps"]) for e in episodes]),
        },
        "episodes": episodes,
    }

    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
        writer.writeheader()
        writer.writerows(episodes)

    print(
        f"[SUMMARY {stem}] succ={summary['metrics']['success_rate']['mean']*100:.1f}% "
        f"max={summary['metrics']['ratio_max']['mean']*100:.2f}% "
        f"end={summary['metrics']['ratio_end']['mean']*100:.2f}% "
        f"ret={summary['metrics']['retention_rate']['mean']*100:.1f}% "
        f"clr={summary['metrics']['min_rim_clearance_mm']['mean']:+.1f}mm "
        f"jerk={summary['metrics']['mean_ee_jerk_mps3']['mean']:.2f} "
        f"-> {json_path}",
        flush=True,
    )
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
