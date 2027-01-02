"""Run closed-loop Fast-RUA simulation evaluation (Scripted vs RL-Residual) & save D455 RGB-D artifacts.

Produces real Fast-RUA-compatible logs matching `rm65_rua`:
  - `01_tray_scan_overlay.jpg` (180-deg upright 640x480 RGB + 80 px coordinate grid)
  - `02_post_scoop_mouth_scan.jpg`
  - `02b_spoon_closeup.jpg` (480x360 2.7x spoon closeup for empty-spoon visual self-check)
  - `depth_preview.png` (false-color calibrated metric depth map)
  - `agent_transcript.json` (structured multi-turn VLM tool-call trace)
  - `telemetry.jsonl` (per-step `rua_table_frame` kinematics, food ratio, rim clearance)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run closed-loop Fast-RUA sim rollout.")
    p.add_argument("--slot", type=int, default=2, choices=[0, 1, 2, 3])
    p.add_argument("--scoop-mode", type=str, default="rl_residual", choices=["scripted", "rl_residual"])
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--tag", type=str, default="slot2_rice")
    p.add_argument("--num-episodes", type=int, default=3)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args()


def _save_depth_preview(depth_u16: np.ndarray, depth_scale_m: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depth_m = depth_u16[::-1, ::-1].astype(np.float32) * float(depth_scale_m)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    im = ax.imshow(np.clip(depth_m, 0.15, 0.90), cmap="turbo")
    ax.set_title("Simulated Wrist D455 Aligned Metric Depth (m)")
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Depth (m)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    os.environ["RM65_TARGET_SLOT"] = str(args.slot)
    app = AppLauncher(headless=True, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.sim_fast_rua_adapter import (
        SimFastRUAAdapter,
    )

    task_id = "Isaac-Feed-RM65-SideMount-RigidFood-PPO-IK-Residual-v0"
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=1)
    env = gym.make(task_id, cfg=env_cfg)

    rl_policy = None
    vec_env = None
    if args.scoop_mode == "rl_residual" and args.checkpoint:
        from rsl_rl.runners import OnPolicyRunner

        vec_env = RslRlVecEnvWrapper(env)
        agent_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
        runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=args.device)
        runner.load(str(Path(args.checkpoint).resolve()))
        rl_policy = runner.get_inference_policy(device=args.device)

    base_out = Path(args.output_dir) / f"{args.tag}__{args.scoop_mode}"
    base_out.mkdir(parents=True, exist_ok=True)

    results = []
    for ep in range(int(args.num_episodes)):
        ep_dir = base_out / f"ep_{ep:02d}"
        adapter = SimFastRUAAdapter(
            env,
            rl_policy=rl_policy,
            vec_env=vec_env,
            output_dir=ep_dir,
            active_slot=args.slot,
            scoop_mode=args.scoop_mode,
        )
        if ep == 0:
            # Also save raw RGBDFrame .npz & metric depth preview on episode 0 for Step 4 verification!
            rgbd = adapter.capture_rgbd()
            np.savez_compressed(
                ep_dir / "rgbd_frame_00.npz",
                rgb_native=rgbd.rgb_native,
                depth_u16=rgbd.depth_u16,
                depth_scale_m=np.array([rgbd.depth_scale_m], dtype=np.float64),
                q_deg=rgbd.q_deg,
                intrinsics=np.array([rgbd.intrinsics.fx, rgbd.intrinsics.fy, rgbd.intrinsics.ppx, rgbd.intrinsics.ppy]),
            )
            _save_depth_preview(rgbd.depth_u16, rgbd.depth_scale_m, ep_dir / "depth_preview.png")

        res = adapter.run_episode_closed_loop(max_steps=350)
        res["episode"] = ep
        res["tag"] = args.tag
        results.append(res)
        print(
            f"[FAST-RUA SIM {args.tag:16s} | {args.scoop_mode:11s}] ep {ep+1}/{args.num_episodes} "
            f"succ={res['success']} max={res['ratio_max']*100:5.2f}% end={res['ratio_end']*100:5.2f}% "
            f"ret={res['retention_rate']*100:5.1f}% clr={res['min_rim_clearance_mm']:+5.1f}mm steps={res['steps']}",
            flush=True,
        )

    summary = {
        "tag": args.tag,
        "slot": args.slot,
        "scoop_mode": args.scoop_mode,
        "num_episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "ratio_max_mean": float(np.mean([r["ratio_max"] for r in results])),
        "ratio_end_mean": float(np.mean([r["ratio_end"] for r in results])),
        "retention_mean": float(np.mean([r["retention_rate"] for r in results])),
        "min_clr_mm_mean": float(np.mean([r["min_rim_clearance_mm"] for r in results])),
        "steps_mean": float(np.mean([r["steps"] for r in results])),
        "episodes": results,
    }
    (base_out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (base_out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[SAVED] {base_out / 'summary.json'}", flush=True)
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
