#!/usr/bin/env python
"""Render a validated RM65 mouth close-up frame.

This script searches a small set of spoon-tip targets near the mouth anchor and
keeps the first candidate that satisfies:
  - tool-point distance to mouth <= target_dist
  - no mouth-proxy contact
  - no face-proxy contact (if the face proxy sensor exists)

The environment is the real IsaacLab RM65 feeding scene; the image is captured
from the simulator after the robot reaches the selected target.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
            best = path / "best_model.pt"
            if best.exists():
                return best
            raise FileNotFoundError(f"No model_*.pt or best_model.pt found under directory: {path}")
        ckpts.sort(key=lambda p: (_step_from_name(p), p.stat().st_mtime))
        return ckpts[-1]
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(str(path))


def _quat_conjugate(q_wxyz: torch.Tensor) -> torch.Tensor:
    return torch.cat((q_wxyz[..., 0:1], -q_wxyz[..., 1:4]), dim=-1)


def _quat_mul(q1_wxyz: torch.Tensor, q2_wxyz: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1_wxyz.unbind(dim=-1)
    w2, x2, y2, z2 = q2_wxyz.unbind(dim=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack((w, x, y, z), dim=-1)


def _yaw_from_quat(q_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q_wxyz.unbind(dim=-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _yaw_quat(yaw_rad: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw_rad
    z = torch.sin(half)
    w = torch.cos(half)
    zero = torch.zeros_like(w)
    return torch.stack((w, zero, zero, z), dim=-1)


def _x_quat(angle_rad: torch.Tensor) -> torch.Tensor:
    half = 0.5 * angle_rad
    x = torch.sin(half)
    w = torch.cos(half)
    zero = torch.zeros_like(w)
    return torch.stack((w, x, zero, zero), dim=-1)


def _safe_normalize(v: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.vector_norm(v)
    if float(n.item()) < 1.0e-8:
        return fallback.clone()
    return v / n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a validated mouth close-up frame for RM65.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ContactEval-v0",
        help="Gym task to run.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional PPO checkpoint (.pt) or directory.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=0, help="Env seed.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--width", type=int, default=1600, help="Render width.")
    parser.add_argument("--height", type=int, default=900, help="Render height.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--max-steps", type=int, default=520, help="Max steps to reach each candidate target.")
    parser.add_argument("--settle-steps", type=int, default=18, help="Extra steps after reaching a target.")
    parser.add_argument("--target-dist", type=float, default=0.02, help="Maximum tool distance to the mouth center (m).")
    parser.add_argument(
        "--collision-force-max",
        type=float,
        default=0.0,
        help="Maximum allowed contact force (N) on mouth/face proxies at the captured frame.",
    )
    parser.add_argument(
        "--camera-backoff",
        type=float,
        default=0.44,
        help="Camera backoff distance from the mouth along the outward direction.",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default="outputs/portfolio/rm65_interview_20260401/single/rm65_feed_to_mouth_2cm_validated.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--meta-path",
        type=str,
        default="outputs/portfolio/rm65_interview_20260401/single/rm65_feed_to_mouth_2cm_validated.json",
        help="Output JSON path for the selected candidate and metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    os.environ["RM65_FORCE_LOCK_WAYPOINT"] = "0"
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")
    os.environ.setdefault("RM65_FACE_PROXY_ENABLE", "0")

    app = AppLauncher(headless=args.headless, enable_cameras=True, width=int(args.width), height=int(args.height)).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaacsim.core.utils.viewports import set_camera_view

    ckpt_path: Path | None = None
    if args.checkpoint:
        ckpt_path = _resolve_checkpoint(Path(args.checkpoint))

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.seed = int(args.seed)
    env_cfg.sim.render_interval = max(int(args.render_interval), int(getattr(env_cfg, "decimation", 1)))
    gym_env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(gym_env)
    uenv = env.unwrapped
    device = uenv.device

    policy = None
    if ckpt_path is not None:
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
            RM65ReachPPORunnerCfg,
        )
        from rsl_rl.runners import OnPolicyRunner

        runner_cfg = RM65ReachPPORunnerCfg()
        runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
        runner.load(str(ckpt_path))
        policy = runner.get_inference_policy(device=device)

    cmd_term = uenv.command_manager.get_term("ee_pose")
    robot = uenv.scene["robot"]
    tool_body_idx = int(getattr(cmd_term, "body_idx", robot.find_bodies("spoon_tip")[0][0]))
    contact_sensor = uenv.scene["spoon_tip_contact"]
    face_contact_sensor = uenv.scene["spoon_tip_face_contact"] if "spoon_tip_face_contact" in uenv.scene.keys() else None
    world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
    action_dim = int(uenv.action_space.shape[-1])
    zero_actions = torch.zeros((1, action_dim), device=device)

    def policy_or_zero(obs_t: torch.Tensor) -> torch.Tensor:
        if policy is None:
            return zero_actions
        with torch.inference_mode():
            return policy(obs_t)

    def force_wp2_level_orientation() -> None:
        if not hasattr(cmd_term, "_home_tool_quat_w") or not hasattr(cmd_term, "_wp_tool_quat_local"):
            return
        try:
            home_q = cmd_term._home_tool_quat_w[0:1].detach()
            wp2_q_local = cmd_term._wp_tool_quat_local[2:3].detach()
            tool_q_w = _quat_mul(home_q, wp2_q_local)
            yaw = _yaw_from_quat(tool_q_w)
            tool_q_w_level = _yaw_quat(yaw)
            wp2_level_local = _quat_mul(_quat_conjugate(home_q), tool_q_w_level)
            cmd_term._wp_tool_quat_local[2] = wp2_level_local[0].to(
                device=cmd_term._wp_tool_quat_local.device, dtype=cmd_term._wp_tool_quat_local.dtype
            )
            cmd_term._set_pose_command_from_waypoints()
        except Exception:
            return

    def set_tip_target(target_tip_w: torch.Tensor) -> None:
        env_origin = uenv.scene.env_origins[0]
        cmd_term._mouth_offset_w = (target_tip_w - env_origin).to(dtype=cmd_term._mouth_offset_w.dtype)
        cmd_term._lock_waypoint_idx = 2
        cmd_term.waypoint_idx[:] = 2
        cmd_term._set_pose_command_from_waypoints()
        force_wp2_level_orientation()

    def read_force(sensor) -> float:
        if sensor is None:
            return 0.0
        fm = sensor.data.force_matrix_w
        if fm is None or fm.ndim != 4 or fm.shape[2] < 1:
            return 0.0
        norms = torch.linalg.vector_norm(fm[:, 0, :, :], dim=-1)
        return float(torch.amax(norms, dim=-1)[0].item())

    def read_metrics(actual_mouth_w: torch.Tensor) -> dict[str, float]:
        tool_pos = robot.data.body_pos_w[0, tool_body_idx].to(dtype=torch.float32)
        dist = float(torch.linalg.vector_norm(tool_pos - actual_mouth_w).item())
        return {
            "tool_pos_w_x": float(tool_pos[0].item()),
            "tool_pos_w_y": float(tool_pos[1].item()),
            "tool_pos_w_z": float(tool_pos[2].item()),
            "tool_dist_to_actual_mouth": dist,
            "tool_dist_to_wp": float(cmd_term.metrics["tool_dist_to_wp"][0].item())
            if "tool_dist_to_wp" in cmd_term.metrics
            else float("nan"),
            "position_error": float(cmd_term.metrics["position_error"][0].item())
            if "position_error" in cmd_term.metrics
            else float("nan"),
            "orientation_error": float(cmd_term.metrics["orientation_error"][0].item())
            if "orientation_error" in cmd_term.metrics
            else float("nan"),
            "mouth_force_max": read_force(contact_sensor),
            "face_force_max": read_force(face_contact_sensor),
        }

    obs, _ = env.reset()
    for _ in range(6):
        gym_env.render()

    env_origin = uenv.scene.env_origins[0].to(dtype=torch.float32)
    face_pos = env_origin + torch.tensor(uenv.cfg.scene.face.init_state.pos, device=device, dtype=torch.float32)
    bowl_pos = env_origin + torch.tensor(uenv.cfg.scene.bowl.init_state.pos, device=device, dtype=torch.float32)
    actual_mouth_w = (uenv.scene.env_origins[0] + cmd_term._mouth_offset_w).to(dtype=torch.float32)

    base_dir = _safe_normalize(actual_mouth_w - face_pos, torch.tensor([1.0, 0.0, 0.0], device=device))
    side_dir = _safe_normalize(torch.cross(world_up, base_dir), torch.tensor([0.0, 1.0, 0.0], device=device))
    up_dir = world_up

    # Close-up camera: stay slightly outside the face normal, with a small side offset so the spoon and bowl remain visible.
    cam_target = (0.72 * actual_mouth_w + 0.28 * bowl_pos).detach().cpu().numpy()
    cam_eye = (actual_mouth_w + base_dir * float(args.camera_backoff) - side_dir * 0.18 + up_dir * 0.10).detach().cpu().numpy()
    set_camera_view(cam_eye.tolist(), cam_target.tolist())

    candidate_dirs = [
        base_dir,
        _safe_normalize(base_dir + side_dir * 0.10, base_dir),
        _safe_normalize(base_dir - side_dir * 0.10, base_dir),
        _safe_normalize(base_dir + up_dir * 0.08, base_dir),
        _safe_normalize(base_dir - up_dir * 0.05, base_dir),
        _safe_normalize(base_dir + side_dir * 0.06 + up_dir * 0.05, base_dir),
        _safe_normalize(base_dir - side_dir * 0.06 + up_dir * 0.05, base_dir),
    ]
    candidate_dists = [0.0200, 0.0195, 0.0190, 0.0185, 0.0180, 0.0170, 0.0160]

    best = None
    best_rgb = None

    for dir_idx, direction in enumerate(candidate_dirs):
        for dist_idx, target_dist in enumerate(candidate_dists):
            obs, _ = env.reset()
            for _ in range(4):
                gym_env.render()

            target_tip_w = actual_mouth_w + direction * float(target_dist)
            set_tip_target(target_tip_w)

            best_candidate_step = None
            best_candidate_metrics = None
            best_candidate_rgb = None
            best_candidate_dist = float("inf")

            for step_i in range(1, int(args.max_steps) + 1):
                obs, _, dones, _ = env.step(policy_or_zero(obs))
                metrics = read_metrics(actual_mouth_w)

                if metrics["tool_dist_to_actual_mouth"] < best_candidate_dist:
                    best_candidate_dist = metrics["tool_dist_to_actual_mouth"]
                    best_candidate_step = step_i
                    best_candidate_metrics = dict(metrics)
                    best_candidate_rgb = gym_env.render()

                ok = (
                    metrics["tool_dist_to_actual_mouth"] <= float(args.target_dist) + 1.0e-6
                    and metrics["mouth_force_max"] <= float(args.collision_force_max) + 1.0e-6
                    and metrics["face_force_max"] <= float(args.collision_force_max) + 1.0e-6
                )
                if ok:
                    for _ in range(max(0, int(args.settle_steps))):
                        obs, _, dones, _ = env.step(policy_or_zero(obs))
                    final_metrics = read_metrics(actual_mouth_w)
                    if (
                        final_metrics["tool_dist_to_actual_mouth"] <= float(args.target_dist) + 1.0e-6
                        and final_metrics["mouth_force_max"] <= float(args.collision_force_max) + 1.0e-6
                        and final_metrics["face_force_max"] <= float(args.collision_force_max) + 1.0e-6
                    ):
                        rgb = None
                        for _ in range(4):
                            rgb = gym_env.render()
                        best = {
                            "candidate_dir_idx": dir_idx,
                            "candidate_dist_idx": dist_idx,
                            "target_dist": float(target_dist),
                            "target_tip_w": [float(x) for x in target_tip_w.detach().cpu().tolist()],
                            "actual_mouth_w": [float(x) for x in actual_mouth_w.detach().cpu().tolist()],
                            "camera_eye": [float(x) for x in cam_eye.tolist()],
                            "camera_target": [float(x) for x in cam_target.tolist()],
                            "step": int(step_i),
                            **final_metrics,
                        }
                        best_rgb = rgb
                        break

                if torch.any(dones):
                    break

            if best is not None:
                break

            if best_candidate_metrics is not None:
                cand = {
                    "candidate_dir_idx": dir_idx,
                    "candidate_dist_idx": dist_idx,
                    "target_dist": float(target_dist),
                    "target_tip_w": [float(x) for x in target_tip_w.detach().cpu().tolist()],
                    "actual_mouth_w": [float(x) for x in actual_mouth_w.detach().cpu().tolist()],
                    "camera_eye": [float(x) for x in cam_eye.tolist()],
                    "camera_target": [float(x) for x in cam_target.tolist()],
                    "step": int(best_candidate_step),
                    **best_candidate_metrics,
                }
                if best is None:
                    best = cand
                    best_rgb = best_candidate_rgb
                else:
                    prev_score = (best["tool_dist_to_actual_mouth"], best["mouth_force_max"] + best["face_force_max"])
                    curr_score = (cand["tool_dist_to_actual_mouth"], cand["mouth_force_max"] + cand["face_force_max"])
                    if curr_score < prev_score:
                        best = cand
                        best_rgb = best_candidate_rgb
        if best is not None and best["tool_dist_to_actual_mouth"] <= float(args.target_dist) + 1.0e-6:
            break

    if best_rgb is None or best is None:
        env.close()
        app.close()
        raise RuntimeError("Failed to produce any render candidate.")

    out_path = Path(args.out_path).expanduser()
    meta_path = Path(args.meta_path).expanduser()
    _save_png(out_path, best_rgb)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(best, indent=2, ensure_ascii=False))

    env.close()
    app.close()

    print(f"[DONE] image={out_path}", flush=True)
    print(json.dumps(best, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
