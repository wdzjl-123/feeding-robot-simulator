#!/usr/bin/env python
"""Capture 3 wide-view screenshots for the RM65 feeding scene.

The three requested shots are:
  1) Spoon above the bowl
  2) Spoon scooping in the bowl (with particles visible in the spoon)
  3) Spoon at the mouth (contact/near-contact)

This script runs a single rollout and saves PNGs to disk. It is designed to work headless
and uses the unified "mesh + SDF proxy" particle-collision configuration via env vars.

Example (headless, seed0):
  SCENE=source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_tuned_latest.json
  env \\
    RM65_SCENE_CFG=$SCENE \\
    RM65_SPOON_PARTICLE_PROXY_ENABLE=1 \\
    RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE=kinematic \\
    RM65_SPOON_PARTICLE_PROXY_MODE=mesh \\
    RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE=sdf \\
    RM65_FOOD_PARTICLE_COUNT=800 \\
    RM65_FOOD_PARTICLE_SPACING_M=0.0025 \\
    RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf \\
    RM65_FOOD_CAVITY_SDF_PATH=source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz \\
    RM65_FOOD_REWARD_NORM_COUNT=800 \\
    ./isaaclab.sh -p scripts/capture_rm65_feed_paper_shots.py --headless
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

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def _resolve_checkpoint(path: Path) -> Path:
    def _step_from_name(p: Path) -> int:
        match = re.search(r"model_(\d+)\\.pt$", p.name)
        return int(match.group(1)) if match else -1

    if path.is_file():
        return path
    if path.is_dir():
        ckpts = list(path.glob("model_*.pt"))
        if not ckpts:
            # Common alias used in this repo.
            best = path / "best_model.pt"
            if best.exists():
                return best
            raise FileNotFoundError(f"No model_*.pt or best_model.pt found under directory: {path}")
        ckpts.sort(key=lambda p: (_step_from_name(p), p.stat().st_mtime))
        return ckpts[-1]
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture RM65 feeding screenshots (wide view).")
    parser.add_argument(
        "--settle-only",
        action="store_true",
        help="Only capture a single 'particles settled in bowl' screenshot (no shot1/2/3).",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=360,
        help="Number of env steps to wait for particle settling before capturing (only used with --settle-only).",
    )
    parser.add_argument(
        "--settle-waypoint",
        type=int,
        default=0,
        help="Which waypoint to lock during settling capture (0=above bowl, 1=scoop, 2=mouth).",
    )
    parser.add_argument(
        "--settle-png-name",
        type=str,
        default="settle_bowl.png",
        help="PNG filename for the settling capture (only used with --settle-only).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ContactEval-v0",
        help="Gym task to run (IK-Residual ContactEval by default).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional PPO checkpoint (.pt) or directory.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=0, help="Env seed.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--width", type=int, default=1280, help="Capture resolution width (pixels).")
    parser.add_argument("--height", type=int, default=720, help="Capture resolution height (pixels).")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--warmup-steps", type=int, default=2, help="Warmup steps after reset before capturing.")
    parser.add_argument("--max-steps", type=int, default=800, help="Max steps per shot before fallback capture.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for PNGs (default: outputs/figures/rm65_paper_shots/<timestamp>).",
    )
    # Capture thresholds
    parser.add_argument("--shot1-dist", type=float, default=0.15, help="Tool distance to waypoint to capture shot1.")
    parser.add_argument("--shot3-dist", type=float, default=0.03, help="Tool distance to waypoint to capture shot3.")
    parser.add_argument(
        "--shot3-level",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force the mouth-delivery (wp2) spoon orientation to be level (spoon surface facing up) for shot3.",
    )
    parser.add_argument(
        "--shot3-up-axis",
        type=str,
        default="z",
        choices=("y", "z"),
        help="Which tool-local axis corresponds to the spoon surface normal for the 'level & facing up' check.",
    )
    parser.add_argument(
        "--shot3-up-dot-min",
        type=float,
        default=0.99,
        help="Minimum dot(tool_surface_normal, world_up) required for shot3 (1.0 = perfectly level & upward).",
    )
    parser.add_argument(
        "--shot2-yield-min",
        type=float,
        default=0.02,
        help="Minimum scoop_yield_end (or scoop_yield_max) required for shot2 if available.",
    )
    parser.add_argument(
        "--force-mouth-after-shot2",
        action="store_true",
        help="After shot2, force waypoint=2 (mouth) even if the task would not advance.",
    )
    parser.add_argument(
        "--pre-mouth-wait-lift",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Before shot3, keep waypoint=1 until the semantic scoop reaches lift phase "
            "(avoids getting stuck in bowl)."
        ),
    )
    parser.add_argument(
        "--pre-mouth-max-steps",
        type=int,
        default=900,
        help="Max sim steps to wait for lift-out (only used when --pre-mouth-wait-lift).",
    )
    parser.add_argument(
        "--pre-mouth-tool-z-minus-rim-min",
        type=float,
        default=0.02,
        help="Minimum tool_z_minus_rim to consider the spoon lifted out (only used when --pre-mouth-wait-lift).",
    )
    parser.add_argument(
        "--reset-per-shot",
        action="store_true",
        help="Reset the environment before each shot (legacy). Default captures all 3 shots from one rollout.",
    )
    return parser.parse_args()


def _maybe_float(x) -> float | None:
    if x is None:
        return None
    if torch.is_tensor(x):
        if x.numel() == 0:
            return None
        return float(x.view(-1)[0].item())
    try:
        return float(x)
    except Exception:
        return None


def _save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(str(path))

def _quat_conjugate(q_wxyz: torch.Tensor) -> torch.Tensor:
    q = q_wxyz
    return torch.cat((q[..., 0:1], -q[..., 1:4]), dim=-1)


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

def _quat_apply(q_wxyz: torch.Tensor, v_xyz: torch.Tensor) -> torch.Tensor:
    # Rotate vectors by quaternion (wxyz). Supports broadcast over leading dims.
    q_vec = q_wxyz[..., 1:4]
    w = q_wxyz[..., 0:1]
    # t = 2 * cross(q_vec, v)
    t = 2.0 * torch.cross(q_vec, v_xyz, dim=-1)
    return v_xyz + w * t + torch.cross(q_vec, t, dim=-1)

def _axis_up_dots(q_wxyz: torch.Tensor, *, up: torch.Tensor) -> tuple[float | None, float | None, float | None]:
    """Return dot(world_up, world_axis) for local x/y/z axes of q."""
    try:
        x = _quat_apply(q_wxyz, torch.tensor([1.0, 0.0, 0.0], device=q_wxyz.device, dtype=q_wxyz.dtype).unsqueeze(0))
        y = _quat_apply(q_wxyz, torch.tensor([0.0, 1.0, 0.0], device=q_wxyz.device, dtype=q_wxyz.dtype).unsqueeze(0))
        z = _quat_apply(q_wxyz, torch.tensor([0.0, 0.0, 1.0], device=q_wxyz.device, dtype=q_wxyz.dtype).unsqueeze(0))
        return (
            float(torch.sum(x * up, dim=-1)[0].item()),
            float(torch.sum(y * up, dim=-1)[0].item()),
            float(torch.sum(z * up, dim=-1)[0].item()),
        )
    except Exception:
        return (None, None, None)


def main() -> None:
    args = parse_args()

    # For paper screenshots we want the full waypoint sequence (above bowl -> scoop -> mouth).
    # NOTE: This overrides any existing value to avoid accidentally locking to scoop-only.
    os.environ["RM65_FORCE_LOCK_WAYPOINT"] = "0"
    # The papers/evals in this repo generally disable semantic termination for fair full-task rollouts.
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

    ckpt_path: Path | None = None
    if args.checkpoint:
        ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
        print(f"[INFO] Using checkpoint: {ckpt_path}", flush=True)
    else:
        print("[INFO] No checkpoint provided: using zero-actions (IK-Residual follows the command).", flush=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.out_dir is None:
        out_dir = Path("outputs") / "figures" / "rm65_paper_shots" / timestamp
    else:
        out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Launch Isaac Sim.
    app = AppLauncher(headless=args.headless, enable_cameras=True, width=int(args.width), height=int(args.height)).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaacsim.core.utils.viewports import set_camera_view

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.seed = int(args.seed)
    env_cfg.sim.render_interval = max(int(args.render_interval), int(getattr(env_cfg, "decimation", 1)))
    gym_env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(gym_env)
    uenv = env.unwrapped
    device = uenv.device

    # Optional PPO policy (rsl_rl runner)
    policy = None
    if ckpt_path is not None:
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
            RM65ReachPPORunnerCfg,
        )

        runner_cfg = RM65ReachPPORunnerCfg()
        runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
        runner.load(str(ckpt_path))
        policy = runner.get_inference_policy(device=device)

    cmd_term = uenv.command_manager.get_term("ee_pose")
    robot = uenv.scene["robot"]
    tool_body_idx = int(getattr(cmd_term, "body_idx", 0))
    world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32).unsqueeze(0)

    def _tool_z_world_up_dot() -> float | None:
        try:
            q = robot.data.body_quat_w[0:1, tool_body_idx].to(dtype=torch.float32)
            tool_z = _quat_apply(q, world_up)
            return float(torch.sum(tool_z * world_up, dim=-1)[0].item())
        except Exception:
            return None

    def _tool_up_dots() -> tuple[float | None, float | None, float | None]:
        q = robot.data.body_quat_w[0:1, tool_body_idx].to(dtype=torch.float32)
        return _axis_up_dots(q, up=world_up)

    def _des_up_dots() -> tuple[float | None, float | None, float | None]:
        try:
            q = cmd_term.pose_command_w[0:1, 3:7].to(dtype=torch.float32)
        except Exception:
            return (None, None, None)
        return _axis_up_dots(q, up=world_up)

    def _read_metrics() -> dict[str, float | int | None]:
        wp_i = int(cmd_term.waypoint_idx.view(-1)[0].item())
        try:
            tool_pos_w = robot.data.body_pos_w[0:1, tool_body_idx].to(dtype=torch.float32)
        except Exception:
            tool_pos_w = None
        try:
            des_pos_w = cmd_term.pose_command_w[0:1, 0:3].to(dtype=torch.float32)
        except Exception:
            des_pos_w = None
        tool_x_up, tool_y_up, tool_z_up = _tool_up_dots()
        des_x_up, des_y_up, des_z_up = _des_up_dots()
        return {
            "waypoint_idx": wp_i,
            "tool_dist_to_wp": _maybe_float(cmd_term.metrics.get("tool_dist_to_wp", None)),
            "position_error": _maybe_float(cmd_term.metrics.get("position_error", None)),
            "orientation_error": _maybe_float(cmd_term.metrics.get("orientation_error", None)),
            "scoop_phase": _maybe_float(cmd_term.metrics.get("scoop_phase", None)),
            "scoop_sweep_prog_raw": _maybe_float(cmd_term.metrics.get("scoop_sweep_prog_raw", None)),
            "tool_z_minus_rim": _maybe_float(cmd_term.metrics.get("tool_z_minus_rim", None)),
            "scoop_yield_end": _maybe_float(cmd_term.metrics.get("scoop_yield_end", None)),
            "scoop_yield_max": _maybe_float(cmd_term.metrics.get("scoop_yield_max", None)),
            "tool_z_world_up_dot": _tool_z_world_up_dot(),
            "tool_x_world_up_dot": tool_x_up,
            "tool_y_world_up_dot": tool_y_up,
            "des_x_world_up_dot": des_x_up,
            "des_y_world_up_dot": des_y_up,
            "des_z_world_up_dot": des_z_up,
            "tool_pos_w_x": _maybe_float(tool_pos_w[0, 0]) if tool_pos_w is not None else None,
            "tool_pos_w_y": _maybe_float(tool_pos_w[0, 1]) if tool_pos_w is not None else None,
            "tool_pos_w_z": _maybe_float(tool_pos_w[0, 2]) if tool_pos_w is not None else None,
            "des_pos_w_x": _maybe_float(des_pos_w[0, 0]) if des_pos_w is not None else None,
            "des_pos_w_y": _maybe_float(des_pos_w[0, 1]) if des_pos_w is not None else None,
            "des_pos_w_z": _maybe_float(des_pos_w[0, 2]) if des_pos_w is not None else None,
        }

    def _policy_or_zero(obs_t: torch.Tensor) -> torch.Tensor:
        if policy is None:
            return zero_actions
        with torch.inference_mode():
            return policy(obs_t)

    def _set_waypoint_lock(idx: int) -> None:
        # Force the command term to a fixed waypoint for staged screenshot capture.
        cmd_term._lock_waypoint_idx = int(idx)
        cmd_term.waypoint_idx[:] = int(idx)
        cmd_term._set_pose_command_from_waypoints()

    def _force_wp2_level_orientation() -> None:
        # Make the wp2 tool orientation level with the spoon surface facing up.
        #
        # NOTE:
        # In this repo's RM65 setup, the spoon "surface normal" is most consistent with the tool +Z axis. We keep
        # the yaw from the existing wp2 orientation, and zero the roll/pitch so the chosen axis points to world up.
        if not hasattr(cmd_term, "_home_tool_quat_w") or not hasattr(cmd_term, "_wp_tool_quat_local"):
            return
        try:
            home_q = cmd_term._home_tool_quat_w[0:1].detach()
            wp2_q_local = cmd_term._wp_tool_quat_local[2:3].detach()
            tool_q_w = _quat_mul(home_q, wp2_q_local)
            yaw = _yaw_from_quat(tool_q_w)
            # Build level orientation:
            # - up_axis == "z": local +Z maps to world +Z => yaw-only
            # - up_axis == "y": local +Y maps to world +Z => yaw * (+90deg about X)
            if str(args.shot3_up_axis).lower() == "y":
                tool_q_w_level = _quat_mul(_yaw_quat(yaw), _x_quat(torch.tensor(np.pi / 2.0, device=home_q.device)))
            else:
                tool_q_w_level = _yaw_quat(yaw)
            wp2_level_local = _quat_mul(_quat_conjugate(home_q), tool_q_w_level)
            cmd_term._wp_tool_quat_local[2] = wp2_level_local[0].to(
                device=cmd_term._wp_tool_quat_local.device, dtype=cmd_term._wp_tool_quat_local.dtype
            )
            cmd_term._set_pose_command_from_waypoints()
        except Exception:
            return

    def _capture_shot(
        *,
        shot_key: str,
        png_name: str,
        lock_waypoint_idx: int,
        predicate,
        max_steps: int,
    ) -> None:
        nonlocal obs
        obs, _ = env.reset()
        _set_waypoint_lock(lock_waypoint_idx)
        if shot_key == "shot3_mouth_contact" and bool(args.shot3_level):
            _force_wp2_level_orientation()
        # Renderer tends to lag a few frames after reset; tick a bit before we rely on images.
        for _ in range(3):
            gym_env.render()
        for _ in range(max(0, int(args.warmup_steps))):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            gym_env.render()
            if torch.any(dones):
                obs, _ = env.reset()
                _set_waypoint_lock(lock_waypoint_idx)

        for step_i in range(1, int(max_steps) + 1):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            m = _read_metrics()
            if predicate(m):
                # Render a couple frames to avoid occasional stale outputs.
                rgb = None
                for _ in range(3):
                    rgb = gym_env.render()
                p = out_dir / png_name
                _save_png(p, rgb)
                shot_paths[shot_key] = str(p)
                shot_meta[shot_key] = {"step": step_i, **m}
                print(f"[INFO] Saved: {p}", flush=True)
                return
            # Keep rendering lightly active for headless rgb_array (reduce overhead vs. rendering every step).
            if step_i % 8 == 0:
                gym_env.render()
            if torch.any(dones):
                break
        # Fallback: capture the current frame anyway so the user gets a usable screenshot.
        rgb = None
        for _ in range(3):
            rgb = gym_env.render()
        p = out_dir / png_name
        _save_png(p, rgb)
        shot_paths[shot_key] = str(p)
        shot_meta[shot_key] = {"step": int(max_steps), **m}
        print(f"[WARN] Predicate unmet for {shot_key}; saved fallback frame: {p}", flush=True)
        return

    # Reset once to set a wide camera view based on bowl+face positions.
    obs, _ = env.reset()
    for _ in range(3):
        gym_env.render()
    bowl_pos = None
    face_pos = None
    try:
        bowl_pos = uenv.scene["bowl"].data.root_pos_w[0].detach().cpu().numpy()
        face_pos = uenv.scene["face"].data.root_pos_w[0].detach().cpu().numpy()
    except Exception:
        pass

    if bowl_pos is not None and face_pos is not None:
        target = 0.5 * (bowl_pos + face_pos)
        target[2] += 0.05
    else:
        target = np.asarray([0.45, 0.0, 0.30], dtype=np.float32)

    eye = target + np.asarray([0.85, -0.95, 0.65], dtype=np.float32)
    set_camera_view(eye.tolist(), target.tolist())

    # Warmup steps
    action_dim = int(uenv.action_space.shape[-1])
    zero_actions = torch.zeros((1, action_dim), device=device)
    shot_paths: dict[str, str] = {}
    shot_meta: dict[str, dict] = {}

    if bool(args.settle_only):
        # Lock to a non-intrusive waypoint and let particles settle.
        _set_waypoint_lock(int(args.settle_waypoint))
        for _ in range(max(0, int(args.warmup_steps))):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            gym_env.render()
            if torch.any(dones):
                obs, _ = env.reset()
                _set_waypoint_lock(int(args.settle_waypoint))

        settle_steps = max(1, int(args.settle_steps))
        for step_i in range(1, settle_steps + 1):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            if step_i % 8 == 0:
                gym_env.render()
            if torch.any(dones):
                break
        rgb = None
        for _ in range(3):
            rgb = gym_env.render()
        png_path = out_dir / str(args.settle_png_name)
        _save_png(png_path, rgb)
        m = _read_metrics()
        shot_meta["settle_bowl"] = {"step": int(settle_steps), **m}
        shot_paths["settle_bowl"] = str(png_path)
        print(f"[INFO] Saved: {png_path}", flush=True)

        meta = {
            "task": args.task,
            "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
            "seed": int(args.seed),
            "camera_eye": eye.tolist(),
            "camera_target": target.tolist(),
            "env": {k: os.getenv(k) for k in sorted(os.environ) if k.startswith("RM65_")},
            "shots": shot_meta,
        }
        (out_dir / "shots_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[INFO] Wrote metadata: {out_dir / 'shots_meta.json'}", flush=True)

        env.close()
        app.close()
        print("[DONE] Captured settling screenshot:", flush=True)
        print(f"  - settle_bowl: {png_path}", flush=True)
        return

    def _shot1_pred(m: dict[str, float | int | None]) -> bool:
        return (
            int(m["waypoint_idx"]) == 0
            and (m["tool_dist_to_wp"] is not None)
            and float(m["tool_dist_to_wp"]) <= float(args.shot1_dist)
        )

    # Shot 2: scooping in bowl with particles visible
    def _shot2_pred(m: dict[str, float | int | None]) -> bool:
        if int(m["waypoint_idx"]) != 1:
            return False
        scoop_phase = m.get("scoop_phase", None)
        sweep_raw = m.get("scoop_sweep_prog_raw", None)
        tool_z_minus_rim = m.get("tool_z_minus_rim", None)
        tool_dist = m.get("tool_dist_to_wp", None)
        yield_end = m.get("scoop_yield_end", None)
        yield_max = m.get("scoop_yield_max", None)

        ok_yield = False
        if isinstance(yield_end, (float, int)) and np.isfinite(float(yield_end)):
            ok_yield = float(yield_end) >= float(args.shot2_yield_min)
        elif isinstance(yield_max, (float, int)) and np.isfinite(float(yield_max)):
            ok_yield = float(yield_max) >= float(args.shot2_yield_min)

        phase_val = float(scoop_phase) if isinstance(scoop_phase, (float, int)) and np.isfinite(float(scoop_phase)) else None
        sweep_ok = (
            isinstance(sweep_raw, (float, int))
            and np.isfinite(float(sweep_raw))
            and 0.20 <= float(sweep_raw) <= 0.98
        )
        inside_bowl = (
            isinstance(tool_z_minus_rim, (float, int))
            and np.isfinite(float(tool_z_minus_rim))
            and float(tool_z_minus_rim) < 0.01
        )
        lifted_above_rim = (
            isinstance(tool_z_minus_rim, (float, int))
            and np.isfinite(float(tool_z_minus_rim))
            and 0.02 <= float(tool_z_minus_rim) <= 0.12
        )
        tracking_ok = (
            isinstance(tool_dist, (float, int))
            and np.isfinite(float(tool_dist))
            and float(tool_dist) <= 0.10
        )

        # Prefer a moment where the spoon is lifting above the rim (particles visible in the spoon), while still
        # in the semantic scooping waypoint.
        if ok_yield and tracking_ok and lifted_above_rim and (phase_val is not None) and (phase_val >= 2.0):
            return True
        # Fallback: capture inside-bowl sweep if we can't find a "lifted" frame in time.
        if ok_yield and tracking_ok and inside_bowl and sweep_ok and (phase_val is not None) and (phase_val <= 1.0):
            return True
        return False

    def _shot3_pred(m: dict[str, float | int | None]) -> bool:
        up_axis = str(args.shot3_up_axis).lower().strip()
        up_dot = m.get("tool_y_world_up_dot", None) if up_axis == "y" else m.get("tool_z_world_up_dot", None)
        return (
            int(m["waypoint_idx"]) >= 2
            and (m["tool_dist_to_wp"] is not None)
            and float(m["tool_dist_to_wp"]) <= float(args.shot3_dist)
            and (up_dot is not None)
            and float(up_dot) >= float(args.shot3_up_dot_min)
        )

    def _capture_shot_with_optional_reset(
        *,
        shot_key: str,
        png_name: str,
        lock_waypoint_idx: int,
        predicate,
        max_steps: int,
        do_reset: bool,
    ) -> None:
        """Capture a single shot.

        If `do_reset` is False, we continue stepping from the current rollout state.
        """
        nonlocal obs
        if do_reset:
            obs, _ = env.reset()
        _set_waypoint_lock(lock_waypoint_idx)
        if shot_key == "shot3_mouth_contact" and bool(args.shot3_level):
            _force_wp2_level_orientation()
        # Renderer tends to lag a few frames after reset/teleport; tick a bit before we rely on images.
        for _ in range(3):
            gym_env.render()
        for _ in range(max(0, int(args.warmup_steps))):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            gym_env.render()
            if torch.any(dones) and do_reset:
                obs, _ = env.reset()
                _set_waypoint_lock(lock_waypoint_idx)

        m = _read_metrics()
        for step_i in range(1, int(max_steps) + 1):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            m = _read_metrics()
            if predicate(m):
                # Render a couple frames to avoid occasional stale outputs.
                rgb = None
                for _ in range(3):
                    rgb = gym_env.render()
                p = out_dir / png_name
                _save_png(p, rgb)
                shot_paths[shot_key] = str(p)
                shot_meta[shot_key] = {"step": step_i, **m}
                print(f"[INFO] Saved: {p}", flush=True)
                return
            # Keep rendering lightly active for headless rgb_array (reduce overhead vs. rendering every step).
            if step_i % 8 == 0:
                gym_env.render()
            if torch.any(dones):
                break
        # Fallback: capture the current frame anyway so the user gets a usable screenshot.
        rgb = None
        for _ in range(3):
            rgb = gym_env.render()
        p = out_dir / png_name
        _save_png(p, rgb)
        shot_paths[shot_key] = str(p)
        shot_meta[shot_key] = {"step": int(max_steps), **m}
        print(f"[WARN] Predicate unmet for {shot_key}; saved fallback frame: {p}", flush=True)

    # Capture from a single rollout by default (reset once, then lock wp=0->1->2 sequentially).
    obs, _ = env.reset()
    for _ in range(3):
        gym_env.render()

    reset_each = bool(args.reset_per_shot)
    _capture_shot_with_optional_reset(
        shot_key="shot1_above_bowl",
        png_name="shot1_above_bowl.png",
        lock_waypoint_idx=0,
        predicate=_shot1_pred,
        max_steps=int(args.max_steps),
        do_reset=False,
    )

    _capture_shot_with_optional_reset(
        shot_key="shot2_scooping",
        png_name="shot2_scooping.png",
        lock_waypoint_idx=1,
        predicate=_shot2_pred,
        max_steps=int(args.max_steps),
        do_reset=reset_each,
    )

    # If we captured shot2 mid-sweep, jumping directly to mouth can wedge the spoon in the bowl.
    # Let the semantic scoop finish the lift phase (phase>=2 and tool above rim) before we go to wp2.
    if (not reset_each) and bool(args.pre_mouth_wait_lift):
        _set_waypoint_lock(1)
        for step_i in range(1, int(args.pre_mouth_max_steps) + 1):
            obs, _, dones, _ = env.step(_policy_or_zero(obs))
            m = _read_metrics()
            phase = m.get("scoop_phase", None)
            z_minus_rim = m.get("tool_z_minus_rim", None)
            if (
                isinstance(phase, (float, int))
                and isinstance(z_minus_rim, (float, int))
                and float(phase) >= 2.0
                and float(z_minus_rim) >= float(args.pre_mouth_tool_z_minus_rim_min)
            ):
                break
            if step_i % 8 == 0:
                gym_env.render()
            if torch.any(dones):
                break

    if bool(args.force_mouth_after_shot2):
        _set_waypoint_lock(2)
        if bool(args.shot3_level):
            _force_wp2_level_orientation()

    _capture_shot_with_optional_reset(
        shot_key="shot3_mouth_contact",
        png_name="shot3_mouth_contact.png",
        lock_waypoint_idx=2,
        predicate=_shot3_pred,
        max_steps=int(args.max_steps),
        do_reset=reset_each,
    )

    # Save metadata for reproducibility (camera + key metrics at capture).
    meta = {
        "task": args.task,
        "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
        "seed": int(args.seed),
        "camera_eye": eye.tolist(),
        "camera_target": target.tolist(),
        "env": {k: os.getenv(k) for k in sorted(os.environ) if k.startswith("RM65_")},
        "shots": shot_meta,
    }
    (out_dir / "shots_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[INFO] Wrote metadata: {out_dir / 'shots_meta.json'}", flush=True)

    env.close()
    app.close()

    print("[DONE] Captured 3 screenshots:", flush=True)
    for k, v in shot_paths.items():
        print(f"  - {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
