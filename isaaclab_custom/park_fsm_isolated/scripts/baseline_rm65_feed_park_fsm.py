#!/usr/bin/env python
"""
Baseline 1: Park-style rule-based FSM baseline (implementation-aligned).

Implements a 3-stage active-feeding controller:
  0) bowl-above waypoint
  1) scoop waypoint (optionally with semantic scoop path)
  2) mouth waypoint

Stage transitions are *rule-only*:
  - (pos/orient) tracking thresholds with hold-steps
  - (scoop->mouth) additionally requires particle-in-spoon ratio >= threshold

Low-level control: Differential IK pose tracking (no RL).
Safety tools: near-mouth speed limit + out-of-bounds corridor clamp.

Example:
  ./isaaclab.sh -p park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py \\
    --task Isaac-Feed-RM65-Waypoint-PPO-v0 --num-envs 1 --num-episodes 10 --headless
"""

from __future__ import annotations

import argparse
import math
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure isolated + repo source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

# isolated additions
ISOLATED_PKGS = ("isaaclab_park_fsm",)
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


def _eprint(*args, **kwargs):
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Park-style rule-based FSM active-feeding baseline (RM65).")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to run (PPO config with food particles by default).",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--num-episodes", type=int, default=10, help="Total episodes to run.")
    parser.add_argument("--seed", type=int, default=0, help="Environment seed (best-effort determinism).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / control device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--video", action="store_true", help="Record videos.")
    parser.add_argument("--video-length", type=int, default=0, help="Max video length in steps (0 = full episode).")
    parser.add_argument("--video-episodes", type=int, default=1, help="Record first N episodes (0 = all).")
    parser.add_argument("--video-dir", type=str, default=None, help="Output dir for videos.")
    parser.add_argument(
        "--capture-dir",
        type=str,
        default=None,
        help=(
            "If set, save three wide-view RGB screenshots (spoon above bowl, scooping with particles, mouth touch) "
            "to this directory. Uses an extra fixed camera in the scene."
        ),
    )
    parser.add_argument("--capture-width", type=int, default=2560, help="Screenshot width (pixels).")
    parser.add_argument("--capture-height", type=int, default=1440, help="Screenshot height (pixels).")
    parser.add_argument(
        "--capture-focal-length",
        type=float,
        default=12.0,
        help="Screenshot camera focal length (cm). Smaller = wider FOV.",
    )
    parser.add_argument(
        "--capture-eye-offset",
        type=float,
        nargs=3,
        default=(-0.45, -0.85, 0.55),
        metavar=("DX", "DY", "DZ"),
        help="Camera eye offset (m) added to midpoint(bowl,mouth) (world axes).",
    )
    parser.add_argument(
        "--capture-target-z",
        type=float,
        default=0.05,
        help="Extra Z offset (m) added to midpoint(bowl,mouth) for the camera look-at target.",
    )
    parser.add_argument(
        "--capture-scoop-min-ratio",
        type=float,
        default=0.03,
        help="Minimum in-spoon ratio (per denom) to trigger the scooping screenshot (waypoint_idx==1).",
    )
    parser.add_argument(
        "--capture-scoop-rim-dz-min",
        type=float,
        default=0.01,
        help="Minimum tool_z_minus_rim_gate (m) to trigger the scooping screenshot (waypoint_idx==1).",
    )
    parser.add_argument(
        "--capture-mouth-dist-max",
        type=float,
        default=0.02,
        help="Fallback max mouth distance (m) to trigger mouth-touch screenshot if ContactEval sensor is unavailable.",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output for per-episode metrics.")
    parser.add_argument(
        "--yield-end-latch-mode",
        type=str,
        default="stage12",
        choices=("stage12", "rim_settle"),
        help=(
            "Defines how scoop_yield_end is latched. "
            "'stage12' (legacy): latch at wp1->wp2 transition (stage 1->2). "
            "'rim_settle': latch at first time tool_z_minus_rim_gate > dz_min for N consecutive steps "
            "(after scoop has started), independent of when wp1->wp2 happens."
        ),
    )
    parser.add_argument(
        "--yield-end-rim-dz-min",
        type=float,
        default=0.0,
        help="Rim-gate threshold (meters) for rim_settle latch: require tool_z_minus_rim_gate > dz_min.",
    )
    parser.add_argument(
        "--yield-end-rim-hold-steps",
        type=int,
        default=10,
        help="Consecutive steps above rim-gate required to latch scoop_yield_end for --yield-end-latch-mode=rim_settle.",
    )
    parser.add_argument(
        "--particle-threshold",
        type=float,
        default=0.01,
        help="Particle-in-spoon ratio threshold used to transition scoop->mouth (ratio per N_norm).",
    )
    parser.add_argument(
        "--particle-threshold-count",
        type=float,
        default=None,
        help=(
            "Alternative to --particle-threshold: specify the threshold as an absolute particle count, then convert "
            "to a ratio using reward_norm_count (N_norm). This keeps the controller behavior comparable when "
            "switching RM65_FOOD_REWARD_NORM_COUNT (e.g., denom=particle_count)."
        ),
    )
    parser.add_argument(
        "--particle-threshold-end",
        type=float,
        default=None,
        help="Optional end-of-scoop retention threshold (ratio per N_norm; defaults to --particle-threshold).",
    )
    parser.add_argument(
        "--particle-threshold-end-count",
        type=float,
        default=None,
        help=(
            "Alternative to --particle-threshold-end: specify the retention threshold as an absolute particle count, "
            "converted to a ratio using reward_norm_count (N_norm)."
        ),
    )
    parser.add_argument(
        "--ratio-hold-steps",
        type=int,
        default=1,
        help="Require particle ratio threshold for N consecutive steps before transitioning.",
    )
    parser.add_argument(
        "--retain-hold-steps",
        type=int,
        default=5,
        help="Require end-of-scoop retention threshold for N consecutive settled steps before transitioning.",
    )
    parser.add_argument(
        "--scoop-exit-settle-min",
        type=int,
        default=10,
        help="Require N settled steps above rim before allowing scoop->mouth transition.",
    )
    parser.add_argument(
        "--scoop-exit-settle-max",
        type=int,
        default=60,
        help="If still below retention threshold after N settled steps, trigger a retry (if enabled).",
    )
    parser.add_argument(
        "--scoop-max-retries",
        type=int,
        default=2,
        help="Maximum number of scoop retries before proceeding anyway.",
    )
    parser.add_argument(
        "--scoop-timeout-steps",
        type=int,
        default=150,
        help="Optional hard timeout (steps) in scoop stage to trigger retry/exit (0 disables).",
    )
    parser.add_argument(
        "--no-rim-gate",
        action="store_true",
        help="Disable rim-gate requirement for scoop->mouth transition (not recommended).",
    )
    parser.add_argument(
        "--rim-dz-min",
        type=float,
        default=0.0,
        help="Additional minimum dz (m) above rim gate when checking rim clearance.",
    )
    parser.add_argument(
        "--no-retain-pose",
        action="store_true",
        help="Disable the closed-loop retain-pose override (advanced/debug).",
    )
    parser.add_argument(
        "--retain-start-dz",
        type=float,
        default=-0.02,
        help="Start retain-pose when tool_z_minus_rim_gate >= dz (m). Use a small negative value to start slightly below rim.",
    )
    parser.add_argument(
        "--retain-ramp-steps",
        type=int,
        default=30,
        help="Interpolate into the retention orientation over N env steps (0 = immediate).",
    )
    parser.add_argument(
        "--retain-z-extra",
        type=float,
        default=0.02,
        help="Extra lift (m) applied to the latched retain pose while holding.",
    )
    parser.add_argument(
        "--retain-min-scoop-steps",
        type=int,
        default=60,
        help="Minimum number of steps in wp1 before enabling retain-pose (prevents freezing too early).",
    )
    parser.add_argument(
        "--retain-rpy-deg",
        type=float,
        nargs=3,
        default=(180.0, 0.0, 0.0),
        metavar=("ROLL", "PITCH", "YAW"),
        help="Retention orientation offset (deg) applied in tool-local frame while holding.",
    )
    parser.add_argument(
        "--scoop-controller",
        type=str,
        default="scripted_kp",
        choices=("cmd", "scripted_kp"),
        help="How to execute the scoop stage: track command-term pose ('cmd') or run a scripted keypoint trajectory ('scripted_kp').",
    )
    # Scripted keypoint scoop tuning (only used when --scoop-controller scripted_kp).
    parser.add_argument("--kp-entry-x", type=float, default=-0.04, help="Scripted KP entry x in bowl frame (m).")
    parser.add_argument("--kp-insert-x", type=float, default=-0.04, help="Scripted KP insert x in bowl frame (m).")
    parser.add_argument("--kp-sweep-x", type=float, default=0.05, help="Scripted KP sweep x in bowl frame (m).")
    parser.add_argument("--kp-lift-x", type=float, default=0.05, help="Scripted KP lift x in bowl frame (m).")
    parser.add_argument("--kp-hold-x", type=float, default=0.05, help="Scripted KP hold x in bowl frame (m).")
    parser.add_argument("--kp-y", type=float, default=0.0, help="Scripted KP shared y in bowl frame (m).")
    parser.add_argument("--kp-entry-pitch-deg", type=float, default=-10.0, help="Scripted KP entry pitch (deg).")
    parser.add_argument("--kp-insert-pitch-deg", type=float, default=-25.0, help="Scripted KP insert pitch (deg).")
    parser.add_argument("--kp-sweep-pitch-deg", type=float, default=-20.0, help="Scripted KP sweep pitch (deg).")
    parser.add_argument("--kp-lift-pitch-deg", type=float, default=-10.0, help="Scripted KP lift pitch (deg).")
    parser.add_argument("--kp-hold-pitch-deg", type=float, default=-5.0, help="Scripted KP hold pitch (deg).")
    parser.add_argument("--kp-entry-roll-deg", type=float, default=0.0, help="Scripted KP entry roll (deg).")
    parser.add_argument("--kp-insert-roll-deg", type=float, default=0.0, help="Scripted KP insert roll (deg).")
    parser.add_argument("--kp-sweep-roll-deg", type=float, default=0.0, help="Scripted KP sweep roll (deg).")
    parser.add_argument("--kp-lift-roll-deg", type=float, default=0.0, help="Scripted KP lift roll (deg).")
    parser.add_argument("--kp-hold-roll-deg", type=float, default=0.0, help="Scripted KP hold roll (deg).")
    parser.add_argument("--kp-entry-yaw-deg", type=float, default=0.0, help="Scripted KP entry yaw (deg).")
    parser.add_argument("--kp-insert-yaw-deg", type=float, default=0.0, help="Scripted KP insert yaw (deg).")
    parser.add_argument("--kp-sweep-yaw-deg", type=float, default=0.0, help="Scripted KP sweep yaw (deg).")
    parser.add_argument("--kp-lift-yaw-deg", type=float, default=0.0, help="Scripted KP lift yaw (deg).")
    parser.add_argument("--kp-hold-yaw-deg", type=float, default=0.0, help="Scripted KP hold yaw (deg).")
    parser.add_argument(
        "--kp-lift-z-extra",
        type=float,
        default=0.0,
        help="Add to computed lift height in bowl frame (meters).",
    )
    parser.add_argument(
        "--kp-hold-z-extra",
        type=float,
        default=0.0,
        help="Add to computed hold height in bowl frame (meters).",
    )
    parser.add_argument(
        "--kp-seg-durations",
        type=float,
        nargs=4,
        default=None,
        metavar=("ENTRY", "INSERT", "SWEEP", "LIFT"),
        help="Scripted KP segment durations (seconds): entry->insert, insert->sweep, sweep->lift, lift->hold.",
    )
    parser.add_argument(
        "--kp-curl-enable",
        action="store_true",
        help="Insert an extra 'curl' keypoint between sweep and lift to rotate before exiting the bowl.",
    )
    parser.add_argument(
        "--kp-curl-roll-deg",
        type=float,
        default=None,
        help="Curl keypoint roll (deg). Defaults to --kp-sweep-roll-deg when omitted.",
    )
    parser.add_argument("--kp-curl-pitch-deg", type=float, default=-45.0, help="Curl keypoint pitch (deg).")
    parser.add_argument(
        "--kp-curl-yaw-deg",
        type=float,
        default=None,
        help="Curl keypoint yaw (deg). Defaults to --kp-sweep-yaw-deg when omitted.",
    )
    parser.add_argument(
        "--kp-curl-z-extra",
        type=float,
        default=0.0,
        help="Add to z_insert for the curl keypoint (meters). Use a small positive value to rotate while lifting.",
    )
    parser.add_argument("--kp-curl-duration", type=float, default=0.4, help="Curl segment duration (seconds).")
    parser.add_argument(
        "--scoop-path-mode",
        type=str,
        default="insert_out",
        help="Scoop trajectory mode inside waypoint 1 (e.g. insert_out, inout, line, arc, semantic_v1).",
    )
    parser.add_argument(
        "--scoop-path-length",
        type=float,
        default=None,
        help="Optional override for RM65 scoop path length (meters).",
    )
    parser.add_argument(
        "--scoop-insert-depth",
        type=float,
        default=None,
        help="Optional override for insert_out insertion depth (meters).",
    )
    parser.add_argument(
        "--scoop-insert-drop",
        type=float,
        default=None,
        help="Optional override for insert_out insertion drop (meters, typically negative).",
    )
    parser.add_argument(
        "--scoop-path-lead",
        type=float,
        default=None,
        help="Optional override for scoop path lead fraction.",
    )
    parser.add_argument("--mouth-vmax", type=float, default=0.08, help="Near-mouth max linear speed (m/s).")
    parser.add_argument("--mouth-wmax", type=float, default=2.0, help="Near-mouth max angular speed (rad/s).")
    parser.add_argument(
        "--mouth-near",
        type=float,
        default=0.0,
        help="Near-mouth distance threshold (m) for speed clamping (0 disables near-mouth clamping).",
    )
    parser.add_argument("--corridor-xy", type=float, default=0.25, help="Corridor XY margin (m) for OOB checks.")
    parser.add_argument("--corridor-z", type=float, default=0.25, help="Corridor Z margin (m) for OOB checks.")
    parser.add_argument(
        "--contact-force-threshold",
        type=float,
        default=1.0,
        help="Contact-force threshold (N) for counting spoon<->bowl contact.",
    )
    parser.add_argument(
        "--contacteval-force-min",
        type=float,
        default=1.0,
        help="Contact-force threshold (N) for mouth/face ContactEval metrics (waypoint_idx==2).",
    )
    parser.add_argument(
        "--delivery-ready-dist",
        type=float,
        default=0.095,
        help="Distance threshold (m) for 'delivery_ready' at wp2 (proximity-to-mouth success).",
    )
    parser.add_argument(
        "--delivery-ready-hold-steps",
        type=int,
        default=1,
        help="Require wp2 mouth-distance threshold for N consecutive steps to count as delivery_ready.",
    )
    parser.add_argument(
        "--mouth-near-zone-dist",
        type=float,
        default=None,
        help=(
            "Distance threshold (m) for accumulating near-mouth exposure time at wp2 "
            "(Mouth Near-Zone Time). Defaults to --delivery-ready-dist."
        ),
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the viewer window open after finishing (ignored in --headless mode).",
    )
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def _summary_finite(values: list[float]) -> dict[str, float]:
    clean: list[float] = []
    for v in values:
        try:
            fv = float(v)
        except Exception:
            continue
        if math.isfinite(fv):
            clean.append(fv)
    return _summary(clean)


def _force_mean(sum_f: torch.Tensor, count: torch.Tensor) -> float:
    c = int(count.item()) if torch.is_tensor(count) else int(count)
    return float(sum_f.item()) / float(c) if c > 0 else 0.0


def _force_rms(sum_sq: torch.Tensor, count: torch.Tensor) -> float:
    c = int(count.item()) if torch.is_tensor(count) else int(count)
    return math.sqrt(float(sum_sq.item()) / float(c)) if c > 0 else 0.0


def main() -> None:
    args = parse_args()

    capture_enabled = bool(args.capture_dir)

    # Ensure we run the *full* 3-waypoint task (not scoop-only lock).
    os.environ["RM65_FORCE_LOCK_WAYPOINT"] = "0"
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")
    # Paper/default eval settings: cavity-SDF spoon counting (r128) + yield normalized by particle_count.
    # - Use setdefault so callers can override from the shell for ablations.
    os.environ.setdefault("RM65_FOOD_SPOON_COUNT_MODE", "cavity_sdf")
    os.environ.setdefault(
        "RM65_FOOD_CAVITY_SDF_PATH",
        "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
    )
    if not os.getenv("RM65_FOOD_REWARD_NORM_COUNT", "").strip():
        particle_count_env = os.getenv("RM65_FOOD_PARTICLE_COUNT", "").strip()
        if particle_count_env:
            os.environ["RM65_FOOD_REWARD_NORM_COUNT"] = particle_count_env

    if args.video_dir is None:
        args.video_dir = str(Path("logs") / "rsl_rl" / "rm65_feed" / "baselines" / "park_fsm" / "videos")

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=(args.video or capture_enabled)).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import isaaclab.sim as sim_utils
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.sensors import CameraCfg, ContactSensorCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    import isaaclab.utils.math as math_utils

    from isaaclab_park_fsm.commands.park_fsm_waypoint_pose_command import ParkFsmWaypointPoseCommandCfg

    # Build env cfg and override the low-level action with IK pose tracking.
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    # Best-effort determinism: seed Python/NumPy/Torch and the env config.
    try:
        import random

        random.seed(int(args.seed))
    except Exception:
        pass
    try:
        import numpy as np

        np.random.seed(int(args.seed))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(int(args.seed))
    except Exception:
        pass
    try:
        env_cfg.seed = int(args.seed)
    except Exception:
        pass
    ik_lambda = os.getenv("RM65_BASELINE_IK_DLS_LAMBDA", "0.001").strip()
    ik_params = None
    if ik_lambda:
        try:
            ik_lambda_f = float(ik_lambda)
            if math.isfinite(ik_lambda_f) and ik_lambda_f > 0.0:
                ik_params = {"lambda_val": float(ik_lambda_f)}
        except Exception:
            ik_params = None
    # IMPORTANT:
    # Many RM65 assets expose `spoon_tip` as a fixed body with unreliable Jacobians for differential IK on
    # some backends. Prefer using Link6 + a fixed tool offset (same as the env IK config) unless the user
    # explicitly opts into targeting `spoon_tip` directly.
    ik_target_spoon_tip = os.getenv("RM65_IK_TARGET_SPOON_TIP", "0").strip().lower() in ("1", "true", "yes", "on")
    if ik_target_spoon_tip:
        env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            body_name="spoon_tip",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls", ik_params=ik_params
            ),
            scale=1.0,
        )
    else:
        env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            body_name="Link6",
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                pos=(0.01800999, 0.03280999, 0.10300438),
                rot=(-0.25979993, -0.55797803, -0.38105866, 0.68989760),
            ),
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls", ik_params=ik_params
            ),
            scale=1.0,
        )

    # Swap command term to the Park-style FSM (reuse existing waypoint parameters).
    base_cmd_cfg = env_cfg.commands.ee_pose
    cfg_kwargs = dict(getattr(base_cmd_cfg, "__dict__", {}))
    cfg_kwargs.pop("class_type", None)
    park_cmd_cfg = ParkFsmWaypointPoseCommandCfg(**cfg_kwargs)
    park_cmd_cfg.lock_waypoint_idx = None

    # Particle ratio thresholds are expressed as "ratio per N_norm" (reward_norm_count).
    # When running paper-style evals with denom=particle_count, the default ratio thresholds (tuned for N_norm=200)
    # become too strict. Provide a count-based interface to keep thresholds comparable across denom changes.
    particle_count = int(getattr(env_cfg, "_food_particle_count", 0))
    reward_norm_count = int(getattr(env_cfg, "_food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = int(max(particle_count, 1))

    particle_thr = float(args.particle_threshold)
    if args.particle_threshold_count is not None:
        particle_thr = float(args.particle_threshold_count) / float(max(reward_norm_count, 1))
    park_cmd_cfg.fsm_particle_ratio_threshold = float(particle_thr)

    particle_thr_end = float(args.particle_threshold_end) if args.particle_threshold_end is not None else None
    if args.particle_threshold_end_count is not None:
        particle_thr_end = float(args.particle_threshold_end_count) / float(max(reward_norm_count, 1))
    if particle_thr_end is not None:
        park_cmd_cfg.fsm_particle_ratio_threshold_end = float(particle_thr_end)

    park_cmd_cfg.fsm_ratio_hold_steps = int(max(1, args.ratio_hold_steps))
    park_cmd_cfg.fsm_retain_hold_steps = int(max(1, args.retain_hold_steps))
    park_cmd_cfg.fsm_scoop_exit_settle_steps_min = int(max(0, args.scoop_exit_settle_min))
    park_cmd_cfg.fsm_scoop_exit_settle_steps_max = int(max(0, args.scoop_exit_settle_max))
    park_cmd_cfg.fsm_scoop_max_retries = int(max(0, args.scoop_max_retries))
    park_cmd_cfg.fsm_scoop_timeout_steps = int(max(0, args.scoop_timeout_steps))
    park_cmd_cfg.fsm_scoop_exit_require_rim_gate = not bool(args.no_rim_gate)
    park_cmd_cfg.fsm_scoop_exit_rim_dz_min = float(args.rim_dz_min)
    park_cmd_cfg.fsm_retain_pose_enable = not bool(args.no_retain_pose)
    park_cmd_cfg.fsm_retain_pose_start_dz = float(args.retain_start_dz)
    park_cmd_cfg.fsm_retain_pose_ramp_steps = int(max(0, args.retain_ramp_steps))
    park_cmd_cfg.fsm_retain_pose_z_extra = float(args.retain_z_extra)
    park_cmd_cfg.fsm_retain_pose_min_scoop_steps = int(max(0, args.retain_min_scoop_steps))
    park_cmd_cfg.fsm_retain_pose_rpy_deg = (float(args.retain_rpy_deg[0]), float(args.retain_rpy_deg[1]), float(args.retain_rpy_deg[2]))
    # Prefer a scoop trajectory that actually collects particles (semantic_v1 is RL-oriented and can under-scoop).
    park_cmd_cfg.scoop_path_enable = True
    park_cmd_cfg.scoop_path_mode = str(args.scoop_path_mode)
    if args.scoop_path_length is not None:
        park_cmd_cfg.scoop_path_length = float(args.scoop_path_length)
    if args.scoop_insert_depth is not None:
        park_cmd_cfg.scoop_insert_depth = float(args.scoop_insert_depth)
    if args.scoop_insert_drop is not None:
        park_cmd_cfg.scoop_insert_drop = float(args.scoop_insert_drop)
    if args.scoop_path_lead is not None:
        park_cmd_cfg.scoop_path_lead = float(args.scoop_path_lead)
    park_cmd_cfg.safety_mouth_max_lin_speed = float(args.mouth_vmax)
    park_cmd_cfg.safety_mouth_max_ang_speed = float(args.mouth_wmax)
    park_cmd_cfg.safety_mouth_near_dist = float(args.mouth_near)
    park_cmd_cfg.safety_corridor_xy_margin = float(args.corridor_xy)
    park_cmd_cfg.safety_corridor_z_margin = float(args.corridor_z)
    env_cfg.commands.ee_pose = park_cmd_cfg

    # Enable contact reporting on the robot and add a filtered contact sensor:
    # spoon_tip <-> bowl. This is used for a "collision/contact rate" metric.
    env_cfg.scene.robot.spawn.activate_contact_sensors = True
    env_cfg.scene.spoon_tip_bowl_contact = ContactSensorCfg(
        # Use regex to be robust to USD root prim naming.
        prim_path="{ENV_REGEX_NS}/Robot/.*spoon_tip.*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Bowl"],
    )

    # Optional: fixed screenshot camera for paper figures.
    if capture_enabled:
        env_cfg.scene.paper_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/PaperCamera",
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(args.capture_focal_length),
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 5.0),
            ),
            width=int(args.capture_width),
            height=int(args.capture_height),
        )

    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        if args.video_episodes <= 0:
            episode_trigger = lambda episode_id: True
        else:
            episode_trigger = lambda episode_id: episode_id < args.video_episodes
        video_kwargs = {
            "video_folder": args.video_dir,
            "episode_trigger": episode_trigger,
            "video_length": int(args.video_length) if args.video_length > 0 else 0,
            "name_prefix": "park-fsm",
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    uenv = env.unwrapped
    device = uenv.device
    cmd_term = uenv.command_manager.get_term("ee_pose")
    contact_sensor = uenv.scene.sensors.get("spoon_tip_bowl_contact", None)
    paper_camera = uenv.scene.sensors.get("paper_camera", None) if capture_enabled else None
    contact_force_threshold = float(args.contact_force_threshold)
    contacteval_sensor = uenv.scene.sensors.get("spoon_tip_contact", None)
    contacteval_face_sensor = uenv.scene.sensors.get("spoon_tip_face_contact", None)
    contacteval_force_min = float(args.contacteval_force_min)

    step_dt = float(getattr(uenv, "step_dt", 0.0))
    if step_dt <= 0:
        step_dt = float(getattr(uenv.cfg.sim, "dt", 1.0 / 60.0)) * float(getattr(uenv.cfg, "decimation", 1))
    if contacteval_sensor is None:
        _eprint(
            "[WARN] ContactEval sensor 'spoon_tip_contact' not found; mouth/face contact metrics disabled. "
            "Use --task Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0 to enable it.",
        )

    mouth_near_zone_dist = float(args.mouth_near_zone_dist) if args.mouth_near_zone_dist is not None else float(args.delivery_ready_dist)

    class _ScoopScriptedKeypoints:
        """Scripted scoop trajectory in the bowl frame (tracked via IK)."""

        def __init__(self, env, cmd_term, step_dt: float):
            self.env = env
            self.cmd_term = cmd_term
            self.device = env.device
            self.num_envs = env.num_envs
            self.step_dt = float(step_dt)

            self._bowl_name = "bowl"

            # Keypoints in bowl frame (meters). NOTE: the RM65 bowl prim origin is at the bowl base
            # (food is spawned at positive Z, e.g. z in [fill_z_min, fill_z_max]).
            # Orientation offsets are roll/pitch/yaw (deg) relative to the command-term scoop orientation
            # expressed in the bowl frame.
            cfg = getattr(env, "cfg", None)
            food_fill_z_min = float(getattr(cfg, "_food_fill_z_min", 0.03))
            food_fill_z_max = float(getattr(cfg, "_food_fill_z_max", 0.08))
            wp_bottom_z = None
            try:
                wp_bottom = getattr(getattr(cfg.commands, "ee_pose", None), "wp_offset_bottom", None)
                if wp_bottom is not None and len(wp_bottom) >= 3:
                    wp_bottom_z = float(wp_bottom[2])
            except Exception:
                wp_bottom_z = None
            wp_bottom_z = float(wp_bottom_z) if wp_bottom_z is not None else 0.5 * (food_fill_z_min + food_fill_z_max)

            z_entry = max(food_fill_z_max + 0.02, wp_bottom_z + 0.02)
            z_insert = max(food_fill_z_min + 0.005, food_fill_z_min)
            z_lift_base = max(food_fill_z_max + 0.01, wp_bottom_z + 0.03)
            # Guarantee that the scripted lift/hold clears the rim-gate by a comfortable margin; otherwise the
            # Park-FSM may deadlock at wp1 when using rim-gated transitions (tool_z_minus_rim_gate never > 0).
            try:
                rim_h = float(getattr(cmd_term, "_scoop_rim_height_m", 0.085))
                gate_m = float(getattr(cmd_term, "_rim_gate_margin_m", 0.01))
            except Exception:
                rim_h, gate_m = 0.085, 0.01
            z_lift_min = float(rim_h + gate_m + 0.03)
            z_lift_base = max(z_lift_base, z_lift_min)
            z_hold_base = max(z_lift_base + 0.02, z_lift_min + 0.02)

            z_lift = max(z_lift_base + float(args.kp_lift_z_extra), z_lift_min)
            z_hold = max(z_hold_base + float(args.kp_hold_z_extra), z_lift + 0.02)

            keypoints = [
                {
                    "pos": (float(args.kp_entry_x), float(args.kp_y), z_entry),
                    "rpy_deg": (float(args.kp_entry_roll_deg), float(args.kp_entry_pitch_deg), float(args.kp_entry_yaw_deg)),
                },
                {
                    "pos": (float(args.kp_insert_x), float(args.kp_y), z_insert),
                    "rpy_deg": (float(args.kp_insert_roll_deg), float(args.kp_insert_pitch_deg), float(args.kp_insert_yaw_deg)),
                },
                {
                    "pos": (float(args.kp_sweep_x), float(args.kp_y), z_insert),
                    "rpy_deg": (float(args.kp_sweep_roll_deg), float(args.kp_sweep_pitch_deg), float(args.kp_sweep_yaw_deg)),
                },
            ]
            segment_durations = list(args.kp_seg_durations) if args.kp_seg_durations is not None else [0.6, 0.6, 0.8, 0.6]
            if args.kp_curl_enable:
                curl_roll = (
                    float(args.kp_sweep_roll_deg) if args.kp_curl_roll_deg is None else float(args.kp_curl_roll_deg)
                )
                curl_yaw = float(args.kp_sweep_yaw_deg) if args.kp_curl_yaw_deg is None else float(args.kp_curl_yaw_deg)
                keypoints.append(
                    {
                        "pos": (float(args.kp_sweep_x), float(args.kp_y), z_insert + float(args.kp_curl_z_extra)),
                        "rpy_deg": (curl_roll, float(args.kp_curl_pitch_deg), curl_yaw),
                    }
                )
                # Split sweep->lift into: sweep->curl (kp_curl_duration) and curl->lift (use original sweep->lift duration).
                segment_durations = [segment_durations[0], segment_durations[1], float(args.kp_curl_duration), segment_durations[2], segment_durations[3]]
            keypoints.extend(
                [
                    {
                        "pos": (float(args.kp_lift_x), float(args.kp_y), z_lift),
                        "rpy_deg": (float(args.kp_lift_roll_deg), float(args.kp_lift_pitch_deg), float(args.kp_lift_yaw_deg)),
                    },
                    {
                        "pos": (float(args.kp_hold_x), float(args.kp_y), z_hold),
                        "rpy_deg": (float(args.kp_hold_roll_deg), float(args.kp_hold_pitch_deg), float(args.kp_hold_yaw_deg)),
                    },
                ]
            )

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

            # Reference scoop orientation expressed in bowl frame (per env).
            self._ref_quat_local = torch.zeros(self.num_envs, 4, device=self.device)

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

        def reset(self, env_ids: torch.Tensor):
            self._segment_idx[env_ids] = 0
            self._segment_step[env_ids] = 0
            self._update_reference_orientation(env_ids)

        def _update_reference_orientation(self, env_ids: torch.Tensor):
            # Use the command-term's current scoop orientation, expressed in the bowl frame.
            ref_quat_b = self.cmd_term.pose_command_b[env_ids, 3:7]
            robot = self.env.scene["robot"]
            root_quat_w = robot.data.root_quat_w[env_ids]
            ref_quat_w = math_utils.quat_mul(root_quat_w, ref_quat_b)
            _, bowl_quat_w = self._bowl_pose()
            bowl_quat_w = bowl_quat_w[env_ids]
            ref_quat_local = math_utils.quat_mul(math_utils.quat_conjugate(bowl_quat_w), ref_quat_w)
            self._ref_quat_local[env_ids] = ref_quat_local

        def act(self) -> torch.Tensor:
            bowl_pos_w, bowl_quat_w = self._bowl_pose()
            robot = self.env.scene["robot"]
            root_pos_w = robot.data.root_pos_w
            root_quat_w = robot.data.root_quat_w

            target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
            target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)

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
            return torch.cat([target_pos_b, target_quat_b], dim=-1)

    scoop_kp = _ScoopScriptedKeypoints(uenv, cmd_term, step_dt=float(step_dt))

    # Particle-based scooping metrics (aligned to scripts/eval_feed_rm65_scoop_metrics.py)
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    cfg = uenv.cfg
    food_enable = bool(getattr(cfg, "_food_enable", False))
    particle_count = int(getattr(cfg, "_food_particle_count", 0))
    reward_every = int(getattr(cfg, "_food_reward_every", 1))
    spoon_box = getattr(cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(cfg, "_scoop_bowl_radius", 0.06))
    # Yield normalization: 0~1 ratio per N_norm (default 200; see RM65_FOOD_REWARD_NORM_COUNT).
    reward_norm_count = int(getattr(cfg, "_food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = int(max(particle_count, 1))
    denom = float(max(reward_norm_count, 1))

    # Per-env episode accumulators.
    num_envs = int(env.num_envs)
    ep_steps = torch.zeros(num_envs, device=device, dtype=torch.long)
    success_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)
    stage2_reached = torch.zeros(num_envs, device=device, dtype=torch.bool)
    prev_stage = cmd_term.waypoint_idx.clone()
    stage01_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    stage12_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    ratio_max = torch.zeros(num_envs, device=device)
    safety_oob_any = torch.zeros(num_envs, device=device, dtype=torch.bool)
    safety_lin_scale_min = torch.ones(num_envs, device=device)

    # Whole-episode max (spill can happen during carry/mouth too). Keep for debugging.
    max_in_spoon = torch.zeros(num_envs, device=device)
    max_outside = torch.zeros(num_envs, device=device)
    # Scoop-stage (k_t=1) max used for paper scooping metrics.
    max_in_spoon_scoop = torch.zeros(num_envs, device=device)
    max_outside_scoop = torch.zeros(num_envs, device=device)
    last_in_spoon = torch.zeros(num_envs, device=device)
    last_outside = torch.zeros(num_envs, device=device)
    last_contact = torch.zeros(num_envs, device=device, dtype=torch.long)
    last_contact_events = torch.zeros(num_envs, device=device, dtype=torch.long)
    last_contact_force_max = torch.zeros(num_envs, device=device)
    last_contact_force_sq_sum = torch.zeros(num_envs, device=device)
    last_in_contact = torch.zeros(num_envs, device=device, dtype=torch.bool)
    last_oob = torch.zeros(num_envs, device=device, dtype=torch.long)
    end_in_spoon = torch.full((num_envs,), float("nan"), device=device)
    end_outside = torch.full((num_envs,), float("nan"), device=device)
    end_latched = torch.zeros(num_envs, device=device, dtype=torch.bool)
    rim_hold = torch.zeros(num_envs, device=device, dtype=torch.long)
    rim_ever_below = torch.zeros(num_envs, device=device, dtype=torch.bool)

    # Scoop-path tracking metrics (only meaningful during waypoint_idx==1).
    scoop_step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    scoop_path_dist_sum = torch.zeros(num_envs, device=device)
    scoop_progress_last = torch.zeros(num_envs, device=device)
    scoop_progress_max = torch.zeros(num_envs, device=device)
    scoop_path_dist_samples: list[list[float]] = [[] for _ in range(num_envs)]

    # ContactEval (mouth/face) contact safety metrics (only collected at waypoint_idx==2).
    contact_time_mouth = torch.zeros(num_envs, device=device)
    contact_time_face = torch.zeros(num_envs, device=device)
    impulse_mouth = torch.zeros(num_envs, device=device)
    impulse_face = torch.zeros(num_envs, device=device)
    event_count_mouth = torch.zeros(num_envs, device=device, dtype=torch.long)
    event_count_face = torch.zeros(num_envs, device=device, dtype=torch.long)
    prev_contact_mouth = torch.zeros(num_envs, device=device, dtype=torch.bool)
    prev_contact_face = torch.zeros(num_envs, device=device, dtype=torch.bool)

    force_sum_mouth = torch.zeros(num_envs, device=device)
    force_sumsq_mouth = torch.zeros(num_envs, device=device)
    force_count_mouth = torch.zeros(num_envs, device=device, dtype=torch.long)
    force_max_mouth = torch.zeros(num_envs, device=device)

    force_sum_face = torch.zeros(num_envs, device=device)
    force_sumsq_face = torch.zeros(num_envs, device=device)
    force_count_face = torch.zeros(num_envs, device=device, dtype=torch.long)
    force_max_face = torch.zeros(num_envs, device=device)

    samples_mouth: list[list[float]] = [[] for _ in range(num_envs)]
    samples_face: list[list[float]] = [[] for _ in range(num_envs)]

    # Delivery-ready (proximity-to-mouth) metrics at wp2.
    delivery_ready_dist = float(args.delivery_ready_dist)
    delivery_ready_hold_steps = int(max(1, args.delivery_ready_hold_steps))
    delivery_ready_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)
    delivery_ready_hold = torch.zeros(num_envs, device=device, dtype=torch.long)
    mouth_dist_min = torch.full((num_envs,), float("inf"), device=device)
    mouth_near_zone_time = torch.zeros(num_envs, device=device)

    results: list[dict[str, float]] = []

    env.reset()
    prev_stage = cmd_term.waypoint_idx.clone()

    # corridor bounds for "out-of-bounds rate" (computed from bowl<->mouth anchors)
    env_origins = uenv.scene.env_origins
    bowl_pos_w = env_origins + cmd_term._bowl_offset_w  # noqa: SLF001
    mouth_pos_w = env_origins + cmd_term._mouth_offset_w  # noqa: SLF001
    xy_m = torch.as_tensor(float(args.corridor_xy), device=device)
    z_m = torch.as_tensor(float(args.corridor_z), device=device)
    margin = torch.stack([xy_m, xy_m, z_m])
    oob_lower = torch.minimum(bowl_pos_w, mouth_pos_w) - margin
    oob_upper = torch.maximum(bowl_pos_w, mouth_pos_w) + margin

    # ContactEval mouth proxy (if present); fallback to the mouth waypoint anchor otherwise.
    mouth_proxy = None
    try:
        mouth_proxy = uenv.scene["mouth_proxy"]
    except Exception:
        mouth_proxy = None

    # Setup screenshot camera pose (fixed wide view) + capture state.
    capture_dir = None
    cap_above = False
    cap_scoop = False
    cap_mouth = False
    if capture_enabled:
        capture_dir = Path(str(args.capture_dir)).expanduser().resolve()
        capture_dir.mkdir(parents=True, exist_ok=True)
        if paper_camera is None:
            _eprint("[WARN] --capture-dir set but paper_camera sensor not found; screenshots disabled.")
            capture_enabled = False
        else:
            # Place the camera to see both bowl and mouth (wide). Use midpoint(bowl,mouth) as target.
            target_w = 0.5 * (bowl_pos_w + mouth_pos_w)
            target_w = target_w + torch.as_tensor([0.0, 0.0, float(args.capture_target_z)], device=device).view(1, 3)
            eye_off = torch.as_tensor(list(args.capture_eye_offset), device=device, dtype=target_w.dtype).view(1, 3)
            eye_w = target_w + eye_off
            try:
                paper_camera.set_world_poses_from_view(eyes=eye_w, targets=target_w)
            except Exception:
                pass
            try:
                paper_camera.reset()
            except Exception:
                pass

            def _capture_rgb(tag: str):
                try:
                    from isaaclab.sensors import save_images_to_file

                    img = paper_camera.data.output.get("rgb", None)
                    if img is None:
                        return
                    # Save env_0 only to avoid grids in multi-env usage.
                    img0 = img[0:1]
                    if img0.dtype == torch.uint8:
                        img0 = img0.to(dtype=torch.float32) / 255.0
                    else:
                        img0 = img0.to(dtype=torch.float32).clamp(0.0, 1.0)
                    save_images_to_file(img0, str(capture_dir / f"{tag}.png"))
                    _eprint(f"[INFO] Wrote screenshot: {capture_dir / f'{tag}.png'}")
                except Exception as exc:
                    _eprint(f"[WARN] Failed to write screenshot '{tag}': {exc}")

    try:
        while len(results) < int(args.num_episodes):
            stage_now = cmd_term.waypoint_idx.clone()
            prev_stage_now = prev_stage.clone()
            stage2_mask = stage_now == 2
            stage2_reached |= stage2_mask

            # Stage entry bookkeeping (use pre-step stage to align with pre-step particle sampling).
            entered01 = (prev_stage_now == 0) & (stage_now == 1) & (stage01_step < 0)
            if torch.any(entered01):
                stage01_step = torch.where(entered01, ep_steps, stage01_step)
                if args.scoop_controller == "scripted_kp":
                    for env_id in torch.nonzero(entered01).flatten().tolist():
                        scoop_kp.reset(torch.as_tensor([env_id], device=device, dtype=torch.long))
            if capture_enabled and (not cap_above) and bool(entered01[0].item()):
                _capture_rgb("01_spoon_above_bowl")
                cap_above = True

            # ---- pre-step scoop-path tracking (state at time t) ----
            if isinstance(getattr(cmd_term, "metrics", None), dict):
                metrics = cmd_term.metrics
                prog = metrics.get("scoop_progress", None)
                path = metrics.get("scoop_path_dist", None)
                if torch.is_tensor(prog) and torch.is_tensor(path):
                    scoop_mask = stage_now == 1
                    if torch.any(scoop_mask):
                        scoop_step_count += scoop_mask.to(dtype=scoop_step_count.dtype)
                        prog_f = prog.to(dtype=scoop_progress_last.dtype)
                        path_f = path.to(dtype=scoop_path_dist_sum.dtype)
                        scoop_progress_last = torch.where(scoop_mask, prog_f, scoop_progress_last)
                        scoop_progress_max = torch.where(scoop_mask, torch.maximum(scoop_progress_max, prog_f), scoop_progress_max)
                        scoop_path_dist_sum += path_f * scoop_mask.to(dtype=path_f.dtype)
                        for env_id in torch.nonzero(scoop_mask).flatten().tolist():
                            scoop_path_dist_samples[env_id].append(float(path_f[env_id].item()))

            actions = cmd_term.command.clone()
            if args.scoop_controller == "scripted_kp":
                scoop_mask = stage_now == 1
                # Closed-loop handoff: once the command term enters its retain-pose override, stop injecting
                # scripted keypoints and let the command term take over for a smooth, stabilized exit.
                retain_active = None
                if isinstance(getattr(cmd_term, "metrics", None), dict):
                    retain_active = cmd_term.metrics.get("fsm_retain_pose_active", None)
                use_kp_mask = scoop_mask
                if torch.is_tensor(retain_active):
                    use_kp_mask = scoop_mask & ~(retain_active > 0.5)
                if torch.any(use_kp_mask):
                    kp_actions = scoop_kp.act()
                    actions[use_kp_mask] = kp_actions[use_kp_mask]

            # ---- pre-step particle sampling (state at time t) ----
            if food_enable and denom > 0:
                in_spoon, outside = food_particles._compute_particle_counts(  # noqa: SLF001
                    env=uenv,
                    bowl_name="bowl",
                    tool_body_name="spoon_tip",
                    spoon_box=spoon_box,
                    bowl_radius=bowl_radius,
                    reward_every=reward_every,
                )
                # Max over the *whole episode* (spill can happen during carry/mouth too).
                max_in_spoon = torch.maximum(max_in_spoon, in_spoon)
                max_outside = torch.maximum(max_outside, outside)
                # Max over scoop stage only (k_t=1 / waypoint_idx==1).
                scoop_mask = stage_now == 1
                if torch.any(scoop_mask):
                    max_in_spoon_scoop = torch.where(
                        scoop_mask, torch.maximum(max_in_spoon_scoop, in_spoon), max_in_spoon_scoop
                    )
                    max_outside_scoop = torch.where(
                        scoop_mask, torch.maximum(max_outside_scoop, outside), max_outside_scoop
                    )
                last_in_spoon = in_spoon
                last_outside = outside

                if capture_enabled and (not cap_scoop) and bool((stage_now[0] == 1).item()):
                    ratio_ok = float((last_in_spoon[0] / float(max(denom, 1.0))).item()) >= float(args.capture_scoop_min_ratio)
                    retain_ok = True
                    if isinstance(getattr(cmd_term, "metrics", None), dict):
                        retain_active = cmd_term.metrics.get("fsm_retain_pose_active", None)
                        if torch.is_tensor(retain_active) and retain_active.numel() >= 1:
                            retain_ok = bool((retain_active[0] > 0.5).item())
                    if ratio_ok and retain_ok:
                        _capture_rgb("02_scooping_particles_in_spoon")
                        cap_scoop = True

            # --- scoop_yield_end latch ---
            # Particle counts are sampled pre-step, so we latch using last_in_spoon/last_outside here.
            #
            # We always record the wp1->wp2 step index for debugging, but allow different definitions for when we
            # latch end-of-scoop particle counts (y_end).
            entered12 = (prev_stage_now == 1) & (stage_now == 2) & (stage12_step < 0)
            if torch.any(entered12):
                stage12_step = torch.where(entered12, ep_steps, stage12_step)
                if args.yield_end_latch_mode == "stage12":
                    # Legacy: latch end-of-scoop at the moment we advance to wp2.
                    latch12 = entered12 & ~end_latched
                    if torch.any(latch12):
                        end_in_spoon = torch.where(latch12, last_in_spoon, end_in_spoon)
                        end_outside = torch.where(latch12, last_outside, end_outside)
                        end_latched |= latch12

            if args.yield_end_latch_mode == "rim_settle":
                dz_gate = None
                if isinstance(getattr(cmd_term, "metrics", None), dict):
                    dz_gate = cmd_term.metrics.get("tool_z_minus_rim_gate", None)
                if torch.is_tensor(dz_gate):
                    # Avoid latching while still at wp0 (tool starts above rim). Only allow once the scoop stage
                    # has been entered at least once *and* the tool has gone below the rim gate at least once.
                    scoop_started = stage01_step >= 0
                    dz_gate_f = dz_gate.to(dtype=torch.float32)
                    rim_ever_below |= scoop_started & (dz_gate_f <= 0.0)
                    above_rim = dz_gate_f > float(args.yield_end_rim_dz_min)
                    hold_mask = scoop_started & rim_ever_below & above_rim
                    hold_next = torch.where(hold_mask, rim_hold + 1, torch.zeros_like(rim_hold))
                    rim_hold = hold_next
                    reached = hold_mask & (hold_next >= int(max(1, args.yield_end_rim_hold_steps)))
                    latch = reached & ~end_latched
                    if torch.any(latch):
                        end_in_spoon = torch.where(latch, last_in_spoon, end_in_spoon)
                        end_outside = torch.where(latch, last_outside, end_outside)
                        end_latched |= latch

            # Update prev stage after all pre-step bookkeeping.
            prev_stage = stage_now.clone()

            # ---- pre-step contact + OOB sampling (state at time t) ----
            # Collision/contact metric: spoon_tip contact with bowl (filtered contact sensor).
            if contact_sensor is not None and contact_sensor.data.force_matrix_w is not None:
                # force_matrix_w: (num_envs, B=1, M=1, 3)
                f = contact_sensor.data.force_matrix_w
                f_norm = torch.linalg.norm(f, dim=-1).squeeze(-1).squeeze(-1)
                in_contact = f_norm > float(contact_force_threshold)
                last_contact += in_contact.to(dtype=torch.long)
                last_contact_events += (in_contact & ~last_in_contact).to(dtype=torch.long)
                last_contact_force_max = torch.maximum(last_contact_force_max, f_norm.to(dtype=last_contact_force_max.dtype))
                last_contact_force_sq_sum += (f_norm * f_norm) * in_contact.to(dtype=last_contact_force_sq_sum.dtype)
                last_in_contact = in_contact

            # Mouth/face contact safety metrics (ContactEval sensor; filtered to proxies).
            in_contact_mouth = torch.zeros(num_envs, device=device, dtype=torch.bool)
            if contacteval_sensor is not None and bool(torch.any(stage2_mask)):
                fm = contacteval_sensor.data.force_matrix_w
                if fm is not None and fm.ndim == 4 and fm.shape[2] >= 1:
                    # Mouth proxies: take max force over all mouth proxy contacts.
                    mouth_norms = torch.linalg.vector_norm(fm[:, 0, :, :], dim=-1)
                    f_mouth = torch.amax(mouth_norms, dim=-1)
                else:
                    f_mouth = torch.zeros(num_envs, device=device)
                # Face proxy (optional): separate sensor to keep aggregation simple.
                f_face = torch.zeros_like(f_mouth)
                if contacteval_face_sensor is not None:
                    ff = contacteval_face_sensor.data.force_matrix_w
                    if ff is not None and ff.ndim == 4 and ff.shape[2] >= 1:
                        face_norms = torch.linalg.vector_norm(ff[:, 0, :, :], dim=-1)
                        f_face = torch.amax(face_norms, dim=-1)

                in_contact_mouth = (f_mouth > float(contacteval_force_min)) & stage2_mask
                in_contact_face = (f_face > float(contacteval_force_min)) & stage2_mask

                contact_time_mouth += in_contact_mouth.to(dtype=contact_time_mouth.dtype) * float(step_dt)
                contact_time_face += in_contact_face.to(dtype=contact_time_face.dtype) * float(step_dt)
                impulse_mouth += f_mouth * float(step_dt) * stage2_mask.to(dtype=impulse_mouth.dtype)
                impulse_face += f_face * float(step_dt) * stage2_mask.to(dtype=impulse_face.dtype)

                event_count_mouth += (in_contact_mouth & ~prev_contact_mouth).to(dtype=event_count_mouth.dtype)
                event_count_face += (in_contact_face & ~prev_contact_face).to(dtype=event_count_face.dtype)
                prev_contact_mouth = in_contact_mouth
                prev_contact_face = in_contact_face

                force_sum_mouth += torch.where(in_contact_mouth, f_mouth, torch.zeros_like(f_mouth))
                force_sumsq_mouth += torch.where(in_contact_mouth, f_mouth * f_mouth, torch.zeros_like(f_mouth))
                force_count_mouth += in_contact_mouth.to(dtype=force_count_mouth.dtype)
                force_max_mouth = torch.maximum(
                    force_max_mouth, torch.where(in_contact_mouth, f_mouth, torch.zeros_like(f_mouth))
                )

                force_sum_face += torch.where(in_contact_face, f_face, torch.zeros_like(f_face))
                force_sumsq_face += torch.where(in_contact_face, f_face * f_face, torch.zeros_like(f_face))
                force_count_face += in_contact_face.to(dtype=force_count_face.dtype)
                force_max_face = torch.maximum(
                    force_max_face, torch.where(in_contact_face, f_face, torch.zeros_like(f_face))
                )

                f_mouth_cpu = f_mouth.detach().to("cpu").tolist()
                f_face_cpu = f_face.detach().to("cpu").tolist()
                in_mouth_cpu = in_contact_mouth.detach().to("cpu").tolist()
                in_face_cpu = in_contact_face.detach().to("cpu").tolist()
                for env_id in range(num_envs):
                    if bool(in_mouth_cpu[env_id]):
                        samples_mouth[env_id].append(float(f_mouth_cpu[env_id]))
                    if bool(in_face_cpu[env_id]):
                        samples_face[env_id].append(float(f_face_cpu[env_id]))
            # Use the same "tool point" as the waypoint controller (may be aligned to the visual mesh tip).
            body_idx = int(cmd_term.body_idx)
            tool_pos_w = uenv.scene["robot"].data.body_pos_w[:, body_idx]
            tool_quat_w = uenv.scene["robot"].data.body_quat_w[:, body_idx]
            try:
                tool_off = getattr(cmd_term, "_spoon_offset_pos", None)
                if tool_off is not None:
                    if not torch.is_tensor(tool_off):
                        tool_off = torch.as_tensor(tool_off, device=device, dtype=tool_pos_w.dtype)
                    if torch.is_tensor(tool_off) and tool_off.numel() == 3:
                        tool_off = tool_off.view(1, 3).to(dtype=tool_pos_w.dtype).expand_as(tool_pos_w)
                        tool_pos_w = tool_pos_w + math_utils.quat_apply(tool_quat_w, tool_off)
            except Exception:
                pass

            # Delivery-ready metrics: close-to-mouth at wp2 for a short hold (more discriminative than hard contact).
            # Use the command-term mouth waypoint anchor for consistency with the wp2 target.
            d_mouth = torch.linalg.vector_norm(tool_pos_w - mouth_pos_w, dim=-1)
            mouth_dist_min = torch.minimum(mouth_dist_min, torch.where(stage2_mask, d_mouth, mouth_dist_min))
            near = (d_mouth < float(delivery_ready_dist)) & stage2_mask
            delivery_ready_hold = torch.where(
                near, delivery_ready_hold + 1, torch.zeros_like(delivery_ready_hold, dtype=delivery_ready_hold.dtype)
            )
            delivery_ready_hit |= delivery_ready_hold >= int(delivery_ready_hold_steps)
            # Near-zone exposure time (seconds) at wp2.
            near_zone = (d_mouth < float(mouth_near_zone_dist)) & stage2_mask
            mouth_near_zone_time += near_zone.to(dtype=mouth_near_zone_time.dtype) * float(step_dt)

            # Out-of-bounds metric: spoon_tip position outside bowl<->mouth corridor.
            oob = torch.any((tool_pos_w < oob_lower) | (tool_pos_w > oob_upper), dim=-1)
            last_oob += oob.to(dtype=torch.long)

            if capture_enabled and (not cap_mouth) and bool((stage_now[0] == 2).item()):
                touched = False
                if contacteval_sensor is not None:
                    touched = bool(in_contact_mouth[0].item())
                else:
                    touched = float(d_mouth[0].item()) <= float(args.capture_mouth_dist_max)
                if touched:
                    _capture_rgb("03_spoon_touch_mouth")
                    cap_mouth = True

            with torch.no_grad():
                _, _, dones, extras = env.step(actions)

            # book-keeping (post-step; note: env may have auto-reset some envs)
            ep_steps += 1

            # Update success latch (one-step ahead of termination due to command-manager compute ordering).
            if isinstance(getattr(cmd_term, "metrics", None), dict) and "final_reached" in cmd_term.metrics:
                fr = cmd_term.metrics["final_reached"]
                if torch.is_tensor(fr):
                    success_hit |= fr > 0.5

            # Track particle ratio + safety metrics (if available).
            if isinstance(getattr(cmd_term, "metrics", None), dict):
                ratio = cmd_term.metrics.get("fsm_particle_ratio", None)
                if torch.is_tensor(ratio):
                    ratio_max = torch.maximum(ratio_max, ratio.to(dtype=ratio_max.dtype))
                oob = cmd_term.metrics.get("safety_oob_clamp", None)
                if torch.is_tensor(oob):
                    safety_oob_any |= oob > 0.5
                lin_scale = cmd_term.metrics.get("safety_lin_scale", None)
                if torch.is_tensor(lin_scale):
                    safety_lin_scale_min = torch.minimum(safety_lin_scale_min, lin_scale.to(dtype=safety_lin_scale_min.dtype))

            # Handle episode completions.
            if torch.any(dones):
                done_ids = torch.nonzero(dones).flatten().tolist()
                for env_id in done_ids:
                    steps = max(int(ep_steps[env_id].item()), 1)

                    # If scoop never ended, use last seen values.
                    if not bool(end_latched[env_id].item()):
                        end_in_spoon[env_id] = last_in_spoon[env_id]
                        end_outside[env_id] = last_outside[env_id]

                    y_max = float((max_in_spoon_scoop[env_id] / denom).item()) if denom > 0 else 0.0
                    y_end = float((end_in_spoon[env_id] / denom).item()) if denom > 0 else 0.0
                    y_wp2 = float((last_in_spoon[env_id] / denom).item()) if denom > 0 else 0.0
                    s_max = float((max_outside_scoop[env_id] / denom).item()) if denom > 0 else 0.0
                    s_end = float((end_outside[env_id] / denom).item()) if denom > 0 else 0.0
                    s_wp2 = float((last_outside[env_id] / denom).item()) if denom > 0 else 0.0
                    retention = (y_end / y_max) if y_max > 1.0e-6 else 0.0
                    contact_steps = int(last_contact[env_id].item())
                    contact_rate = float(contact_steps) / float(steps)
                    contact_events = int(last_contact_events[env_id].item())
                    contact_force_max = float(last_contact_force_max[env_id].item())
                    contact_force_rms = math.sqrt(float(last_contact_force_sq_sum[env_id].item()) / float(contact_steps)) if contact_steps > 0 else 0.0
                    oob_rate = float(last_oob[env_id].item()) / float(steps)

                    mouth_p95 = float(np.percentile(samples_mouth[env_id], 95.0)) if samples_mouth[env_id] else 0.0
                    face_p95 = float(np.percentile(samples_face[env_id], 95.0)) if samples_face[env_id] else 0.0
                    scoop_path_p95 = (
                        float(np.percentile(scoop_path_dist_samples[env_id], 95.0)) if scoop_path_dist_samples[env_id] else 0.0
                    )
                    dmin = float(mouth_dist_min[env_id].item())
                    if not math.isfinite(dmin):
                        dmin = float("nan")
                    scoop_steps = max(int(scoop_step_count[env_id].item()), 1)
                    path_dist_mean = float(scoop_path_dist_sum[env_id].item()) / float(scoop_steps)
                    progress_end = float(scoop_progress_last[env_id].item())
                    progress_max = float(scoop_progress_max[env_id].item())

                    result = {
                        "success": float(success_hit[env_id].item()),
                        "stage2_reached": float(stage2_reached[env_id].item()),
                        # Delivery definition (ContactEval): require a mouth-proxy touch at waypoint_idx==2.
                        "mouth_touched": float(event_count_mouth[env_id].item() > 0),
                        "delivery_success": float(bool(success_hit[env_id].item()) and (event_count_mouth[env_id].item() > 0)),
                        # Proximity-based delivery success (wp2 and close-to-mouth for a short hold).
                        "delivery_ready": float(delivery_ready_hit[env_id].item()),
                        "mouth_dist_min": float(dmin),
                        "mouth_near_zone_time": float(mouth_near_zone_time[env_id].item()),
                        "episode_steps": float(steps),
                        "advance_01_step": float(stage01_step[env_id].item()),
                        "advance_12_step": float(stage12_step[env_id].item()),
                        "particle_ratio_max": float(ratio_max[env_id].item()),
                        # scoop-aligned metrics
                        "scoop_yield_max": float(y_max),
                        "scoop_yield_end": float(y_end),
                        "retention_rate": float(retention),
                        "scoop_spill_max": float(s_max),
                        "scoop_spill_end": float(s_end),
                        "scoop_path_dist_mean": float(path_dist_mean),
                        "scoop_path_dist_p95": float(scoop_path_p95),
                        "scoop_progress_end": float(progress_end),
                        "scoop_progress_max": float(progress_max),
                        # feed-stage metrics (at final waypoint / wp2, since full pipeline terminates there)
                        "feed_yield_end": float(y_wp2),
                        "feed_spill_end": float(s_wp2),
                        # safety/feasibility rates
                        "bowl_contact_rate": float(contact_rate),
                        "bowl_contact_steps": float(contact_steps),
                        "bowl_contact_events": float(contact_events),
                        "bowl_contact_force_max": float(contact_force_max),
                        "bowl_contact_force_rms": float(contact_force_rms),
                        "oob_rate": float(oob_rate),
                        "safety_oob_any": float(safety_oob_any[env_id].item()),
                        "safety_lin_scale_min": float(safety_lin_scale_min[env_id].item()),
                        # mouth contact safety (ContactEval)
                        "mouth_collision_event_count": float(event_count_mouth[env_id].item()),
                        "mouth_contact_time": float(contact_time_mouth[env_id].item()),
                        "mouth_impulse": float(impulse_mouth[env_id].item()),
                        "mouth_F_max": float(force_max_mouth[env_id].item()),
                        "mouth_F_mean": _force_mean(force_sum_mouth[env_id], force_count_mouth[env_id]),
                        "mouth_F_rms": _force_rms(force_sumsq_mouth[env_id], force_count_mouth[env_id]),
                        "mouth_F_p95": float(mouth_p95),
                        # face contact safety (ContactEval)
                        "face_collision_event_count": float(event_count_face[env_id].item()),
                        "face_contact_time": float(contact_time_face[env_id].item()),
                        "face_impulse": float(impulse_face[env_id].item()),
                        "face_F_max": float(force_max_face[env_id].item()),
                        "face_F_mean": _force_mean(force_sum_face[env_id], force_count_face[env_id]),
                        "face_F_rms": _force_rms(force_sumsq_face[env_id], force_count_face[env_id]),
                        "face_F_p95": float(face_p95),
                    }
                    results.append(result)
                    if len(results) >= int(args.num_episodes):
                        break

                    # reset local accumulators for that env (env itself already reset internally)
                    ep_steps[env_id] = 0
                    success_hit[env_id] = False
                    stage2_reached[env_id] = False
                    stage01_step[env_id] = -1
                    stage12_step[env_id] = -1
                    ratio_max[env_id] = 0.0
                    safety_oob_any[env_id] = False
                    safety_lin_scale_min[env_id] = 1.0
                    max_in_spoon[env_id] = 0.0
                    max_outside[env_id] = 0.0
                    max_in_spoon_scoop[env_id] = 0.0
                    max_outside_scoop[env_id] = 0.0
                    last_in_spoon[env_id] = 0.0
                    last_outside[env_id] = 0.0
                    last_contact[env_id] = 0
                    last_contact_events[env_id] = 0
                    last_contact_force_max[env_id] = 0.0
                    last_contact_force_sq_sum[env_id] = 0.0
                    last_in_contact[env_id] = False
                    last_oob[env_id] = 0
                    end_in_spoon[env_id] = float("nan")
                    end_outside[env_id] = float("nan")
                    end_latched[env_id] = False
                    rim_hold[env_id] = 0
                    rim_ever_below[env_id] = False
                    scoop_step_count[env_id] = 0
                    scoop_path_dist_sum[env_id] = 0.0
                    scoop_progress_last[env_id] = 0.0
                    scoop_progress_max[env_id] = 0.0
                    scoop_path_dist_samples[env_id].clear()

                    contact_time_mouth[env_id] = 0.0
                    contact_time_face[env_id] = 0.0
                    impulse_mouth[env_id] = 0.0
                    impulse_face[env_id] = 0.0
                    event_count_mouth[env_id] = 0
                    event_count_face[env_id] = 0
                    prev_contact_mouth[env_id] = False
                    prev_contact_face[env_id] = False
                    force_sum_mouth[env_id] = 0.0
                    force_sumsq_mouth[env_id] = 0.0
                    force_count_mouth[env_id] = 0
                    force_max_mouth[env_id] = 0.0
                    force_sum_face[env_id] = 0.0
                    force_sumsq_face[env_id] = 0.0
                    force_count_face[env_id] = 0
                    force_max_face[env_id] = 0.0
                    samples_mouth[env_id].clear()
                    samples_face[env_id].clear()
                    delivery_ready_hit[env_id] = False
                    delivery_ready_hold[env_id] = 0
                    mouth_dist_min[env_id] = float("inf")
                    mouth_near_zone_time[env_id] = 0.0

    except KeyboardInterrupt:
        _eprint("[INFO] Stopped by user (KeyboardInterrupt).")
    finally:
        # write summary
        summary = {
            "baseline_name": "Park-style rule-based FSM baseline (implementation-aligned)",
            "paper_alias": "Park et al., RAS 2020",
            # Eval/config metadata (paper reproducibility)
            "food_particle_count": int(particle_count),
            "food_reward_norm_count": int(reward_norm_count),
            "food_spoon_count_mode": os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "").strip(),
            "food_cavity_sdf_path": os.getenv("RM65_FOOD_CAVITY_SDF_PATH", "").strip(),
            "yield_end_latch_mode": str(args.yield_end_latch_mode),
            "yield_end_rim_dz_min": float(args.yield_end_rim_dz_min),
            "yield_end_rim_hold_steps": int(args.yield_end_rim_hold_steps),
            "fsm_particle_ratio_threshold": float(particle_thr),
            "fsm_particle_ratio_threshold_end": float(particle_thr_end) if particle_thr_end is not None else None,
            "fsm_ratio_hold_steps": int(max(1, args.ratio_hold_steps)),
            "fsm_retain_hold_steps": int(max(1, args.retain_hold_steps)),
            "delivery_ready_dist": float(args.delivery_ready_dist),
            "delivery_ready_hold_steps": int(max(1, args.delivery_ready_hold_steps)),
            "scene_cfg": os.getenv("RM65_SCENE_CFG", "").strip(),
            "spoon_proxy_enable": os.getenv("RM65_SPOON_PARTICLE_PROXY_ENABLE", "").strip(),
            "spoon_proxy_mode": os.getenv("RM65_SPOON_PARTICLE_PROXY_MODE", "").strip(),
            "episodes": len(results),
            "success_rate": _summary([r["success"] for r in results]),
            "stage2_reached": _summary([r["stage2_reached"] for r in results]),
            "mouth_touch_rate": _summary([r["mouth_touched"] for r in results]),
            "delivery_success_rate": _summary([r["delivery_success"] for r in results]),
            "delivery_ready_rate": _summary([r["delivery_ready"] for r in results]),
            "mouth_dist_min": _summary_finite([r["mouth_dist_min"] for r in results]),
            "mouth_near_zone_time": _summary([r["mouth_near_zone_time"] for r in results]),
            "episode_steps": _summary([r["episode_steps"] for r in results]),
            "particle_ratio_max": _summary([r["particle_ratio_max"] for r in results]),
            "scoop_yield_max": _summary([r["scoop_yield_max"] for r in results]),
            "scoop_yield_end": _summary([r["scoop_yield_end"] for r in results]),
            "retention_rate": _summary([r["retention_rate"] for r in results]),
            "scoop_spill_max": _summary([r["scoop_spill_max"] for r in results]),
            "scoop_spill_end": _summary([r["scoop_spill_end"] for r in results]),
            "scoop_path_dist_mean": _summary([r["scoop_path_dist_mean"] for r in results]),
            "scoop_path_dist_p95": _summary([r["scoop_path_dist_p95"] for r in results]),
            "scoop_progress_end": _summary([r["scoop_progress_end"] for r in results]),
            "scoop_progress_max": _summary([r["scoop_progress_max"] for r in results]),
            "feed_yield_end": _summary([r["feed_yield_end"] for r in results]),
            "feed_spill_end": _summary([r["feed_spill_end"] for r in results]),
            "bowl_contact_rate": _summary([r["bowl_contact_rate"] for r in results]),
            "bowl_contact_steps": _summary([r["bowl_contact_steps"] for r in results]),
            "bowl_contact_events": _summary([r["bowl_contact_events"] for r in results]),
            "bowl_contact_force_max": _summary([r["bowl_contact_force_max"] for r in results]),
            "bowl_contact_force_rms": _summary([r["bowl_contact_force_rms"] for r in results]),
            "oob_rate": _summary([r["oob_rate"] for r in results]),
            "safety_oob_any": _summary([r["safety_oob_any"] for r in results]),
            "safety_lin_scale_min": _summary([r["safety_lin_scale_min"] for r in results]),
            "mouth_collision_event_count": _summary([r["mouth_collision_event_count"] for r in results]),
            "mouth_contact_time": _summary([r["mouth_contact_time"] for r in results]),
            "mouth_F_max": _summary([r["mouth_F_max"] for r in results]),
            "mouth_F_rms": _summary([r["mouth_F_rms"] for r in results]),
            "mouth_impulse": _summary([r["mouth_impulse"] for r in results]),
            "face_collision_event_count": _summary([r["face_collision_event_count"] for r in results]),
            "face_contact_time": _summary([r["face_contact_time"] for r in results]),
            "face_F_max": _summary([r["face_F_max"] for r in results]),
            "face_F_rms": _summary([r["face_F_rms"] for r in results]),
            "face_impulse": _summary([r["face_impulse"] for r in results]),
        }
        # Proximity-to-mouth rates derived from `mouth_dist_min` (more discriminative than hard contact).
        # Note: `mouth_dist_min` is only updated at waypoint_idx==2; if stage2 is never reached, this will be NaN
        # and the near_mouth_* rates will be 0.
        for thr in (0.12, 0.10, 0.08, 0.05, 0.03):
            key = f"near_mouth_rate_{thr:.2f}".replace(".", "p")
            hits = []
            for r in results:
                d = r.get("mouth_dist_min", float("nan"))
                try:
                    d = float(d)
                except Exception:
                    d = float("nan")
                hits.append(float((d == d) and (d <= float(thr))))
            summary[key] = _summary(hits)

        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
            _eprint(f"[INFO] Wrote metrics: {out_path}")
        else:
            _eprint(json.dumps(summary, indent=2))

        if args.keep_open and not args.headless:
            _eprint("[INFO] Keeping viewer open (Ctrl+C or close the window to exit).")
            try:
                while app.is_running():
                    app.update()
            except KeyboardInterrupt:
                pass

        env.close()
        app.close()


if __name__ == "__main__":
    main()
