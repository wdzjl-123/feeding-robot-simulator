#!/usr/bin/env python
"""
Baseline 2: Trajectory-improvement baseline (Rhodes & Veloso-style).

Idea:
  - Use the task's existing "demonstration" scoop trajectory (scoop_path_mode=semantic_v1)
    plus the built-in mouth waypoint.
  - Do *no PPO training*. Instead, run black-box search (CEM) to tune semantic trajectory
    parameters (entry/insert/lift heights, insert depth, sweep length, etc.).
  - Objective (default): +in_spoon_ratio_max - spill_ratio_max.

Example:
  ./isaaclab.sh -p traj_improve_isolated/scripts/baseline_rm65_feed_traj_improve.py \\
    --task Isaac-Feed-RM65-Waypoint-PPO-v0 \\
    --num-envs 1 --headless \\
    --search-iters 10 --population 8 \\
    --episodes-per-candidate 2 --final-episodes 50 \\
    --output /tmp/traj_improve_rhodes_veloso.json
"""

from __future__ import annotations

import argparse
import math
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure isolated + repo source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

# isolated additions
ISOLATED_PKGS = ("isaaclab_traj_improve",)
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
    parser = argparse.ArgumentParser(description="Trajectory-improvement baseline (RM65 feeding).")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--params-json",
        type=str,
        default=None,
        help=(
            "Optional JSON file to load semantic parameters before evaluation/search. "
            "Supports this script's outputs (best.params) or a flat {param: value} mapping."
        ),
    )

    # --- waypoint logic ---
    parser.add_argument(
        "--scoop-progress-threshold",
        type=float,
        default=None,
        help="Advance waypoint 1->2 once semantic scoop progress reaches this threshold (default: command cfg).",
    )
    parser.add_argument(
        "--scoop-progress-hold-steps",
        type=int,
        default=None,
        help="Require progress threshold for N consecutive steps before advancing (default: command cfg).",
    )
    parser.add_argument(
        "--scoop-force-advance-steps",
        type=int,
        default=None,
        help="Force waypoint 1->2 after N scoop steps (0 disables). Overrides the command cfg (default: cfg value).",
    )
    parser.add_argument(
        "--ti-scoop-phase-dist-max-m",
        type=float,
        default=0.10,
        help="Overrides RM65_SCOOP_PHASE_DIST_MAX_M (semantic progress update tube). Larger can reduce deadlocks.",
    )
    parser.add_argument(
        "--ti-scoop-phase-end-progress",
        type=float,
        default=None,
        help="Optional override for RM65_SCOOP_PHASE_END_PROGRESS (segment completion threshold).",
    )
    parser.add_argument(
        "--ti-scoop-tilt-lift-deg",
        type=float,
        default=None,
        help="Optional override for RM65_SCOOP_TILT_LIFT_DEG (retention tilt during lift).",
    )
    parser.add_argument(
        "--ti-auto-lift-rim-extra-m",
        type=float,
        default=None,
        help="Optional override for RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M (extra lift above rim gate).",
    )
    parser.add_argument(
        "--ti-particle-gate-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gate waypoint 1->2 on particle ratio once semantic progress is complete (closed-loop retention).",
    )
    parser.add_argument(
        "--ti-particle-threshold",
        type=float,
        default=0.08,
        help="Particle-in-spoon ratio threshold used by the Traj-Improve particle gate (ratio per N_norm).",
    )
    parser.add_argument(
        "--ti-particle-threshold-count",
        type=float,
        default=None,
        help=(
            "Alternative to --ti-particle-threshold: specify the threshold as an absolute particle count, then "
            "convert to a ratio using reward_norm_count (N_norm). This keeps the gate comparable when switching "
            "RM65_FOOD_REWARD_NORM_COUNT (e.g., denom=particle_count)."
        ),
    )
    parser.add_argument(
        "--ti-ratio-hold-steps",
        type=int,
        default=3,
        help="Require particle threshold for N consecutive steps before advancing (Traj-Improve particle gate).",
    )
    parser.add_argument(
        "--ti-retain-gate-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Additionally require being above the rim-gate (and particle threshold) before advancing to wp2.",
    )
    parser.add_argument(
        "--ti-retain-hold-steps",
        type=int,
        default=10,
        help="Require retain condition for N consecutive steps before advancing (Traj-Improve retain gate).",
    )
    parser.add_argument(
        "--ti-retry-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Retry semantic scoop (reset scoop progress/state while staying in wp1) when stuck.",
    )
    parser.add_argument(
        "--ti-retry-timeout-steps",
        type=int,
        default=150,
        help="Trigger a retry after N attempt steps in wp1 without satisfying gates.",
    )
    parser.add_argument(
        "--ti-retry-low-yield-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Retry when semantic progress is complete but particle gate is still not met (low-yield loop).",
    )
    parser.add_argument(
        "--ti-retry-low-yield-wait-steps",
        type=int,
        default=30,
        help="Wait N steps in 'progress done but low yield' before retrying (requires --ti-retry-low-yield-enable).",
    )
    parser.add_argument(
        "--ti-max-retries",
        type=int,
        default=2,
        help="Maximum retries per episode (0 disables retries).",
    )

    # --- search ---
    parser.add_argument("--search-iters", type=int, default=10, help="CEM iterations (0 = no search, eval only).")
    parser.add_argument("--population", type=int, default=8, help="Candidates per CEM iteration.")
    parser.add_argument("--elite-frac", type=float, default=0.25, help="Elite fraction for CEM update.")
    parser.add_argument("--episodes-per-candidate", type=int, default=2, help="Episodes to score a candidate.")
    parser.add_argument("--init-episodes", type=int, default=0, help="Optional episodes to report the initial demo.")
    parser.add_argument("--final-episodes", type=int, default=50, help="Episodes to evaluate the best params.")

    # --- objective ---
    parser.add_argument(
        "--objective",
        type=str,
        default="yield_end_plus_yield_max_minus_spill_end",
        choices=(
            "yield_max_minus_spill_max",
            "yield_end_minus_spill_max",
            "yield_end_minus_spill_end",
            "yield_end_plus_yield_max_minus_spill_end",
            "paper_scoop_success_yield_end",
            "paper_scoop_success_shaped",
        ),
        help="Objective computed per-episode and then averaged.",
    )
    parser.add_argument("--w-yield", type=float, default=1.0)
    parser.add_argument("--w-spill", type=float, default=1.0)
    parser.add_argument(
        "--w-progress",
        type=float,
        default=1.0,
        help="Weight on progress_end (only used by paper_scoop_success_shaped).",
    )
    parser.add_argument(
        "--w-path",
        type=float,
        default=1.0,
        help="Weight on path_dist_mean (only used by paper_scoop_success_shaped).",
    )
    parser.add_argument(
        "--success-bonus",
        type=float,
        default=10.0,
        help="Bonus for reaching final waypoint (encourages full pipeline wp2 success).",
    )
    parser.add_argument(
        "--scoop-success-bonus",
        type=float,
        default=10.0,
        help="Bonus for meeting the paper scoop-success predicate (used by paper_scoop_success_* objectives).",
    )
    parser.add_argument(
        "--paper-yield-end-thr",
        type=float,
        default=0.05,
        help="Paper scoop-success threshold for scoop_yield_end (ratio).",
    )
    parser.add_argument(
        "--paper-yield-end-thr-count",
        type=float,
        default=None,
        help=(
            "Alternative to --paper-yield-end-thr: specify the scoop-yield threshold as an absolute particle count, "
            "converted to a ratio using reward_norm_count (N_norm)."
        ),
    )
    parser.add_argument(
        "--paper-progress-end-thr",
        type=float,
        default=0.90,
        help="Paper scoop-success threshold for progress_end.",
    )
    parser.add_argument(
        "--paper-path-dist-mean-thr",
        type=float,
        default=0.10,
        help="Paper scoop-success threshold for path_dist_mean (m).",
    )

    # --- safety tools (hard constraints) ---
    parser.add_argument("--safety-enable", action="store_true", help="Enable near-mouth speed + corridor clamps.")
    parser.add_argument("--corridor-xy", type=float, default=0.25, help="Corridor XY margin (m).")
    parser.add_argument("--corridor-z", type=float, default=0.25, help="Corridor Z margin (m).")
    parser.add_argument("--mouth-near", type=float, default=0.12, help="Near-mouth distance threshold (m).")
    parser.add_argument("--mouth-vmax", type=float, default=0.08, help="Near-mouth max linear speed (m/s).")
    parser.add_argument("--mouth-wmax", type=float, default=2.0, help="Near-mouth max angular speed (rad/s).")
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

    parser.add_argument("--output", type=str, default=None, help="JSON output path.")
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
        "--save-every-iter",
        action="store_true",
        help="Write intermediate JSON output after each CEM iteration (useful to monitor long runs).",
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


def _safe_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


def _quat_slerp_batched(q1_wxyz: torch.Tensor, q2_wxyz: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Batched SLERP for quaternions in (w,x,y,z). tau can be scalar or (N,)."""
    assert isinstance(q1_wxyz, torch.Tensor)
    assert isinstance(q2_wxyz, torch.Tensor)
    if q1_wxyz.ndim != 2 or q2_wxyz.ndim != 2 or q1_wxyz.shape[-1] != 4 or q2_wxyz.shape[-1] != 4:
        raise ValueError(f"Expected (N,4) quats, got {tuple(q1_wxyz.shape)} and {tuple(q2_wxyz.shape)}")
    if torch.is_tensor(tau):
        tau_t = tau.to(device=q1_wxyz.device, dtype=q1_wxyz.dtype).flatten()
        if tau_t.numel() == 1:
            tau_t = tau_t.repeat(q1_wxyz.shape[0])
    else:
        tau_t = torch.full((q1_wxyz.shape[0],), float(tau), device=q1_wxyz.device, dtype=q1_wxyz.dtype)
    tau_t = torch.clamp(tau_t, 0.0, 1.0)

    # Ensure same hemisphere.
    d = torch.sum(q1_wxyz * q2_wxyz, dim=-1)
    q2 = torch.where(d.unsqueeze(-1) < 0.0, -q2_wxyz, q2_wxyz)
    d = torch.abs(d)

    eps = torch.finfo(q1_wxyz.dtype).eps * 4.0
    angle = torch.acos(torch.clamp(d, -1.0, 1.0))
    sin_angle = torch.sin(angle)
    small = (torch.abs(angle) < eps) | (torch.abs(sin_angle) < eps)
    isin = torch.where(small, torch.zeros_like(sin_angle), 1.0 / sin_angle)

    w1 = torch.sin((1.0 - tau_t) * angle) * isin
    w2 = torch.sin(tau_t * angle) * isin
    out = q1_wxyz * w1.unsqueeze(-1) + q2 * w2.unsqueeze(-1)

    # Fallback for tiny angles (avoid NaNs).
    out = torch.where(small.unsqueeze(-1), q1_wxyz, out)
    out = out / torch.linalg.norm(out, dim=-1, keepdim=True).clamp(min=1.0e-9)
    return out


def _apply_safety_filters(
    *,
    uenv,
    cmd_term,
    action_b: torch.Tensor,
    corridor_xy: float,
    corridor_z: float,
    mouth_near: float,
    mouth_vmax: float,
    mouth_wmax: float,
    dt: float,
):
    """Apply hard constraints to pose commands (in root frame). Returns (safe_action_b, metrics)."""
    import isaaclab.utils.math as math_utils

    device = uenv.device
    robot = uenv.scene["robot"]
    body_idx = int(cmd_term.body_idx)

    root_pos_w = robot.data.root_pos_w
    root_quat_w = robot.data.root_quat_w

    des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, action_b[:, :3])
    des_quat_w = math_utils.quat_mul(root_quat_w, action_b[:, 3:7])

    env_origins = uenv.scene.env_origins
    bowl_pos_w = env_origins + cmd_term._bowl_offset_w  # noqa: SLF001
    mouth_pos_w = env_origins + cmd_term._mouth_offset_w  # noqa: SLF001

    xy_m = torch.as_tensor(float(corridor_xy), device=device, dtype=des_pos_w.dtype)
    z_m = torch.as_tensor(float(corridor_z), device=device, dtype=des_pos_w.dtype)
    margin = torch.stack([xy_m, xy_m, z_m])
    lower = torch.minimum(bowl_pos_w, mouth_pos_w) - margin
    upper = torch.maximum(bowl_pos_w, mouth_pos_w) + margin
    pos_corr = torch.clamp(des_pos_w, min=lower, max=upper)
    oob = torch.any(torch.abs(pos_corr - des_pos_w) > 1.0e-6, dim=-1)

    curr_pos_w = robot.data.body_pos_w[:, body_idx]
    curr_quat_w = robot.data.body_quat_w[:, body_idx]
    dist_to_mouth = torch.linalg.norm(curr_pos_w - mouth_pos_w, dim=-1)
    near_mouth = (cmd_term.waypoint_idx >= cmd_term._last_wp) & (dist_to_mouth <= float(mouth_near))  # noqa: SLF001

    max_lin_step = max(0.0, float(mouth_vmax) * float(dt))
    max_ang_step = max(0.0, float(mouth_wmax) * float(dt))

    delta = pos_corr - curr_pos_w
    dist = torch.linalg.norm(delta, dim=-1).clamp(min=1.0e-9)
    lin_scale = torch.clamp(max_lin_step / dist, max=1.0)
    pos_limited = curr_pos_w + delta * lin_scale.unsqueeze(-1)

    # angular clamp via slerp
    q_err = math_utils.quat_mul(des_quat_w, math_utils.quat_conjugate(curr_quat_w))
    ang = 2.0 * torch.acos(torch.clamp(q_err[:, 0], -1.0, 1.0))
    ang_scale = torch.where(ang > 1.0e-6, torch.clamp(max_ang_step / ang, max=1.0), torch.ones_like(ang))
    quat_limited = _quat_slerp_batched(curr_quat_w, des_quat_w, tau=ang_scale)

    pos_safe = torch.where(near_mouth.unsqueeze(-1), pos_limited, pos_corr)
    quat_safe = torch.where(near_mouth.unsqueeze(-1), quat_limited, des_quat_w)
    lin_scale = torch.where(near_mouth, lin_scale, torch.ones_like(lin_scale))

    # back to root frame
    root_quat_conj = math_utils.quat_conjugate(root_quat_w)
    pos_b = math_utils.quat_apply(root_quat_conj, pos_safe - root_pos_w)
    quat_b = math_utils.quat_mul(root_quat_conj, quat_safe)
    safe = torch.cat([pos_b, quat_b], dim=-1)

    metrics = {
        "safety_near_mouth": near_mouth.to(dtype=torch.float32),
        "safety_lin_scale": lin_scale.to(dtype=torch.float32),
        "safety_oob_clamp": oob.to(dtype=torch.float32),
    }
    return safe, metrics


def _compute_candidate_score(
    *,
    objective: str,
    w_yield: float,
    w_spill: float,
    w_progress: float,
    w_path: float,
    scoop_success_bonus: float,
    success_bonus: float,
    scoop_yield_max: float,
    scoop_yield_end: float,
    spill_rate_max: float,
    spill_rate_end: float,
    success: float,
    path_dist_mean: float,
    progress_end: float,
    paper_yield_end_thr: float,
    paper_progress_end_thr: float,
    paper_path_dist_mean_thr: float,
):
    if objective == "yield_max_minus_spill_max":
        y = scoop_yield_max
        s = spill_rate_max
    elif objective == "yield_end_minus_spill_max":
        y = scoop_yield_end
        s = spill_rate_max
    elif objective == "yield_end_minus_spill_end":
        y = scoop_yield_end
        s = spill_rate_end
    elif objective == "yield_end_plus_yield_max_minus_spill_end":
        # Encourage aggressive scooping (yield_max) while still optimizing end-of-scoop retention (yield_end).
        y = scoop_yield_end + 0.5 * scoop_yield_max
        s = spill_rate_end
    elif objective == "paper_scoop_success_yield_end":
        paper_success = (
            (scoop_yield_end >= float(paper_yield_end_thr))
            and (progress_end >= float(paper_progress_end_thr))
            and (path_dist_mean <= float(paper_path_dist_mean_thr))
        )
        y = scoop_yield_end
        s = spill_rate_end
        return (
            float(scoop_success_bonus) * float(paper_success)
            + float(w_yield) * float(y)
            - float(w_spill) * float(s)
            + float(success_bonus) * float(success)
        )
    elif objective == "paper_scoop_success_shaped":
        paper_success = (
            (scoop_yield_end >= float(paper_yield_end_thr))
            and (progress_end >= float(paper_progress_end_thr))
            and (path_dist_mean <= float(paper_path_dist_mean_thr))
        )
        y = scoop_yield_end
        s = spill_rate_end
        return (
            float(scoop_success_bonus) * float(paper_success)
            + float(w_yield) * float(y)
            - float(w_spill) * float(s)
            + float(w_progress) * float(progress_end)
            - float(w_path) * float(path_dist_mean)
            + float(success_bonus) * float(success)
        )
    else:
        raise ValueError(f"Unknown objective: {objective}")
    return float(w_yield) * float(y) - float(w_spill) * float(s) + float(success_bonus) * float(success)


def _eval_params(
    *,
    env,
    uenv,
    cmd_term,
    params: dict[str, float],
    num_episodes: int,
    yield_end_latch_mode: str,
    yield_end_rim_dz_min: float,
    yield_end_rim_hold_steps: int,
    objective: str,
    w_yield: float,
    w_spill: float,
    w_progress: float,
    w_path: float,
    scoop_success_bonus: float,
    success_bonus: float,
    paper_yield_end_thr: float,
    paper_progress_end_thr: float,
    paper_path_dist_mean_thr: float,
    safety_enable: bool,
    safety_cfg: dict,
    contact_force_threshold: float,
    contacteval_force_min: float,
    delivery_ready_dist: float,
    mouth_near_zone_dist: float,
    delivery_ready_hold_steps: int,
):
    """Run episodes with given params and return (mean_score, summary, per_episode)."""
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles
    import isaaclab.utils.math as math_utils

    # Apply params (keep semantic_v1 enabled)
    if hasattr(cmd_term, "set_semantic_params"):
        cmd_term.set_semantic_params(**params)
    else:
        raise RuntimeError("Command term does not expose set_semantic_params(); wrong command term?")

    # Resolve particle metric denom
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

    # Per-env accumulators
    device = uenv.device
    num_envs = int(env.num_envs)
    robot = uenv.scene["robot"]
    body_idx = int(cmd_term.body_idx)
    contact_sensor = uenv.scene.sensors.get("spoon_tip_bowl_contact", None)
    contacteval_sensor = uenv.scene.sensors.get("spoon_tip_contact", None)
    contacteval_face_sensor = uenv.scene.sensors.get("spoon_tip_face_contact", None)
    step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    scoop_step_count = torch.zeros(num_envs, device=device, dtype=torch.long)

    sum_path_dist = torch.zeros(num_envs, device=device)
    sum_progress = torch.zeros(num_envs, device=device)
    progress_last = torch.zeros(num_envs, device=device)
    progress_max = torch.zeros(num_envs, device=device)
    path_dist_samples: list[list[float]] = [[] for _ in range(num_envs)]
    sum_pos_err = torch.zeros(num_envs, device=device)
    sum_ori_err = torch.zeros(num_envs, device=device)
    sum_yaw_err = torch.zeros(num_envs, device=device)

    max_in_spoon = torch.zeros(num_envs, device=device)
    max_outside = torch.zeros(num_envs, device=device)
    max_in_spoon_scoop = torch.zeros(num_envs, device=device)
    max_outside_scoop = torch.zeros(num_envs, device=device)
    last_in_spoon = torch.zeros(num_envs, device=device)
    last_outside = torch.zeros(num_envs, device=device)
    contact_steps = torch.zeros(num_envs, device=device, dtype=torch.long)
    contact_events = torch.zeros(num_envs, device=device, dtype=torch.long)
    contact_force_max = torch.zeros(num_envs, device=device)
    contact_force_sq_sum = torch.zeros(num_envs, device=device)
    prev_in_contact = torch.zeros(num_envs, device=device, dtype=torch.bool)
    oob_steps = torch.zeros(num_envs, device=device, dtype=torch.long)
    end_in_spoon = torch.full((num_envs,), float("nan"), device=device)
    end_outside = torch.full((num_envs,), float("nan"), device=device)
    end_latched = torch.zeros(num_envs, device=device, dtype=torch.bool)
    rim_hold = torch.zeros(num_envs, device=device, dtype=torch.long)
    rim_ever_below = torch.zeros(num_envs, device=device, dtype=torch.bool)

    prev_stage = cmd_term.waypoint_idx.clone()
    stage01_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    stage12_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
    stage2_reached = torch.zeros(num_envs, device=device, dtype=torch.bool)
    success_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)

    safety_oob_any = torch.zeros(num_envs, device=device, dtype=torch.bool)
    safety_lin_scale_min = torch.ones(num_envs, device=device)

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
    delivery_ready_dist = float(delivery_ready_dist)
    mouth_near_zone_dist = float(mouth_near_zone_dist)
    delivery_ready_hold_steps = int(max(1, delivery_ready_hold_steps))
    delivery_ready_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)
    delivery_ready_hold = torch.zeros(num_envs, device=device, dtype=torch.long)
    mouth_dist_min = torch.full((num_envs,), float("inf"), device=device)
    mouth_near_zone_time = torch.zeros(num_envs, device=device)

    per_episode: list[dict[str, float]] = []

    env.reset()
    prev_stage = cmd_term.waypoint_idx.clone()

    # step_dt from env (used for safety clamps)
    step_dt = float(getattr(uenv, "step_dt", 0.0))
    if step_dt <= 0:
        step_dt = float(getattr(uenv.cfg.sim, "dt", 1.0 / 60.0)) * float(getattr(uenv.cfg, "decimation", 1))
    f_min = float(contacteval_force_min)

    # corridor bounds for OOB checks (tool position outside bowl<->mouth corridor)
    env_origins = uenv.scene.env_origins
    bowl_pos_w = env_origins + cmd_term._bowl_offset_w  # noqa: SLF001
    mouth_pos_w = env_origins + cmd_term._mouth_offset_w  # noqa: SLF001
    xy_m = torch.as_tensor(float(safety_cfg["corridor_xy"]), device=device)
    z_m = torch.as_tensor(float(safety_cfg["corridor_z"]), device=device)
    margin = torch.stack([xy_m, xy_m, z_m])
    oob_lower = torch.minimum(bowl_pos_w, mouth_pos_w) - margin
    oob_upper = torch.maximum(bowl_pos_w, mouth_pos_w) + margin

    # ContactEval mouth proxy (if present); fallback to the mouth waypoint anchor otherwise.
    mouth_proxy = None
    try:
        mouth_proxy = uenv.scene["mouth_proxy"]
    except Exception:
        mouth_proxy = None

    while len(per_episode) < int(num_episodes):
        stage_now = cmd_term.waypoint_idx.clone()
        prev_stage_now = prev_stage.clone()
        stage2_mask = stage_now == 2
        stage2_reached |= stage2_mask

        # ---- pre-step sampling (state at time t) ----
        metrics = getattr(cmd_term, "metrics", None)
        scoop_mask = stage_now == 1
        if isinstance(metrics, dict):
            if "scoop_path_dist" in metrics:
                path = _safe_tensor(metrics["scoop_path_dist"], device)
                sum_path_dist += path * scoop_mask.float()
                if torch.any(scoop_mask):
                    for env_id in torch.nonzero(scoop_mask).flatten().tolist():
                        path_dist_samples[env_id].append(float(path[env_id].item()))
            if "scoop_progress" in metrics:
                prog = _safe_tensor(metrics["scoop_progress"], device)
                sum_progress += prog * scoop_mask.float()
                progress_last = torch.where(scoop_mask, prog, progress_last)
                progress_max = torch.where(scoop_mask, torch.maximum(progress_max, prog), progress_max)
            if "position_error" in metrics:
                sum_pos_err += _safe_tensor(metrics["position_error"], device) * scoop_mask.float()
            if "orientation_error" in metrics:
                sum_ori_err += _safe_tensor(metrics["orientation_error"], device) * scoop_mask.float()
            if "tool_yaw_err" in metrics:
                sum_yaw_err += _safe_tensor(metrics["tool_yaw_err"], device) * scoop_mask.float()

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
            if torch.any(scoop_mask):
                max_in_spoon_scoop = torch.where(
                    scoop_mask, torch.maximum(max_in_spoon_scoop, in_spoon), max_in_spoon_scoop
                )
                max_outside_scoop = torch.where(
                    scoop_mask, torch.maximum(max_outside_scoop, outside), max_outside_scoop
                )
            last_in_spoon = in_spoon
            last_outside = outside

        # Stage entry bookkeeping (use pre-step stage to align with pre-step particle sampling).
        entered01 = (prev_stage_now == 0) & (stage_now == 1) & (stage01_step < 0)
        if torch.any(entered01):
            stage01_step = torch.where(entered01, step_count, stage01_step)

        # --- scoop_yield_end latch ---
        # Particle counts are sampled pre-step, so we latch using last_in_spoon/last_outside here.
        #
        # We always record the wp1->wp2 step index for debugging, but allow different definitions for when we
        # latch end-of-scoop particle counts (y_end).
        entered12 = (prev_stage_now == 1) & (stage_now == 2) & (stage12_step < 0)
        if torch.any(entered12):
            stage12_step = torch.where(entered12, step_count, stage12_step)
            if yield_end_latch_mode == "stage12":
                # Legacy: latch end-of-scoop at the moment we advance to wp2.
                latch12 = entered12 & ~end_latched
                if torch.any(latch12):
                    end_in_spoon = torch.where(latch12, last_in_spoon, end_in_spoon)
                    end_outside = torch.where(latch12, last_outside, end_outside)
                    end_latched |= latch12

        if yield_end_latch_mode == "rim_settle":
            dz_gate = None
            if isinstance(getattr(cmd_term, "metrics", None), dict):
                dz_gate = cmd_term.metrics.get("tool_z_minus_rim_gate", None)
            if torch.is_tensor(dz_gate):
                # Avoid latching while still at wp0 (tool starts above rim). Only allow once the scoop stage
                # has been entered at least once *and* the tool has gone below the rim gate at least once.
                scoop_started = stage01_step >= 0
                dz_gate_f = dz_gate.to(dtype=torch.float32)
                rim_ever_below |= scoop_started & (dz_gate_f <= 0.0)
                above_rim = dz_gate_f > float(yield_end_rim_dz_min)
                hold_mask = scoop_started & rim_ever_below & above_rim
                hold_next = torch.where(hold_mask, rim_hold + 1, torch.zeros_like(rim_hold))
                rim_hold = hold_next
                reached = hold_mask & (hold_next >= int(max(1, yield_end_rim_hold_steps)))
                latch = reached & ~end_latched
                if torch.any(latch):
                    end_in_spoon = torch.where(latch, last_in_spoon, end_in_spoon)
                    end_outside = torch.where(latch, last_outside, end_outside)
                    end_latched |= latch

        # Update prev stage after all pre-step bookkeeping.
        prev_stage = stage_now.clone()

        # ---- pre-step contact + OOB sampling (state at time t) ----
        if contact_sensor is not None and contact_sensor.data.force_matrix_w is not None:
            f = contact_sensor.data.force_matrix_w
            f_norm = torch.linalg.norm(f, dim=-1).squeeze(-1).squeeze(-1)
            in_contact = f_norm > float(contact_force_threshold)
            contact_steps += in_contact.to(dtype=torch.long)
            contact_events += (in_contact & ~prev_in_contact).to(dtype=torch.long)
            contact_force_max = torch.maximum(contact_force_max, f_norm.to(dtype=contact_force_max.dtype))
            contact_force_sq_sum += (f_norm * f_norm) * in_contact.to(dtype=contact_force_sq_sum.dtype)
            prev_in_contact = in_contact

        # Mouth/face contact safety metrics (ContactEval sensor; filtered to proxies).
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
            in_contact_mouth = (f_mouth > float(f_min)) & stage2_mask
            in_contact_face = (f_face > float(f_min)) & stage2_mask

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
        tool_pos_w = robot.data.body_pos_w[:, body_idx]
        tool_quat_w = robot.data.body_quat_w[:, body_idx]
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
        near_zone = (d_mouth < float(mouth_near_zone_dist)) & stage2_mask
        mouth_near_zone_time += near_zone.to(dtype=mouth_near_zone_time.dtype) * float(step_dt)

        oob = torch.any((tool_pos_w < oob_lower) | (tool_pos_w > oob_upper), dim=-1)
        oob_steps += oob.to(dtype=torch.long)

        step_count += 1
        scoop_step_count += scoop_mask.to(dtype=torch.long)

        # ---- action ----
        actions = cmd_term.command.clone()
        if safety_enable:
            actions, sm = _apply_safety_filters(
                uenv=uenv,
                cmd_term=cmd_term,
                action_b=actions,
                corridor_xy=float(safety_cfg["corridor_xy"]),
                corridor_z=float(safety_cfg["corridor_z"]),
                mouth_near=float(safety_cfg["mouth_near"]),
                mouth_vmax=float(safety_cfg["mouth_vmax"]),
                mouth_wmax=float(safety_cfg["mouth_wmax"]),
                dt=float(step_dt),
            )
            safety_oob_any |= sm["safety_oob_clamp"] > 0.5
            safety_lin_scale_min = torch.minimum(safety_lin_scale_min, sm["safety_lin_scale"])

        with torch.no_grad():
            _, _, dones, _ = env.step(actions)

        # latch success (one-step ahead of termination due to manager compute ordering)
        if isinstance(getattr(cmd_term, "metrics", None), dict) and "final_reached" in cmd_term.metrics:
            fr = cmd_term.metrics["final_reached"]
            if torch.is_tensor(fr):
                success_hit |= fr > 0.5

        # Handle episode completions.
        if torch.any(dones):
            done_ids = torch.nonzero(dones).flatten().tolist()
            for env_id in done_ids:
                steps = max(int(step_count[env_id].item()), 1)
                scoop_steps = max(int(scoop_step_count[env_id].item()), 1)

                # if scoop never ended, use last seen values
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
                success = float(success_hit[env_id].item())
                contact_steps_i = int(contact_steps[env_id].item())
                contact_rate = float(contact_steps_i) / float(steps)
                contact_events_i = int(contact_events[env_id].item())
                contact_force_max_i = float(contact_force_max[env_id].item())
                contact_force_rms_i = (
                    math.sqrt(float(contact_force_sq_sum[env_id].item()) / float(contact_steps_i))
                    if contact_steps_i > 0
                    else 0.0
                )
                oob_rate = float(oob_steps[env_id].item()) / float(steps)

                mouth_p95 = float(np.percentile(samples_mouth[env_id], 95.0)) if samples_mouth[env_id] else 0.0
                face_p95 = float(np.percentile(samples_face[env_id], 95.0)) if samples_face[env_id] else 0.0
                path_p95 = float(np.percentile(path_dist_samples[env_id], 95.0)) if path_dist_samples[env_id] else 0.0
                dmin = float(mouth_dist_min[env_id].item())
                if not math.isfinite(dmin):
                    dmin = float("nan")

                path_mean = float(sum_path_dist[env_id].item()) / scoop_steps
                progress_end = float(progress_last[env_id].item())
                score = _compute_candidate_score(
                    objective=objective,
                    w_yield=w_yield,
                    w_spill=w_spill,
                    w_progress=w_progress,
                    w_path=w_path,
                    scoop_success_bonus=scoop_success_bonus,
                    success_bonus=success_bonus,
                    scoop_yield_max=y_max,
                    scoop_yield_end=y_end,
                    spill_rate_max=s_max,
                    spill_rate_end=s_end,
                    success=success,
                    path_dist_mean=path_mean,
                    progress_end=progress_end,
                    paper_yield_end_thr=paper_yield_end_thr,
                    paper_progress_end_thr=paper_progress_end_thr,
                    paper_path_dist_mean_thr=paper_path_dist_mean_thr,
                )

                result = {
                    "score": float(score),
                    "success": float(success),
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
                    # scoop-aligned metrics (matching scripts/eval_feed_rm65_scoop_metrics.py keys)
                    "scoop_yield_max": float(y_max),
                    "scoop_yield_end": float(y_end),
                    "retention_rate": float(retention),
                    "scoop_spill_max": float(s_max),
                    "scoop_spill_end": float(s_end),
                    # feed-stage metrics (at episode end; in full pipeline, this corresponds to reaching wp2)
                    "feed_yield_end": float(y_wp2),
                    "feed_spill_end": float(s_wp2),
                    # safety/feasibility rates
                    "bowl_contact_rate": float(contact_rate),
                    "bowl_contact_steps": float(contact_steps_i),
                    "bowl_contact_events": float(contact_events_i),
                    "bowl_contact_force_max": float(contact_force_max_i),
                    "bowl_contact_force_rms": float(contact_force_rms_i),
                    "oob_rate": float(oob_rate),
                    "path_dist_mean": float(path_mean),
                    "path_dist_p95": float(path_p95),
                    "progress_mean": float(sum_progress[env_id].item()) / scoop_steps,
                    "progress_end": float(progress_end),
                    "progress_max": float(progress_max[env_id].item()),
                    "pos_err_mean": float(sum_pos_err[env_id].item()) / scoop_steps,
                    "ori_err_mean": float(sum_ori_err[env_id].item()) / scoop_steps,
                    "yaw_err_mean": float(sum_yaw_err[env_id].item()) / scoop_steps,
                    # safety metrics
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
                per_episode.append(result)
                if len(per_episode) >= int(num_episodes):
                    break

                # reset per-env accumulators (env itself already reset internally)
                step_count[env_id] = 0
                scoop_step_count[env_id] = 0
                sum_path_dist[env_id] = 0.0
                sum_progress[env_id] = 0.0
                progress_last[env_id] = 0.0
                progress_max[env_id] = 0.0
                path_dist_samples[env_id].clear()
                sum_pos_err[env_id] = 0.0
                sum_ori_err[env_id] = 0.0
                sum_yaw_err[env_id] = 0.0
                max_in_spoon[env_id] = 0.0
                max_outside[env_id] = 0.0
                max_in_spoon_scoop[env_id] = 0.0
                max_outside_scoop[env_id] = 0.0
                last_in_spoon[env_id] = 0.0
                last_outside[env_id] = 0.0
                contact_steps[env_id] = 0
                contact_events[env_id] = 0
                contact_force_max[env_id] = 0.0
                contact_force_sq_sum[env_id] = 0.0
                prev_in_contact[env_id] = False
                oob_steps[env_id] = 0
                end_in_spoon[env_id] = float("nan")
                end_outside[env_id] = float("nan")
                end_latched[env_id] = False
                rim_hold[env_id] = 0
                rim_ever_below[env_id] = False
                stage01_step[env_id] = -1
                stage12_step[env_id] = -1
                stage2_reached[env_id] = False
                success_hit[env_id] = False
                safety_oob_any[env_id] = False
                safety_lin_scale_min[env_id] = 1.0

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

    scores = [float(r["score"]) for r in per_episode]
    summary = {
        # Eval/config metadata (paper reproducibility)
        "food_particle_count": int(particle_count),
        "food_reward_norm_count": int(reward_norm_count),
        "food_spoon_count_mode": os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "").strip(),
        "food_cavity_sdf_path": os.getenv("RM65_FOOD_CAVITY_SDF_PATH", "").strip(),
        "yield_end_latch_mode": str(yield_end_latch_mode),
        "yield_end_rim_dz_min": float(yield_end_rim_dz_min),
        "yield_end_rim_hold_steps": int(yield_end_rim_hold_steps),
        "episodes": len(per_episode),
        "score": _summary(scores),
        "success_rate": _summary([r["success"] for r in per_episode]),
        "stage2_reached": _summary([r["stage2_reached"] for r in per_episode]),
        "mouth_touch_rate": _summary([r["mouth_touched"] for r in per_episode]),
        "delivery_success_rate": _summary([r["delivery_success"] for r in per_episode]),
        "delivery_ready_rate": _summary([r["delivery_ready"] for r in per_episode]),
        "mouth_dist_min": _summary_finite([r["mouth_dist_min"] for r in per_episode]),
        "mouth_near_zone_time": _summary([r["mouth_near_zone_time"] for r in per_episode]),
        "scoop_yield_max": _summary([r["scoop_yield_max"] for r in per_episode]),
        "scoop_yield_end": _summary([r["scoop_yield_end"] for r in per_episode]),
        "retention_rate": _summary([r["retention_rate"] for r in per_episode]),
        "scoop_spill_max": _summary([r["scoop_spill_max"] for r in per_episode]),
        "scoop_spill_end": _summary([r["scoop_spill_end"] for r in per_episode]),
        "feed_yield_end": _summary([r["feed_yield_end"] for r in per_episode]),
        "feed_spill_end": _summary([r["feed_spill_end"] for r in per_episode]),
        "bowl_contact_rate": _summary([r["bowl_contact_rate"] for r in per_episode]),
        "bowl_contact_steps": _summary([r["bowl_contact_steps"] for r in per_episode]),
        "bowl_contact_events": _summary([r["bowl_contact_events"] for r in per_episode]),
        "bowl_contact_force_max": _summary([r["bowl_contact_force_max"] for r in per_episode]),
        "bowl_contact_force_rms": _summary([r["bowl_contact_force_rms"] for r in per_episode]),
        "oob_rate": _summary([r["oob_rate"] for r in per_episode]),
        "path_dist_mean": _summary([r["path_dist_mean"] for r in per_episode]),
        "path_dist_p95": _summary([r["path_dist_p95"] for r in per_episode]),
        "progress_mean": _summary([r["progress_mean"] for r in per_episode]),
        "progress_end": _summary([r["progress_end"] for r in per_episode]),
        "progress_max": _summary([r["progress_max"] for r in per_episode]),
        "pos_err_mean": _summary([r["pos_err_mean"] for r in per_episode]),
        "ori_err_mean": _summary([r["ori_err_mean"] for r in per_episode]),
        "yaw_err_mean": _summary([r["yaw_err_mean"] for r in per_episode]),
        "episode_steps": _summary([r["episode_steps"] for r in per_episode]),
        "safety_oob_any": _summary([r["safety_oob_any"] for r in per_episode]),
        "safety_lin_scale_min": _summary([r["safety_lin_scale_min"] for r in per_episode]),
        "mouth_collision_event_count": _summary([r["mouth_collision_event_count"] for r in per_episode]),
        "mouth_contact_time": _summary([r["mouth_contact_time"] for r in per_episode]),
        "mouth_F_max": _summary([r["mouth_F_max"] for r in per_episode]),
        "mouth_F_rms": _summary([r["mouth_F_rms"] for r in per_episode]),
        "mouth_impulse": _summary([r["mouth_impulse"] for r in per_episode]),
        "face_collision_event_count": _summary([r["face_collision_event_count"] for r in per_episode]),
        "face_contact_time": _summary([r["face_contact_time"] for r in per_episode]),
        "face_F_max": _summary([r["face_F_max"] for r in per_episode]),
        "face_F_rms": _summary([r["face_F_rms"] for r in per_episode]),
        "face_impulse": _summary([r["face_impulse"] for r in per_episode]),
    }
    # Proximity-to-mouth rates derived from `mouth_dist_min` (more discriminative than hard contact).
    # Note: `mouth_dist_min` is only updated at waypoint_idx==2; if stage2 is never reached, this will be NaN
    # and the near_mouth_* rates will be 0.
    for thr in (0.12, 0.10, 0.08, 0.05, 0.03):
        key = f"near_mouth_rate_{thr:.2f}".replace(".", "p")
        hits = []
        for r in per_episode:
            d = r.get("mouth_dist_min", float("nan"))
            try:
                d = float(d)
            except Exception:
                d = float("nan")
            hits.append(float((d == d) and (d <= float(thr))))
        summary[key] = _summary(hits)
    mean_score = float(summary["score"]["mean"])
    return mean_score, summary, per_episode


def main() -> None:
    args = parse_args()

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    mouth_near_zone_dist = float(args.mouth_near_zone_dist) if args.mouth_near_zone_dist is not None else float(args.delivery_ready_dist)

    # Ensure we run the *full* 3-waypoint task (not scoop-only lock).
    os.environ["RM65_FORCE_LOCK_WAYPOINT"] = "0"
    os.environ.setdefault("RM65_LOCK_WAYPOINT_IDX", "")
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
    # Trajectory-improvement baseline tunes semantic parameters directly; disable auto-calibration (which would
    # overwrite entry/insert/lift parameters based on particle stats and confound the search).
    os.environ["RM65_SCOOP_AUTO_CALIBRATE"] = "0"
    # Root-fix: under ContactEval (extra spoon_tip collision geometry), semantic sweep progress can stall when
    # the Z-alignment gate or segment distance gate is too strict. Loosen these defaults for the black-box search.
    os.environ["RM65_SCOOP_SWEEP_Z_GATE_M"] = "0"
    os.environ["RM65_SCOOP_PHASE_DIST_MAX_M"] = str(float(args.ti_scoop_phase_dist_max_m))
    if args.ti_scoop_phase_end_progress is not None:
        os.environ["RM65_SCOOP_PHASE_END_PROGRESS"] = str(float(args.ti_scoop_phase_end_progress))
    if args.ti_scoop_tilt_lift_deg is not None:
        os.environ["RM65_SCOOP_TILT_LIFT_DEG"] = str(float(args.ti_scoop_tilt_lift_deg))
    if args.ti_auto_lift_rim_extra_m is not None:
        os.environ["RM65_SCOOP_AUTO_LIFT_RIM_EXTRA_M"] = str(float(args.ti_auto_lift_rim_extra_m))
    # More deadlock escapes for the progress-gated waypoint 1->2 transition.
    # - Use pure path-following (no far-field blend) so semantic progress advances deterministically.
    # - Keep path lead gated in near-field to avoid prematurely commanding the insert segment (can stall progress).
    # - Disable insert-depth Z gate (often fails under contacts/IK) so phase0 can progress.
    # - Add mild phase timeouts so progress cannot stall forever (keeps the baseline evaluable).
    os.environ["RM65_SCOOP_COMMAND_MODE"] = "path"
    os.environ["RM65_SCOOP_LEAD_NEARFIELD_ONLY"] = "1"
    os.environ["RM65_SCOOP_INSERT_Z_TOL_M"] = "0.0"
    os.environ["RM65_SCOOP_PHASE1_TIMEOUT_STEPS"] = "150"
    os.environ["RM65_SCOOP_PHASE1_TIMEOUT_MIN_PROGRESS"] = "0.30"
    os.environ["RM65_SCOOP_PHASE2_TIMEOUT_STEPS"] = "150"
    os.environ["RM65_SCOOP_PHASE2_TIMEOUT_MIN_PROGRESS"] = "0.30"

    # Default output
    if args.output is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.output = f"/tmp/traj_improve_rhodes_veloso_{ts}.json"

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from isaaclab_traj_improve.commands.traj_improve_waypoint_pose_command import TrajImprovWaypointPoseCommandCfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    # Ensure determinism for evaluation (best-effort).
    try:
        env_cfg.seed = int(args.seed)
    except Exception:
        pass

    particle_count = int(getattr(env_cfg, "_food_particle_count", 0))
    reward_norm_count = int(getattr(env_cfg, "_food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = int(max(particle_count, 1))

    ti_particle_threshold = float(args.ti_particle_threshold)
    if args.ti_particle_threshold_count is not None:
        ti_particle_threshold = float(args.ti_particle_threshold_count) / float(max(reward_norm_count, 1))

    paper_yield_end_thr = float(args.paper_yield_end_thr)
    if args.paper_yield_end_thr_count is not None:
        paper_yield_end_thr = float(args.paper_yield_end_thr_count) / float(max(reward_norm_count, 1))

    # Low-level control: pose tracking via Differential IK (no RL policy).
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

    # Swap command term to trajectory-improvement variant (reuse existing waypoint parameters).
    base_cmd_cfg = env_cfg.commands.ee_pose
    cfg_kwargs = dict(getattr(base_cmd_cfg, "__dict__", {}))
    cfg_kwargs.pop("class_type", None)
    cmd_cfg = TrajImprovWaypointPoseCommandCfg(**cfg_kwargs)
    if args.scoop_progress_threshold is not None:
        cmd_cfg.scoop_progress_threshold = float(args.scoop_progress_threshold)
    if args.scoop_progress_hold_steps is not None:
        cmd_cfg.scoop_progress_hold_steps = int(max(1, args.scoop_progress_hold_steps))
    if args.scoop_force_advance_steps is not None:
        cmd_cfg.scoop_force_advance_steps = int(max(0, args.scoop_force_advance_steps))
    cmd_cfg.fsm_particle_gate_enable = bool(args.ti_particle_gate_enable)
    cmd_cfg.fsm_particle_ratio_threshold = float(ti_particle_threshold)
    cmd_cfg.fsm_ratio_hold_steps = int(max(1, args.ti_ratio_hold_steps))
    cmd_cfg.fsm_retain_gate_enable = bool(args.ti_retain_gate_enable)
    cmd_cfg.fsm_retain_hold_steps = int(max(1, args.ti_retain_hold_steps))
    cmd_cfg.scoop_retry_enable = bool(args.ti_retry_enable)
    cmd_cfg.scoop_retry_timeout_steps = int(max(0, args.ti_retry_timeout_steps))
    cmd_cfg.scoop_max_retries = int(max(0, args.ti_max_retries))
    cmd_cfg.scoop_retry_on_low_yield_enable = bool(args.ti_retry_low_yield_enable)
    cmd_cfg.scoop_retry_low_yield_wait_steps = int(max(1, args.ti_retry_low_yield_wait_steps))
    cmd_cfg.lock_waypoint_idx = None
    cmd_cfg.scoop_path_enable = True
    cmd_cfg.scoop_path_mode = "semantic_v1"
    env_cfg.commands.ee_pose = cmd_cfg

    # Enable contact reporting and add a filtered contact sensor (spoon_tip <-> bowl).
    env_cfg.scene.robot.spawn.activate_contact_sensors = True
    env_cfg.scene.spoon_tip_bowl_contact = ContactSensorCfg(
        # Use regex to be robust to USD root prim naming.
        prim_path="{ENV_REGEX_NS}/Robot/.*spoon_tip.*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Bowl"],
    )

    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    uenv = env.unwrapped
    cmd_term = uenv.command_manager.get_term("ee_pose")

    # Initial semantic params (from cfg defaults)
    if not hasattr(cmd_term, "get_semantic_params"):
        raise RuntimeError("Command term does not expose get_semantic_params(); wrong command term?")
    init_params = cmd_term.get_semantic_params()

    param_names = [
        "scoop_sem_entry_height",
        "scoop_sem_insert_depth",
        "scoop_sem_sweep_length",
        "scoop_sem_lift_height",
        "scoop_sem_entry_back",
        "scoop_sem_exit_back",
        "scoop_path_lead",
    ]

    # Optionally override semantic params from a previous run (useful to skip the expensive CEM search
    # when you just want to re-evaluate under updated metrics).
    params_json_path = None
    if args.params_json:
        params_json_path = Path(args.params_json)
        if not params_json_path.exists():
            raise FileNotFoundError(f"--params-json not found: {params_json_path}")
        try:
            payload = json.loads(params_json_path.read_text())
        except Exception as exc:
            raise RuntimeError(f"Failed to read --params-json: {params_json_path}") from exc

        loaded = None
        if isinstance(payload, dict):
            best = payload.get("best")
            if isinstance(best, dict) and isinstance(best.get("params"), dict):
                loaded = best.get("params")
            elif isinstance(payload.get("params"), dict):
                loaded = payload.get("params")
            else:
                loaded = payload
        if not isinstance(loaded, dict):
            raise ValueError(f"--params-json does not contain a dict of parameters: {params_json_path}")

        used = 0
        for name in param_names:
            if name in loaded:
                try:
                    init_params[name] = float(loaded[name])
                    used += 1
                except Exception:
                    continue
        if used <= 0:
            raise ValueError(
                f"--params-json did not provide any of the expected keys: {param_names} (file: {params_json_path})"
            )
        print(f"[INFO] Loaded semantic params from: {params_json_path} (keys_used={used}/{len(param_names)})", flush=True)

    # Bounds (meters; lead is unitless fraction)
    # NOTE: Slightly widened vs. the original conservative ranges to allow stronger scoops under cavity_sdf counting.
    bounds = {
        "scoop_sem_entry_height": (0.02, 0.13),
        "scoop_sem_insert_depth": (0.01, 0.10),
        "scoop_sem_sweep_length": (0.03, 0.20),
        "scoop_sem_lift_height": (0.02, 0.16),
        "scoop_sem_entry_back": (0.00, 0.15),
        "scoop_sem_exit_back": (0.00, 0.15),
        "scoop_path_lead": (0.00, 0.60),
    }

    bmin = np.array([bounds[n][0] for n in param_names], dtype=np.float64)
    bmax = np.array([bounds[n][1] for n in param_names], dtype=np.float64)
    mean = np.array([float(init_params[n]) for n in param_names], dtype=np.float64)
    mean = np.clip(mean, bmin, bmax)

    # Initial std: 15% of range, with a small floor.
    std = 0.15 * (bmax - bmin)
    std = np.maximum(std, 0.01 * (bmax - bmin))

    safety_cfg = {
        "corridor_xy": float(args.corridor_xy),
        "corridor_z": float(args.corridor_z),
        "mouth_near": float(args.mouth_near),
        "mouth_vmax": float(args.mouth_vmax),
        "mouth_wmax": float(args.mouth_wmax),
    }

    out = {
        "baseline_name": "Trajectory-improvement baseline (Rhodes & Veloso-style)",
        "paper_alias": "Rhodes & Veloso, IROS 2018",
        "task": str(args.task),
        "num_envs": int(args.num_envs),
        "seed": int(args.seed),
        # Eval/config metadata (paper reproducibility)
        "food_particle_count": int(particle_count),
        "food_reward_norm_count": int(reward_norm_count),
        "food_spoon_count_mode": os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "").strip(),
        "food_cavity_sdf_path": os.getenv("RM65_FOOD_CAVITY_SDF_PATH", "").strip(),
        "yield_end_latch_mode": str(args.yield_end_latch_mode),
        "yield_end_rim_dz_min": float(args.yield_end_rim_dz_min),
        "yield_end_rim_hold_steps": int(args.yield_end_rim_hold_steps),
        "params_json": str(params_json_path) if params_json_path is not None else None,
        "objective": {
            "name": str(args.objective),
            "w_yield": float(args.w_yield),
            "w_spill": float(args.w_spill),
            "w_progress": float(args.w_progress),
            "w_path": float(args.w_path),
            "success_bonus": float(args.success_bonus),
            "scoop_success_bonus": float(args.scoop_success_bonus),
            "paper_yield_end_thr": float(paper_yield_end_thr),
            "paper_progress_end_thr": float(args.paper_progress_end_thr),
            "paper_path_dist_mean_thr": float(args.paper_path_dist_mean_thr),
        },
        "safety": {"enabled": bool(args.safety_enable), **safety_cfg},
        "bounds": bounds,
        "init_params": {k: float(init_params[k]) for k in param_names},
        "waypoint_logic": {
            "scoop_progress_threshold": float(cmd_cfg.scoop_progress_threshold),
            "scoop_progress_hold_steps": int(cmd_cfg.scoop_progress_hold_steps),
            "scoop_force_advance_steps": int(getattr(cmd_cfg, "scoop_force_advance_steps", 0)),
            "ti_particle_gate_enable": bool(getattr(cmd_cfg, "fsm_particle_gate_enable", False)),
            "ti_particle_ratio_threshold": float(getattr(cmd_cfg, "fsm_particle_ratio_threshold", 0.0)),
            "ti_ratio_hold_steps": int(getattr(cmd_cfg, "fsm_ratio_hold_steps", 1)),
            "ti_retain_gate_enable": bool(getattr(cmd_cfg, "fsm_retain_gate_enable", False)),
            "ti_retain_hold_steps": int(getattr(cmd_cfg, "fsm_retain_hold_steps", 1)),
            "ti_retry_enable": bool(getattr(cmd_cfg, "scoop_retry_enable", False)),
            "ti_retry_timeout_steps": int(getattr(cmd_cfg, "scoop_retry_timeout_steps", 0)),
            "ti_max_retries": int(getattr(cmd_cfg, "scoop_max_retries", 0)),
            "ti_retry_low_yield_enable": bool(getattr(cmd_cfg, "scoop_retry_on_low_yield_enable", False)),
            "ti_retry_low_yield_wait_steps": int(getattr(cmd_cfg, "scoop_retry_low_yield_wait_steps", 0)),
        },
        "search": {
            "iters": int(args.search_iters),
            "population": int(args.population),
            "elite_frac": float(args.elite_frac),
            "episodes_per_candidate": int(args.episodes_per_candidate),
        },
        "init_eval": None,
        "best": None,
        "history": [],
    }

    try:
        # Helpful episode-count estimate (users often think the run is stuck).
        total_search_eps = int(args.search_iters) * int(args.population) * int(args.episodes_per_candidate)
        total_eps = int(args.init_episodes) + total_search_eps + int(args.final_episodes)
        _eprint(
            "[INFO] Traj-improve run plan: "
            f"init={int(args.init_episodes)} eps, "
            f"search={total_search_eps} eps "
            f"({int(args.search_iters)} iters * {int(args.population)} pop * {int(args.episodes_per_candidate)} eps/cand), "
            f"final={int(args.final_episodes)} eps; "
            f"total={total_eps} eps.",
        )

        if int(args.init_episodes) > 0:
            _eprint(f"[INFO] Evaluating initial demonstration (semantic_v1): {int(args.init_episodes)} episodes...")
            init_score, init_summary, _ = _eval_params(
                env=env,
                uenv=uenv,
                cmd_term=cmd_term,
                params={k: float(init_params[k]) for k in param_names},
                num_episodes=int(args.init_episodes),
                yield_end_latch_mode=str(args.yield_end_latch_mode),
                yield_end_rim_dz_min=float(args.yield_end_rim_dz_min),
                yield_end_rim_hold_steps=int(args.yield_end_rim_hold_steps),
                objective=str(args.objective),
                w_yield=float(args.w_yield),
                w_spill=float(args.w_spill),
                w_progress=float(args.w_progress),
                w_path=float(args.w_path),
                scoop_success_bonus=float(args.scoop_success_bonus),
                success_bonus=float(args.success_bonus),
                paper_yield_end_thr=float(paper_yield_end_thr),
                paper_progress_end_thr=float(args.paper_progress_end_thr),
                paper_path_dist_mean_thr=float(args.paper_path_dist_mean_thr),
                safety_enable=bool(args.safety_enable),
                safety_cfg=safety_cfg,
                contact_force_threshold=float(args.contact_force_threshold),
                contacteval_force_min=float(args.contacteval_force_min),
                delivery_ready_dist=float(args.delivery_ready_dist),
                mouth_near_zone_dist=float(mouth_near_zone_dist),
                delivery_ready_hold_steps=int(args.delivery_ready_hold_steps),
            )
            out["init_eval"] = {"mean_score": float(init_score), "summary": init_summary}
            _eprint(
                f"[INFO] Init demo done: mean_score={float(init_score):.4f} "
                f"scoop_yield_max={float(init_summary['scoop_yield_max']['mean']):.4f} "
                f"retention_rate={float(init_summary['retention_rate']['mean']):.4f} "
                f"success_rate={float(init_summary['success_rate']['mean']):.3f}",
            )

        best_score = -1.0e9
        best_params = {k: float(init_params[k]) for k in param_names}

        if int(args.search_iters) > 0 and int(args.population) > 0:
            elite_k = max(1, int(np.ceil(float(args.elite_frac) * float(args.population))))
            min_std = 0.02 * (bmax - bmin)

            for it in range(int(args.search_iters)):
                _eprint(
                    f"[CEM] iter {it + 1}/{int(args.search_iters)} "
                    f"(pop={int(args.population)}, elite_k={int(elite_k)}, eps/cand={int(args.episodes_per_candidate)})",
                )
                candidates = np.random.randn(int(args.population), len(param_names)) * std[None, :] + mean[None, :]
                candidates = np.clip(candidates, bmin[None, :], bmax[None, :])

                iter_results = []
                for i in range(int(args.population)):
                    _eprint(f"[CEM]  eval cand {i + 1}/{int(args.population)} ...")
                    p = {name: float(candidates[i, j]) for j, name in enumerate(param_names)}
                    score, summary, _ = _eval_params(
                        env=env,
                        uenv=uenv,
                        cmd_term=cmd_term,
                        params=p,
                        num_episodes=int(args.episodes_per_candidate),
                        yield_end_latch_mode=str(args.yield_end_latch_mode),
                        yield_end_rim_dz_min=float(args.yield_end_rim_dz_min),
                        yield_end_rim_hold_steps=int(args.yield_end_rim_hold_steps),
                        objective=str(args.objective),
                        w_yield=float(args.w_yield),
                        w_spill=float(args.w_spill),
                        w_progress=float(args.w_progress),
                        w_path=float(args.w_path),
                        scoop_success_bonus=float(args.scoop_success_bonus),
                        success_bonus=float(args.success_bonus),
                        paper_yield_end_thr=float(args.paper_yield_end_thr),
                        paper_progress_end_thr=float(args.paper_progress_end_thr),
                        paper_path_dist_mean_thr=float(args.paper_path_dist_mean_thr),
                        safety_enable=bool(args.safety_enable),
                        safety_cfg=safety_cfg,
                        contact_force_threshold=float(args.contact_force_threshold),
                        contacteval_force_min=float(args.contacteval_force_min),
                        delivery_ready_dist=float(args.delivery_ready_dist),
                        mouth_near_zone_dist=float(mouth_near_zone_dist),
                        delivery_ready_hold_steps=int(args.delivery_ready_hold_steps),
                    )
                    iter_results.append({"score": float(score), "params": p, "summary": summary})
                    _eprint(
                        f"[CEM]   cand {i + 1}/{int(args.population)} score={float(score):.4f} "
                        f"yield_max={float(summary['scoop_yield_max']['mean']):.4f} "
                        f"retention={float(summary['retention_rate']['mean']):.4f} "
                        f"success={float(summary['success_rate']['mean']):.3f}",
                    )

                iter_results.sort(key=lambda r: r["score"], reverse=True)
                elites = iter_results[:elite_k]

                elite_vec = np.array([[e["params"][n] for n in param_names] for e in elites], dtype=np.float64)
                mean = elite_vec.mean(axis=0)
                std = elite_vec.std(axis=0)
                std = np.maximum(std, min_std)

                out["history"].append(
                    {
                        "iter": int(it),
                        "elite_k": int(elite_k),
                        "best_iter_score": float(iter_results[0]["score"]),
                        "best_iter_params": iter_results[0]["params"],
                        "mean": {n: float(mean[j]) for j, n in enumerate(param_names)},
                        "std": {n: float(std[j]) for j, n in enumerate(param_names)},
                    }
                )

                if float(iter_results[0]["score"]) > float(best_score):
                    best_score = float(iter_results[0]["score"])
                    best_params = dict(iter_results[0]["params"])

                _eprint(
                    f"[CEM] iter {it + 1}/{int(args.search_iters)} best_score={float(iter_results[0]['score']):.4f} "
                    f"global_best={float(best_score):.4f}",
                )
                if args.save_every_iter and args.output is not None:
                    # Write a partial file so long runs can be monitored.
                    Path(args.output).write_text(json.dumps(out, indent=2))
                    _eprint(f"[INFO] Wrote intermediate: {args.output}")

        # Final evaluation of best params
        _eprint(f"[INFO] Final eval of best params: {int(args.final_episodes)} episodes...")
        try:
            final_score, final_summary, final_per_episode = _eval_params(
                env=env,
                uenv=uenv,
                cmd_term=cmd_term,
                params=best_params,
                num_episodes=int(args.final_episodes),
                yield_end_latch_mode=str(args.yield_end_latch_mode),
                yield_end_rim_dz_min=float(args.yield_end_rim_dz_min),
                yield_end_rim_hold_steps=int(args.yield_end_rim_hold_steps),
                objective=str(args.objective),
                w_yield=float(args.w_yield),
                w_spill=float(args.w_spill),
                w_progress=float(args.w_progress),
                w_path=float(args.w_path),
                scoop_success_bonus=float(args.scoop_success_bonus),
                success_bonus=float(args.success_bonus),
                paper_yield_end_thr=float(paper_yield_end_thr),
                paper_progress_end_thr=float(args.paper_progress_end_thr),
                paper_path_dist_mean_thr=float(args.paper_path_dist_mean_thr),
                safety_enable=bool(args.safety_enable),
                safety_cfg=safety_cfg,
                contact_force_threshold=float(args.contact_force_threshold),
                contacteval_force_min=float(args.contacteval_force_min),
                delivery_ready_dist=float(args.delivery_ready_dist),
                mouth_near_zone_dist=float(mouth_near_zone_dist),
                delivery_ready_hold_steps=int(args.delivery_ready_hold_steps),
            )
        except BaseException as exc:
            import traceback

            _eprint(f"[ERROR] Final eval crashed: {type(exc).__name__}: {exc}")
            _eprint(traceback.format_exc())
            out["best"] = {
                "params": best_params,
                "final_eval": {"mean_score": float("nan"), "summary": {"error": str(exc)}, "per_episode": []},
            }
            if args.output is not None:
                try:
                    Path(args.output).write_text(json.dumps(out, indent=2))
                    _eprint(f"[INFO] Wrote partial metrics: {args.output}")
                except Exception as write_exc:
                    _eprint(f"[ERROR] Failed to write partial metrics: {type(write_exc).__name__}: {write_exc}")
            raise
        out["best"] = {
            "params": best_params,
            "final_eval": {"mean_score": float(final_score), "summary": final_summary, "per_episode": final_per_episode},
        }

        Path(args.output).write_text(json.dumps(out, indent=2))
        _eprint(f"[INFO] Wrote metrics: {args.output}")
        _eprint(json.dumps(out["best"]["final_eval"]["summary"], indent=2))

    finally:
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
