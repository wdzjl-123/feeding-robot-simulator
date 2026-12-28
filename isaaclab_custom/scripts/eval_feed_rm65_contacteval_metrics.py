#!/usr/bin/env python
"""
Evaluate RM65 feeding policies with ContactEval metrics (mouth-stage contact safety).

This script runs the evaluation-only task variant:
  Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0

It reports both:
  - scooping effectiveness metrics (particle yield/spill + process quality), and
  - mouth-stage (waypoint_idx==2) contact safety metrics using a ContactSensor on spoon_tip.
It also reports distance-based delivery success at wp2 (`delivery_success_rate`) and legacy contact-gated success
(`delivery_success_contact_rate`).

Example:
  ./isaaclab.sh -p scripts/eval_feed_rm65_contacteval_metrics.py \\
    --checkpoint logs/rsl_rl/rm65_feed/<run>/model_1499.pt \\
    --num-envs 1 --num-episodes 50 --headless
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


def _summary_finite(values: list[float]) -> dict[str, float]:
    clean: list[float] = []
    for v in values:
        try:
            fv = float(v)
        except Exception:
            continue
        if np.isfinite(fv):
            clean.append(fv)
    return _summary(clean)


def _eprint(*args, **kwargs):
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _safe_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


def _checkpoint_policy_obs_dim(ckpt_path: Path) -> int | None:
    """Infer the policy observation dimension expected by an rsl_rl ActorCritic checkpoint.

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
    # Fallback: search for a matching key in case the prefix differs.
    for k, v in state.items():
        if isinstance(k, str) and k.endswith("actor.0.weight") and torch.is_tensor(v) and v.ndim == 2:
            return int(v.shape[1])
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 ContactEval metrics (mouth contact safety).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt) or its directory.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0",
        help="Gym task to evaluate (ContactEval variant by default).",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--num-episodes", type=int, default=50, help="Total episodes to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for the environment.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics.")

    # Contact metric definition
    parser.add_argument("--contact-force-min", type=float, default=1.0, help="F_min threshold (N) for contact events.")
    parser.add_argument(
        "--delivery-ready-dist",
        type=float,
        default=0.095,
        help="Distance threshold (m) for 'delivery_ready' at wp2 (proximity-to-mouth task success).",
    )
    parser.add_argument(
        "--delivery-ready-hold-steps",
        type=int,
        default=1,
        help="Require wp2 mouth-distance threshold for N consecutive steps to count as delivery_ready.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Force the full 3-waypoint task for ContactEval (avoid scoop-only default locking).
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

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    ckpt_obs_dim = _checkpoint_policy_obs_dim(ckpt_path)
    if args.output is None:
        args.output = str(ckpt_path.parent / f"eval_contacteval_{ckpt_path.stem}.json")

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=False).app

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

    _eprint(
        f"[INFO] Evaluating ContactEval checkpoint: {ckpt_path} (episodes={args.num_episodes}, envs={args.num_envs})",
    )
    if ckpt_obs_dim is not None:
        _eprint(f"[INFO] Checkpoint policy obs dim: {ckpt_obs_dim}")
    _eprint(f"[INFO] Task: {args.task}")
    _eprint(f"[INFO] Output: {args.output}")

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        env_cfg.seed = int(args.seed)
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
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    # Sanity: verify env policy obs dim matches checkpoint before constructing the runner.
    if ckpt_obs_dim is not None:
        try:
            obs_check = env.get_observations()
            if "policy" in obs_check.keys():
                env_obs_dim = int(obs_check["policy"].shape[-1])
                if env_obs_dim != int(ckpt_obs_dim):
                    raise RuntimeError(
                        f"Checkpoint expects policy obs dim={ckpt_obs_dim}, but env provides dim={env_obs_dim}. "
                        "This usually means the observation config changed (e.g., waypoint_idx added/removed)."
                    )
        except Exception:
            env.close()
            app.close()
            raise

    runner_cfg = RM65ReachPPORunnerCfg()
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
    runner.load(str(ckpt_path))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    uenv = env.unwrapped
    device = uenv.device
    dt = float(getattr(uenv, "step_dt", 0.0))
    f_min = float(args.contact_force_min)
    delivery_ready_dist = float(args.delivery_ready_dist)
    delivery_ready_hold_steps = int(max(1, int(args.delivery_ready_hold_steps)))

    # Command and contact sensor handles
    cmd_term = uenv.command_manager.get_term("ee_pose")
    if "spoon_tip_contact" not in uenv.scene.keys() or uenv.scene["spoon_tip_contact"] is None:
        raise RuntimeError(
            "Contact sensor not found in scene. Ensure you are using the ContactEval task and that "
            "'scene.spoon_tip_contact' is configured."
        )
    contact_sensor = uenv.scene["spoon_tip_contact"]

    # Particle metric parameters (match task config)
    particle_count = int(getattr(uenv.cfg, "_food_particle_count", 0))
    reward_norm_count = int(getattr(uenv.cfg, "_food_reward_norm_count", 0))
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    # Yield normalization: intuitive 0~1 ratio (by total particle count).
    denom = float(max(particle_count, 1))

    num_envs = int(env.num_envs)
    robot = uenv.scene["robot"]
    ee_body_id = int(robot.find_bodies("spoon_tip")[0][0])

    # Mouth anchor (world): use command-term offsets to stay consistent with wp2 target definition.
    env_origins = uenv.scene.env_origins
    mouth_off = getattr(cmd_term, "_mouth_offset_w", torch.tensor(uenv.cfg.scene.mouth.init_state.pos, device=device))
    if not torch.is_tensor(mouth_off):
        mouth_off = torch.as_tensor(mouth_off, device=device)
    mouth_pos_w = env_origins + mouth_off

    # Per-env episode accumulators
    step_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    final_reached = torch.zeros(num_envs, device=device, dtype=torch.bool)
    stage2_reached = torch.zeros(num_envs, device=device, dtype=torch.bool)
    prev_wp_idx = torch.zeros(num_envs, device=device, dtype=torch.long)

    sum_path_dist = torch.zeros(num_envs, device=device)
    sum_progress = torch.zeros(num_envs, device=device)
    sum_pos_err = torch.zeros(num_envs, device=device)
    sum_ori_err = torch.zeros(num_envs, device=device)
    sum_yaw_err = torch.zeros(num_envs, device=device)

    max_in_spoon = torch.zeros(num_envs, device=device)
    max_outside = torch.zeros(num_envs, device=device)
    last_in_spoon = torch.zeros(num_envs, device=device)
    last_outside = torch.zeros(num_envs, device=device)
    end_in_spoon = torch.full((num_envs,), float("nan"), device=device)
    end_outside = torch.full((num_envs,), float("nan"), device=device)
    end_latched = torch.zeros(num_envs, device=device, dtype=torch.bool)

    # Contact metrics (mouth proxies only; face proxy disabled in current ContactEval setup)
    contact_time_mouth = torch.zeros(num_envs, device=device)
    contact_time_face = torch.zeros(num_envs, device=device)
    impulse_mouth = torch.zeros(num_envs, device=device)
    impulse_face = torch.zeros(num_envs, device=device)
    event_count_mouth = torch.zeros(num_envs, device=device, dtype=torch.long)
    event_count_face = torch.zeros(num_envs, device=device, dtype=torch.long)
    prev_contact_mouth = torch.zeros(num_envs, device=device, dtype=torch.bool)
    prev_contact_face = torch.zeros(num_envs, device=device, dtype=torch.bool)

    # Force stats for contact samples only (F > F_min)
    force_sum_mouth = torch.zeros(num_envs, device=device)
    force_sumsq_mouth = torch.zeros(num_envs, device=device)
    force_count_mouth = torch.zeros(num_envs, device=device, dtype=torch.long)
    force_max_mouth = torch.zeros(num_envs, device=device)

    force_sum_face = torch.zeros(num_envs, device=device)
    force_sumsq_face = torch.zeros(num_envs, device=device)
    force_count_face = torch.zeros(num_envs, device=device, dtype=torch.long)
    force_max_face = torch.zeros(num_envs, device=device)

    # For p95 we keep per-episode samples (typically small since stage2 is short).
    samples_mouth: list[list[float]] = [[] for _ in range(num_envs)]
    samples_face: list[list[float]] = [[] for _ in range(num_envs)]

    # Delivery-ready (proximity-to-mouth) metrics at wp2.
    delivery_ready_hit = torch.zeros(num_envs, device=device, dtype=torch.bool)
    delivery_ready_hold = torch.zeros(num_envs, device=device, dtype=torch.long)
    mouth_dist_min = torch.full((num_envs,), float("inf"), device=device)

    results: list[dict[str, float]] = []
    obs, _ = env.reset()
    # Initialize previous stage to current waypoint_idx to avoid false stage2 entry on first step.
    try:
        wp0 = getattr(cmd_term, "waypoint_idx", None)
        if wp0 is None:
            wp0 = torch.zeros(num_envs, device=device, dtype=torch.long)
        if not torch.is_tensor(wp0):
            wp0 = torch.as_tensor(wp0, device=device, dtype=torch.long)
        prev_wp_idx = wp0.to(device=device, dtype=torch.long).view(-1)
    except Exception:
        prev_wp_idx = torch.zeros(num_envs, device=device, dtype=torch.long)

    while len(results) < int(args.num_episodes):
        # -----------------------------
        # Pre-step sampling at time t
        # -----------------------------
        step_count += 1

        # Waypoint stage and final reached flags
        wp_idx = getattr(cmd_term, "waypoint_idx", None)
        if wp_idx is None:
            wp_idx = torch.zeros(num_envs, device=device, dtype=torch.long)
        if not torch.is_tensor(wp_idx):
            wp_idx = torch.as_tensor(wp_idx, device=device, dtype=torch.long)
        wp_idx = wp_idx.to(device=device, dtype=torch.long).view(-1)
        in_stage2 = wp_idx == 2
        stage2_reached |= in_stage2

        fr = getattr(cmd_term, "final_reached", None)
        if fr is not None:
            if not torch.is_tensor(fr):
                fr = torch.as_tensor(fr, device=device, dtype=torch.bool)
            final_reached |= fr.to(device=device, dtype=torch.bool).view(-1)

        # Command-term metrics (process quality)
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

        # Particle counts (for scooping metrics)
        if particle_count > 0 and bool(getattr(uenv.cfg, "_food_enable", False)):
            in_spoon, outside = food_particles._compute_particle_counts(
                env=uenv,
                bowl_name="bowl",
                tool_body_name="spoon_tip",
                spoon_box=spoon_box,
                bowl_radius=bowl_radius,
                reward_every=reward_every,
            )
            max_in_spoon = torch.maximum(max_in_spoon, in_spoon)
            max_outside = torch.maximum(max_outside, outside)
            last_in_spoon = in_spoon
            last_outside = outside
        # Stage 1->2 transition: latch end-of-scoop particle counts at the *start* of stage2.
        # We allow 0->2 jumps too (first time waypoint_idx becomes 2).
        entered_stage2 = (wp_idx == 2) & (prev_wp_idx != 2) & (~end_latched)
        if torch.any(entered_stage2):
            end_in_spoon = torch.where(entered_stage2, last_in_spoon, end_in_spoon)
            end_outside = torch.where(entered_stage2, last_outside, end_outside)
            end_latched |= entered_stage2

        # Contact forces (only in stage2; filtered to mouth proxies)
        if bool(in_stage2.any()):
            fm = contact_sensor.data.force_matrix_w
            if fm is not None and fm.ndim == 4 and fm.shape[2] >= 1:
                # Expected shape: (N, B=1, M>=1, 3), where M is the number of mouth proxies.
                mouth_norms = torch.linalg.vector_norm(fm[:, 0, :, :], dim=-1)
                f_mouth = torch.amax(mouth_norms, dim=-1)
            else:
                f_mouth = torch.zeros(num_envs, device=device)
            # Face proxy is disabled; keep face safety metrics at zero.
            f_face = torch.zeros(num_envs, device=device)

            # Only count metrics during stage2.
            f_mouth = torch.where(in_stage2, f_mouth, torch.zeros_like(f_mouth))
            f_face = torch.where(in_stage2, f_face, torch.zeros_like(f_face))

            in_contact_mouth = f_mouth > f_min
            in_contact_face = f_face > f_min

            # Event count: rising edge within stage2
            event_count_mouth += (in_contact_mouth & ~prev_contact_mouth).to(dtype=event_count_mouth.dtype)
            event_count_face += (in_contact_face & ~prev_contact_face).to(dtype=event_count_face.dtype)
            prev_contact_mouth = in_contact_mouth
            prev_contact_face = in_contact_face

            # Time + impulse (discrete force integral)
            contact_time_mouth += in_contact_mouth.to(dtype=contact_time_mouth.dtype) * dt
            contact_time_face += in_contact_face.to(dtype=contact_time_face.dtype) * dt
            impulse_mouth += f_mouth * dt
            impulse_face += f_face * dt

            # Force stats on contact samples only
            mouth_mask = in_contact_mouth
            face_mask = in_contact_face
            force_sum_mouth += torch.where(mouth_mask, f_mouth, torch.zeros_like(f_mouth))
            force_sumsq_mouth += torch.where(mouth_mask, f_mouth * f_mouth, torch.zeros_like(f_mouth))
            force_count_mouth += mouth_mask.to(dtype=force_count_mouth.dtype)
            force_max_mouth = torch.maximum(force_max_mouth, torch.where(mouth_mask, f_mouth, force_max_mouth))

            force_sum_face += torch.where(face_mask, f_face, torch.zeros_like(f_face))
            force_sumsq_face += torch.where(face_mask, f_face * f_face, torch.zeros_like(f_face))
            force_count_face += face_mask.to(dtype=force_count_face.dtype)
            force_max_face = torch.maximum(force_max_face, torch.where(face_mask, f_face, force_max_face))

            # Store samples for percentile (CPU lists)
            f_mouth_cpu = f_mouth.detach().to("cpu").tolist()
            f_face_cpu = f_face.detach().to("cpu").tolist()
            in_stage2_cpu = in_stage2.detach().to("cpu").tolist()
            for env_id in range(num_envs):
                if not in_stage2_cpu[env_id]:
                    continue
                if f_mouth_cpu[env_id] > f_min:
                    samples_mouth[env_id].append(float(f_mouth_cpu[env_id]))
                if f_face_cpu[env_id] > f_min:
                    samples_face[env_id].append(float(f_face_cpu[env_id]))
        else:
            # Reset edge detector outside stage2
            prev_contact_mouth.zero_()
            prev_contact_face.zero_()

        # Proximity-to-mouth metrics at wp2 (stage2 only).
        # Use the same "tool point" as the waypoint controller (may be aligned to the visual mesh tip).
        tool_pos_w = robot.data.body_pos_w[:, ee_body_id]
        tool_quat_w = robot.data.body_quat_w[:, ee_body_id]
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
        d_mouth = torch.linalg.vector_norm(tool_pos_w - mouth_pos_w, dim=-1)
        mouth_dist_min = torch.minimum(mouth_dist_min, torch.where(in_stage2, d_mouth, mouth_dist_min))
        near = (d_mouth < delivery_ready_dist) & in_stage2
        delivery_ready_hold = torch.where(
            near, delivery_ready_hold + 1, torch.zeros_like(delivery_ready_hold, dtype=delivery_ready_hold.dtype)
        )
        delivery_ready_hit |= delivery_ready_hold >= delivery_ready_hold_steps

        # Update previous stage after all pre-step bookkeeping.
        prev_wp_idx = wp_idx.clone()

        # ---- step ----
        # Only run the policy under inference_mode. Avoid wrapping env.step() so that the environment does not
        # accidentally store "inference tensors" internally (which can break later in-place updates).
        with torch.inference_mode():
            actions = policy(obs)
        obs, _, dones, _ = env.step(actions)

        if torch.any(dones):
            done_ids = torch.nonzero(dones).flatten().tolist()
            for env_id in done_ids:
                steps = max(int(step_count[env_id].item()), 1)

                max_in = float(max_in_spoon[env_id].item())
                last_in = float(last_in_spoon[env_id].item())
                max_out = float(max_outside[env_id].item())
                last_out = float(last_outside[env_id].item())

                # If stage2 was never entered, use last seen values for end-of-scoop latch.
                if not bool(end_latched[env_id].item()):
                    end_in_spoon[env_id] = last_in_spoon[env_id]
                    end_outside[env_id] = last_outside[env_id]

                # Contact stats helpers
                def _force_mean(sum_t: torch.Tensor, count_t: torch.Tensor) -> float:
                    c = int(count_t.item())
                    return float(sum_t.item()) / float(c) if c > 0 else 0.0

                def _force_rms(sumsq_t: torch.Tensor, count_t: torch.Tensor) -> float:
                    c = int(count_t.item())
                    return float(np.sqrt(float(sumsq_t.item()) / float(c))) if c > 0 else 0.0

                mouth_p95 = float(np.percentile(samples_mouth[env_id], 95.0)) if samples_mouth[env_id] else 0.0
                face_p95 = float(np.percentile(samples_face[env_id], 95.0)) if samples_face[env_id] else 0.0

                # Delivery definitions.
                # - delivery_ready: distance-based "near mouth" condition at wp2 (does not require contact).
                # - delivery_success: distance-based delivery success (alias of delivery_ready).
                # - delivery_success_strict: stricter delivery success (final reached AND delivery_ready).
                # - delivery_success_contact: legacy contact-gated success (final reached AND mouth touch).
                mouth_touched = bool(event_count_mouth[env_id].item() > 0)
                delivery_ready = bool(delivery_ready_hit[env_id].item() > 0.5)
                delivery_success = delivery_ready
                delivery_success_strict = bool(final_reached[env_id].item() > 0.5) and delivery_ready
                delivery_success_contact = bool(final_reached[env_id].item() > 0.5) and mouth_touched
                dmin = float(mouth_dist_min[env_id].item())

                result = {
                    # episode/meta
                    "success_final": float(final_reached[env_id].item()),
                    "success": float(final_reached[env_id].item()),
                    "stage2_reached": float(stage2_reached[env_id].item()),
                    "mouth_touched": float(mouth_touched),
                    "delivery_success": float(delivery_success),
                    "delivery_success_strict": float(delivery_success_strict),
                    "delivery_success_contact": float(delivery_success_contact),
                    "delivery_ready": float(delivery_ready),
                    "mouth_dist_min": float(dmin),
                    "episode_steps": float(steps),
                    "dt": float(dt),
                    "contact_force_min": float(f_min),
                    # scooping effectiveness
                    "scoop_yield_max": max_in / denom,
                    "scoop_yield_end": float(end_in_spoon[env_id].item()) / denom,
                    "retention_rate": (float(end_in_spoon[env_id].item()) / max_in) if max_in > 1.0e-6 else 0.0,
                    # feeding effectiveness (end of episode)
                    "feed_yield_end": last_in / denom,
                    # process quality (means over env steps)
                    "path_dist_mean": float(sum_path_dist[env_id].item()) / steps,
                    "progress_mean": float(sum_progress[env_id].item()) / steps,
                    "pos_err_mean": float(sum_pos_err[env_id].item()) / steps,
                    "ori_err_mean": float(sum_ori_err[env_id].item()) / steps,
                    "yaw_err_mean": float(sum_yaw_err[env_id].item()) / steps,
                    # mouth contact safety
                    "mouth_collision_event_count": float(event_count_mouth[env_id].item()),
                    "mouth_contact_time": float(contact_time_mouth[env_id].item()),
                    "mouth_impulse": float(impulse_mouth[env_id].item()),
                    "mouth_F_max": float(force_max_mouth[env_id].item()),
                    "mouth_F_mean": _force_mean(force_sum_mouth[env_id], force_count_mouth[env_id]),
                    "mouth_F_rms": _force_rms(force_sumsq_mouth[env_id], force_count_mouth[env_id]),
                    "mouth_F_p95": mouth_p95,
                    # face contact safety
                    "face_collision_event_count": float(event_count_face[env_id].item()),
                    "face_contact_time": float(contact_time_face[env_id].item()),
                    "face_impulse": float(impulse_face[env_id].item()),
                    "face_F_max": float(force_max_face[env_id].item()),
                    "face_F_mean": _force_mean(force_sum_face[env_id], force_count_face[env_id]),
                    "face_F_rms": _force_rms(force_sumsq_face[env_id], force_count_face[env_id]),
                    "face_F_p95": face_p95,
                }
                results.append(result)

                if len(results) == 1 or len(results) == int(args.num_episodes) or len(results) % 10 == 0:
                    _eprint(
                        f"[EVAL] ep={len(results)}/{args.num_episodes} "
                        f"stage2={int(result['stage2_reached'])} "
                        f"mouth_Fmax={result['mouth_F_max']:.2f}N "
                        f"face_Fmax={result['face_F_max']:.2f}N "
                        f"yield_max={result['scoop_yield_max']:.3f} "
                        f"retention={result['retention_rate']:.3f}",
                    )
                if len(results) >= int(args.num_episodes):
                    break

                # reset accumulators for that env
                step_count[env_id] = 0
                final_reached[env_id] = False
                stage2_reached[env_id] = False
                prev_wp_idx[env_id] = 0
                delivery_ready_hit[env_id] = False
                delivery_ready_hold[env_id] = 0
                mouth_dist_min[env_id] = float("inf")

                sum_path_dist[env_id] = 0.0
                sum_progress[env_id] = 0.0
                sum_pos_err[env_id] = 0.0
                sum_ori_err[env_id] = 0.0
                sum_yaw_err[env_id] = 0.0

                max_in_spoon[env_id] = 0.0
                max_outside[env_id] = 0.0
                last_in_spoon[env_id] = 0.0
                last_outside[env_id] = 0.0
                end_in_spoon[env_id] = float("nan")
                end_outside[env_id] = float("nan")
                end_latched[env_id] = False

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

    summary = {
        "episodes": len(results),
        "success_final": _summary([r["success_final"] for r in results]),
        "success_rate": _summary([r["success_final"] for r in results]),
        "stage2_reached": _summary([r["stage2_reached"] for r in results]),
        "mouth_touch_rate": _summary([r["mouth_touched"] for r in results]),
        "delivery_success_rate": _summary([r["delivery_success"] for r in results]),
        "delivery_success_strict_rate": _summary([r["delivery_success_strict"] for r in results]),
        "delivery_success_contact_rate": _summary([r["delivery_success_contact"] for r in results]),
        "delivery_ready_rate": _summary([r["delivery_ready"] for r in results]),
        "mouth_dist_min": _summary_finite([r["mouth_dist_min"] for r in results]),
        "episode_steps": _summary([r["episode_steps"] for r in results]),
        # scooping
        "scoop_yield_max": _summary([r["scoop_yield_max"] for r in results]),
        "scoop_yield_end": _summary([r["scoop_yield_end"] for r in results]),
        "retention_rate": _summary([r["retention_rate"] for r in results]),
        "feed_yield_end": _summary([r["feed_yield_end"] for r in results]),
        # contact
        "mouth_contact_time": _summary([r["mouth_contact_time"] for r in results]),
        "mouth_F_max": _summary([r["mouth_F_max"] for r in results]),
        "mouth_impulse": _summary([r["mouth_impulse"] for r in results]),
        "face_contact_time": _summary([r["face_contact_time"] for r in results]),
        "face_F_max": _summary([r["face_F_max"] for r in results]),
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

    out_payload = {
        "checkpoint": str(ckpt_path),
        "task": args.task,
        "num_envs": int(args.num_envs),
        "num_episodes": int(args.num_episodes),
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        # Eval/config metadata (paper reproducibility)
        "food_particle_count": int(particle_count),
        "food_reward_norm_count": int(reward_norm_count),
        "food_spoon_count_mode": os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "").strip(),
        "food_cavity_sdf_path": os.getenv("RM65_FOOD_CAVITY_SDF_PATH", "").strip(),
        "yield_end_latch_mode": "stage12",
        "scene_cfg": os.getenv("RM65_SCENE_CFG", "").strip(),
        "spoon_proxy_enable": os.getenv("RM65_SPOON_PARTICLE_PROXY_ENABLE", "").strip(),
        "spoon_proxy_mode": os.getenv("RM65_SPOON_PARTICLE_PROXY_MODE", "").strip(),
        "summary": summary,
        "per_episode": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2))
    _eprint(f"[INFO] Saved ContactEval metrics to: {args.output}")
    _eprint(json.dumps(summary, indent=2))

    env.close()
    app.close()


if __name__ == "__main__":
    main()
