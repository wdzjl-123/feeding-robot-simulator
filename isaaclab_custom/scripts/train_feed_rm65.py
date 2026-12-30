#!/usr/bin/env python
"""
Train RM65 feed task (waypoint variant) with RSL-RL PPO.

Example:
  ./isaaclab.sh -p scripts/train_feed_rm65.py \
    --task Isaac-Feed-RM65-Waypoint-PPO-v0 \
    --agent-cfg isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg \
    --headless --num-envs 256 --render-interval 2 --max-iters 1500 --seed 42 --run-name rm65_seed42
"""

from __future__ import annotations

import argparse
import sys
import json
import os
from pathlib import Path
from datetime import datetime

# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RM65 feed task with RSL-RL PPO")
    parser.add_argument("--num-envs", type=int, default=256, help="Number of parallel environments")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device")
    parser.add_argument("--max-iters", type=int, default=1500, help="Training iterations")
    parser.add_argument("--save-interval", type=int, default=50, help="Checkpoint save interval (iterations)")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0", help="Gym task name to train")
    parser.add_argument(
        "--agent-cfg",
        type=str,
        default=None,
        help="Agent runner cfg entrypoint (defaults to task gym spec rsl_rl_cfg_entry_point).",
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run without viewer (faster)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Environment / RL seed")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run name suffix for log dir")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint (.pt) or directory to resume training from.",
    )
    parser.add_argument(
        "--render-interval",
        type=int,
        default=1,
        help="Render every N sim steps (only used when not headless)",
    )
    parser.add_argument(
        "--checks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print and save simple reach diagnostics each iteration (min_dist, thresholds, progress).",
    )
    parser.add_argument(
        "--check-warn-iters",
        type=int,
        default=25,
        help="Warn if near-field criteria are never met after this many iterations.",
    )
    parser.add_argument(
        "--save-best",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save best checkpoint during training as best_model.pt (uses --best-key).",
    )
    parser.add_argument(
        "--best-key",
        type=str,
        default="Metrics/ee_pose/scoop_yield_max",
        help="Metric key to select best checkpoint from runner.logger.ep_extras (higher is better by default).",
    )
    parser.add_argument(
        "--best-key2",
        type=str,
        default=None,
        help=(
            "Optional secondary metric key for best checkpoint selection (used when --best-combine != single). "
            "Example: Metrics/ee_pose/scoop_carry_yield_end"
        ),
    )
    parser.add_argument(
        "--best-mode",
        type=str,
        default="max",
        choices=("max", "min"),
        help="Whether larger (max) or smaller (min) values of --best-key are considered better.",
    )
    parser.add_argument(
        "--best-mode2",
        type=str,
        default=None,
        choices=("max", "min"),
        help="Whether larger (max) or smaller (min) values of --best-key2 are considered better (defaults to --best-mode).",
    )
    parser.add_argument(
        "--best-combine",
        type=str,
        default="single",
        choices=("single", "sum", "lexi"),
        help=(
            "How to select best checkpoint when --best-key2 is provided: "
            "single=use only --best-key; "
            "sum=score = best_key + alpha * best_key2; "
            "lexi=lexicographic: improve best_key first, then best_key2."
        ),
    )
    parser.add_argument(
        "--best-alpha",
        type=float,
        default=0.25,
        help="Weight alpha for --best-combine=sum (score = best_key + alpha * best_key2).",
    )
    parser.add_argument(
        "--best-min-delta",
        type=float,
        default=0.0,
        help="Minimum improvement required to overwrite best_model.pt.",
    )
    parser.add_argument(
        "--best-min-delta2",
        type=float,
        default=0.0,
        help="Minimum improvement required for --best-key2 in lexicographic tie-break (--best-combine=lexi).",
    )
    parser.add_argument(
        "--best-tie-eps",
        type=float,
        default=1e-6,
        help="Treat |best_key - best_key_best| <= eps as a tie for lexicographic tie-break (--best-combine=lexi).",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Early-stop if --best-key has not improved for N iterations (0 disables).",
    )
    parser.add_argument(
        "--early-stop-min-iters",
        type=int,
        default=0,
        help="Minimum iteration before early-stop can trigger (requires --early-stop-patience > 0).",
    )
    return parser.parse_args()


def _resolve_checkpoint(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        ckpts = list(path.glob("model_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No model_*.pt found under directory: {path}")
        ckpts.sort(key=lambda p: (p.stat().st_mtime, p.name))
        return ckpts[-1]
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _checkpoint_policy_obs_dim(ckpt_path: Path) -> int | None:
    """Infer expected policy obs dim for an rsl_rl ActorCritic checkpoint.

    We use the input feature dimension of the first actor MLP layer (actor.0.weight).
    """
    try:
        import torch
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


def main() -> None:
    args = parse_args()

    # Align training-time particle counting + normalization with the ContactEval evaluation script defaults:
    # - counting: cavity SDF proxy (r128)
    # - denom: normalize by particle_count (so Metrics/ee_pose/scoop_yield_* is comparable to eval outputs)
    #
    # Use `setdefault` so ablations can override from the shell.
    os.environ.setdefault("RM65_FOOD_SPOON_COUNT_MODE", "cavity_sdf")
    if "SideMount" not in str(args.task):
        os.environ.setdefault(
            "RM65_FOOD_CAVITY_SDF_PATH",
            "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
        )
    if not os.getenv("RM65_FOOD_REWARD_NORM_COUNT", "").strip():
        particle_count_env = os.getenv("RM65_FOOD_PARTICLE_COUNT", "").strip()
        if particle_count_env:
            os.environ["RM65_FOOD_REWARD_NORM_COUNT"] = particle_count_env

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # ensure task registration
    import isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint as fe
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    import importlib

    task = args.task

    # DBG: show feed_env_waypoint path and actual gym entry_point
    print(f"[DBG] feed_env_waypoint file: {fe.__file__}", flush=True)
    spec = gym.spec(task)
    print(f"[DBG] gym spec entry_point: {spec.entry_point}", flush=True)
    print(f"[DBG] gym spec kwargs keys: {list(getattr(spec, 'kwargs', {}).keys())}", flush=True)

    # Resolve runner cfg from CLI override or gym task registration
    agent_cfg_entry = args.agent_cfg
    if not agent_cfg_entry:
        agent_cfg_entry = getattr(spec, "kwargs", {}).get(
            "rsl_rl_cfg_entry_point",
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg",
        )
    args.agent_cfg = agent_cfg_entry
    module_path, class_name = agent_cfg_entry.split(":")
    runner_cfg_cls = getattr(importlib.import_module(module_path), class_name)

    ckpt_path = None
    ckpt_obs_dim = None
    if args.checkpoint:
        ckpt_path = _resolve_checkpoint(args.checkpoint)
        ckpt_obs_dim = _checkpoint_policy_obs_dim(ckpt_path)
        print(f"[INFO] Resume checkpoint file: {ckpt_path}", flush=True)
        if ckpt_obs_dim is not None:
            print(f"[INFO] Resume checkpoint policy obs dim: {ckpt_obs_dim}", flush=True)

    env_cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        env_cfg.seed = args.seed
    # Compatibility: if resuming from an older checkpoint, make the env policy obs match checkpoint input dim.
    if ckpt_obs_dim is not None and hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        policy_obs_cfg = env_cfg.observations.policy
        # Legacy: no waypoint_idx term (obs dim 25 instead of 26)
        if ckpt_obs_dim == 25 and getattr(policy_obs_cfg, "waypoint_idx", None) is not None:
            print("[INFO] Disabling observation term: observations.policy.waypoint_idx (compat mode).", flush=True)
            policy_obs_cfg.waypoint_idx = None
        # Legacy: no semantic-scoop diagnostic terms (obs dim <= 26)
        if ckpt_obs_dim <= 26:
            for name in ("scoop_path_dist", "tool_z_minus_rim", "pos_err_vec", "scoop_phase", "scoop_progress"):
                if getattr(policy_obs_cfg, name, None) is not None:
                    print(f"[INFO] Disabling observation term: observations.policy.{name} (compat mode).", flush=True)
                    setattr(policy_obs_cfg, name, None)
    # Control render frequency; keep it >= decimation to avoid render/physics mismatch warnings.
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)

    env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg))

    runner_cfg = runner_cfg_cls()
    runner_cfg.max_iterations = args.max_iters
    runner_cfg.save_interval = args.save_interval

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_suffix = args.run_name or (f"seed{args.seed}" if args.seed is not None else "")
    run_dir_name = f"{timestamp}_{run_suffix}" if run_suffix else timestamp
    log_dir = ROOT / "logs" / "rsl_rl" / (runner_cfg.experiment_name or "rm65_feed") / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    # Persist minimal run metadata for traceability under the timestamped log directory.
    run_meta = {
        "task": task,
        "num_envs": args.num_envs,
        "max_iters": args.max_iters,
        "save_interval": args.save_interval,
        "seed": args.seed,
        "device": args.device,
        "render_interval": env_cfg.sim.render_interval,
        "timestamp": timestamp,
        "run_name": run_suffix or "",
        "command": " ".join(sys.argv),
        "usd_path": env_cfg.scene.robot.spawn.usd_path,
        "agent_cfg": args.agent_cfg,
        "best_checkpoint": {
            "enabled": bool(args.save_best),
            "key": str(args.best_key),
            "key2": (str(args.best_key2) if args.best_key2 is not None else ""),
            "combine": str(args.best_combine),
            "mode": str(args.best_mode),
            "mode2": (str(args.best_mode2) if args.best_mode2 is not None else ""),
            "min_delta": float(args.best_min_delta),
            "min_delta2": float(args.best_min_delta2),
            "tie_eps": float(args.best_tie_eps),
            "alpha": float(args.best_alpha),
        },
        "early_stop": {
            "patience": int(args.early_stop_patience),
            "min_iters": int(args.early_stop_min_iters),
        },
    }
    rm65_env = {k: os.environ.get(k, "") for k in sorted(os.environ.keys()) if k.startswith("RM65_")}
    if rm65_env:
        run_meta["env"] = rm65_env
    if args.checkpoint:
        run_meta["resume_checkpoint"] = str(ckpt_path) if ckpt_path is not None else args.checkpoint
    (log_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(log_dir))
    if args.checkpoint:
        print(f"[INFO] Loading checkpoint file: {ckpt_path}", flush=True)
        runner.load(str(ckpt_path))
        print(f"[INFO] Loaded checkpoint file: {ckpt_path}", flush=True)
    elif os.getenv("RM65_PPO_ZERO_INIT_ACTOR", "0").strip().lower() in ("1", "true", "yes", "on"):
        # Residual Policy Learning (Silver et al., 2018): near-zero init of the final actor layer
        # preserves the base IK trajectory at iter 0 so PPO immediately experiences successful food delivery.
        import torch as _torch

        actor_net = getattr(getattr(runner.alg, "policy", None), "actor", None)
        if actor_net is not None:
            last_linear = None
            for mod in actor_net.modules():
                if isinstance(mod, _torch.nn.Linear):
                    last_linear = mod
            if last_linear is not None:
                with _torch.no_grad():
                    last_linear.weight.mul_(0.01)
                    if last_linear.bias is not None:
                        last_linear.bias.zero_()
                print("[INFO] Applied near-zero residual initialization to final actor layer.", flush=True)
    cfg_dict = runner_cfg.to_dict() if hasattr(runner_cfg, "to_dict") else runner_cfg
    print("[DBG] runner cfg keys:", sorted(cfg_dict.keys()), flush=True)
    print("[DBG] num_steps_per_env:", cfg_dict.get("num_steps_per_env", None), flush=True)
    print("[DBG] max_iterations:", runner_cfg.max_iterations, flush=True)
    try:
        cur_it = runner.current_learning_iteration
    except Exception:
        cur_it = None
    print("[DBG] current_learning_iteration:", cur_it, flush=True)

    # Tee stdout/stderr to log_dir for later inspection of per-iteration metrics.
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
            return len(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    log_file = open(log_dir / "train_log.txt", "a", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    import math
    import torch

    def _mean_extra(ep_extras: list[dict], key: str, device: str) -> float | None:
        if not ep_extras:
            return None
        vals = []
        for ep in ep_extras:
            if key not in ep:
                continue
            v = ep[key]
            if not isinstance(v, torch.Tensor):
                try:
                    v = torch.as_tensor(v, device=device, dtype=torch.float32)
                except Exception:
                    continue
            v = v.to(device=device, dtype=torch.float32)
            if v.ndim == 0:
                v = v.view(1)
            else:
                v = v.reshape(-1)
            if v.numel() > 0:
                vals.append(v)
        if not vals:
            return None
        t = torch.cat(vals)
        if t.numel() == 0:
            return None
        return float(torch.mean(t).item())

    save_best = bool(args.save_best)
    best_key = str(args.best_key)
    best_key2 = (str(args.best_key2).strip() if args.best_key2 is not None else "")
    best_mode = str(args.best_mode)
    best_mode2 = str(args.best_mode2).strip() if args.best_mode2 is not None else ""
    if best_mode2 == "":
        best_mode2 = best_mode
    best_combine = str(args.best_combine)
    best_alpha = float(args.best_alpha)
    best_min_delta = float(args.best_min_delta)
    best_min_delta2 = float(args.best_min_delta2)
    best_tie_eps = float(args.best_tie_eps)
    # NOTE:
    # - best_value/best_value2 store the best *component* values (key/key2) for reporting.
    # - best_score stores the best *selection score* used for early-stop and best checkpoint selection.
    best_value = float("-inf") if best_mode == "max" else float("inf")
    best_value2 = float("-inf") if best_mode2 == "max" else float("inf")
    best_score = float("-inf") if best_mode == "max" else float("inf")
    best_it: int | None = None
    warned_best_missing = False
    warned_best2_missing = False
    early_stop_patience = int(max(0, int(args.early_stop_patience)))
    early_stop_min_iters = int(max(0, int(args.early_stop_min_iters)))
    stop_it: int | None = None

    if best_combine != "single" and not best_key2:
        raise ValueError("--best-key2 must be provided when --best-combine is not 'single'.")
    if best_combine == "sum" and best_mode2 != best_mode:
        raise ValueError("--best-combine=sum requires --best-mode2 to match --best-mode.")

    class _EarlyStop(Exception):
        pass

    has_runner_logger = hasattr(runner, "logger") and hasattr(runner.logger, "log")
    orig_logger_log = runner.logger.log if has_runner_logger else None
    orig_runner_log = runner.log if not has_runner_logger else None

    def _maybe_save_best(it: int, ep_extras: list[dict], device: str) -> bool:
        nonlocal best_value, best_value2, best_score, best_it, warned_best_missing, warned_best2_missing
        if not save_best:
            return False

        def _warn_missing(which: str, key: str):
            nonlocal warned_best_missing, warned_best2_missing
            if ep_extras:
                if which == "primary" and warned_best_missing:
                    return
                if which == "secondary" and warned_best2_missing:
                    return
                if which == "primary":
                    warned_best_missing = True
                else:
                    warned_best2_missing = True
                try:
                    example_keys = sorted({k for ep in ep_extras for k in ep.keys()})
                except Exception:
                    example_keys = []
                head = ", ".join(example_keys[:24])
                tail = "" if len(example_keys) <= 24 else f", ... (+{len(example_keys) - 24} more)"
                print(
                    f"[BEST][WARN] best key '{key}' not found/finite in ep_extras (it={it}). "
                    f"Example keys: {head}{tail}",
                    flush=True,
                )

        v1 = _mean_extra(ep_extras, best_key, device)
        if v1 is None or (not math.isfinite(v1)):
            _warn_missing("primary", best_key)
            return False

        # Secondary (optional)
        v2 = None
        if best_combine != "single":
            v2 = _mean_extra(ep_extras, best_key2, device)
            if v2 is None or (not math.isfinite(v2)):
                _warn_missing("secondary", best_key2)
                return False

        improved = False
        score = float(v1)
        if best_combine == "single":
            if best_mode == "max":
                improved = score > (best_score + best_min_delta)
            else:
                improved = score < (best_score - best_min_delta)
        elif best_combine == "sum":
            score = float(v1) + float(best_alpha) * float(v2)
            if best_mode == "max":
                improved = score > (best_score + best_min_delta)
            else:
                improved = score < (best_score - best_min_delta)
        elif best_combine == "lexi":
            # Lexicographic compare: improve primary first; on tie, improve secondary.
            a = float(v1)
            b = float(v2)
            if best_mode == "max":
                if a > (best_value + best_min_delta):
                    improved = True
                elif abs(a - best_value) <= best_tie_eps and b > (best_value2 + best_min_delta2):
                    improved = True
            else:
                if a < (best_value - best_min_delta):
                    improved = True
                elif abs(a - best_value) <= best_tie_eps and b < (best_value2 - best_min_delta2):
                    improved = True
        else:
            raise ValueError(f"unsupported best_combine: {best_combine}")

        if not improved:
            return False

        best_value = float(v1)
        if best_combine != "single" and v2 is not None:
            best_value2 = float(v2)
        if best_combine in ("single", "sum"):
            best_score = float(score)
        best_it = int(it)
        best_path = Path(log_dir) / "best_model.pt"
        info_path = Path(log_dir) / "best_model_info.json"
        runner.save(str(best_path))
        info = {
            "it": int(best_it),
            "best_combine": best_combine,
            "key": best_key,
            "mode": best_mode,
            "value": float(best_value),
            "key2": best_key2 if best_combine != "single" else None,
            "mode2": best_mode2 if best_combine != "single" else None,
            "value2": float(best_value2) if best_combine != "single" else None,
            "alpha": float(best_alpha) if best_combine == "sum" else None,
            "score": float(best_score) if best_combine in ("single", "sum") else None,
            "path": str(best_path),
        }
        info_path.write_text(json.dumps(info, indent=2))
        if best_combine == "single":
            msg = f"[BEST] saved {best_path} (it={best_it} {best_key}={best_value:.6f})"
        elif best_combine == "sum":
            msg = (
                f"[BEST] saved {best_path} (it={best_it} score={best_score:.6f} "
                f"{best_key}={float(v1):.6f} {best_key2}={float(v2):.6f} alpha={best_alpha:.3f})"
            )
        else:
            msg = (
                f"[BEST] saved {best_path} (it={best_it} "
                f"{best_key}={best_value:.6f} {best_key2}={best_value2:.6f})"
            )
        print(msg, flush=True)
        return True

    def _maybe_early_stop(it: int) -> None:
        nonlocal stop_it
        if early_stop_patience <= 0:
            return
        if best_it is None:
            return
        if it < early_stop_min_iters:
            return
        gap = int(it) - int(best_it)
        if gap < int(early_stop_patience):
            return
        stop_it = int(it)
        best_label = best_key if best_combine == "single" else f"{best_combine}({best_key},{best_key2})"
        best_val = best_score if best_combine in ("single", "sum") else best_value
        raise _EarlyStop(
            f"no improvement in '{best_label}' for {gap} iters (patience={early_stop_patience}); "
            f"best_it={best_it} best_value={best_val:.6f}"
        )

    checks_file = None
    if args.checks:
        checks_file = open(log_dir / "train_checks.jsonl", "a", buffering=1)

        _check_keys = {
            "min_dist_to_wp": "Metrics/ee_pose/min_dist_to_wp",
            "pos_threshold_now": "Metrics/ee_pose/pos_threshold_now",
            "within_threshold": "Metrics/ee_pose/within_threshold",
            "hold_reached": "Metrics/ee_pose/hold_reached",
            "orientation_error": "Metrics/ee_pose/orientation_error",
            "ori_threshold_now": "Metrics/ee_pose/ori_threshold_now",
            "reach_progress_delta": "Episode_Reward/reach_progress_delta",
        }

        best_min_dist = float("inf")
        near_field_seen = False
        warned_near_field = False
        progress_ema = None

        def _pre_checks(it: int, start_it: int, ep_extras: list[dict], device: str) -> dict:
            nonlocal best_min_dist, near_field_seen, warned_near_field, progress_ema

            _maybe_save_best(int(it), ep_extras, device)

            stats = {k: _mean_extra(ep_extras, key, device) for k, key in _check_keys.items()}
            min_dist = stats.get("min_dist_to_wp", None)
            pos_thr = stats.get("pos_threshold_now", None)
            within = stats.get("within_threshold", None)
            hold = stats.get("hold_reached", None)
            ori_err = stats.get("orientation_error", None)
            ori_thr = stats.get("ori_threshold_now", None)
            prog = stats.get("reach_progress_delta", None)

            near_field_pos = (
                min_dist is not None
                and pos_thr is not None
                and math.isfinite(min_dist)
                and math.isfinite(pos_thr)
                and min_dist < pos_thr
            )
            within_nonzero = within is not None and within > 0.0
            hold_nonzero = hold is not None and hold > 0.0
            near_field = near_field_pos or within_nonzero or hold_nonzero
            ori_in = (
                ori_err is not None
                and ori_thr is not None
                and math.isfinite(ori_err)
                and math.isfinite(ori_thr)
                and ori_err < ori_thr
            )
            prog_pos = prog is not None and prog > 0.0

            improved = False
            if min_dist is not None and math.isfinite(min_dist) and min_dist < best_min_dist - 1e-6:
                best_min_dist = min_dist
                improved = True

            if prog is not None and math.isfinite(prog):
                progress_ema = prog if progress_ema is None else (0.9 * progress_ema + 0.1 * prog)

            if near_field and not near_field_seen:
                print(f"[CHECK] near-field reached at it={it}", flush=True)
                near_field_seen = True

            elapsed = it - start_it + 1
            if (
                not warned_near_field
                and not near_field_seen
                and elapsed >= int(args.check_warn_iters)
                and (min_dist is not None or within is not None or hold is not None)
            ):
                print(
                    f"[CHECK][WARN] no near-field after {elapsed} iters "
                    f"(best_min_dist={best_min_dist if math.isfinite(best_min_dist) else None})",
                    flush=True,
                )
                warned_near_field = True

            if checks_file is not None:
                rec = {
                    "it": int(it),
                    **stats,
                    "best_min_dist_to_wp": None if not math.isfinite(best_min_dist) else float(best_min_dist),
                    "progress_ema": None if progress_ema is None else float(progress_ema),
                    "flags": {
                        "near_field_pos": bool(near_field_pos),
                        "within_nonzero": bool(within_nonzero),
                        "hold_nonzero": bool(hold_nonzero),
                        "near_field": bool(near_field),
                        "ori_in": bool(ori_in),
                        "reach_progress_positive": bool(prog_pos),
                        "min_dist_improved": bool(improved),
                    },
                }
                checks_file.write(json.dumps(rec) + "\n")
            return stats

        def _post_checks(it: int, stats: dict) -> None:
            min_dist = stats.get("min_dist_to_wp", None)
            pos_thr = stats.get("pos_threshold_now", None)
            within = stats.get("within_threshold", None)
            hold = stats.get("hold_reached", None)
            ori_err = stats.get("orientation_error", None)
            ori_thr = stats.get("ori_threshold_now", None)
            prog = stats.get("reach_progress_delta", None)
            if args.checks:
                print(
                    "[CHECK] it={it} "
                    "min_dist={md} pos_thr={pt} within={w} hold={h} "
                    "ori_err={oe} ori_thr={ot} prog={pg} ema={ema} best={best}".format(
                        it=it,
                        md="NA" if min_dist is None else f"{min_dist:.4f}",
                        pt="NA" if pos_thr is None else f"{pos_thr:.4f}",
                        w="NA" if within is None else f"{within:.4f}",
                        h="NA" if hold is None else f"{hold:.4f}",
                        oe="NA" if ori_err is None else f"{ori_err:.4f}",
                        ot="NA" if ori_thr is None else f"{ori_thr:.4f}",
                        pg="NA" if prog is None else f"{prog:.6f}",
                        ema="NA" if progress_ema is None else f"{progress_ema:.6f}",
                        best="NA" if not math.isfinite(best_min_dist) else f"{best_min_dist:.4f}",
                    ),
                    flush=True,
                )
            _maybe_early_stop(int(it))

        if has_runner_logger:
            def _logger_log_with_checks(
                it: int,
                start_it: int,
                total_it: int,
                collect_time: float,
                learn_time: float,
                loss_dict: dict,
                learning_rate: float,
                action_std,
                rnd_weight,
                print_minimal: bool = False,
                width: int = 80,
                pad: int = 40,
            ) -> None:
                device = getattr(runner.logger, "device", "cpu")
                ep_extras = getattr(runner.logger, "ep_extras", [])
                stats = _pre_checks(int(it), int(start_it), ep_extras, device)
                orig_logger_log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=learning_rate,
                    action_std=action_std,
                    rnd_weight=rnd_weight,
                    print_minimal=print_minimal,
                    width=width,
                    pad=pad,
                )
                _post_checks(int(it), stats)

            runner.logger.log = _logger_log_with_checks  # type: ignore[method-assign]
        else:
            def _runner_log_with_checks(locs: dict, width: int = 80, pad: int = 35) -> None:
                it = int(locs.get("it", 0))
                start_it = int(locs.get("start_iter", 0))
                ep_extras = list(locs.get("ep_infos", []) or [])
                device = str(getattr(runner, "device", "cpu"))
                stats = _pre_checks(it, start_it, ep_extras, device)
                orig_runner_log(locs, width=width, pad=pad)
                _post_checks(it, stats)

            runner.log = _runner_log_with_checks  # type: ignore[method-assign]
    else:
        # Even if checks are disabled, still support best-checkpoint saving.
        if has_runner_logger:
            def _logger_log_with_best(
                it: int,
                start_it: int,
                total_it: int,
                collect_time: float,
                learn_time: float,
                loss_dict: dict,
                learning_rate: float,
                action_std,
                rnd_weight,
                print_minimal: bool = False,
                width: int = 80,
                pad: int = 40,
            ) -> None:
                device = getattr(runner.logger, "device", "cpu")
                ep_extras = getattr(runner.logger, "ep_extras", [])
                _maybe_save_best(int(it), ep_extras, device)
                orig_logger_log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=learning_rate,
                    action_std=action_std,
                    rnd_weight=rnd_weight,
                    print_minimal=print_minimal,
                    width=width,
                    pad=pad,
                )
                _maybe_early_stop(int(it))

            runner.logger.log = _logger_log_with_best  # type: ignore[method-assign]
        else:
            def _runner_log_with_best(locs: dict, width: int = 80, pad: int = 35) -> None:
                it = int(locs.get("it", 0))
                ep_extras = list(locs.get("ep_infos", []) or [])
                device = str(getattr(runner, "device", "cpu"))
                _maybe_save_best(it, ep_extras, device)
                orig_runner_log(locs, width=width, pad=pad)
                _maybe_early_stop(it)

            runner.log = _runner_log_with_best  # type: ignore[method-assign]

    try:
        print("[DBG] entering runner.learn", flush=True)
        runner.learn(num_learning_iterations=runner_cfg.max_iterations)
        print("[DBG] runner.learn done", flush=True)
        # Always save the final checkpoint (save_interval may miss the last iteration due to 0-based indexing).
        try:
            final_it = getattr(runner, "current_learning_iteration", None)
            if final_it is None:
                final_it = runner_cfg.max_iterations
            final_path = Path(log_dir) / f"model_{int(final_it)}.pt"
            if not final_path.exists():
                runner.save(str(final_path))
                print(f"[INFO] Saved final checkpoint file: {final_path}", flush=True)
        except Exception as e:
            print(f"[WARN] Failed to save final checkpoint: {e}", flush=True)

        if not args.headless:
            print("Training finished. Viewer will remain open; press Ctrl+C to exit.")
            try:
                while app.is_running():
                    app.update()
            except KeyboardInterrupt:
                pass
    except _EarlyStop as e:
        print(f"[EARLY_STOP] {e}", flush=True)
        try:
            final_it = stop_it
            if final_it is None:
                final_it = getattr(runner, "current_learning_iteration", None)
            if final_it is None:
                final_it = runner_cfg.max_iterations
            final_path = Path(log_dir) / f"model_{int(final_it)}.pt"
            if not final_path.exists():
                runner.save(str(final_path))
                print(f"[INFO] Saved early-stop checkpoint file: {final_path}", flush=True)
        except Exception as save_e:
            print(f"[WARN] Failed to save early-stop checkpoint: {save_e}", flush=True)
    except Exception:
        import traceback

        print("[DBG] runner.learn raised exception:", flush=True)
        traceback.print_exc()
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        if checks_file is not None:
            checks_file.close()
        log_file.close()
        env.close()
        app.close()


if __name__ == "__main__":
    main()
