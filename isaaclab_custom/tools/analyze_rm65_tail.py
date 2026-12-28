#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re


KEYS = {
    "Episode_Termination/final_waypoint_reached",
    "Metrics/ee_pose/final_reached",
    "Episode_Termination/time_out",
    "Metrics/ee_pose/dist_to_wp",
    "Metrics/ee_pose/pos_threshold_now",
    "Metrics/ee_pose/ori_threshold_now",
    "Metrics/ee_pose/hold_steps_now",
    "Metrics/ee_pose/pos_ok",
    "Metrics/ee_pose/hold_reached",
    "Metrics/ee_pose/hold_counter",
    "Mean reward",
    "Mean episode length",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")


def _parse_log(path: Path):
    blocks = []
    current = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            clean = ANSI_RE.sub("", line).strip()
            m = ITER_RE.search(clean)
            if m:
                if current is not None:
                    blocks.append(current)
                it = int(m.group(1))
                current = {"iter": it, "metrics": {}}
                continue
            if current is None or ":" not in clean:
                continue
            key, val = clean.split(":", 1)
            key = key.strip()
            if key in KEYS:
                try:
                    current["metrics"][key] = float(val.strip())
                except ValueError:
                    pass
    if current is not None:
        blocks.append(current)
    return blocks


def _mean(vals):
    return sum(vals) / len(vals) if vals else None


def _stat(vals):
    if not vals:
        return None
    return {
        "min": min(vals),
        "max": max(vals),
        "mean": _mean(vals),
        "last": vals[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze tail metrics for RM65 waypoint training.")
    parser.add_argument("log_path", help="Path to train_log.txt or log directory")
    parser.add_argument("--tail-iters", type=int, default=200, help="Number of last iterations to analyze")
    parser.add_argument("--min-success", type=float, default=0.8, help="Minimum success rate to consider converged")
    parser.add_argument("--max-timeout", type=float, default=0.1, help="Maximum timeout rate to consider converged")
    parser.add_argument("--max-dist", type=float, default=0.1, help="Maximum dist_to_wp mean to consider converged")
    parser.add_argument(
        "--dist-vs-threshold",
        action="store_true",
        help="Use dist_to_wp <= pos_threshold_now (+margin) instead of max-dist",
    )
    parser.add_argument("--dist-margin", type=float, default=0.02, help="Margin added to pos_threshold_now")
    args = parser.parse_args()

    path = Path(args.log_path)
    if path.is_dir():
        path = path / "train_log.txt"
    if not path.exists():
        raise SystemExit(f"train_log.txt not found: {path}")

    blocks = _parse_log(path)
    if not blocks:
        raise SystemExit("No iterations found in log.")

    tail = blocks[-args.tail_iters :]
    n = len(tail)

    # Pick success metric: prefer termination if present.
    success_key = "Episode_Termination/final_waypoint_reached"
    if not any(success_key in b["metrics"] for b in tail):
        success_key = "Metrics/ee_pose/final_reached"

    def series(key):
        return [b["metrics"][key] for b in tail if key in b["metrics"]]

    success_vals = series(success_key)
    timeout_vals = series("Episode_Termination/time_out")
    dist_vals = series("Metrics/ee_pose/dist_to_wp")
    pos_thr_vals = series("Metrics/ee_pose/pos_threshold_now")
    ori_thr_vals = series("Metrics/ee_pose/ori_threshold_now")
    hold_vals = series("Metrics/ee_pose/hold_steps_now")
    pos_ok_vals = series("Metrics/ee_pose/pos_ok")
    hold_reached_vals = series("Metrics/ee_pose/hold_reached")
    hold_counter_vals = series("Metrics/ee_pose/hold_counter")

    stats = {
        "success_rate": _stat(success_vals),
        "time_out_rate": _stat(timeout_vals),
        "dist_to_wp": _stat(dist_vals),
        "pos_threshold_now": _stat(pos_thr_vals),
        "ori_threshold_now": _stat(ori_thr_vals),
        "hold_steps_now": _stat(hold_vals),
        "pos_ok": _stat(pos_ok_vals),
        "hold_reached": _stat(hold_reached_vals),
        "hold_counter": _stat(hold_counter_vals),
        "mean_reward": _stat(series("Mean reward")),
        "mean_episode_length": _stat(series("Mean episode length")),
    }

    reasons = []
    if not success_vals:
        reasons.append("missing success metric")
    if not timeout_vals:
        reasons.append("missing time_out metric")
    if not dist_vals:
        reasons.append("missing dist_to_wp metric")

    success_rate = stats["success_rate"]["mean"] if stats["success_rate"] else None
    timeout_rate = stats["time_out_rate"]["mean"] if stats["time_out_rate"] else None
    dist_mean = stats["dist_to_wp"]["mean"] if stats["dist_to_wp"] else None
    pos_thr_mean = stats["pos_threshold_now"]["mean"] if stats["pos_threshold_now"] else None

    if success_rate is not None and success_rate < args.min_success:
        reasons.append(f"success_rate {success_rate:.3f} < {args.min_success:.3f}")
    if timeout_rate is not None and timeout_rate > args.max_timeout:
        reasons.append(f"time_out_rate {timeout_rate:.3f} > {args.max_timeout:.3f}")

    if dist_mean is not None:
        if args.dist_vs_threshold and pos_thr_mean is not None:
            if dist_mean > pos_thr_mean + args.dist_margin:
                reasons.append(
                    f"dist_to_wp_mean {dist_mean:.3f} > pos_threshold_now_mean {pos_thr_mean:.3f} + {args.dist_margin:.3f}"
                )
        else:
            if dist_mean > args.max_dist:
                reasons.append(f"dist_to_wp_mean {dist_mean:.3f} > {args.max_dist:.3f}")

    verdict = "CONVERGED" if not reasons else "NOT CONVERGED"

    print(f"[Tail] log={path}")
    print(f"[Tail] iters={n} (requested {args.tail_iters})")
    print(f"[Tail] success_key={success_key}")
    for name, s in stats.items():
        if s is None:
            print(f"[Tail] {name}: MISSING")
        else:
            print(
                f"[Tail] {name}: mean={s['mean']:.4f} min={s['min']:.4f} max={s['max']:.4f} last={s['last']:.4f}"
            )
    print(f"[Tail] verdict={verdict}")
    if reasons:
        print("[Tail] reasons:")
        for r in reasons:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
