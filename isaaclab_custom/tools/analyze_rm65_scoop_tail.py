#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")


DEFAULT_KEYS = (
    # Absolute (not reward-gated) particle metrics (if enabled)
    "Metrics/ee_pose/scoop_yield_max",
    "Metrics/ee_pose/scoop_yield_end",
    "Metrics/ee_pose/spill_rate_max",
    "Metrics/ee_pose/spill_rate_end",
    # Scoop phase/progress
    "Metrics/ee_pose/scoop_phase",
    "Metrics/ee_pose/scoop_progress_max",
    "Metrics/ee_pose/scoop_sweep_prog_max",
    "Metrics/ee_pose/scoop_lift_prog_max",
    # Reward-gated signals (useful but can be 0 early)
    "Episode_Reward/scoop_lift_above_rim",
    "Episode_Reward/food_particle_scoop",
    "Episode_Reward/food_particle_retain",
    "Episode_Reward/food_particle_spill",
)


def _parse_float(raw: str) -> float | None:
    s = raw.strip()
    if s in ("inf", "+inf", "Infinity", "+Infinity"):
        return math.inf
    if s in ("-inf", "-Infinity"):
        return -math.inf
    try:
        return float(s)
    except ValueError:
        return None


def _parse_log(path: Path, keys: set[str]):
    blocks: list[dict] = []
    current: dict | None = None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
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
            if key not in keys:
                continue
            fval = _parse_float(val)
            if fval is None:
                continue
            current["metrics"][key] = fval
    if current is not None:
        blocks.append(current)
    return blocks


def _stat(vals: list[float]):
    if not vals:
        return None
    n = len(vals)
    nz = sum(1 for v in vals if v > 0.0)
    gt1e3 = sum(1 for v in vals if v > 1.0e-3)
    gt1e2 = sum(1 for v in vals if v > 1.0e-2)
    return {
        "n": n,
        "min": min(vals),
        "max": max(vals),
        "mean": sum(vals) / n,
        "last": vals[-1],
        "nonzero_frac": nz / n,
        "gt1e-3_frac": gt1e3 / n,
        "gt1e-2_frac": gt1e2 / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze RM65 scoop/particle metrics from train_log.txt.")
    parser.add_argument("log_path", help="Path to train_log.txt or log directory")
    parser.add_argument("--tail-iters", type=int, default=200, help="Number of last iterations to analyze")
    parser.add_argument(
        "--keys",
        type=str,
        default="",
        help="Comma-separated keys to analyze (default: a curated RM65 scoop set).",
    )
    args = parser.parse_args()

    path = Path(args.log_path)
    if path.is_dir():
        path = path / "train_log.txt"
    if not path.exists():
        raise SystemExit(f"train_log.txt not found: {path}")

    keys = set(DEFAULT_KEYS)
    if args.keys.strip():
        keys = {k.strip() for k in args.keys.split(",") if k.strip()}
    blocks = _parse_log(path, keys)
    if not blocks:
        raise SystemExit("No iterations found in log.")

    tail = blocks[-args.tail_iters :]
    n = len(tail)

    def series(key: str) -> list[float]:
        return [b["metrics"][key] for b in tail if key in b["metrics"]]

    print(f"[Tail] log={path}")
    print(f"[Tail] iters={n} (requested {args.tail_iters})")
    for key in sorted(keys):
        vals = series(key)
        s = _stat(vals)
        if s is None:
            print(f"[Tail] {key}: MISSING")
            continue
        print(
            f"[Tail] {key}: mean={s['mean']:.6g} min={s['min']:.6g} max={s['max']:.6g} last={s['last']:.6g} "
            f"nz={s['nonzero_frac']:.3f} >1e-3={s['gt1e-3_frac']:.3f} >1e-2={s['gt1e-2_frac']:.3f}"
        )

    # Lightweight, actionable hint for the most common “scoop but no retain” failure mode.
    yield_end = series("Metrics/ee_pose/scoop_yield_end")
    lift_above = series("Episode_Reward/scoop_lift_above_rim")
    retain = series("Episode_Reward/food_particle_retain")
    if yield_end and lift_above and retain:
        yield_mean = sum(yield_end) / len(yield_end)
        lift_mean = sum(lift_above) / len(lift_above)
        retain_mean = sum(retain) / len(retain)
        if yield_mean > 0.05 and lift_mean < 1.0e-4 and retain_mean == 0.0:
            print(
                "[Hint] scoop_yield_end is non-trivial but lift_above_rim/retain are ~0.\n"
                "       Common cause: commanded lift target is below the retain gate.\n"
                "       Try increasing `RM65_SCOOP_AUTO_LIFT_MARGIN_M` and/or reducing `RM65_FOOD_LIFT_MARGIN_M`."
            )


if __name__ == "__main__":
    main()

