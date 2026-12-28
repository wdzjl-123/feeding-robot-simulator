#!/usr/bin/env python3
"""
Make a key-metrics CSV for multiple RM65 evaluation JSONs (baselines + checkpoints).

This is intentionally stdlib-only (no pandas) so it runs inside IsaacLab envs.

Input JSON formats supported:
  - {"summary": {...}, "results": [...]}
  - {"summary": {...}, "per_episode": [...]}
  - {"best": {"final_eval": {"summary": {...}, "per_episode": [...]}}}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _load_eval(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load (summary, per-episode list, raw root dict) from supported eval JSON formats."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Eval JSON must be an object: {path}")

    # Format A: {"summary": {...}, "results": [...]}
    if isinstance(data.get("summary", None), dict) and isinstance(data.get("results", None), list):
        return data["summary"], [r for r in data["results"] if isinstance(r, dict)], data

    # Format A2: {"summary": {...}, "per_episode": [...]}
    if isinstance(data.get("summary", None), dict) and isinstance(data.get("per_episode", None), list):
        return data["summary"], [r for r in data["per_episode"] if isinstance(r, dict)], data

    # Format B: {"best": {"final_eval": {"summary": {...}, "per_episode": [...]}}}
    if (
        isinstance(data.get("best", None), dict)
        and isinstance(data["best"].get("final_eval", None), dict)
        and isinstance(data["best"]["final_eval"].get("summary", None), dict)
        and isinstance(data["best"]["final_eval"].get("per_episode", None), list)
    ):
        return (
            data["best"]["final_eval"]["summary"],
            [r for r in data["best"]["final_eval"]["per_episode"] if isinstance(r, dict)],
            data,
        )

    # Format C: {"summary": {...}} (no per-episode details)
    if isinstance(data.get("summary", None), dict):
        return data["summary"], [], data

    raise ValueError(f"Unrecognized eval JSON format: {path}")


def _fmt4(v: Any) -> str:
    try:
        fv = float(v)
    except Exception:
        return "NA"
    if not math.isfinite(fv):
        return "NA"
    return f"{fv:.4f}"


def _mean_std_from_values(values: list[float]) -> tuple[str, str]:
    if not values:
        return ("NA", "NA")
    mean = sum(values) / float(len(values))
    var = sum((x - mean) ** 2 for x in values) / float(len(values))
    std = math.sqrt(var)
    return (_fmt4(mean), _fmt4(std))


def _mean_std(
    summary: dict[str, Any],
    per_episode: list[dict[str, Any]],
    summary_key: str,
    per_episode_key: str | None = None,
) -> tuple[str, str]:
    v = summary.get(summary_key, None)
    if isinstance(v, dict) and ("mean" in v or "std" in v):
        return (_fmt4(v.get("mean", None)), _fmt4(v.get("std", None)))

    if per_episode:
        k = per_episode_key or summary_key
        values: list[float] = []
        for r in per_episode:
            rv = r.get(k, None)
            if isinstance(rv, bool):
                values.append(float(rv))
            elif isinstance(rv, (int, float)) and math.isfinite(float(rv)):
                values.append(float(rv))
        return _mean_std_from_values(values)

    return ("NA", "NA")


def _task_success_rate(
    summary: dict[str, Any],
    per_episode: list[dict[str, Any]],
    task_success_dist: float | None,
) -> tuple[str, str]:
    """Task success rate.

    Priority order:
      1) If task_success_dist is provided and per-episode data exists:
         task_success = stage2_reached & (mouth_dist_min <= task_success_dist)
      2) delivery_ready_rate (per-episode key: delivery_ready)
      3) delivery_success_rate (per-episode key: delivery_success)
    """
    if task_success_dist is not None and per_episode:
        thr = float(task_success_dist)
        flags: list[float] = []
        for r in per_episode:
            stage2 = r.get("stage2_reached", None)
            if stage2 is None:
                a12 = r.get("advance_12_step", None)
                if isinstance(a12, (int, float)) and math.isfinite(float(a12)):
                    stage2 = float(a12) >= 0.0
                else:
                    stage2 = False
            stage2_ok = bool(float(stage2) > 0.5) if isinstance(stage2, (int, float, bool)) else False

            try:
                dmin = float(r.get("mouth_dist_min", float("inf")))
            except Exception:
                dmin = float("inf")

            ok = stage2_ok and math.isfinite(dmin) and (dmin <= thr)
            flags.append(1.0 if ok else 0.0)
        return _mean_std_from_values(flags)

    ms = _mean_std(summary, per_episode, "delivery_ready_rate", per_episode_key="delivery_ready")
    if ms != ("NA", "NA"):
        return ms
    return _mean_std(summary, per_episode, "delivery_success_rate", per_episode_key="delivery_success")


def _parse_inputs(items: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if "=" in item:
            label, path_s = item.split("=", 1)
            label = label.strip()
            path = Path(path_s.strip())
        else:
            path = Path(item.strip())
            label = path.stem
        out.append((label, path))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a key-metrics CSV for multiple eval JSON files.")
    p.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input as LABEL=path.json (repeatable). If LABEL is omitted, uses file stem.",
    )
    p.add_argument("--out", type=Path, required=True, help="Output CSV path.")
    p.add_argument(
        "--task-success-dist",
        type=float,
        default=None,
        help="Optional override to compute task success from per-episode mouth_dist_min.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    inputs = _parse_inputs(list(args.input))

    rows: list[dict[str, str]] = []
    for idx, (label, path) in enumerate(inputs, 1):
        summary, per_episode, raw = _load_eval(path)

        ckpt = raw.get("checkpoint", None)
        task = raw.get("task", None)

        rows.append(
            {
                "编号": str(idx),
                "方法": str(label),
                "回合数": str(summary.get("episodes", "NA")),
                # scoop metrics (before feed metrics)
                "舀取产出_max_mean": _mean_std(summary, per_episode, "scoop_yield_max")[0],
                "舀取产出_max_std": _mean_std(summary, per_episode, "scoop_yield_max")[1],
                "留存率_mean": _mean_std(summary, per_episode, "retention_rate")[0],
                "留存率_std": _mean_std(summary, per_episode, "retention_rate")[1],
                # feed metrics
                "喂食剩余_end_mean": _mean_std(summary, per_episode, "feed_yield_end")[0],
                "喂食剩余_end_std": _mean_std(summary, per_episode, "feed_yield_end")[1],
                "任务成功率_mean": _task_success_rate(summary, per_episode, args.task_success_dist)[0],
                "任务成功率_std": _task_success_rate(summary, per_episode, args.task_success_dist)[1],
                "喂食口距最小值_mean": _mean_std(summary, per_episode, "mouth_dist_min")[0],
                "喂食口距最小值_std": _mean_std(summary, per_episode, "mouth_dist_min")[1],
                # safety
                "嘴部最大力_mean": _mean_std(summary, per_episode, "mouth_F_max")[0],
                "嘴部最大力_std": _mean_std(summary, per_episode, "mouth_F_max")[1],
                "面部最大力_mean": _mean_std(summary, per_episode, "face_F_max")[0],
                "面部最大力_std": _mean_std(summary, per_episode, "face_F_max")[1],
                # provenance
                "任务": str(task) if task is not None else "NA",
                "checkpoint": str(ckpt) if ckpt is not None else "NA",
                "产物": str(path),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"[INFO] Wrote CSV: {args.out}")


if __name__ == "__main__":
    main()

