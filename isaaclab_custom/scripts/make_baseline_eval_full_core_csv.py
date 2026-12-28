#!/usr/bin/env python3
"""
Generate a compact, core-metrics CSV for RM65 feeding baselines.

This is intentionally stdlib-only (no pandas) so it runs inside IsaacLab envs.

Example:
  python scripts/make_baseline_eval_full_core_csv.py \
    --park-fsm-json outputs/park_fsm/park_fsm_baseline_full_with_feed_20260112.json \
    --traj-improve-json outputs/traj_improve/traj_improve_rhodes_veloso_full_with_feed_20260112.json \
    --out outputs/baseline_eval_full_core.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _load_eval(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load (summary, per-episode list) from supported eval JSON formats."""
    data = json.loads(path.read_text())

    # Format A: {"summary": {...}, "results": [...]}
    if (
        isinstance(data, dict)
        and isinstance(data.get("summary", None), dict)
        and isinstance(data.get("results", None), list)
    ):
        return data["summary"], [r for r in data["results"] if isinstance(r, dict)]

    # Format A2: {"summary": {...}, "per_episode": [...]}
    if (
        isinstance(data, dict)
        and isinstance(data.get("summary", None), dict)
        and isinstance(data.get("per_episode", None), list)
    ):
        return data["summary"], [r for r in data["per_episode"] if isinstance(r, dict)]

    # Format B: {"best": {"final_eval": {"summary": {...}, "per_episode": [...]}}}
    if (
        isinstance(data, dict)
        and isinstance(data.get("best", None), dict)
        and isinstance(data["best"].get("final_eval", None), dict)
        and isinstance(data["best"]["final_eval"].get("summary", None), dict)
        and isinstance(data["best"]["final_eval"].get("per_episode", None), list)
    ):
        return data["best"]["final_eval"]["summary"], [
            r for r in data["best"]["final_eval"]["per_episode"] if isinstance(r, dict)
        ]

    # Format C: {"summary": {...}} (no per-episode details)
    if isinstance(data, dict) and isinstance(data.get("summary", None), dict):
        return data["summary"], []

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
        mean = v.get("mean", None)
        std = v.get("std", None)
        return (_fmt4(mean), _fmt4(std))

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


def _stage2_reached(summary: dict[str, Any], per_episode: list[dict[str, Any]]) -> tuple[str, str]:
    """Try to get stage2_reached as a rate, with fallbacks."""
    ms = _mean_std(summary, per_episode, "stage2_reached")
    if ms != ("NA", "NA"):
        return ms
    # Fallback: infer from advance_12_step (>=0 means entered stage 2 at least once)
    if per_episode and any("advance_12_step" in r for r in per_episode):
        flags: list[float] = []
        for r in per_episode:
            v = r.get("advance_12_step", None)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                flags.append(1.0 if float(v) >= 0.0 else 0.0)
        return _mean_std_from_values(flags)
    return ("NA", "NA")


def _task_success_rate(
    summary: dict[str, Any],
    per_episode: list[dict[str, Any]],
    task_success_dist: float | None,
) -> tuple[str, str]:
    """Task success (任务成功率).

    Priority order:
      1) If task_success_dist is provided and per-episode data exists:
         task_success = stage2_reached & (mouth_dist_min <= task_success_dist)
         (equivalent to a 1-step "close-to-mouth" criterion; more discriminative than hard contact).
      2) delivery_ready (from eval JSON; may include a hold-steps requirement).
      3) delivery_success (touch-based; ContactEval-style).
    """
    if task_success_dist is not None and per_episode:
        flags: list[float] = []
        thr = float(task_success_dist)
        for r in per_episode:
            stage2 = r.get("stage2_reached", None)
            if stage2 is None:
                a12 = r.get("advance_12_step", None)
                if isinstance(a12, (int, float)) and math.isfinite(float(a12)):
                    stage2 = float(a12) >= 0.0
                else:
                    stage2 = False
            stage2_ok = bool(float(stage2) > 0.5) if isinstance(stage2, (int, float, bool)) else False

            dmin = r.get("mouth_dist_min", None)
            try:
                dmin_f = float(dmin)
            except Exception:
                dmin_f = float("inf")
            ok = stage2_ok and math.isfinite(dmin_f) and (dmin_f <= thr)
            flags.append(1.0 if ok else 0.0)
        return _mean_std_from_values(flags)

    ms = _mean_std(summary, per_episode, "delivery_ready_rate", per_episode_key="delivery_ready")
    if ms != ("NA", "NA"):
        return ms
    return _mean_std(summary, per_episode, "delivery_success_rate", per_episode_key="delivery_success")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make baseline_eval_full_core.csv (core metrics + Chinese headers).")
    p.add_argument("--park-fsm-json", type=Path, required=True)
    p.add_argument("--traj-improve-json", type=Path, required=True)
    p.add_argument(
        "--preset",
        type=str,
        default="key",
        choices=("key", "full_core"),
        help="Which columns to export: key = minimal proof metrics, full_core = debug-friendly core set.",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--park-fsm-name", type=str, default="规则FSM（Park风格）")
    p.add_argument("--traj-improve-name", type=str, default="轨迹改进（CEM，Rhodes&Veloso风格）")
    p.add_argument(
        "--task-success-dist",
        type=float,
        default=None,
        help="Override task success distance threshold (m) computed from per-episode mouth_dist_min (stage2 only).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.out is None:
        args.out = Path("outputs/baseline_eval_key.csv" if args.preset == "key" else "outputs/baseline_eval_full_core.csv")

    rows: list[dict[str, str]] = []

    # Baseline 1: Park-style FSM
    s1, e1 = _load_eval(args.park_fsm_json)
    ts1 = _task_success_rate(s1, e1, args.task_success_dist)
    if args.preset == "key":
        rows.append(
            {
                "基线": "1",
                "方法": args.park_fsm_name,
                "回合数": str(s1.get("episodes", "NA")),
                "舀取产出_max_mean": _mean_std(s1, e1, "scoop_yield_max")[0],
                "舀取产出_max_std": _mean_std(s1, e1, "scoop_yield_max")[1],
                "留存率_mean": _mean_std(s1, e1, "retention_rate")[0],
                "留存率_std": _mean_std(s1, e1, "retention_rate")[1],
                "喂食剩余_end_mean": _mean_std(s1, e1, "feed_yield_end")[0],
                "喂食剩余_end_std": _mean_std(s1, e1, "feed_yield_end")[1],
                "任务成功率_mean": ts1[0],
                "任务成功率_std": ts1[1],
                "喂食口距最小值_mean": _mean_std(s1, e1, "mouth_dist_min")[0],
                "喂食口距最小值_std": _mean_std(s1, e1, "mouth_dist_min")[1],
                "嘴部最大力_mean": _mean_std(s1, e1, "mouth_F_max")[0],
                "嘴部最大力_std": _mean_std(s1, e1, "mouth_F_max")[1],
                "面部最大力_mean": _mean_std(s1, e1, "face_F_max")[0],
                "面部最大力_std": _mean_std(s1, e1, "face_F_max")[1],
                "产物": str(args.park_fsm_json),
            }
        )
    else:
        rows.append(
            {
                "基线": "1",
                "方法": args.park_fsm_name,
                "回合数": str(s1.get("episodes", "NA")),
                "成功率_mean": _mean_std(s1, e1, "success_rate", per_episode_key="success")[0],
                "成功率_std": _mean_std(s1, e1, "success_rate", per_episode_key="success")[1],
                "到达喂食阶段(stage2)_mean": _stage2_reached(s1, e1)[0],
                "到达喂食阶段(stage2)_std": _stage2_reached(s1, e1)[1],
                "触嘴率_mean": _mean_std(s1, e1, "mouth_touch_rate", per_episode_key="mouth_touched")[0],
                "触嘴率_std": _mean_std(s1, e1, "mouth_touch_rate", per_episode_key="mouth_touched")[1],
                "舀取产出_max_mean": _mean_std(s1, e1, "scoop_yield_max")[0],
                "舀取产出_max_std": _mean_std(s1, e1, "scoop_yield_max")[1],
                "舀取产出_end_mean": _mean_std(s1, e1, "scoop_yield_end")[0],
                "舀取产出_end_std": _mean_std(s1, e1, "scoop_yield_end")[1],
                "留存率_mean": _mean_std(s1, e1, "retention_rate")[0],
                "留存率_std": _mean_std(s1, e1, "retention_rate")[1],
                "喂食剩余_end_mean": _mean_std(s1, e1, "feed_yield_end")[0],
                "喂食剩余_end_std": _mean_std(s1, e1, "feed_yield_end")[1],
                "任务成功率_mean": ts1[0],
                "任务成功率_std": ts1[1],
                "喂食口距最小值_mean": _mean_std(s1, e1, "mouth_dist_min")[0],
                "喂食口距最小值_std": _mean_std(s1, e1, "mouth_dist_min")[1],
                "碰撞率(bowl)_mean": _mean_std(s1, e1, "bowl_contact_rate")[0],
                "碰撞率(bowl)_std": _mean_std(s1, e1, "bowl_contact_rate")[1],
                "碰撞次数(bowl)_mean": _mean_std(s1, e1, "bowl_contact_events")[0],
                "碰撞次数(bowl)_std": _mean_std(s1, e1, "bowl_contact_events")[1],
                "碰撞最大力(bowl)_mean": _mean_std(s1, e1, "bowl_contact_force_max")[0],
                "碰撞最大力(bowl)_std": _mean_std(s1, e1, "bowl_contact_force_max")[1],
                "碰撞力RMS(bowl)_mean": _mean_std(s1, e1, "bowl_contact_force_rms")[0],
                "碰撞力RMS(bowl)_std": _mean_std(s1, e1, "bowl_contact_force_rms")[1],
                "嘴部接触次数_mean": _mean_std(s1, e1, "mouth_collision_event_count")[0],
                "嘴部接触次数_std": _mean_std(s1, e1, "mouth_collision_event_count")[1],
                "嘴部最大力_mean": _mean_std(s1, e1, "mouth_F_max")[0],
                "嘴部最大力_std": _mean_std(s1, e1, "mouth_F_max")[1],
                "嘴部力RMS_mean": _mean_std(s1, e1, "mouth_F_rms")[0],
                "嘴部力RMS_std": _mean_std(s1, e1, "mouth_F_rms")[1],
                "面部接触次数_mean": _mean_std(s1, e1, "face_collision_event_count")[0],
                "面部接触次数_std": _mean_std(s1, e1, "face_collision_event_count")[1],
                "面部最大力_mean": _mean_std(s1, e1, "face_F_max")[0],
                "面部最大力_std": _mean_std(s1, e1, "face_F_max")[1],
                "面部力RMS_mean": _mean_std(s1, e1, "face_F_rms")[0],
                "面部力RMS_std": _mean_std(s1, e1, "face_F_rms")[1],
                "越位率(oob)_mean": _mean_std(s1, e1, "oob_rate")[0],
                "越位率(oob)_std": _mean_std(s1, e1, "oob_rate")[1],
                "安全夹紧触发率_mean": _mean_std(s1, e1, "safety_oob_any")[0],
                "安全夹紧触发率_std": _mean_std(s1, e1, "safety_oob_any")[1],
                "安全速度缩放最小值_mean": _mean_std(s1, e1, "safety_lin_scale_min")[0],
                "安全速度缩放最小值_std": _mean_std(s1, e1, "safety_lin_scale_min")[1],
                "回合步数_mean": _mean_std(s1, e1, "episode_steps")[0],
                "回合步数_std": _mean_std(s1, e1, "episode_steps")[1],
                "产物": str(args.park_fsm_json),
            }
        )

    # Baseline 2: Trajectory-improvement
    s2, e2 = _load_eval(args.traj_improve_json)
    ts2 = _task_success_rate(s2, e2, args.task_success_dist)
    if args.preset == "key":
        rows.append(
            {
                "基线": "2",
                "方法": args.traj_improve_name,
                "回合数": str(s2.get("episodes", "NA")),
                "舀取产出_max_mean": _mean_std(s2, e2, "scoop_yield_max")[0],
                "舀取产出_max_std": _mean_std(s2, e2, "scoop_yield_max")[1],
                "留存率_mean": _mean_std(s2, e2, "retention_rate")[0],
                "留存率_std": _mean_std(s2, e2, "retention_rate")[1],
                "喂食剩余_end_mean": _mean_std(s2, e2, "feed_yield_end")[0],
                "喂食剩余_end_std": _mean_std(s2, e2, "feed_yield_end")[1],
                "任务成功率_mean": ts2[0],
                "任务成功率_std": ts2[1],
                "喂食口距最小值_mean": _mean_std(s2, e2, "mouth_dist_min")[0],
                "喂食口距最小值_std": _mean_std(s2, e2, "mouth_dist_min")[1],
                "嘴部最大力_mean": _mean_std(s2, e2, "mouth_F_max")[0],
                "嘴部最大力_std": _mean_std(s2, e2, "mouth_F_max")[1],
                "面部最大力_mean": _mean_std(s2, e2, "face_F_max")[0],
                "面部最大力_std": _mean_std(s2, e2, "face_F_max")[1],
                "产物": str(args.traj_improve_json),
            }
        )
    else:
        rows.append(
            {
                "基线": "2",
                "方法": args.traj_improve_name,
                "回合数": str(s2.get("episodes", "NA")),
                "成功率_mean": _mean_std(s2, e2, "success_rate", per_episode_key="success")[0],
                "成功率_std": _mean_std(s2, e2, "success_rate", per_episode_key="success")[1],
                "到达喂食阶段(stage2)_mean": _stage2_reached(s2, e2)[0],
                "到达喂食阶段(stage2)_std": _stage2_reached(s2, e2)[1],
                "触嘴率_mean": _mean_std(s2, e2, "mouth_touch_rate", per_episode_key="mouth_touched")[0],
                "触嘴率_std": _mean_std(s2, e2, "mouth_touch_rate", per_episode_key="mouth_touched")[1],
                "舀取产出_max_mean": _mean_std(s2, e2, "scoop_yield_max")[0],
                "舀取产出_max_std": _mean_std(s2, e2, "scoop_yield_max")[1],
                "舀取产出_end_mean": _mean_std(s2, e2, "scoop_yield_end")[0],
                "舀取产出_end_std": _mean_std(s2, e2, "scoop_yield_end")[1],
                "留存率_mean": _mean_std(s2, e2, "retention_rate")[0],
                "留存率_std": _mean_std(s2, e2, "retention_rate")[1],
                "喂食剩余_end_mean": _mean_std(s2, e2, "feed_yield_end")[0],
                "喂食剩余_end_std": _mean_std(s2, e2, "feed_yield_end")[1],
                "任务成功率_mean": ts2[0],
                "任务成功率_std": ts2[1],
                "喂食口距最小值_mean": _mean_std(s2, e2, "mouth_dist_min")[0],
                "喂食口距最小值_std": _mean_std(s2, e2, "mouth_dist_min")[1],
                "碰撞率(bowl)_mean": _mean_std(s2, e2, "bowl_contact_rate")[0],
                "碰撞率(bowl)_std": _mean_std(s2, e2, "bowl_contact_rate")[1],
                "碰撞次数(bowl)_mean": _mean_std(s2, e2, "bowl_contact_events")[0],
                "碰撞次数(bowl)_std": _mean_std(s2, e2, "bowl_contact_events")[1],
                "碰撞最大力(bowl)_mean": _mean_std(s2, e2, "bowl_contact_force_max")[0],
                "碰撞最大力(bowl)_std": _mean_std(s2, e2, "bowl_contact_force_max")[1],
                "碰撞力RMS(bowl)_mean": _mean_std(s2, e2, "bowl_contact_force_rms")[0],
                "碰撞力RMS(bowl)_std": _mean_std(s2, e2, "bowl_contact_force_rms")[1],
                "嘴部接触次数_mean": _mean_std(s2, e2, "mouth_collision_event_count")[0],
                "嘴部接触次数_std": _mean_std(s2, e2, "mouth_collision_event_count")[1],
                "嘴部最大力_mean": _mean_std(s2, e2, "mouth_F_max")[0],
                "嘴部最大力_std": _mean_std(s2, e2, "mouth_F_max")[1],
                "嘴部力RMS_mean": _mean_std(s2, e2, "mouth_F_rms")[0],
                "嘴部力RMS_std": _mean_std(s2, e2, "mouth_F_rms")[1],
                "面部接触次数_mean": _mean_std(s2, e2, "face_collision_event_count")[0],
                "面部接触次数_std": _mean_std(s2, e2, "face_collision_event_count")[1],
                "面部最大力_mean": _mean_std(s2, e2, "face_F_max")[0],
                "面部最大力_std": _mean_std(s2, e2, "face_F_max")[1],
                "面部力RMS_mean": _mean_std(s2, e2, "face_F_rms")[0],
                "面部力RMS_std": _mean_std(s2, e2, "face_F_rms")[1],
                "越位率(oob)_mean": _mean_std(s2, e2, "oob_rate")[0],
                "越位率(oob)_std": _mean_std(s2, e2, "oob_rate")[1],
                "安全夹紧触发率_mean": _mean_std(s2, e2, "safety_oob_any")[0],
                "安全夹紧触发率_std": _mean_std(s2, e2, "safety_oob_any")[1],
                "安全速度缩放最小值_mean": _mean_std(s2, e2, "safety_lin_scale_min")[0],
                "安全速度缩放最小值_std": _mean_std(s2, e2, "safety_lin_scale_min")[1],
                "回合步数_mean": _mean_std(s2, e2, "episode_steps")[0],
                "回合步数_std": _mean_std(s2, e2, "episode_steps")[1],
                "产物": str(args.traj_improve_json),
            }
        )

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"[INFO] Wrote CSV: {out_path}")


if __name__ == "__main__":
    main()
