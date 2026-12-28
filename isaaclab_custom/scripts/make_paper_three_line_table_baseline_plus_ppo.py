#!/usr/bin/env python3
"""
Generate paper-friendly CSV tables (mean±std + numeric stats) for RM65 ContactEval runs.

This script targets the "baseline + PPO" unified-eval folders and adds stage2 contact metrics
(mouth contact force/impulse) to the three-line table.

Stdlib only (no pandas).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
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


def _as_float(x: Any) -> float | None:
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return v


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = sum(values) / float(len(values))
    var = sum((x - mean) ** 2 for x in values) / float(len(values))
    return mean, math.sqrt(var)


def _fmt_pm(mean: float | None, std: float | None, *, decimals: int) -> str:
    if mean is None or not math.isfinite(float(mean)):
        return "NA"
    if std is None or not math.isfinite(float(std)):
        std = 0.0
    return f"{float(mean):.{decimals}f}±{float(std):.{decimals}f}"


def _get_stat(summary: dict[str, Any], key: str) -> tuple[float | None, float | None]:
    v = summary.get(key, None)
    if isinstance(v, dict) and ("mean" in v or "std" in v):
        return _as_float(v.get("mean", None)), _as_float(v.get("std", None))
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v), None
    return None, None


def _stage2_reached(ep: dict[str, Any]) -> bool:
    v = ep.get("stage2_reached", None)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v) > 0.5
    a12 = ep.get("advance_12_step", None)
    if isinstance(a12, (int, float)) and math.isfinite(float(a12)):
        return float(a12) >= 0.0
    return False


def _mean_std_from_episode_key(
    episodes: list[dict[str, Any]],
    key: str,
    *,
    stage2_only: bool,
) -> tuple[float | None, float | None]:
    vals: list[float] = []
    for ep in episodes:
        if stage2_only and not _stage2_reached(ep):
            continue
        v = _as_float(ep.get(key, None))
        if v is None:
            continue
        vals.append(float(v))
    return _mean_std(vals)


def _guess_particle_count(summary: dict[str, Any], raw: dict[str, Any], path: Path) -> int | None:
    for obj in (summary, raw):
        v = obj.get("food_particle_count", None)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return int(v)
    m = re.search(r"_p(\\d+)", path.stem)
    if m:
        return int(m.group(1))
    return None


def _guess_method(path: Path, raw: dict[str, Any]) -> str:
    name = path.name
    if name.startswith("park_fsm"):
        return "Park-FSM"
    if name.startswith("traj_improve"):
        return "Traj-Improve"
    if name.startswith("ppo_") or isinstance(raw.get("checkpoint", None), str):
        hint = f"{raw.get('checkpoint','')} {name}".lower()
        # Explicit paper methods (main + ablations)
        if any(k in hint for k in ("ppo_full", "full_semcalib")):
            return "PPO-Full"
        if any(k in hint for k in ("ppo_abla", "abla_", "pointscoop", "point_scoop")):
            return "PPO-AblA"
        if any(k in hint for k in ("ppo_ablb", "ablb_", "fixedsem", "fixed_sem")):
            return "PPO-AblB"
        if "tightwp" in hint:
            return "PPO_tightwp"
        if "carry_warmup" in hint:
            return "PPO_carry_warmup"
        if "from_gatefix_best" in hint or "gatefix_best" in hint:
            return "PPO_gatefix_best"
        return "PPO"
    return path.stem


@dataclass(frozen=True)
class RowSpec:
    method: str
    particles: int
    path: Path
    summary: dict[str, Any]
    per_episode: list[dict[str, Any]]


def _select_latest_by_key(items: list[RowSpec]) -> dict[tuple[str, int], RowSpec]:
    """If multiple JSONs map to same (method, particles), keep latest mtime."""
    best: dict[tuple[str, int], RowSpec] = {}
    for it in items:
        key = (it.method, it.particles)
        if key not in best or it.path.stat().st_mtime > best[key].path.stat().st_mtime:
            best[key] = it
    return best


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make paper CSV tables for baseline + PPO unified evals.")
    p.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("outputs/baselines/paper/runs_unified_20260202"),
        help="Directory containing baseline JSON outputs.",
    )
    p.add_argument(
        "--ppo-dir",
        type=Path,
        default=Path("outputs/baselines/paper/runs_ppo_unified_20260202"),
        help="Directory containing PPO JSON outputs.",
    )
    p.add_argument(
        "--out-three-line",
        type=Path,
        default=Path("outputs/baselines/paper/paper_three_line_table_baseline_plus_ppo_20260202.csv"),
        help="Output CSV path for paper three-line table (mean±std strings).",
    )
    p.add_argument(
        "--out-stats",
        type=Path,
        default=Path("outputs/baselines/paper/paper_table_stats_baseline_plus_ppo_20260202.csv"),
        help="Output CSV path for numeric mean/std columns.",
    )
    p.add_argument("--decimals", type=int, default=4, help="Decimals for mean±std formatting.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[RowSpec] = []

    for d in (args.baseline_dir, args.ppo_dir):
        if not d.exists():
            continue
        for path in sorted(d.glob("*.json")):
            summary, per_episode, raw = _load_eval(path)
            particles = _guess_particle_count(summary, raw, path)
            if particles is None:
                continue
            method = _guess_method(path, raw)
            rows.append(RowSpec(method=method, particles=int(particles), path=path, summary=summary, per_episode=per_episode))

    selected = _select_latest_by_key(rows)

    method_order = [
        "Park-FSM",
        "Traj-Improve",
        "PPO-Full",
        "PPO-AblA",
        "PPO-AblB",
        "PPO_tightwp",
        "PPO_gatefix_best",
        "PPO_carry_warmup",
        "PPO",
    ]
    sorted_keys = sorted(
        selected.keys(),
        key=lambda k: (method_order.index(k[0]) if k[0] in method_order else 999, int(k[1])),
    )

    stats_rows: list[dict[str, str]] = []
    three_rows: list[dict[str, str]] = []
    for method, particles in sorted_keys:
        it = selected[(method, particles)]
        s = it.summary
        eps = it.per_episode

        # Primary metrics (from summary when available)
        succ_m, succ_s = _get_stat(s, "success_rate")
        st2_m, st2_s = _get_stat(s, "stage2_reached")
        del_m, del_s = _get_stat(s, "delivery_ready_rate")
        yend_m, yend_s = _get_stat(s, "scoop_yield_end")
        ymax_m, ymax_s = _get_stat(s, "scoop_yield_max")
        ret_m, ret_s = _get_stat(s, "retention_rate")

        # Stage2-only metrics computed from per-episode data for consistency.
        md_m, md_s = _mean_std_from_episode_key(eps, "mouth_dist_min", stage2_only=True)
        mf_m, mf_s = _mean_std_from_episode_key(eps, "mouth_F_max", stage2_only=True)
        mi_m, mi_s = _mean_std_from_episode_key(eps, "mouth_impulse", stage2_only=True)
        mct_m, mct_s = _mean_std_from_episode_key(eps, "mouth_contact_time", stage2_only=True)
        mec_m, mec_s = _mean_std_from_episode_key(eps, "mouth_collision_event_count", stage2_only=True)

        episodes_n = int(s.get("episodes", len(eps) or 0)) if isinstance(s.get("episodes", None), (int, float)) else (len(eps) or 0)

        stats_rows.append(
            {
                "Method": method,
                "Particles": str(int(particles)),
                "Episodes": str(int(episodes_n)),
                "Success_mean": str(succ_m) if succ_m is not None else "NA",
                "Success_std": str(succ_s) if succ_s is not None else "NA",
                "Stage2Reached_mean": str(st2_m) if st2_m is not None else "NA",
                "Stage2Reached_std": str(st2_s) if st2_s is not None else "NA",
                "DeliveryReady_mean": str(del_m) if del_m is not None else "NA",
                "DeliveryReady_std": str(del_s) if del_s is not None else "NA",
                "ScoopYieldEnd_mean": str(yend_m) if yend_m is not None else "NA",
                "ScoopYieldEnd_std": str(yend_s) if yend_s is not None else "NA",
                "ScoopYieldMax_mean": str(ymax_m) if ymax_m is not None else "NA",
                "ScoopYieldMax_std": str(ymax_s) if ymax_s is not None else "NA",
                "Retention_mean": str(ret_m) if ret_m is not None else "NA",
                "Retention_std": str(ret_s) if ret_s is not None else "NA",
                "MouthDistMin_stage2_mean": str(md_m) if md_m is not None else "NA",
                "MouthDistMin_stage2_std": str(md_s) if md_s is not None else "NA",
                "MouthFMax_stage2_mean": str(mf_m) if mf_m is not None else "NA",
                "MouthFMax_stage2_std": str(mf_s) if mf_s is not None else "NA",
                "MouthImpulse_stage2_mean": str(mi_m) if mi_m is not None else "NA",
                "MouthImpulse_stage2_std": str(mi_s) if mi_s is not None else "NA",
                "MouthContactTime_stage2_mean": str(mct_m) if mct_m is not None else "NA",
                "MouthContactTime_stage2_std": str(mct_s) if mct_s is not None else "NA",
                "MouthContactEvents_stage2_mean": str(mec_m) if mec_m is not None else "NA",
                "MouthContactEvents_stage2_std": str(mec_s) if mec_s is not None else "NA",
                "Artifact": str(it.path),
            }
        )

        three_rows.append(
            {
                "Method": method,
                "Particles": str(int(particles)),
                "Success": _fmt_pm(succ_m, succ_s, decimals=int(args.decimals)),
                "Stage2Reached": _fmt_pm(st2_m, st2_s, decimals=int(args.decimals)),
                "DeliveryReady": _fmt_pm(del_m, del_s, decimals=int(args.decimals)),
                "ScoopYieldEnd": _fmt_pm(yend_m, yend_s, decimals=int(args.decimals)),
                "ScoopYieldMax": _fmt_pm(ymax_m, ymax_s, decimals=int(args.decimals)),
                "Retention": _fmt_pm(ret_m, ret_s, decimals=int(args.decimals)),
                "MouthDistMin(stage2)": _fmt_pm(md_m, md_s, decimals=int(args.decimals)),
                "MouthFMax(stage2)": _fmt_pm(mf_m, mf_s, decimals=int(args.decimals)),
                "MouthImpulse(stage2)": _fmt_pm(mi_m, mi_s, decimals=int(args.decimals)),
                "MouthContactTime(stage2)": _fmt_pm(mct_m, mct_s, decimals=int(args.decimals)),
                "MouthContactEvents(stage2)": _fmt_pm(mec_m, mec_s, decimals=int(args.decimals)),
            }
        )

    args.out_stats.parent.mkdir(parents=True, exist_ok=True)
    with args.out_stats.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()) if stats_rows else [])
        w.writeheader()
        for r in stats_rows:
            w.writerow(r)

    args.out_three_line.parent.mkdir(parents=True, exist_ok=True)
    with args.out_three_line.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(three_rows[0].keys()) if three_rows else [])
        w.writeheader()
        for r in three_rows:
            w.writerow(r)

    print(f"[INFO] Wrote: {args.out_three_line}")
    print(f"[INFO] Wrote: {args.out_stats}")


if __name__ == "__main__":
    main()
