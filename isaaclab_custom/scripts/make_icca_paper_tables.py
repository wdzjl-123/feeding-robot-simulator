#!/usr/bin/env python3
"""
Generate ICCA paper tables (Scooping + Delivery/ContactEval) from baseline JSON outputs.

Expected inputs (defaults):
  - Park-FSM: outputs/baselines/paper/runs/park_fsm_contacteval_seed*_ep*.json
  - Traj-Improve: outputs/baselines/paper/runs/traj_improve_contacteval_seed*_finalep*.json

Outputs (defaults):
  - outputs/baselines/paper/Table1_scooping.csv
  - outputs/baselines/paper/Table2_delivery_contacteval.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class EpisodeRecord:
    baseline: str
    seed: int
    particle_count: int
    reward_norm_count: int
    stage2_reached: bool

    # k_t = 1 (scoop stage)
    yield_max: float
    yield_end: float
    retention: float
    spill_max: float
    spill_end: float
    path_dist_mean: float
    progress_end: float

    # k_t = 2 (delivery/contact)
    mouth_dist_min: float
    mouth_near_zone_time: float
    mouth_contact_count: float
    mouth_contact_time: float
    mouth_F_max: float
    mouth_impulse: float


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if not math.isfinite(v):
        return float(default)
    return v


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    return float(sum(vals) / float(len(vals)))


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def _parse_seed_from_path(path: str) -> int:
    m = re.search(r"seed(\d+)", Path(path).name)
    if not m:
        return 0
    return int(m.group(1))


def _parse_particle_count_from_path(path: str) -> int:
    # Convention: *_p300.json / *_p800.json
    m = re.search(r"(?:^|[_-])p(\d+)(?:[_-]|\..*$|$)", Path(path).name)
    if not m:
        return 0
    return int(m.group(1))


def _load_park_fsm(path: str) -> list[EpisodeRecord]:
    seed = _parse_seed_from_path(path)
    data = json.load(open(path, "r"))
    summary = data.get("summary", {}) if isinstance(data, dict) else {}
    particle_count = _safe_int(summary.get("food_particle_count", 0))
    if particle_count <= 0:
        particle_count = _parse_particle_count_from_path(path)
    reward_norm_count = _safe_int(summary.get("food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = int(particle_count) if particle_count > 0 else 0
    eps = data.get("results", [])
    out: list[EpisodeRecord] = []
    for r in eps:
        out.append(
            EpisodeRecord(
                baseline="Park-FSM",
                seed=seed,
                particle_count=int(particle_count),
                reward_norm_count=int(reward_norm_count),
                stage2_reached=bool(_safe_float(r.get("stage2_reached", 0.0)) > 0.5),
                yield_max=_safe_float(r.get("scoop_yield_max", 0.0)),
                yield_end=_safe_float(r.get("scoop_yield_end", 0.0)),
                retention=_safe_float(r.get("retention_rate", 0.0)),
                spill_max=_safe_float(r.get("scoop_spill_max", 0.0)),
                spill_end=_safe_float(r.get("scoop_spill_end", 0.0)),
                path_dist_mean=_safe_float(r.get("scoop_path_dist_mean", 0.0)),
                progress_end=_safe_float(r.get("scoop_progress_end", 0.0)),
                mouth_dist_min=_safe_float(r.get("mouth_dist_min", float("nan")), default=float("nan")),
                mouth_near_zone_time=_safe_float(r.get("mouth_near_zone_time", 0.0)),
                mouth_contact_count=_safe_float(r.get("mouth_collision_event_count", 0.0)),
                mouth_contact_time=_safe_float(r.get("mouth_contact_time", 0.0)),
                mouth_F_max=_safe_float(r.get("mouth_F_max", 0.0)),
                mouth_impulse=_safe_float(r.get("mouth_impulse", 0.0)),
            )
        )
    return out


def _load_traj_improve(path: str) -> list[EpisodeRecord]:
    seed = _parse_seed_from_path(path)
    data = json.load(open(path, "r"))
    final_summary = (
        data.get("best", {})
        .get("final_eval", {})
        .get("summary", {})
    )
    particle_count = _safe_int(final_summary.get("food_particle_count", 0))
    if particle_count <= 0:
        particle_count = _safe_int(data.get("food_particle_count", 0))
    if particle_count <= 0:
        particle_count = _parse_particle_count_from_path(path)
    reward_norm_count = _safe_int(final_summary.get("food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = _safe_int(data.get("food_reward_norm_count", 0))
    if reward_norm_count <= 0:
        reward_norm_count = int(particle_count) if particle_count > 0 else 0
    eps = (
        data.get("best", {})
        .get("final_eval", {})
        .get("per_episode", [])
    )
    out: list[EpisodeRecord] = []
    for r in eps:
        out.append(
            EpisodeRecord(
                baseline="Traj-Improve",
                seed=seed,
                particle_count=int(particle_count),
                reward_norm_count=int(reward_norm_count),
                stage2_reached=bool(_safe_float(r.get("stage2_reached", 0.0)) > 0.5),
                yield_max=_safe_float(r.get("scoop_yield_max", 0.0)),
                yield_end=_safe_float(r.get("scoop_yield_end", 0.0)),
                retention=_safe_float(r.get("retention_rate", 0.0)),
                spill_max=_safe_float(r.get("scoop_spill_max", 0.0)),
                spill_end=_safe_float(r.get("scoop_spill_end", 0.0)),
                path_dist_mean=_safe_float(r.get("path_dist_mean", 0.0)),
                progress_end=_safe_float(r.get("progress_end", 0.0)),
                mouth_dist_min=_safe_float(r.get("mouth_dist_min", float("nan")), default=float("nan")),
                mouth_near_zone_time=_safe_float(r.get("mouth_near_zone_time", 0.0)),
                mouth_contact_count=_safe_float(r.get("mouth_collision_event_count", 0.0)),
                mouth_contact_time=_safe_float(r.get("mouth_contact_time", 0.0)),
                mouth_F_max=_safe_float(r.get("mouth_F_max", 0.0)),
                mouth_impulse=_safe_float(r.get("mouth_impulse", 0.0)),
            )
        )
    return out


def _write_table1(
    out_path: Path,
    rows: list[dict[str, Any]],
    *,
    key_metrics: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        if key_metrics:
            fieldnames = [
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                # key scooping metrics (6–7)
                "scoop_success_rate",
                "yield_max_mean",
                "yield_end_mean",
                "retention_mean",
                "spill_end_mean",
                "path_dist_mean",
                "progress_end_mean",
            ]
        else:
            fieldnames = [
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                "scoop_success_rate",
                "yield_max_mean",
                "yield_end_mean",
                "retention_mean",
                "spill_max_mean",
                "spill_end_mean",
                "path_dist_mean",
                "progress_end_mean",
            ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_table2(
    out_path: Path,
    rows: list[dict[str, Any]],
    *,
    key_metrics: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        if key_metrics:
            fieldnames = [
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                # key delivery metrics (mouth-only; 6–7)
                "stage2_reached_rate",
                "mouth_dist_min_mean",
                "mouth_near_zone_time_mean",
                "mouth_contact_count_mean",
                "mouth_contact_time_mean",
                "mouth_F_max_mean",
                "mouth_impulse_mean",
            ]
        else:
            fieldnames = [
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                "stage2_reached_rate",
                "stage2_episodes",
                "mouth_contact_count_mean",
                "mouth_contact_time_mean",
                "mouth_F_max_mean",
                "mouth_impulse_mean",
                "mouth_dist_min_mean",
                "mouth_near_zone_time_mean",
            ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_combined(
    out_path: Path,
    rows: list[dict[str, Any]],
    *,
    key_metrics: bool,
) -> None:
    """Write a single CSV containing both scooping + delivery metrics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        if key_metrics:
            fieldnames = [
                # identity
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                # Table 1 (Scooping) key metrics
                "scoop_success_rate",
                "yield_max_mean",
                "yield_end_mean",
                "retention_mean",
                "spill_end_mean",
                "path_dist_mean",
                "progress_end_mean",
                # Table 2 (Delivery) key metrics
                "stage2_reached_rate",
                "mouth_dist_min_mean",
                "mouth_near_zone_time_mean",
                "mouth_contact_count_mean",
                "mouth_contact_time_mean",
                "mouth_F_max_mean",
                "mouth_impulse_mean",
            ]
        else:
            fieldnames = [
                # identity
                "baseline",
                "seed",
                "particle_count",
                "reward_norm_count",
                "episodes",
                # Table 1 (Scooping)
                "scoop_success_rate",
                "yield_max_mean",
                "yield_end_mean",
                "retention_mean",
                "spill_max_mean",
                "spill_end_mean",
                "path_dist_mean",
                "progress_end_mean",
                # Table 2 (Delivery / mouth-only)
                "stage2_reached_rate",
                "stage2_episodes",
                "mouth_contact_count_mean",
                "mouth_contact_time_mean",
                "mouth_F_max_mean",
                "mouth_impulse_mean",
                "mouth_dist_min_mean",
                "mouth_near_zone_time_mean",
            ]
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _summarize_table1(
    episodes: list[EpisodeRecord],
    *,
    yield_thr: float,
    yield_thr_count: float | None,
    progress_thr: float | None,
    path_dist_thr: float | None,
) -> dict[str, Any]:
    def success(e: EpisodeRecord) -> bool:
        if yield_thr_count is not None:
            denom = int(e.reward_norm_count) if int(e.reward_norm_count) > 0 else int(e.particle_count)
            denom = int(denom) if int(denom) > 0 else 1
            ok = e.yield_end >= (float(yield_thr_count) / float(denom))
        else:
            ok = e.yield_end >= float(yield_thr)
        if progress_thr is not None:
            ok = ok and (e.progress_end >= float(progress_thr))
        if path_dist_thr is not None:
            ok = ok and (e.path_dist_mean <= float(path_dist_thr))
        return bool(ok)

    succ_rate = _mean([1.0 if success(e) else 0.0 for e in episodes])
    return {
        "episodes": len(episodes),
        "scoop_success_rate": succ_rate,
        "yield_max_mean": _mean([e.yield_max for e in episodes]),
        "yield_end_mean": _mean([e.yield_end for e in episodes]),
        "retention_mean": _mean([e.retention for e in episodes]),
        "spill_max_mean": _mean([e.spill_max for e in episodes]),
        "spill_end_mean": _mean([e.spill_end for e in episodes]),
        "path_dist_mean": _mean([e.path_dist_mean for e in episodes]),
        "progress_end_mean": _mean([e.progress_end for e in episodes]),
    }


def _summarize_table2(episodes: list[EpisodeRecord]) -> dict[str, Any]:
    stage2_rate = _mean([1.0 if e.stage2_reached else 0.0 for e in episodes])
    stage2_eps = [e for e in episodes if e.stage2_reached]
    return {
        "episodes": len(episodes),
        "stage2_reached_rate": stage2_rate,
        "stage2_episodes": len(stage2_eps),
        # Condition contact metrics on stage2 reached (avoid "never reached mouth => 0" pseudo-advantage).
        "mouth_contact_count_mean": _mean([e.mouth_contact_count for e in stage2_eps]),
        "mouth_contact_time_mean": _mean([e.mouth_contact_time for e in stage2_eps]),
        "mouth_F_max_mean": _mean([e.mouth_F_max for e in stage2_eps]),
        "mouth_impulse_mean": _mean([e.mouth_impulse for e in stage2_eps]),
        # Additional non-contact delivery proxies (to avoid all-zeros when there is no collision).
        "mouth_dist_min_mean": _mean([e.mouth_dist_min for e in stage2_eps]),
        "mouth_near_zone_time_mean": _mean([e.mouth_near_zone_time for e in stage2_eps]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Make ICCA tables from baseline outputs.")
    parser.add_argument(
        "--runs-dir",
        type=str,
        default="outputs/baselines/paper/runs",
        help="Directory containing baseline JSON outputs.",
    )
    parser.add_argument(
        "--park-glob",
        type=str,
        default="park_fsm_contacteval_seed*_ep*.json",
        help="Glob (relative to --runs-dir) for Park-FSM outputs.",
    )
    parser.add_argument(
        "--traj-glob",
        type=str,
        default="traj_improve_contacteval_seed*_finalep*.json",
        help="Glob (relative to --runs-dir) for Traj-Improve outputs.",
    )
    parser.add_argument(
        "--table1-out",
        type=str,
        default="outputs/baselines/paper/Table1_scooping.csv",
        help="Output CSV path for Table 1 (Scooping metrics).",
    )
    parser.add_argument(
        "--table2-out",
        type=str,
        default="outputs/baselines/paper/Table2_delivery_contacteval.csv",
        help="Output CSV path for Table 2 (Delivery/ContactEval metrics).",
    )
    parser.add_argument(
        "--combined-out",
        type=str,
        default=None,
        help="Optional single CSV containing both Table 1 + Table 2 metrics (one row per baseline/seed/particle_count).",
    )
    parser.add_argument(
        "--key-metrics",
        action="store_true",
        help="Write compact tables (6–7 key metrics per table) suitable for paper tables.",
    )
    # Scoop success definition (paper-dependent).
    parser.add_argument(
        "--scoop-success-yield-thr",
        type=float,
        default=0.05,
        help="Scoop Success requires yield_end >= thr (ratio per N_norm; default 0.05 ~= 10 particles / 200).",
    )
    parser.add_argument(
        "--scoop-success-yield-thr-count",
        type=float,
        default=None,
        help=(
            "Optional override: define Scoop Success as end-of-scoop particles >= thr_count (absolute count). "
            "Implemented as yield_end >= thr_count / reward_norm_count (per-run denom)."
        ),
    )
    parser.add_argument(
        "--scoop-success-progress-thr",
        type=float,
        default=0.90,
        help="Optional Scoop Success requires progress_end >= thr. Set negative to disable.",
    )
    parser.add_argument(
        "--scoop-success-pathdist-thr",
        type=float,
        default=0.10,
        help="Optional Scoop Success requires path_dist_mean <= thr. Set negative to disable.",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    park_paths = sorted(glob.glob(str(runs_dir / args.park_glob)))
    traj_paths = sorted(glob.glob(str(runs_dir / args.traj_glob)))
    if not park_paths and not traj_paths:
        raise SystemExit(f"No run files found under: {runs_dir}")

    episodes: list[EpisodeRecord] = []
    for p in park_paths:
        episodes.extend(_load_park_fsm(p))
    for p in traj_paths:
        episodes.extend(_load_traj_improve(p))

    progress_thr = None if float(args.scoop_success_progress_thr) < 0.0 else float(args.scoop_success_progress_thr)
    path_dist_thr = None if float(args.scoop_success_pathdist_thr) < 0.0 else float(args.scoop_success_pathdist_thr)

    # Build rows per baseline per seed, and a baseline-wide aggregate row ("all").
    table1_rows: list[dict[str, Any]] = []
    table2_rows: list[dict[str, Any]] = []
    for baseline in ("Park-FSM", "Traj-Improve"):
        eps_b = [e for e in episodes if e.baseline == baseline]
        if not eps_b:
            continue
        particle_counts = sorted({e.particle_count for e in eps_b})
        for particle_count in particle_counts:
            eps_p = [e for e in eps_b if e.particle_count == particle_count]
            if not eps_p:
                continue

            seeds = sorted({e.seed for e in eps_p})
            for seed in seeds:
                eps = [e for e in eps_p if e.seed == seed]
                if not eps:
                    continue
                t1 = _summarize_table1(
                    eps,
                    yield_thr=float(args.scoop_success_yield_thr),
                    yield_thr_count=float(args.scoop_success_yield_thr_count)
                    if args.scoop_success_yield_thr_count is not None
                    else None,
                    progress_thr=progress_thr,
                    path_dist_thr=path_dist_thr,
                )
                t2 = _summarize_table2(eps)
                table1_rows.append(
                    {
                        "baseline": baseline,
                        "seed": seed,
                        "particle_count": int(particle_count),
                        "reward_norm_count": int(eps[0].reward_norm_count),
                        **t1,
                    }
                )
                table2_rows.append(
                    {
                        "baseline": baseline,
                        "seed": seed,
                        "particle_count": int(particle_count),
                        "reward_norm_count": int(eps[0].reward_norm_count),
                        **t2,
                    }
                )

            t1_all = _summarize_table1(
                eps_p,
                yield_thr=float(args.scoop_success_yield_thr),
                yield_thr_count=float(args.scoop_success_yield_thr_count)
                if args.scoop_success_yield_thr_count is not None
                else None,
                progress_thr=progress_thr,
                path_dist_thr=path_dist_thr,
            )
            t2_all = _summarize_table2(eps_p)
            table1_rows.append(
                {
                    "baseline": baseline,
                    "seed": "all",
                    "particle_count": int(particle_count),
                    "reward_norm_count": int(eps_p[0].reward_norm_count),
                    **t1_all,
                }
            )
            table2_rows.append(
                {
                    "baseline": baseline,
                    "seed": "all",
                    "particle_count": int(particle_count),
                    "reward_norm_count": int(eps_p[0].reward_norm_count),
                    **t2_all,
                }
            )

    _write_table1(Path(args.table1_out), table1_rows, key_metrics=bool(args.key_metrics))
    _write_table2(Path(args.table2_out), table2_rows, key_metrics=bool(args.key_metrics))
    if args.combined_out:
        t2_map = {(r["baseline"], r["seed"], r.get("particle_count", 0)): r for r in table2_rows}
        combined_rows: list[dict[str, Any]] = []
        for r1 in table1_rows:
            key = (r1["baseline"], r1["seed"], r1.get("particle_count", 0))
            row = dict(r1)
            for k, v in t2_map.get(key, {}).items():
                if k in ("baseline", "seed", "particle_count", "reward_norm_count"):
                    continue
                row[k] = v
            combined_rows.append(row)
        _write_combined(Path(args.combined_out), combined_rows, key_metrics=bool(args.key_metrics))

    print(f"[OK] Wrote: {args.table1_out}")
    print(f"[OK] Wrote: {args.table2_out}")
    if args.combined_out:
        print(f"[OK] Wrote: {args.combined_out}")


if __name__ == "__main__":
    main()
