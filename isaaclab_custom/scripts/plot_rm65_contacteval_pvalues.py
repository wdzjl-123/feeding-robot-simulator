#!/usr/bin/env python3
"""
Plot ContactEval metrics with per-episode scatter + p-values (50 episodes) from evaluation JSONs.

This script is designed for the paper/unified-eval outputs under:
  - outputs/baselines/paper/runs_unified_meshSdfProxy_20260202
  - outputs/baselines/paper/runs_ppo_unified_meshSdfProxy_20260202

It produces, for each metric, two figures:
  1) Baselines vs PPO-Full: Park-FSM, Traj-Improve, PPO-Full
  2) Ablations vs PPO-Full: PPO-Full, PPO-AblA, PPO-AblB

Each figure contains two subplots (p300 and p800), and annotates p-values
for each non-reference method compared against PPO-Full (reference).

Run with IsaacLab kit python:
  ./_isaac_sim/python.sh scripts/plot_rm65_contacteval_pvalues.py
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

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class MetricSpec:
    name: str
    episode_keys: tuple[str, ...]
    binary: bool
    stage2_only: bool


def _load_eval(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load (summary, per-episode list) from supported eval JSON formats."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Eval JSON must be an object: {path}")

    if isinstance(data.get("summary", None), dict) and isinstance(data.get("results", None), list):
        return data["summary"], [r for r in data["results"] if isinstance(r, dict)]
    if isinstance(data.get("summary", None), dict) and isinstance(data.get("per_episode", None), list):
        return data["summary"], [r for r in data["per_episode"] if isinstance(r, dict)]
    if (
        isinstance(data.get("best", None), dict)
        and isinstance(data["best"].get("final_eval", None), dict)
        and isinstance(data["best"]["final_eval"].get("summary", None), dict)
        and isinstance(data["best"]["final_eval"].get("per_episode", None), list)
    ):
        return data["best"]["final_eval"]["summary"], [
            r for r in data["best"]["final_eval"]["per_episode"] if isinstance(r, dict)
        ]

    raise ValueError(f"Unrecognized eval JSON format: {path}")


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


def _extract_metric(episodes: list[dict[str, Any]], spec: MetricSpec) -> np.ndarray:
    vals: list[float] = []
    for ep in episodes:
        if spec.stage2_only and not _stage2_reached(ep):
            continue
        raw = None
        for k in spec.episode_keys:
            if k in ep:
                raw = ep.get(k, None)
                break
        if raw is None:
            continue
        try:
            v = float(raw)
        except Exception:
            continue
        if not math.isfinite(v):
            continue
        vals.append(v)
    return np.asarray(vals, dtype=np.float64)


def _pvalue(spec: MetricSpec, a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 1 or b.size < 1:
        return None
    if spec.binary:
        a_s = int(np.sum(a > 0.5))
        b_s = int(np.sum(b > 0.5))
        a_f = int(a.size - a_s)
        b_f = int(b.size - b_s)
        _, p = stats.fisher_exact([[a_s, a_f], [b_s, b_f]], alternative="two-sided")
        return float(p)
    try:
        res = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
        return float(res.pvalue)
    except Exception:
        res = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        return float(res.pvalue) if res.pvalue is not None else None


def _fmt_p(p: float | None) -> str:
    if p is None or (not math.isfinite(float(p))):
        return "p=NA"
    if p < 1.0e-3:
        return "p<1e-3"
    return f"p={p:.3f}"


def _sanitize_filename(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_").lower()
    return s or "metric"


def _style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 260,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 12,
            "ytick.labelsize": 10,
        }
    )


def _add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0)
    ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=10)


def _bar_scatter_with_pvalues(
    *,
    metric: MetricSpec,
    particles: list[int],
    methods: list[str],
    ref_method: str,
    get_values: callable,
    title: str,
    out_path: Path,
):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(particles), figsize=(10.8, 3.9), sharey=False)
    if len(particles) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(methods)))
    method_to_color = {m: colors[i] for i, m in enumerate(methods)}

    for ax, part in zip(axes, particles, strict=True):
        xs = np.arange(len(methods), dtype=np.float64)
        vals_by_method: dict[str, np.ndarray] = {m: get_values(m, part) for m in methods}

        means = []
        stds = []
        ns = []
        for m in methods:
            v = vals_by_method[m]
            ns.append(int(v.size))
            if v.size < 1:
                means.append(float("nan"))
                stds.append(0.0)
            else:
                means.append(float(np.mean(v)))
                stds.append(float(np.std(v, ddof=0)))

        means_arr = np.asarray(means, dtype=np.float64)
        stds_arr = np.asarray(stds, dtype=np.float64)

        # Plot bars + std. Missing bars (n=0) are shown in light gray with an n=0 label.
        for i, m in enumerate(methods):
            mean = means_arr[i]
            std = stds_arr[i]
            n = ns[i]
            color = method_to_color[m]
            if not math.isfinite(float(mean)):
                ax.bar(xs[i], 0.0, color="lightgray", edgecolor="black", linewidth=0.25, width=0.65)
                ax.text(xs[i], 0.0, "n=0", ha="center", va="bottom", fontsize=9)
                continue
            ax.bar(xs[i], mean, yerr=std, capsize=3.0, color=color, alpha=0.88, edgecolor="black", linewidth=0.25, width=0.65)
            # Scatter episode points
            v = vals_by_method[m]
            if v.size > 0:
                jitter = rng.uniform(-0.14, 0.14, size=v.size)
                ax.scatter(xs[i] + jitter, v, s=10, color=color, alpha=0.25, linewidths=0.0)
            # small n label
            ax.text(xs[i], mean + std + 0.02 * (abs(mean) + 1.0e-6), f"n={n}", ha="center", va="bottom", fontsize=8)

        # p-values vs reference method
        ref_vals = vals_by_method.get(ref_method, np.asarray([], dtype=np.float64))
        finite_heights = []
        for i in range(len(methods)):
            if math.isfinite(float(means_arr[i])):
                finite_heights.append(float(means_arr[i] + stds_arr[i]))
        y_max = max(finite_heights) if finite_heights else 1.0
        y_min = 0.0
        span = max(1.0e-6, y_max - y_min)
        h = span * 0.05
        y0 = y_max + span * 0.08
        comp_idx = 0
        for i, m in enumerate(methods):
            if m == ref_method:
                continue
            p = _pvalue(metric, vals_by_method[m], ref_vals)
            if p is None:
                continue
            y = y0 + comp_idx * (h * 2.2)
            _add_bracket(ax, float(xs[i]), float(xs[methods.index(ref_method)]), y, h, _fmt_p(p))
            comp_idx += 1

        ax.set_title(f"p{part}")
        ax.set_xticks(xs)
        ax.set_xticklabels(methods, rotation=0, ha="center")
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)

        # Expand y-limits for brackets.
        top = y0 + max(0.0, (comp_idx - 1)) * (h * 2.2) + h * 3.0
        ax.set_ylim(y_min - span * 0.02, max(top, y_max + span * 0.12))

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot ContactEval metrics with p-values (50 episodes).")
    p.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("outputs/baselines/paper/runs_unified_meshSdfProxy_20260202"),
        help="Directory containing baseline eval JSONs (Park-FSM / Traj-Improve).",
    )
    p.add_argument(
        "--ppo-dir",
        type=Path,
        default=Path("outputs/baselines/paper/runs_ppo_unified_meshSdfProxy_20260202"),
        help="Directory containing PPO eval JSONs (PPO-Full / AblA / AblB).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/baselines/paper/plots_pvalues"),
        help="Output directory for p-value figures + CSV.",
    )
    p.add_argument("--particles", type=int, nargs="*", default=[300, 800], help="Particle counts to include.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _style()

    metrics = [
        MetricSpec("Success", ("success_final", "success"), binary=True, stage2_only=False),
        MetricSpec("Stage2Reached", ("stage2_reached",), binary=True, stage2_only=False),
        MetricSpec("DeliveryReady", ("delivery_ready",), binary=True, stage2_only=False),
        MetricSpec("ScoopYieldEnd", ("scoop_yield_end",), binary=False, stage2_only=False),
        MetricSpec("ScoopYieldMax", ("scoop_yield_max",), binary=False, stage2_only=False),
        MetricSpec("Retention", ("retention_rate",), binary=False, stage2_only=False),
        MetricSpec("MouthDistMin(stage2)", ("mouth_dist_min",), binary=False, stage2_only=True),
        MetricSpec("MouthFMax(stage2)", ("mouth_F_max",), binary=False, stage2_only=True),
        MetricSpec("MouthImpulse(stage2)", ("mouth_impulse",), binary=False, stage2_only=True),
        MetricSpec("MouthContactTime(stage2)", ("mouth_contact_time",), binary=False, stage2_only=True),
        MetricSpec("MouthContactEvents(stage2)", ("mouth_collision_event_count",), binary=False, stage2_only=True),
    ]

    # File mapping (seed0, ep50) for the meshSdfProxy unified-eval sets.
    def _path(method: str, part: int) -> Path:
        if method == "Park-FSM":
            return args.baseline_dir / f"park_fsm_contacteval_seed0_ep50_p{part}.json"
        if method == "Traj-Improve":
            return args.baseline_dir / f"traj_improve_contacteval_seed0_finalep50_p{part}.json"
        if method == "PPO-Full":
            return args.ppo_dir / f"ppo_full_contacteval_seed0_ep50_p{part}.json"
        if method == "PPO-AblA":
            return args.ppo_dir / f"ppo_ablA_contacteval_seed0_ep50_p{part}.json"
        if method == "PPO-AblB":
            return args.ppo_dir / f"ppo_ablB_contacteval_seed0_ep50_p{part}.json"
        raise KeyError(method)

    # Preload episodes
    cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for part in args.particles:
        for method in ("Park-FSM", "Traj-Improve", "PPO-Full", "PPO-AblA", "PPO-AblB"):
            p = _path(method, int(part))
            if not p.is_file():
                continue
            _, eps = _load_eval(p)
            cache[(method, int(part))] = eps

    def get_values(method: str, part: int, spec: MetricSpec) -> np.ndarray:
        eps = cache.get((method, int(part)), [])
        return _extract_metric(eps, spec)

    out_dir = Path(args.out_dir)
    per_metric_dir = out_dir / "per_metric"
    per_metric_dir.mkdir(parents=True, exist_ok=True)

    # Write p-values table while plotting.
    pvals_rows: list[dict[str, str]] = []

    def record_pvals(group: str, spec: MetricSpec, part: int, method: str, ref: str) -> None:
        a = get_values(method, part, spec)
        b = get_values(ref, part, spec)
        p = _pvalue(spec, a, b)
        pvals_rows.append(
            {
                "group": group,
                "metric": spec.name,
                "particles": str(part),
                "method": method,
                "ref": ref,
                "n_method": str(int(a.size)),
                "n_ref": str(int(b.size)),
                "test": "fisher" if spec.binary else "mannwhitneyu",
                "p_value": "NA" if p is None else f"{p:.6g}",
            }
        )

    baseline_methods = ["Park-FSM", "Traj-Improve", "PPO-Full"]
    ablation_methods = ["PPO-Full", "PPO-AblA", "PPO-AblB"]

    for spec in metrics:
        slug = _sanitize_filename(spec.name)

        # Baselines vs PPO-Full
        def _vals_baseline(method: str, part: int) -> np.ndarray:
            return get_values(method, part, spec)

        for part in args.particles:
            for m in baseline_methods:
                if m == "PPO-Full":
                    continue
                record_pvals("baselines_vs_ppo_full", spec, int(part), m, "PPO-Full")

        _bar_scatter_with_pvalues(
            metric=spec,
            particles=[int(p) for p in args.particles],
            methods=baseline_methods,
            ref_method="PPO-Full",
            get_values=_vals_baseline,
            title=f"{spec.name} | baselines vs PPO-Full (ep50)",
            out_path=per_metric_dir / f"{slug}__baselines_vs_ppo_full.png",
        )

        # Ablations vs PPO-Full
        def _vals_ablation(method: str, part: int) -> np.ndarray:
            return get_values(method, part, spec)

        for part in args.particles:
            for m in ablation_methods:
                if m == "PPO-Full":
                    continue
                record_pvals("ablations_vs_ppo_full", spec, int(part), m, "PPO-Full")

        _bar_scatter_with_pvalues(
            metric=spec,
            particles=[int(p) for p in args.particles],
            methods=ablation_methods,
            ref_method="PPO-Full",
            get_values=_vals_ablation,
            title=f"{spec.name} | ablations vs PPO-Full (ep50)",
            out_path=per_metric_dir / f"{slug}__ablations_vs_ppo_full.png",
        )

    # Save p-values CSV
    pvals_csv = out_dir / "pvalues_ep50_vs_ppo_full.csv"
    with pvals_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pvals_rows[0].keys()) if pvals_rows else [])
        w.writeheader()
        for row in pvals_rows:
            w.writerow(row)

    # Copy training curve plot if available (optional for PPT generator).
    src_train = Path("outputs/baselines/paper/plots/train_curves.png")
    if src_train.is_file():
        (out_dir / "train_curves.png").write_bytes(src_train.read_bytes())


if __name__ == "__main__":
    main()

