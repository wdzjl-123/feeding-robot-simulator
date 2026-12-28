#!/usr/bin/env python3
"""
Plot RM65 paper figures from:
  1) A mean±std CSV (e.g. outputs/baselines/paper/1_example.csv), and
  2) Training logs (logs/rsl_rl/rm65_feed/<run>/train_log.txt).

This script is intentionally lightweight (stdlib + numpy + matplotlib) and is
meant to be run with IsaacLab's kit python, e.g.:

  ./_isaac_sim/python.sh scripts/plot_rm65_paper_figs.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class MeanStd:
    mean: float
    std: float


def _parse_mean_std(text: str) -> MeanStd | None:
    s = (text or "").strip()
    if not s or s.upper() == "NA":
        return None
    # Accept formats like: "0.1234±0.0567" or "0.1234 +- 0.0567"
    s = s.replace("+/-", "±").replace("+-", "±")
    if "±" not in s:
        try:
            return MeanStd(float(s), 0.0)
        except Exception:
            return None
    left, right = s.split("±", 1)
    try:
        return MeanStd(float(left.strip()), float(right.strip()))
    except Exception:
        return None


def _normalize_method(name: str) -> str:
    n = (name or "").strip()
    if not n:
        return n
    if n.upper().startswith("EXAMPLE "):
        return n.split(" ", 1)[1].strip()
    return n


def _load_pm_csv(
    path: Path,
) -> tuple[list[str], list[int], list[str], dict[tuple[str, int], dict[str, MeanStd | None]]]:
    rows: list[dict[str, str]] = []
    metric_headers: list[str] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        metric_headers = [k for k in (reader.fieldnames or []) if k not in ("Method", "Particles")]
        for row in reader:
            rows.append({k: (v if v is not None else "") for k, v in row.items()})

    if not rows:
        raise ValueError(f"CSV has no rows: {path}")

    methods: list[str] = []
    particles: list[int] = []
    data: dict[tuple[str, int], dict[str, MeanStd | None]] = {}

    for row in rows:
        method = _normalize_method(row.get("Method", ""))
        part_raw = (row.get("Particles", "") or "").strip()
        if not method or not part_raw:
            continue
        try:
            part = int(float(part_raw))
        except Exception:
            continue

        if method not in methods:
            methods.append(method)
        if part not in particles:
            particles.append(part)

        key = (method, part)
        metrics: dict[str, MeanStd | None] = {}
        for k, v in row.items():
            if k in ("Method", "Particles"):
                continue
            metrics[k] = _parse_mean_std(v)
        data[key] = metrics

    particles.sort()
    return methods, particles, metric_headers, data


def _style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            # Make x-axis labels readable in Word.
            "xtick.labelsize": 11,
            "ytick.labelsize": 9,
        }
    )


_PAREN_LABEL_RE = re.compile(r"^(.*?)\s*\((.*?)\)\s*$")


def _format_method_tick(method: str) -> str:
    """Keep ticks horizontal by wrapping long names into multiple lines."""
    m = (method or "").strip()
    if not m:
        return m
    match = _PAREN_LABEL_RE.match(m)
    if match:
        head = match.group(1).strip()
        tail = match.group(2).strip()
        if head and tail:
            return f"{head}\n{tail}"
    return m


def _plot_grouped_bars(
    *,
    methods: list[str],
    particles: list[int],
    data: dict[tuple[str, int], dict[str, MeanStd | None]],
    metric_keys: list[str],
    title: str,
    out_path: Path,
    pvalues: dict[tuple[str, int, str, str], float] | None = None,
    pvalue_ref_method: str | None = None,
    pvalues_note: str | None = None,
    method_label_map: dict[str, str] | None = None,
    xtick_fontsize: int | None = None,
):
    if len(particles) < 1:
        raise ValueError("No particle groups found to plot.")

    fig_w = max(5.6, 2.6 * len(metric_keys))
    fig_h = 3.8 if len(metric_keys) == 1 else 3.4
    fig, axes = plt.subplots(1, len(metric_keys), figsize=(fig_w, fig_h), sharex=False)
    if len(metric_keys) == 1:
        axes = [axes]

    x = np.arange(len(methods), dtype=np.float64)
    total_width = 0.78
    bar_w = total_width / float(max(len(particles), 1))
    offsets = (np.arange(len(particles), dtype=np.float64) - (len(particles) - 1) / 2.0) * bar_w
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(particles)))

    def _method_key(name: str) -> str:
        n = _normalize_method(name)
        l = n.lower()
        if "ppo-abla" in l:
            return "PPO-AblA"
        if "ppo-ablb" in l:
            return "PPO-AblB"
        if l == "ppo-full" or "ppo-full" in l:
            return "PPO-Full"
        return n

    def _fmt_p(p: float | None) -> str:
        if p is None or (not np.isfinite(float(p))):
            return "p=NA"
        if p < 1.0e-3:
            return "p<1e-3"
        return f"p={p:.3f}"

    def _add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, *, color) -> None:
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, linewidth=1.1)
        # Place the label *above* the bracket in screen coordinates to avoid the text box overlapping the line.
        ax.annotate(
            text,
            xy=((x1 + x2) / 2.0, y + h),
            xytext=(0, 6),  # points
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.25},
        )

    for ax, metric in zip(axes, metric_keys, strict=True):
        # Keep bar heights for bracket placement.
        bar_tops: dict[tuple[int, int], float] = {}
        for i, part in enumerate(particles):
            means = []
            stds = []
            for m in methods:
                ms = data.get((m, part), {}).get(metric, None)
                means.append(ms.mean if ms is not None else np.nan)
                stds.append(ms.std if ms is not None else 0.0)
            means_arr = np.asarray(means, dtype=np.float64)
            stds_arr = np.asarray(stds, dtype=np.float64)
            for j, m in enumerate(methods):
                if np.isfinite(means_arr[j]):
                    bar_tops[(i, j)] = float(means_arr[j] + stds_arr[j])
            ax.bar(
                x + offsets[i],
                means_arr,
                yerr=stds_arr,
                capsize=2.5,
                width=bar_w * 0.95,
                color=colors[i],
                alpha=0.9,
                label=f"p{part}",
                edgecolor="black",
                linewidth=0.25,
            )
        ax.set_title(metric, pad=18)
        ax.set_xticks(x)
        tick_labels: list[str] = []
        for m in methods:
            disp = method_label_map.get(m, m) if method_label_map else m
            tick_labels.append(_format_method_tick(disp))
        ax.set_xticklabels(
            tick_labels,
            rotation=0,
            ha="center",
            fontsize=(int(xtick_fontsize) if xtick_fontsize is not None else None),
        )

        # P-value brackets (method vs reference), aggregated into ONE bracket per method.
        # Label contains per-particle p-values (e.g., "p300=0.005\\np800=0.003").
        if pvalues and pvalue_ref_method:
            ref_key = _method_key(pvalue_ref_method)
            ref_idx = None
            for idx, m in enumerate(methods):
                if _method_key(m) == ref_key:
                    ref_idx = idx
                    break
            if ref_idx is not None:
                finite_tops = [v for v in bar_tops.values() if np.isfinite(v)]
                y_max = max(finite_tops) if finite_tops else 1.0
                y_min = 0.0
                span = max(1.0e-6, y_max - y_min)

                # Compact, 2-line max brackets (one per method). Use a stable minimum spacing so titles
                # don't collide with p-value labels on small-range metrics.
                h = max(span * 0.02, 1.0e-4)
                spacing = max(h * 4.0, span * 0.07)
                y0 = y_max + max(span * 0.10, h * 5.0)

                def _fmt_p_short(p: float | None) -> str:
                    if p is None or (not np.isfinite(float(p))):
                        return "NA"
                    if float(p) < 1.0e-3:
                        return "<1e-3"
                    return f"{float(p):.3f}"

                # Build one bracket per non-reference method.
                comps: list[tuple[float, float, str, float]] = []
                for j, m in enumerate(methods):
                    if j == ref_idx:
                        continue
                    mk = _method_key(m)
                    parts_txt: list[str] = []
                    for part in particles:
                        pv = pvalues.get((metric, int(part), mk, ref_key), None)
                        ps = _fmt_p_short(pv)
                        if ps.startswith("<"):
                            parts_txt.append(f"p{int(part)}{ps}")
                        else:
                            parts_txt.append(f"p{int(part)}={ps}")
                    if not parts_txt:
                        continue
                    txt = ", ".join(parts_txt)

                    left_idx = min(j, ref_idx)
                    right_idx = max(j, ref_idx)
                    x1 = float(x[left_idx] + float(offsets.min()))
                    x2 = float(x[right_idx] + float(offsets.max()))
                    comps.append((x1, x2, txt, abs(x2 - x1)))

                # Longer brackets below shorter ones for readability.
                comps.sort(key=lambda t: t[3], reverse=True)

                max_top = y_max
                for k, (x1, x2, txt, _) in enumerate(comps):
                    _add_bracket(ax, x1, x2, y0 + float(k) * spacing, h, txt, color="black")
                    max_top = max(max_top, y0 + float(k) * spacing + h * 4.0)

                ax.set_ylim(y_min - span * 0.02, max(max_top, y_max + span * 0.10))

    # Put the particle-count legend outside the plot area (top-right of the figure) so it doesn't occlude
    # error-bar caps (variance "black lines").
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(0.985, 0.97),
            frameon=True,
        )
    fig.suptitle(title)
    if pvalues_note:
        fig.text(0.01, 0.02, pvalues_note, ha="left", va="bottom", fontsize=9)
    # Reserve right margin for the legend.
    fig.tight_layout(rect=[0, 0.12, 0.86, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_method_bars_by_particle(
    *,
    methods: list[str],
    particles: list[int],
    data: dict[tuple[str, int], dict[str, MeanStd | None]],
    metric_key: str,
    title: str,
    out_path: Path,
    pvalues: dict[tuple[str, int, str, str], float] | None = None,
    pvalue_ref_method: str | None = None,
    pvalues_note: str | None = None,
    method_label_map: dict[str, str] | None = None,
    xtick_fontsize: int | None = None,
):
    """Bar chart with one subplot per particle count (cleaner for p-value brackets)."""
    if len(particles) < 1:
        raise ValueError("No particle groups found to plot.")

    fig, axes = plt.subplots(1, len(particles), figsize=(10.8, 3.9), sharey=True)
    if len(particles) == 1:
        axes = [axes]

    x = np.arange(len(methods), dtype=np.float64)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(methods)))

    def _method_key(name: str) -> str:
        n = _normalize_method(name)
        l = n.lower()
        if "ppo-abla" in l:
            return "PPO-AblA"
        if "ppo-ablb" in l:
            return "PPO-AblB"
        if l == "ppo-full" or "ppo-full" in l:
            return "PPO-Full"
        return n

    def _fmt_p(p: float | None) -> str:
        if p is None or (not np.isfinite(float(p))):
            return "p=NA"
        if p < 1.0e-3:
            return "p<1e-3"
        return f"p={p:.3f}"

    def _add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str) -> None:
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0)
        ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=10)

    ref_idx = None
    if pvalues and pvalue_ref_method:
        ref_key = _method_key(pvalue_ref_method)
        for idx, m in enumerate(methods):
            if _method_key(m) == ref_key:
                ref_idx = idx
                break

    global_top_needed = 0.0
    y_min = 0.0

    for ax, part in zip(axes, particles, strict=True):
        means = []
        stds = []
        for m in methods:
            ms = data.get((m, part), {}).get(metric_key, None)
            means.append(ms.mean if ms is not None else np.nan)
            stds.append(ms.std if ms is not None else 0.0)
        means_arr = np.asarray(means, dtype=np.float64)
        stds_arr = np.asarray(stds, dtype=np.float64)
        bar_tops = np.where(np.isfinite(means_arr), means_arr + stds_arr, np.nan)

        ax.bar(
            x,
            np.where(np.isfinite(means_arr), means_arr, 0.0),
            yerr=np.where(np.isfinite(means_arr), stds_arr, 0.0),
            capsize=3.0,
            width=0.72,
            color=colors,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.25,
        )

        ax.set_title(f"p{part}")
        ax.set_xticks(x)
        tick_labels: list[str] = []
        for m in methods:
            disp = method_label_map.get(m, m) if method_label_map else m
            tick_labels.append(_format_method_tick(disp))
        ax.set_xticklabels(
            tick_labels,
            rotation=0,
            ha="center",
            fontsize=(int(xtick_fontsize) if xtick_fontsize is not None else None),
        )
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)

        # p-values vs reference method
        if pvalues and ref_idx is not None:
            finite_tops = [float(v) for v in bar_tops.tolist() if np.isfinite(v)]
            y_max = max(finite_tops) if finite_tops else 1.0
            span = max(1.0e-6, y_max - y_min)
            h = span * 0.05
            y0 = y_max + span * 0.10
            comp_idx = 0
            for j, m in enumerate(methods):
                if j == ref_idx:
                    continue
                pv = pvalues.get((metric_key, int(part), _method_key(m), _method_key(pvalue_ref_method)), None)
                if pv is None:
                    continue
                y = y0 + comp_idx * (h * 2.2)
                _add_bracket(ax, float(x[j]), float(x[ref_idx]), y, h, _fmt_p(float(pv)))
                comp_idx += 1

            top_needed = y0 + max(0.0, (comp_idx - 1)) * (h * 2.2) + h * 3.0
            global_top_needed = max(global_top_needed, float(top_needed))
        else:
            finite_tops = [float(v) for v in bar_tops.tolist() if np.isfinite(v)]
            y_max = max(finite_tops) if finite_tops else 1.0
            global_top_needed = max(global_top_needed, float(y_max * 1.10))

    # Apply shared y-limits with enough headroom for brackets.
    if global_top_needed <= 0.0:
        global_top_needed = 1.0
    for ax in axes:
        ax.set_ylim(y_min, global_top_needed)

    fig.suptitle(metric_key if not title else title)
    if pvalues_note:
        fig.text(0.01, 0.02, pvalues_note, ha="left", va="bottom", fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _run_label(run_dir: Path) -> str:
    meta = run_dir / "run_meta.json"
    if meta.is_file():
        try:
            payload = json.loads(meta.read_text())
            name = payload.get("run_name", None)
            if isinstance(name, str) and name.strip():
                return name.strip()
        except Exception:
            pass
    return run_dir.name


def _parse_train_log_metrics(train_log: Path, metric_keys: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {metric: (iters, values)} from train_log.txt for requested metrics."""
    wanted = {k: re.compile(re.escape(k) + r":\s*([-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?|inf|-inf)") for k in metric_keys}
    it_re = re.compile(r"Learning iteration\s+(\d+)/")

    series: dict[str, dict[int, float]] = {k: {} for k in metric_keys}
    curr_it: int | None = None

    for raw in train_log.read_text(errors="ignore").splitlines():
        line = _ANSI_RE.sub("", raw).strip()
        m_it = it_re.search(line)
        if m_it:
            try:
                curr_it = int(m_it.group(1))
            except Exception:
                curr_it = None
            continue
        if curr_it is None:
            continue
        for key, rx in wanted.items():
            m = rx.search(line)
            if not m:
                continue
            try:
                v = float(m.group(1))
            except Exception:
                continue
            if np.isfinite(v):
                series[key][curr_it] = v

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, by_it in series.items():
        if not by_it:
            continue
        iters = np.asarray(sorted(by_it.keys()), dtype=np.int32)
        vals = np.asarray([by_it[i] for i in iters], dtype=np.float64)
        out[k] = (iters, vals)
    return out


def _moving_avg(y: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or y.size < win:
        return y
    kernel = np.ones(win, dtype=np.float64) / float(win)
    return np.convolve(y, kernel, mode="same")


def _plot_training_curves(
    *,
    run_dirs: list[Path],
    metric_keys: list[str],
    smooth_win: int,
    out_path: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.0))
    axes = axes.flatten()

    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(run_dirs)))
    metrics_to_plot = metric_keys[:4]
    if len(metrics_to_plot) < 1:
        raise ValueError("No metrics specified for training curve plot.")

    for ax, metric in zip(axes, metrics_to_plot + [None] * (4 - len(metrics_to_plot)), strict=True):
        if metric is None:
            ax.axis("off")
            continue
        for idx, run_dir in enumerate(run_dirs):
            log_path = run_dir / "train_log.txt"
            if not log_path.is_file():
                continue
            series = _parse_train_log_metrics(log_path, [metric]).get(metric, None)
            if series is None:
                continue
            iters, vals = series
            vals_s = _moving_avg(vals, smooth_win)
            ax.plot(iters, vals_s, color=colors[idx], linewidth=1.6, label=_run_label(run_dir))
        ax.set_title(metric)
        ax.set_xlabel("Iteration")
        ax.grid(True, alpha=0.3)

    # Keep the legend outside the axes to avoid hiding curves in dense regions.
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.82, 0.95),
            frameon=True,
        )
    fig.suptitle(f"Training curves (smooth={smooth_win})")
    fig.tight_layout(rect=[0, 0, 0.82, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot grouped bar charts and training curves for RM65.")
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("outputs/baselines/paper/1_example.csv"),
        help="CSV with mean±std values to plot (grouped bars).",
    )
    p.add_argument(
        "--runs",
        type=Path,
        nargs="*",
        default=[
            Path("logs/rsl_rl/rm65_feed/20260202_190418_ppo_full_semcalib_meshsdf_p300"),
            Path("logs/rsl_rl/rm65_feed/20260202_195532_ppo_ablA_pointscoop_meshsdf_p300_from190418"),
            Path("logs/rsl_rl/rm65_feed/20260202_195716_ppo_ablB_fixedsem_meshsdf_p300_from190418"),
        ],
        help="Run directories (each contains train_log.txt).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/baselines/paper/plots"),
        help="Output directory for figures.",
    )
    p.add_argument(
        "--pvalues-csv",
        type=Path,
        default=None,
        help="Optional p-values CSV to annotate on bar charts (expects columns: particles,metric,method,ref_method,p_value).",
    )
    p.add_argument(
        "--pvalues-note",
        type=str,
        default="",
        help="Optional small footnote to add to plots (e.g., p-value source).",
    )
    p.add_argument(
        "--particles-as-subplots",
        action="store_true",
        help="Plot p300/p800 as separate subplots (recommended when annotating p-values).",
    )
    p.add_argument("--smooth", type=int, default=7, help="Moving-average window for training curves.")
    return p.parse_args()


def _sanitize_filename(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_").lower()
    return s or "metric"


def _pick_methods(methods: list[str], patterns: list[str]) -> list[str]:
    picked: list[str] = []
    for pat in patterns:
        pat_l = pat.strip().lower()
        if not pat_l:
            continue
        for m in methods:
            ml = m.lower()
            if ml == pat_l or pat_l in ml:
                if m not in picked:
                    picked.append(m)
                break
    return picked


def main() -> None:
    args = parse_args()
    _style()

    if args.csv.is_file():
        methods, particles, metric_headers, data = _load_pm_csv(args.csv)
        pvalues_map: dict[tuple[str, int, str, str], float] | None = None
        pvalues_note: str | None = None
        if args.pvalues_csv and args.pvalues_csv.is_file():
            pvalues_map = {}
            with args.pvalues_csv.open(newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    metric = (row.get("metric", "") or "").strip()
                    part_s = (row.get("particles", "") or "").strip()
                    method = (row.get("method", "") or "").strip()
                    ref = (row.get("ref_method", "") or row.get("ref", "") or "").strip()
                    pv_s = (row.get("p_value", "") or "").strip()
                    if not metric or not part_s or not method or not ref or not pv_s or pv_s.upper() == "NA":
                        continue
                    try:
                        part = int(float(part_s))
                        pv = float(pv_s)
                    except Exception:
                        continue
                    if not np.isfinite(pv):
                        continue

                    def _mk(name: str) -> str:
                        n = _normalize_method(name)
                        l = n.lower()
                        if "ppo-abla" in l:
                            return "PPO-AblA"
                        if "ppo-ablb" in l:
                            return "PPO-AblB"
                        if l == "ppo-full" or "ppo-full" in l:
                            return "PPO-Full"
                        return n

                    pvalues_map[(metric, part, _mk(method), _mk(ref))] = pv
            pvalues_note = args.pvalues_note.strip() or f"p-values source: {args.pvalues_csv.name}"

        # Per-metric grouped bars (two panels per metric).
        baseline_group = _pick_methods(methods, ["Park-FSM", "Traj-Improve", "PPO-Full"])
        ablation_group = _pick_methods(methods, ["PPO-Full", "PPO-AblA", "PPO-AblB"])
        # Ablation plots: simplify method ticks to "PPO-AblA"/"PPO-AblB" (requested for clean Word figures).
        ablation_label_map: dict[str, str] = {}
        for m in ablation_group:
            ml = m.lower()
            if "ppo-abla" in ml:
                ablation_label_map[m] = "PPO-AblA"
            elif "ppo-ablb" in ml:
                ablation_label_map[m] = "PPO-AblB"
            else:
                ablation_label_map[m] = m
        all_group = list(methods)
        has_ppo_full = any(m.strip().lower() == "ppo-full" for m in methods)

        for metric in metric_headers:
            metric_slug = _sanitize_filename(metric)
            if len(all_group) >= 2:
                _plot_grouped_bars(
                    methods=all_group,
                    particles=particles,
                    data=data,
                    metric_keys=[metric],
                    title=f"{metric} | all methods ({args.csv.name})",
                    out_path=args.out_dir / "per_metric" / f"{metric_slug}__all_methods.png",
                    xtick_fontsize=11,
                )
            if has_ppo_full and len(baseline_group) >= 2:
                if args.particles_as_subplots and pvalues_map and len(particles) > 1:
                    _plot_method_bars_by_particle(
                        methods=baseline_group,
                        particles=particles,
                        data=data,
                        metric_key=metric,
                        title=f"{metric} | baselines vs PPO-Full ({args.csv.name})",
                        out_path=args.out_dir / "per_metric" / f"{metric_slug}__baselines_vs_ppo_full.png",
                        pvalues=pvalues_map,
                        pvalue_ref_method="PPO-Full",
                        pvalues_note=pvalues_note,
                        xtick_fontsize=11,
                    )
                else:
                    _plot_grouped_bars(
                        methods=baseline_group,
                        particles=particles,
                        data=data,
                        metric_keys=[metric],
                        title=f"{metric} | baselines vs PPO-Full ({args.csv.name})",
                        out_path=args.out_dir / "per_metric" / f"{metric_slug}__baselines_vs_ppo_full.png",
                        pvalues=pvalues_map,
                        pvalue_ref_method="PPO-Full",
                        pvalues_note=pvalues_note,
                        xtick_fontsize=11,
                    )
            if has_ppo_full and len(ablation_group) >= 2:
                if args.particles_as_subplots and pvalues_map and len(particles) > 1:
                    _plot_method_bars_by_particle(
                        methods=ablation_group,
                        particles=particles,
                        data=data,
                        metric_key=metric,
                        title=f"{metric} | ablations vs PPO-Full ({args.csv.name})",
                        out_path=args.out_dir / "per_metric" / f"{metric_slug}__ablations_vs_ppo_full.png",
                        pvalues=pvalues_map,
                        pvalue_ref_method="PPO-Full",
                        pvalues_note=pvalues_note,
                        method_label_map=ablation_label_map,
                        xtick_fontsize=11,
                    )
                else:
                    _plot_grouped_bars(
                        methods=ablation_group,
                        particles=particles,
                        data=data,
                        metric_keys=[metric],
                        title=f"{metric} | ablations vs PPO-Full ({args.csv.name})",
                        out_path=args.out_dir / "per_metric" / f"{metric_slug}__ablations_vs_ppo_full.png",
                        pvalues=pvalues_map,
                        pvalue_ref_method="PPO-Full",
                        pvalues_note=pvalues_note,
                        method_label_map=ablation_label_map,
                        xtick_fontsize=11,
                    )

    # Training curves
    metric_keys = [
        "Episode_Termination/final_waypoint_reached",
        "Metrics/ee_pose/scoop_carry_yield_end",
        "Metrics/ee_pose/scoop_yield_end",
        "Metrics/ee_pose/lift_gate_g_lift_nz",
    ]
    run_dirs = [Path(p) for p in args.runs if Path(p).is_dir()]
    if run_dirs:
        _plot_training_curves(
            run_dirs=run_dirs,
            metric_keys=metric_keys,
            smooth_win=max(int(args.smooth), 1),
            out_path=args.out_dir / "train_curves.png",
        )


if __name__ == "__main__":
    main()
