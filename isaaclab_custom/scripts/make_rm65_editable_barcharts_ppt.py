#!/usr/bin/env python3
"""
Create an *editable* PowerPoint deck with RM65 bar charts as native PPT shapes.

Motivation:
  - PNG plots are not editable in PowerPoint.
  - python-pptx does not support SVG import nor chart error-bars reliably.
  - This script draws bars/error-bars/p-value brackets using PPT shapes so every element
    (bars, text, lines) can be manually adjusted in PowerPoint.

Inputs:
  - mean±std CSV (e.g. outputs/baselines/paper/1_example.csv)
  - p-values CSV with columns: particles,metric,method,ref_method,p_value
    (e.g. outputs/baselines/paper/pvalues_from_1_example_assumed_n50.csv)

Run with IsaacLab kit python:
  ./_isaac_sim/python.sh scripts/make_rm65_editable_barcharts_ppt.py \\
    --csv outputs/baselines/paper/1_example.csv \\
    --pvalues outputs/baselines/paper/pvalues_from_1_example_assumed_n50.csv \\
    --out outputs/baselines/paper/rm65_plots_1_example_editable_shapes.pptx
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


@dataclass(frozen=True)
class MeanStd:
    mean: float
    std: float


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_FONT_NAME = "微软雅黑"


def _parse_mean_std(text: str) -> MeanStd | None:
    s = (text or "").strip()
    if not s or s.upper() == "NA":
        return None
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
    n = re.sub(r"^EXAMPLE\s+", "", n, flags=re.IGNORECASE).strip()
    if n.startswith("PPO-AblA"):
        return "PPO-AblA"
    if n.startswith("PPO-AblB"):
        return "PPO-AblB"
    return n


def _load_mean_std_csv(path: Path) -> tuple[list[str], list[int], list[str], dict[tuple[str, int], dict[str, MeanStd | None]]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        metric_headers = [k for k in reader.fieldnames if k not in ("Method", "Particles")]
        rows = list(reader)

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

        metrics: dict[str, MeanStd | None] = {}
        for k in metric_headers:
            metrics[k] = _parse_mean_std(row.get(k, ""))
        data[(method, part)] = metrics

    particles.sort()
    return methods, particles, metric_headers, data


def _load_pvalues_csv(path: Path) -> dict[tuple[str, int, str, str], float]:
    out: dict[tuple[str, int, str, str], float] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = (row.get("metric", "") or "").strip()
            part_s = (row.get("particles", "") or "").strip()
            method = _normalize_method(row.get("method", ""))
            ref = _normalize_method(row.get("ref_method", "") or row.get("ref", "") or "")
            pv_s = (row.get("p_value", "") or "").strip()
            if not metric or not part_s or not method or not ref or not pv_s or pv_s.upper() == "NA":
                continue
            try:
                part = int(float(part_s))
                pv = float(pv_s)
            except Exception:
                continue
            if not math.isfinite(pv):
                continue
            out[(metric, part, method, ref)] = pv
    return out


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


def _parse_train_log_metrics(train_log: Path, metric_keys: list[str]) -> dict[str, tuple[list[int], list[float]]]:
    """Return {metric: (iters, values)} from train_log.txt for requested metrics."""
    wanted = {
        k: re.compile(re.escape(k) + r":\s*([-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?|inf|-inf)")
        for k in metric_keys
    }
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
            if math.isfinite(v):
                series[key][curr_it] = v

    out: dict[str, tuple[list[int], list[float]]] = {}
    for k, by_it in series.items():
        if not by_it:
            continue
        iters = sorted(by_it.keys())
        vals = [float(by_it[i]) for i in iters]
        out[k] = (iters, vals)
    return out


def _moving_avg(vals: list[float], win: int) -> list[float]:
    if win <= 1 or len(vals) < win:
        return vals
    half = max(1, win) // 2
    prefix = [0.0] * (len(vals) + 1)
    for i, v in enumerate(vals):
        prefix[i + 1] = prefix[i] + float(v)
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        denom = max(1, hi - lo)
        out.append((prefix[hi] - prefix[lo]) / float(denom))
    return out


def _downsample_xy(x: list[int], y: list[float], max_points: int) -> tuple[list[int], list[float]]:
    if max_points <= 0 or len(x) <= max_points:
        return x, y
    step = int(math.ceil(len(x) / float(max_points)))
    xs = x[::step]
    ys = y[::step]
    if xs and xs[-1] != x[-1]:
        xs.append(x[-1])
        ys.append(y[-1])
    return xs, ys


def _add_title(slide, text: str, *, left_in: float, top_in: float, width_in: float, size_pt: int) -> None:
    box = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(width_in), Inches(0.6))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size_pt)
    run.font.bold = True
    run.font.name = _FONT_NAME
    p.alignment = PP_ALIGN.LEFT


def _add_centered_text(
    slide,
    text: str,
    *,
    left_in: float,
    top_in: float,
    width_in: float,
    height_in: float,
    size_pt: int,
    bold: bool = False,
) -> None:
    box = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(width_in), Inches(height_in))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size_pt)
    run.font.bold = bool(bold)
    run.font.name = _FONT_NAME
    p.alignment = PP_ALIGN.CENTER


def _fmt_p_short(p: float | None) -> str:
    if p is None or (not math.isfinite(float(p))):
        return "NA"
    if float(p) < 1.0e-3:
        return "<1e-3"
    return f"{float(p):.3f}"


def _rgb(hex_color: str) -> RGBColor:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(hex_color)
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _add_line(slide, x1_in: float, y1_in: float, x2_in: float, y2_in: float, *, width_pt: float = 1.0, color: RGBColor | None = None):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1_in), Inches(y1_in), Inches(x2_in), Inches(y2_in)
    )
    line.line.width = Pt(width_pt)
    if color is not None:
        line.line.color.rgb = color
    return line


def _add_rect(slide, x_in: float, y_in: float, w_in: float, h_in: float, *, fill: RGBColor, line: RGBColor | None = None, line_width_pt: float = 0.5):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x_in), Inches(y_in), Inches(w_in), Inches(h_in))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width_pt)
    return shape


def _nice_upper(v: float) -> float:
    """Round v up to a nice axis max (1/2/5 * 10^k)."""
    if not math.isfinite(v) or v <= 0.0:
        return 1.0
    k = math.floor(math.log10(v))
    base = 10.0**k
    m = v / base
    if m <= 1.0:
        n = 1.0
    elif m <= 2.0:
        n = 2.0
    elif m <= 5.0:
        n = 5.0
    else:
        n = 10.0
    return n * base


def _add_training_curves_slide(
    *,
    prs: Presentation,
    blank_layout,
    run_dirs: list[Path],
    metric_keys: list[str],
    smooth_win: int,
    max_points: int,
    slide_w_in: float,
    slide_h_in: float,
) -> None:
    parsed_runs: list[tuple[str, dict[str, tuple[list[int], list[float]]]]] = []
    for run_dir in run_dirs:
        log_path = run_dir / "train_log.txt"
        if not log_path.is_file():
            continue
        parsed = _parse_train_log_metrics(log_path, metric_keys)
        if parsed:
            parsed_runs.append((_run_label(run_dir), parsed))
    if not parsed_runs:
        return

    slide = prs.slides.add_slide(blank_layout)
    _add_title(
        slide,
        f"Training curves (smooth={max(int(smooth_win), 1)})",
        left_in=0.6,
        top_in=0.25,
        width_in=slide_w_in - 1.2,
        size_pt=24,
    )

    # Layout: 2x2 charts + legend area on the right.
    margin = 0.55
    gap = 0.35
    legend_w = 3.15
    legend_gap = 0.30
    charts_left = margin
    charts_top = 1.10
    charts_w = slide_w_in - 2 * margin - legend_w - legend_gap
    charts_h = slide_h_in - charts_top - margin
    chart_w = (charts_w - gap) / 2.0
    chart_h = (charts_h - gap) / 2.0

    # Colors (tab10-like)
    series_colors = [
        _rgb("#1f77b4"),
        _rgb("#ff7f0e"),
        _rgb("#2ca02c"),
        _rgb("#d62728"),
        _rgb("#9467bd"),
        _rgb("#8c564b"),
        _rgb("#e377c2"),
        _rgb("#7f7f7f"),
        _rgb("#bcbd22"),
        _rgb("#17becf"),
    ]

    # Legend as editable shapes (outside charts)
    leg_left = charts_left + charts_w + legend_gap
    leg_top = charts_top
    _add_centered_text(slide, "Runs", left_in=leg_left, top_in=leg_top - 0.35, width_in=legend_w, height_in=0.3, size_pt=14)
    for i, (label, _) in enumerate(parsed_runs):
        c = series_colors[i % len(series_colors)]
        y = leg_top + i * 0.35
        _add_line(slide, leg_left + 0.10, y + 0.12, leg_left + 0.55, y + 0.12, width_pt=3.0, color=c)
        box = slide.shapes.add_textbox(Inches(leg_left + 0.60), Inches(y), Inches(legend_w - 0.65), Inches(0.28))
        tf = box.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = label
        run.font.size = Pt(12)
        run.font.name = _FONT_NAME
        p.alignment = PP_ALIGN.LEFT

    pretty_titles = {
        "Episode_Termination/final_waypoint_reached": "final_waypoint_reached",
        "Metrics/ee_pose/scoop_carry_yield_end": "scoop_carry_yield_end",
        "Metrics/ee_pose/scoop_yield_end": "scoop_yield_end",
        "Metrics/ee_pose/lift_gate_g_lift_nz": "lift_gate_g_lift_nz",
    }
    keys4 = metric_keys[:4]
    keys4 = keys4 + [None] * (4 - len(keys4))

    for idx, metric in enumerate(keys4):
        if metric is None:
            continue
        row = idx // 2
        col = idx % 2
        left = charts_left + col * (chart_w + gap)
        top = charts_top + row * (chart_h + gap)

        cd = XyChartData()
        for si, (label, payload) in enumerate(parsed_runs):
            series = cd.add_series(label)
            iters, vals = payload.get(metric, ([], []))
            if not iters:
                continue
            vals_s = _moving_avg(vals, max(int(smooth_win), 1))
            it_s, v_s = _downsample_xy(iters, vals_s, max_points=max(int(max_points), 50))
            for x, y in zip(it_s, v_s, strict=True):
                series.add_data_point(float(x), float(y))

        frame = slide.shapes.add_chart(
            XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,
            Inches(left),
            Inches(top),
            Inches(chart_w),
            Inches(chart_h),
            cd,
        )
        chart = frame.chart
        chart.has_title = True
        chart.chart_title.text_frame.text = pretty_titles.get(metric, metric)
        try:
            for para in chart.chart_title.text_frame.paragraphs:
                for r in para.runs:
                    r.font.name = _FONT_NAME
                    r.font.bold = True
        except Exception:
            pass
        chart.has_legend = False

        # Styling: light gridlines, consistent series colors.
        try:
            chart.value_axis.has_major_gridlines = True
            chart.value_axis.major_gridlines.format.line.color.rgb = _rgb("#DDDDDD")
            chart.value_axis.major_gridlines.format.line.width = Pt(0.75)
        except Exception:
            pass
        try:
            chart.category_axis.has_major_gridlines = True
            chart.category_axis.major_gridlines.format.line.color.rgb = _rgb("#EEEEEE")
            chart.category_axis.major_gridlines.format.line.width = Pt(0.5)
        except Exception:
            pass

        for si, s in enumerate(chart.series):
            c = series_colors[si % len(series_colors)]
            try:
                s.format.line.color.rgb = c
                s.format.line.width = Pt(1.6)
            except Exception:
                pass
        try:
            chart.value_axis.tick_labels.font.name = _FONT_NAME
            chart.value_axis.tick_labels.font.size = Pt(10)
        except Exception:
            pass
        try:
            chart.category_axis.tick_labels.font.name = _FONT_NAME
            chart.category_axis.tick_labels.font.size = Pt(10)
        except Exception:
            pass

    # Footnote
    foot = slide.shapes.add_textbox(Inches(0.6), Inches(slide_h_in - 0.45), Inches(slide_w_in - 1.2), Inches(0.3))
    tf = foot.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = f"Curves from train_log.txt (downsampled to ≤{max_points} points/series)"
    run.font.size = Pt(12)
    run.font.name = _FONT_NAME
    p.alignment = PP_ALIGN.LEFT


def _draw_bar_chart(
    *,
    slide,
    box_left_in: float,
    box_top_in: float,
    box_w_in: float,
    box_h_in: float,
    subtitle: str,
    metric: str,
    methods: list[str],
    particles: list[int],
    mean_std: dict[tuple[str, int], dict[str, MeanStd | None]],
    pvalues: dict[tuple[str, int, str, str], float] | None,
    ref_method: str,
    colors_by_particle: dict[int, RGBColor],
    xtick_font_pt: int = 18,
) -> None:
    pad_left = 0.55
    pad_right = 0.15
    # Extra headroom for per-chart metric title + subtitle.
    pad_top = 0.95
    pad_bottom = 0.75

    plot_left = box_left_in + pad_left
    plot_top = box_top_in + pad_top
    plot_w = max(0.1, box_w_in - pad_left - pad_right)
    plot_h = max(0.1, box_h_in - pad_top - pad_bottom)
    plot_bottom = plot_top + plot_h

    # Per-chart metric title + subtitle (matches the user's manual format).
    _add_centered_text(
        slide,
        metric,
        left_in=box_left_in,
        top_in=box_top_in + 0.02,
        width_in=box_w_in,
        height_in=0.40,
        size_pt=22,
        bold=True,
    )
    _add_centered_text(
        slide,
        subtitle,
        left_in=box_left_in,
        top_in=box_top_in + 0.44,
        width_in=box_w_in,
        height_in=0.28,
        size_pt=14,
    )

    # Gather y-range
    y_max_data = 0.0
    for m in methods:
        for part in particles:
            ms = mean_std.get((m, part), {}).get(metric, None)
            if ms is None:
                continue
            y_max_data = max(y_max_data, float(ms.mean + ms.std))
    y_tick_max = _nice_upper(y_max_data) if y_max_data > 0 else 1.0
    # Headroom for p-value brackets (2 lines)
    y_max = y_tick_max * 1.35
    y_min = 0.0

    def y_to_in(v: float) -> float:
        vv = max(y_min, min(float(v), y_max))
        return plot_bottom - (vv - y_min) / (y_max - y_min) * plot_h

    # Axes
    axis_color = _rgb("#555555")
    grid_color = _rgb("#DDDDDD")
    _add_line(slide, plot_left, plot_bottom, plot_left + plot_w, plot_bottom, width_pt=1.2, color=axis_color)
    _add_line(slide, plot_left, plot_top, plot_left, plot_bottom, width_pt=1.2, color=axis_color)
    # Close the plot-area border (top + right) so the grid looks enclosed.
    _add_line(slide, plot_left, plot_top, plot_left + plot_w, plot_top, width_pt=1.0, color=axis_color)
    _add_line(slide, plot_left + plot_w, plot_top, plot_left + plot_w, plot_bottom, width_pt=1.0, color=axis_color)

    # Y ticks + grid
    ticks = 4
    for i in range(ticks + 1):
        tv = y_tick_max * float(i) / float(ticks)
        y = y_to_in(tv)
        _add_line(slide, plot_left, y, plot_left + plot_w, y, width_pt=0.6, color=grid_color)
        # tick label
        box = slide.shapes.add_textbox(Inches(box_left_in), Inches(y - 0.10), Inches(pad_left - 0.10), Inches(0.22))
        tf = box.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = f"{tv:.3g}"
        run.font.size = Pt(12)
        run.font.name = _FONT_NAME
        p.alignment = PP_ALIGN.RIGHT

    # Layout bars
    n_cat = len(methods)
    n_ser = len(particles)
    if n_cat < 1 or n_ser < 1:
        return
    cat_w = plot_w / float(n_cat)
    group_pad = cat_w * 0.18
    group_span = cat_w - 2 * group_pad
    bar_gap = group_span * 0.08 if n_ser > 1 else 0.0
    bar_w = (group_span - bar_gap * float(max(0, n_ser - 1))) / float(n_ser)
    bar_w *= 0.98

    # Precompute group x ranges for p-value brackets
    group_x: dict[str, tuple[float, float]] = {}

    for ci, m in enumerate(methods):
        gx0 = plot_left + float(ci) * cat_w + group_pad
        gx1 = gx0 + group_span
        group_x[m] = (gx0, gx1)

        # x tick labels
        tick_box = slide.shapes.add_textbox(
            Inches(plot_left + float(ci) * cat_w), Inches(plot_bottom + 0.05), Inches(cat_w), Inches(0.55)
        )
        tf = tick_box.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = m
        run.font.size = Pt(xtick_font_pt)
        run.font.bold = True
        run.font.name = _FONT_NAME
        p.alignment = PP_ALIGN.CENTER

        for si, part in enumerate(particles):
            ms = mean_std.get((m, part), {}).get(metric, None)
            if ms is None:
                continue
            mean = float(ms.mean)
            std = float(ms.std)
            x0 = gx0 + float(si) * (bar_w + bar_gap)
            y_mean = y_to_in(mean)
            y0 = y_to_in(0.0)
            h = max(0.0, y0 - y_mean)
            fill = colors_by_particle.get(int(part), _rgb("#999999"))
            _add_rect(slide, x0, y_mean, bar_w, h, fill=fill, line=_rgb("#222222"), line_width_pt=0.5)

            # error bars
            hi = mean + std
            lo = max(0.0, mean - std)
            y_hi = y_to_in(hi)
            y_lo = y_to_in(lo)
            xc = x0 + bar_w / 2.0
            _add_line(slide, xc, y_hi, xc, y_lo, width_pt=1.5, color=_rgb("#000000"))
            cap = min(0.10, bar_w * 0.45)
            _add_line(slide, xc - cap, y_hi, xc + cap, y_hi, width_pt=1.5, color=_rgb("#000000"))
            _add_line(slide, xc - cap, y_lo, xc + cap, y_lo, width_pt=1.5, color=_rgb("#000000"))

    # p-value brackets: exactly 2 (each non-reference method vs reference)
    if pvalues:
        comps = [m for m in methods if m != ref_method]
        # longer bracket first (lower y)
        comps.sort(key=lambda mm: abs(group_x[mm][0] - group_x[ref_method][0]), reverse=True)
        y_base = y_to_in(y_tick_max) - 0.15  # start above top tick
        # convert a "data height" to inches: use fixed inch offsets for readability
        y1 = y_base - 0.25
        y2 = y1 - 0.28
        ys = [y1, y2]
        tick_h = 0.10
        for idx, mm in enumerate(comps[:2]):
            x1 = min(group_x[mm][0], group_x[ref_method][0])
            x2 = max(group_x[mm][1], group_x[ref_method][1])
            y = ys[idx]
            _add_line(slide, x1, y, x2, y, width_pt=1.3, color=_rgb("#000000"))
            _add_line(slide, x1, y, x1, y + tick_h, width_pt=1.3, color=_rgb("#000000"))
            _add_line(slide, x2, y, x2, y + tick_h, width_pt=1.3, color=_rgb("#000000"))

            pv_parts = []
            for part in particles:
                pv = pvalues.get((metric, int(part), mm, ref_method), None)
                pv_parts.append(f"p{int(part)}={_fmt_p_short(pv)}")
            label = ", ".join(pv_parts)
            # place label above the bracket (no overlap)
            lbl_box = slide.shapes.add_textbox(Inches((x1 + x2) / 2.0 - 1.4), Inches(y - 0.22), Inches(2.8), Inches(0.22))
            lbl_box.fill.solid()
            lbl_box.fill.fore_color.rgb = RGBColor(255, 255, 255)
            lbl_box.line.fill.background()
            tf = lbl_box.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = label
            run.font.size = Pt(12)
            run.font.name = _FONT_NAME
            p.alignment = PP_ALIGN.CENTER


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make editable PPT bar charts (shapes).")
    p.add_argument("--csv", type=Path, required=True, help="Mean±std CSV (e.g., 1_example.csv)")
    p.add_argument("--pvalues", type=Path, required=False, default=None, help="p-values CSV (optional)")
    p.add_argument("--out", type=Path, required=True, help="Output .pptx path")
    p.add_argument("--title", type=str, default="RM65 Results (editable shapes)", help="Deck title")
    p.add_argument(
        "--runs",
        type=Path,
        nargs="*",
        default=[
            Path("logs/rsl_rl/rm65_feed/20260202_190418_ppo_full_semcalib_meshsdf_p300"),
            Path("logs/rsl_rl/rm65_feed/20260202_195532_ppo_ablA_pointscoop_meshsdf_p300_from190418"),
            Path("logs/rsl_rl/rm65_feed/20260202_195716_ppo_ablB_fixedsem_meshsdf_p300_from190418"),
        ],
        help="Run directories for training curves (each contains train_log.txt).",
    )
    p.add_argument("--smooth", type=int, default=7, help="Moving-average window for training curves.")
    p.add_argument("--curve-max-points", type=int, default=400, help="Downsample training curves to this many points/series.")
    p.add_argument("--no-train-curves", action="store_true", help="Skip the training-curve slide.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    methods_all, particles, metrics, mean_std = _load_mean_std_csv(args.csv)
    pvals = _load_pvalues_csv(args.pvalues) if args.pvalues and args.pvalues.is_file() else None

    # Method groups
    baseline_methods = [m for m in ["Park-FSM", "Traj-Improve", "PPO-Full"] if m in methods_all]
    ablation_methods = [m for m in ["PPO-Full", "PPO-AblA", "PPO-AblB"] if m in methods_all]

    # Two particle series (keep ordering stable)
    particles = [p for p in particles if p in (300, 800)] or particles
    colors_by_particle = {
        300: _rgb("#1f77b4"),  # matplotlib tab:blue
        800: _rgb("#17becf"),  # matplotlib tab:cyan-ish
    }

    prs = Presentation()
    slide_w_in = 13.333
    slide_h_in = 7.5
    prs.slide_width = Inches(slide_w_in)
    prs.slide_height = Inches(slide_h_in)
    blank = prs.slide_layouts[6]

    # Title slide
    s0 = prs.slides.add_slide(blank)
    _add_title(s0, args.title, left_in=0.6, top_in=0.3, width_in=slide_w_in - 1.2, size_pt=28)
    _add_centered_text(
        s0,
        f"Source CSV: {args.csv.name}",
        left_in=0.6,
        top_in=1.1,
        width_in=slide_w_in - 1.2,
        height_in=0.4,
        size_pt=16,
    )
    if args.pvalues:
        _add_centered_text(
            s0,
            f"p-values: {Path(args.pvalues).name}",
            left_in=0.6,
            top_in=1.55,
            width_in=slide_w_in - 1.2,
            height_in=0.35,
            size_pt=14,
        )
    if args.runs and not args.no_train_curves:
        _add_centered_text(
            s0,
            f"Runs: {len(list(args.runs))}",
            left_in=0.6,
            top_in=1.95,
            width_in=slide_w_in - 1.2,
            height_in=0.3,
            size_pt=12,
        )

    # Training curves slide (native chart objects; editable in PPT).
    if args.runs and not args.no_train_curves:
        run_dirs = [Path(p) for p in args.runs if Path(p).is_dir()]
        metric_keys = [
            "Episode_Termination/final_waypoint_reached",
            "Metrics/ee_pose/scoop_carry_yield_end",
            "Metrics/ee_pose/scoop_yield_end",
            "Metrics/ee_pose/lift_gate_g_lift_nz",
        ]
        _add_training_curves_slide(
            prs=prs,
            blank_layout=blank,
            run_dirs=run_dirs,
            metric_keys=metric_keys,
            smooth_win=max(int(args.smooth), 1),
            max_points=max(int(args.curve_max_points), 50),
            slide_w_in=slide_w_in,
            slide_h_in=slide_h_in,
        )

    # Layout for charts
    margin = 0.55
    gap = 0.35
    title_top = 0.25
    title_h = 0.65
    charts_top = 1.05
    charts_h = slide_h_in - charts_top - margin
    chart_w = (slide_w_in - 2 * margin - gap) / 2.0

    # Slide legend (one per slide, outside chart boxes)
    def add_slide_legend(slide):
        x0 = slide_w_in - margin - 1.2
        y0 = 0.85
        for i, part in enumerate(particles):
            c = colors_by_particle.get(int(part), _rgb("#999999"))
            _add_rect(slide, x0, y0 + i * 0.32, 0.18, 0.18, fill=c, line=_rgb("#222222"), line_width_pt=0.5)
            box = slide.shapes.add_textbox(Inches(x0 + 0.22), Inches(y0 + i * 0.32 - 0.03), Inches(0.9), Inches(0.25))
            tf = box.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = f"p{int(part)}"
            run.font.size = Pt(14)
            run.font.name = _FONT_NAME
            p.alignment = PP_ALIGN.LEFT

    for metric in metrics:
        slide = prs.slides.add_slide(blank)
        add_slide_legend(slide)

        # Left: baselines
        if len(baseline_methods) >= 2:
            _draw_bar_chart(
                slide=slide,
                box_left_in=margin,
                box_top_in=charts_top,
                box_w_in=chart_w,
                box_h_in=charts_h,
                subtitle="Baselines vs PPO-Full",
                metric=metric,
                methods=baseline_methods,
                particles=particles,
                mean_std=mean_std,
                pvalues=pvals,
                ref_method="PPO-Full",
                colors_by_particle=colors_by_particle,
                xtick_font_pt=18,
            )

        # Right: ablations
        if len(ablation_methods) >= 2:
            _draw_bar_chart(
                slide=slide,
                box_left_in=margin + chart_w + gap,
                box_top_in=charts_top,
                box_w_in=chart_w,
                box_h_in=charts_h,
                subtitle="Ablations vs PPO-Full",
                metric=metric,
                methods=ablation_methods,
                particles=particles,
                mean_std=mean_std,
                pvalues=pvals,
                ref_method="PPO-Full",
                colors_by_particle=colors_by_particle,
                xtick_font_pt=18,
            )

        # Footnote
        if args.pvalues:
            foot = slide.shapes.add_textbox(Inches(0.6), Inches(slide_h_in - 0.45), Inches(slide_w_in - 1.2), Inches(0.3))
            tf = foot.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = "p-values from mean±std (assumed n=50) — editable PPT shapes"
            run.font.size = Pt(12)
            run.font.name = _FONT_NAME
            p.alignment = PP_ALIGN.LEFT

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(args.out))

    manifest = args.out.with_suffix(".manifest.txt")
    manifest.write_text(
        "\n".join(
            [
                f"pptx={args.out}",
                f"csv={args.csv}",
                f"pvalues={args.pvalues or ''}",
                f"metrics={len(metrics)}",
            ]
        )
        + "\n"
    )
    print(f"[OK] wrote: {args.out}")


if __name__ == "__main__":
    main()
