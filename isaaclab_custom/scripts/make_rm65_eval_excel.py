#!/usr/bin/env python3
"""Create an Excel summary (+ bar charts) from RM65 evaluation JSON files.

This script is intentionally lightweight (no pandas/matplotlib). It uses openpyxl to:
  - load evaluation JSON outputs (PPO ContactEval / Park FSM / Traj-Improve),
  - extract a small set of comparable metrics (mean/std), and
  - write a single .xlsx with a summary table and bar charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _as_float(x: Any) -> float | None:
    try:
        v = float(x)
    except Exception:
        return None
    if v != v:  # NaN
        return None
    return v


def _get_stat(obj: dict[str, Any], key: str) -> tuple[float | None, float | None]:
    """Return (mean, std) for a metric key in a summary dict."""
    if key not in obj:
        return None, None
    v = obj.get(key)
    if isinstance(v, dict):
        return _as_float(v.get("mean")), _as_float(v.get("std"))
    # allow scalar values
    return _as_float(v), None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _extract_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize different baseline output formats to a single 'summary' dict."""
    if isinstance(payload.get("summary"), dict):
        return payload["summary"]
    # Traj-improve baseline: metrics live under best.final_eval.summary
    best = payload.get("best")
    if isinstance(best, dict):
        final_eval = best.get("final_eval")
        if isinstance(final_eval, dict) and isinstance(final_eval.get("summary"), dict):
            return final_eval["summary"]
    raise KeyError("Could not locate summary dict in JSON payload.")

def _extract_per_episode(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize different output formats to a per-episode list of dicts."""
    # Park FSM baseline: per-episode metrics live under `results`.
    results = payload.get("results")
    if isinstance(results, list) and results and isinstance(results[0], dict):
        return results

    # Traj-improve baseline: per-episode metrics live under best.final_eval.per_episode
    best = payload.get("best")
    if isinstance(best, dict):
        final_eval = best.get("final_eval")
        if isinstance(final_eval, dict):
            per = final_eval.get("per_episode")
            if isinstance(per, list) and per and isinstance(per[0], dict):
                return per

    # PPO eval scripts often store `per_episode` at top-level.
    per = payload.get("per_episode")
    if isinstance(per, list) and per and isinstance(per[0], dict):
        return per

    return []


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / float(len(values))


def _scoop_duration_steps(per_episode: list[dict[str, Any]]) -> float | None:
    """Mean scoop duration in env steps, measured as (advance_12_step - advance_01_step)."""
    durs: list[float] = []
    for r in per_episode:
        a01 = _as_float(r.get("advance_01_step"))
        a12 = _as_float(r.get("advance_12_step"))
        if a01 is None or a12 is None:
            continue
        if a01 < 0 or a12 < 0:
            continue
        durs.append(float(a12 - a01))
    return _mean(durs)

def _any_mouth_contact(per_episode: list[dict[str, Any]]) -> bool | None:
    """Whether any episode has a mouth contact event (ContactEval force threshold already applied upstream)."""
    if not per_episode:
        return None
    for r in per_episode:
        mt = _as_float(r.get("mouth_touched"))
        if mt is not None and mt > 0.5:
            return True
        mec = _as_float(r.get("mouth_collision_event_count"))
        if mec is not None and mec > 0.0:
            return True
        mf = _as_float(r.get("mouth_F_max"))
        if mf is not None and mf > 0.0:
            return True
    return False


def _bool_cn(v: bool | None) -> str:
    if v is None:
        return "NA"
    return "是" if v else "否"


def _extract_task(payload: dict[str, Any]) -> str | None:
    for k in ("task", "Task"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    # Traj-improve stores task at top-level
    v = payload.get("task")
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def _extract_checkpoint(payload: dict[str, Any]) -> str | None:
    v = payload.get("checkpoint")
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build RM65 baseline/PPO eval Excel summary + bar charts.")
    p.add_argument("--output", type=str, required=True, help="Output .xlsx path.")

    p.add_argument("--baseline1-name", type=str, default="基线1-规则FSM（Park风格）")
    p.add_argument("--baseline1-json", type=str, required=True)

    p.add_argument("--baseline2-name", type=str, default="基线2-轨迹改进（CEM）")
    p.add_argument("--baseline2-json", type=str, required=True)

    p.add_argument("--ppo-name", type=str, default="PPO-rm65_scoop_stable-latest")
    p.add_argument(
        "--ppo-json",
        type=str,
        default=None,
        help="Optional PPO eval JSON. If omitted, the Excel will include only baselines.",
    )

    p.add_argument("--decimals", type=int, default=4, help="Round metric cells to N decimals.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from openpyxl import Workbook
        from openpyxl.chart import BarChart, Reference
        from openpyxl.comments import Comment
        from openpyxl.styles import Alignment, Font
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "openpyxl is required. Install via: python -m pip install --user openpyxl"
        ) from exc

    entries = [
        ("1", args.baseline1_name, Path(args.baseline1_json)),
        ("2", args.baseline2_name, Path(args.baseline2_json)),
    ]
    if args.ppo_json:
        entries.append(("3", args.ppo_name, Path(args.ppo_json)))

    # Load + extract stats
    rows: list[dict[str, Any]] = []
    for idx, name, path in entries:
        payload = _load_json(path)
        summary = _extract_summary(payload)
        per_episode = _extract_per_episode(payload)
        task = _extract_task(payload) or "NA"
        ckpt = _extract_checkpoint(payload) or "NA"

        def stat(key: str) -> tuple[float | None, float | None]:
            return _get_stat(summary, key)

        episodes = None
        if "episodes" in summary:
            episodes = summary.get("episodes")
        if episodes is None and isinstance(payload.get("num_episodes"), int):
            episodes = payload.get("num_episodes")
        episodes_i = int(episodes) if isinstance(episodes, (int, float)) else None

        scoop_yield_max_mean, _ = stat("scoop_yield_max")
        scoop_yield_end_mean, _ = stat("scoop_yield_end")
        scoop_dur_mean = _scoop_duration_steps(per_episode)
        retention_mean, _ = stat("retention_rate")
        feed_yield_end_mean, _ = stat("feed_yield_end")
        task_succ_mean, _ = stat("delivery_ready_rate")
        mouth_dist_mean, _ = stat("mouth_dist_min")
        mouth_contact_any = _any_mouth_contact(per_episode)
        face_fmax_mean, _ = stat("face_F_max")

        rows.append(
            {
                "方法": name,
                "回合数": episodes_i,
                "舀取产出_max_mean": scoop_yield_max_mean,
                # Extra scoop-stage metrics (more diagnostic than max-only):
                # - end yield: how much remains at wp1->wp2 transition
                # - duration: how long the controller spends in wp1 before advancing
                "舀取产出_end_mean": scoop_yield_end_mean,
                "舀取耗时_step_mean": scoop_dur_mean,
                "留存率_mean": retention_mean,
                "喂食剩余_end_mean": feed_yield_end_mean,
                "任务成功率_mean": task_succ_mean,
                "喂食口距最小值_mean": mouth_dist_mean,
                "是否触嘴(>1N)": _bool_cn(mouth_contact_any),
                "面部最大力_mean": face_fmax_mean,
                "产物": str(path),
            }
        )

    # Build workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"

    headers = list(rows[0].keys())
    ws.append(headers)
    for r in rows:
        ws.append([r.get(h) for h in headers])

    # Style header
    header_font = Font(bold=True)
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Header notes (metric definitions) to make force metrics unambiguous.
    header_notes = {
        "喂食口距最小值_mean": (
            "仅在 waypoint_idx==2（喂食阶段）统计。\n"
            "若方法从未推进到 wp2，则该值为 NaN（表内会显示为空/NaN）。"
        ),
        "是否触嘴(>1N)": (
            "仅在 waypoint_idx==2（喂食阶段）统计。\n"
            "来自 ContactEval 的 spoon_tip_contact 传感器（过滤 MouthProxy）。\n"
            "仅在接触力 F > --contacteval-force-min（默认 1N）时计入；若任一回合发生触嘴接触事件则为“是”，否则为“否”。"
        ),
        "面部最大力_mean": (
            "仅在 waypoint_idx==2（喂食阶段）统计。\n"
            "来自 ContactEval 的 spoon_tip_contact 传感器（过滤 FaceProxy）。\n"
            "仅在接触力 F > --contacteval-force-min（默认 1N）时计入；若没有满足条件的触脸接触事件，则为 0。"
        ),
    }
    for col_idx, h in enumerate(headers, start=1):
        note = header_notes.get(h)
        if note:
            ws.cell(row=1, column=col_idx).comment = Comment(note, "RM65-Eval")

    # Number formats
    dec = max(0, int(args.decimals))
    fmt = "0." + ("0" * dec) if dec > 0 else "0"
    # Apply number formatting to known numeric columns.
    numeric_cols = {
        "舀取产出_max_mean",
        "舀取产出_end_mean",
        "舀取耗时_step_mean",
        "留存率_mean",
        "喂食剩余_end_mean",
        "任务成功率_mean",
        "喂食口距最小值_mean",
        "面部最大力_mean",
    }
    col_to_letter = {}
    for i, h in enumerate(headers, start=1):
        col_to_letter[h] = ws.cell(row=1, column=i).column_letter
        if h in numeric_cols:
            for row_idx in range(2, 2 + len(rows)):
                c = ws.cell(row=row_idx, column=i)
                c.number_format = fmt

    # Autofit-ish: set column widths based on header length (avoid heavy measurement).
    for i, h in enumerate(headers, start=1):
        width = max(10, min(45, int(len(h) * 1.6)))
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width

    # Charts sheet
    charts = wb.create_sheet("Charts")
    charts["A1"] = "柱形图（使用 Summary 表中的 *_mean 指标）"
    charts["A1"].font = Font(bold=True)

    # Definitions sheet (human-readable metric meaning).
    defs = wb.create_sheet("指标说明")
    defs_headers = ["列名", "来源字段", "统计口径/含义", "单位/范围"]
    defs.append(defs_headers)
    for i, h in enumerate(defs_headers, start=1):
        c = defs.cell(row=1, column=i)
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    defs_rows = [
        (
            "舀取产出_max_mean",
            "scoop_yield_max",
            "每回合：舀取阶段/全回合内，勺内粒子占比的最大值；再对所有回合取均值。",
            "比例(0~1)",
        ),
        (
            "舀取产出_end_mean",
            "scoop_yield_end",
            "每回合：wp1→wp2 切换时（舀取结束点）勺内粒子占比；再对所有回合取均值。",
            "比例(0~1)",
        ),
        (
            "舀取耗时_step_mean",
            "advance_12_step - advance_01_step",
            "每回合：进入 wp1 到推进到 wp2 的步数差；仅对两者都存在且>=0 的回合取均值。",
            "步(step)",
        ),
        (
            "留存率_mean",
            "retention_rate",
            "每回合：retention = scoop_yield_end / scoop_yield_max（若 scoop_yield_max≈0 则记 0）；再取均值。",
            "比例(0~1)",
        ),
        (
            "喂食剩余_end_mean",
            "feed_yield_end",
            "每回合：到达 wp2（喂食阶段）末尾/终止时勺内粒子占比；再取均值。",
            "比例(0~1)",
        ),
        (
            "任务成功率_mean",
            "delivery_ready_rate",
            "每回合：在 wp2 时 spoon_tip 到 mouth waypoint 的距离 < delivery_ready_dist 且保持 hold_steps 判成功；再取均值。",
            "比例(0~1)",
        ),
        (
            "喂食口距最小值_mean",
            "mouth_dist_min",
            "每回合：仅在 wp2 统计 spoon_tip 到 mouth waypoint 的最小距离；从未到达 wp2 则为 NaN；再对有限值取均值。",
            "米(m)",
        ),
        (
            "是否触嘴(>1N)",
            "mouth_touched 或 mouth_collision_event_count>0",
            "仅在 wp2，ContactEval spoon_tip_contact 对 MouthProxy 的接触力超过 --contacteval-force-min（默认 1N）"
            "时计为接触；若任一回合出现触嘴接触事件则为“是”，否则为“否”。",
            "是/否",
        ),
        (
            "面部最大力_mean",
            "face_F_max",
            "每回合：仅在 wp2，ContactEval spoon_tip_contact 传感器对 FaceProxy 的接触力；"
            "仅统计 F > --contacteval-force-min（默认 1N）时刻；该回合取最大值；再对回合取均值。",
            "牛(N)",
        ),
    ]
    for r in defs_rows:
        defs.append(list(r))
    for col in ("A", "B", "C", "D"):
        defs.column_dimensions[col].width = 28 if col != "C" else 70
    for row in defs.iter_rows(min_row=2, max_row=1 + len(defs_rows)):
        for c in row:
            c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    def add_bar_chart(title: str, value_col_name: str, anchor: str) -> None:
        chart = BarChart()
        chart.type = "col"
        chart.title = title
        chart.y_axis.title = value_col_name
        chart.x_axis.title = "方法"
        chart.width = 20
        chart.height = 11

        cat_col = headers.index("方法") + 1
        val_col = headers.index(value_col_name) + 1
        cats = Reference(ws, min_col=cat_col, min_row=2, max_row=1 + len(rows))
        data = Reference(ws, min_col=val_col, min_row=1, max_row=1 + len(rows))
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        charts.add_chart(chart, anchor)

    add_bar_chart("舀取产出（max mean）", "舀取产出_max_mean", "A3")
    add_bar_chart("舀取产出（end mean）", "舀取产出_end_mean", "A20")
    add_bar_chart("舀取耗时（step mean）", "舀取耗时_step_mean", "A37")
    add_bar_chart("留存率（mean）", "留存率_mean", "V3")
    add_bar_chart("喂食剩余（end mean）", "喂食剩余_end_mean", "V20")
    add_bar_chart("任务成功率（mean）", "任务成功率_mean", "V37")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"[OK] Wrote: {out_path}")


if __name__ == "__main__":
    main()
