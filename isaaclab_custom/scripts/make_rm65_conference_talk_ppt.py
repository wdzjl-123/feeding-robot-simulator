#!/usr/bin/env python3
"""Generate a Chinese conference-talk deck for the RM65 feeding project.

The deck is intentionally built from local project artifacts:
  - RM65 feeding task code and method summary
  - paper CSV result tables
  - rendered screenshots / evaluation plots

Run:
  python scripts/make_rm65_conference_talk_ppt.py
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "presentations"
OUT_PPTX = OUT_DIR / "rm65_feeding_conference_talk.pptx"
OUT_NOTES = OUT_DIR / "rm65_feeding_conference_talk_notes.md"

CSV_KEY = ROOT / "outputs/baselines/paper/paper_three_line_table_baseline_plus_ppo_20260202.csv"
CSV_STATS = ROOT / "outputs/baselines/paper/paper_table_stats_baseline_plus_ppo_20260202.csv"
IMG_HERO = ROOT / "截图 2025-12-04 22-01-29.png"
IMG_SCENE = ROOT / "截图 2026-03-12 17-08-20.png"
IMG_SEQ_A = ROOT / "outputs/debug_vis/frames_progrelax_crop/frame_006.jpg"
IMG_SEQ_B = ROOT / "outputs/debug_vis/frames_progrelax_crop/frame_012.jpg"
IMG_SEQ_C = ROOT / "outputs/debug_vis/frames_progrelax_crop/frame_020.jpg"
IMG_TASK = ROOT / "outputs/baselines/paper/plots/bar_task_chain.png"
IMG_SCOOP = ROOT / "outputs/baselines/paper/plots/bar_scoop_metrics.png"
IMG_MOUTH = ROOT / "outputs/baselines/paper/plots/bar_mouth_metrics.png"
IMG_TRAIN = ROOT / "outputs/baselines/paper/plots_example_pvalues_v5/train_curves.png"
IMG_SUCCESS_ALL = ROOT / "outputs/baselines/paper/plots_example_pvalues_v5/per_metric/success__all_methods.png"


FONT = "Microsoft YaHei"
W_IN = 13.333
H_IN = 7.5

BG = RGBColor(248, 250, 252)
TEXT = RGBColor(31, 41, 55)
MUTED = RGBColor(100, 116, 139)
INK = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
CYAN = RGBColor(8, 145, 178)
GREEN = RGBColor(22, 163, 74)
ORANGE = RGBColor(234, 88, 12)
RED = RGBColor(220, 38, 38)
LINE = RGBColor(203, 213, 225)
PANEL = RGBColor(255, 255, 255)


@dataclass(frozen=True)
class Fit:
    left: float
    top: float
    width: float
    height: float


def _rgb(hex_color: str) -> RGBColor:
    h = hex_color.strip().lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _set_bg(slide, color: RGBColor = BG) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def _fit_image(path: Path, box_left: float, box_top: float, box_w: float, box_h: float) -> Fit:
    with Image.open(path) as im:
        iw, ih = im.size
    if iw <= 0 or ih <= 0:
        return Fit(box_left, box_top, box_w, box_h)
    img_ar = iw / ih
    box_ar = box_w / box_h
    if img_ar >= box_ar:
        w = box_w
        h = w / img_ar
    else:
        h = box_h
        w = h * img_ar
    return Fit(box_left + (box_w - w) / 2.0, box_top + (box_h - h) / 2.0, w, h)


def _crop_fill(slide, path: Path, left: float, top: float, width: float, height: float):
    """Add image cropped to fill a target box."""
    with Image.open(path) as im:
        iw, ih = im.size
    img_ar = iw / ih
    box_ar = width / height
    pic = slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width), height=Inches(height))
    if img_ar > box_ar:
        crop = 1.0 - box_ar / img_ar
        pic.crop_left = crop / 2.0
        pic.crop_right = crop / 2.0
    elif img_ar < box_ar:
        crop = 1.0 - img_ar / box_ar
        pic.crop_top = crop / 2.0
        pic.crop_bottom = crop / 2.0
    return pic


def _add_text(
    slide,
    text: str,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    size: int = 18,
    color: RGBColor = TEXT,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    valign: bool = False,
):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
    if valign:
        tf.vertical_anchor = 3
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    return box


def _add_title(slide, title: str, subtitle: str | None = None) -> None:
    _add_text(slide, title, 0.65, 0.28, 11.9, 0.45, size=24, color=INK, bold=True)
    if subtitle:
        _add_text(slide, subtitle, 0.66, 0.78, 11.8, 0.28, size=10, color=MUTED)
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.65), Inches(1.15), Inches(12.65), Inches(1.15))
    line.line.color.rgb = LINE
    line.line.width = Pt(0.8)


def _add_footer(slide, idx: int) -> None:
    _add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=MUTED, align=PP_ALIGN.RIGHT)
    _add_text(slide, "RM65 Feeding | Isaac Lab", 0.65, 7.05, 2.5, 0.2, size=8, color=MUTED)


def _add_bullets(
    slide,
    items: Iterable[str],
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    size: int = 18,
    color: RGBColor = TEXT,
    bullet_color: RGBColor = BLUE,
    gap: float = 0.58,
) -> None:
    y = top
    for item in items:
        circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left), Inches(y + 0.11), Inches(0.12), Inches(0.12))
        circ.fill.solid()
        circ.fill.fore_color.rgb = bullet_color
        circ.line.fill.background()
        _add_text(slide, item, left + 0.25, y, width - 0.25, gap - 0.05, size=size, color=color)
        y += gap


def _add_panel(slide, left: float, top: float, width: float, height: float, *, fill: RGBColor = PANEL):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = LINE
    shape.line.width = Pt(0.8)
    shape.adjustments[0] = 0.08
    return shape


def _add_tag(slide, text: str, left: float, top: float, width: float, *, color: RGBColor):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.32))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.adjustments[0] = 0.18
    _add_text(slide, text, left + 0.08, top + 0.055, width - 0.16, 0.18, size=8, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)


def _add_arrow(slide, x1: float, y1: float, x2: float, y2: float, *, color: RGBColor = BLUE, width: float = 1.6):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    line.line.end_arrowhead = True
    return line


def _load_key_rows() -> list[dict[str, str]]:
    if not CSV_KEY.exists():
        return []
    with CSV_KEY.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_stats_rows() -> list[dict[str, str]]:
    if not CSV_STATS.exists():
        return []
    with CSV_STATS.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt_pct(v: str | float) -> str:
    try:
        return f"{float(v) * 100:.0f}%"
    except Exception:
        return "NA"


def _fmt_num(v: str | float, digits: int = 3) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return "NA"


def _summary_numbers(rows: list[dict[str, str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    by_key = {(r.get("Method", ""), r.get("Particles", "")): r for r in rows}
    for method, part in [
        ("Park-FSM", "300"),
        ("Traj-Improve", "300"),
        ("Traj-Improve", "800"),
        ("PPO_gatefix_best", "300"),
        ("PPO_carry_warmup", "800"),
    ]:
        r = by_key.get((method, part), {})
        prefix = f"{method}_{part}"
        out[prefix + "_success"] = _fmt_pct(r.get("Success_mean", ""))
        out[prefix + "_stage2"] = _fmt_pct(r.get("Stage2Reached_mean", ""))
        out[prefix + "_ready"] = _fmt_pct(r.get("DeliveryReady_mean", ""))
        out[prefix + "_yieldmax"] = _fmt_num(r.get("ScoopYieldMax_mean", ""), 3)
        out[prefix + "_retention"] = _fmt_num(r.get("Retention_mean", ""), 3)
    return out


def _add_table(
    slide,
    rows: list[list[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    header_fill: RGBColor = INK,
    font_size: int = 9,
) -> None:
    nrows = len(rows)
    ncols = max(len(r) for r in rows)
    table = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height)).table
    for i in range(ncols):
        table.columns[i].width = Inches(width / ncols)
    for r_idx, row in enumerate(rows):
        for c_idx in range(ncols):
            cell = table.cell(r_idx, c_idx)
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.text = row[c_idx] if c_idx < len(row) else ""
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER
            run = para.runs[0]
            run.font.name = FONT
            run.font.size = Pt(font_size)
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.bold = True
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255) if r_idx % 2 else RGBColor(241, 245, 249)
                run.font.color.rgb = TEXT


def _image_or_placeholder(slide, path: Path, left: float, top: float, width: float, height: float) -> None:
    if path.exists():
        fit = _fit_image(path, left, top, width, height)
        slide.shapes.add_picture(str(path), Inches(fit.left), Inches(fit.top), width=Inches(fit.width), height=Inches(fit.height))
    else:
        _add_panel(slide, left, top, width, height)
        _add_text(slide, f"缺少图像：{path.relative_to(ROOT)}", left + 0.2, top + height / 2 - 0.15, width - 0.4, 0.3, size=11, color=MUTED, align=PP_ALIGN.CENTER)


def slide_title(prs: Presentation, rows: list[dict[str, str]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, RGBColor(243, 246, 250))
    if IMG_HERO.exists():
        _crop_fill(slide, IMG_HERO, 0, 0, W_IN, H_IN)
        overlay = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(W_IN), Inches(H_IN))
        overlay.fill.solid()
        overlay.fill.fore_color.rgb = RGBColor(2, 6, 23)
        overlay.fill.transparency = 35
        overlay.line.fill.background()
    _add_text(slide, "面向机器人辅助喂食的分层控制与安全评估框架", 0.85, 1.15, 11.6, 0.7, size=28, color=RGBColor(255, 255, 255), bold=True)
    _add_text(slide, "基于 Isaac Lab 的 RM65 语义舀取、Residual IK-PPO 与 ContactEval", 0.9, 2.0, 10.6, 0.42, size=16, color=RGBColor(226, 232, 240))
    _add_text(slide, "Conference Paper Presentation · mycobot_ros2/IsaacLab", 0.9, 6.55, 7.5, 0.28, size=10, color=RGBColor(226, 232, 240))
    if rows:
        _add_tag(slide, "50 episodes · 300/800 particles · ContactEval", 8.65, 6.43, 3.55, color=CYAN)


def slide_motivation(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "研究背景与问题", "真实辅助喂食需要同时优化“有效舀取”和“近口安全递送”")
    _add_bullets(
        slide,
        [
            "现有工作常把舀取、递送、接触安全拆开评估，子任务收益不一定转化为端到端喂食能力。",
            "真实平台实验成本高、可复现性弱；近口交互一旦发生碰撞，安全风险和伦理成本都很高。",
            "食物具有颗粒/流体特性，勺内留存、洒落和口部接触必须用物理语义指标统一描述。",
            "核心问题：如何在仿真中形成可解释、可复现、可对比的主动喂食闭环评估框架？",
        ],
        0.85,
        1.6,
        6.35,
        4.0,
        size=15,
        gap=0.82,
        bullet_color=ORANGE,
    )
    _add_panel(slide, 7.6, 1.55, 4.75, 4.6)
    _add_text(slide, "任务链路", 8.0, 1.85, 1.2, 0.3, size=14, color=INK, bold=True)
    stages = [("预位", "above bowl", BLUE), ("舀取", "scoop particles", GREEN), ("递送", "mouth contact", RED)]
    x = 8.0
    for i, (cn, en, color) in enumerate(stages):
        _add_panel(slide, x, 2.55, 1.18, 1.0, fill=RGBColor(239, 246, 255))
        _add_text(slide, cn, x + 0.08, 2.72, 1.02, 0.25, size=15, color=color, bold=True, align=PP_ALIGN.CENTER)
        _add_text(slide, en, x + 0.08, 3.05, 1.02, 0.22, size=8, color=MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            _add_arrow(slide, x + 1.25, 3.05, x + 1.78, 3.05, color=LINE, width=1.3)
        x += 1.8
    _add_text(slide, "评估不能只看“是否安全”，还要区分：\n未到达口部、到达但未触嘴、触嘴但力/冲量过大。", 8.0, 4.15, 3.75, 0.8, size=13, color=TEXT)
    _add_footer(slide, idx)


def slide_contributions(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "本文贡献", "从命令语义、学习控制和安全评测三个层面构建统一框架")
    cards = [
        ("1", "语义航点外化", "WaypointPoseCommand 显式维护 k∈{0,1,2}，用阈值保持与课程退火推进阶段。", BLUE),
        ("2", "分段舀取轨迹", "entry→insert→sweep→lift，把稀疏到点问题转化为可诊断的物理过程。", GREEN),
        ("3", "Residual IK-PPO", "策略只学习 6D 位姿残差；零动作即跟随语义轨迹，搜索空间更小。", CYAN),
        ("4", "ContactEval 协议", "训练/评估分离；mouth/face proxy + spoon_tip 接触传感，报告力和冲量。", RED),
    ]
    for i, (num, title, body, color) in enumerate(cards):
        col = i % 2
        row = i // 2
        left = 0.85 + col * 6.0
        top = 1.65 + row * 2.15
        _add_panel(slide, left, top, 5.45, 1.55)
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left + 0.25), Inches(top + 0.28), Inches(0.55), Inches(0.55))
        badge.fill.solid()
        badge.fill.fore_color.rgb = color
        badge.line.fill.background()
        _add_text(slide, num, left + 0.25, top + 0.38, 0.55, 0.2, size=12, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
        _add_text(slide, title, left + 1.0, top + 0.24, 3.7, 0.25, size=15, color=INK, bold=True)
        _add_text(slide, body, left + 1.0, top + 0.66, 3.95, 0.6, size=12, color=TEXT)
    _add_text(slide, "工程目标：不是只训练一个策略，而是建立可复现实验协议，能定位“舀不上、拿不稳、送不到、碰得重”分别发生在哪里。", 1.0, 6.25, 11.0, 0.45, size=14, color=INK, bold=True, align=PP_ALIGN.CENTER)
    _add_footer(slide, idx)


def slide_system(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "系统与仿真环境", "RM65 + 勺具 + 碗/食物/口部代理几何，全部在 Isaac Lab 中统一建模")
    _image_or_placeholder(slide, IMG_SCENE, 0.85, 1.5, 5.4, 3.5)
    _add_bullets(
        slide,
        [
            "机器人：RM65 六自由度机械臂，末端安装勺具；低层由 Differential IK 输出关节目标。",
            "食物：PhysX PBD 粒子，评估使用 300 与 800 两种粒子规模；勺内统计优先采用 cavity_sdf。",
            "场景：碗、面部和 mouth_proxy/face_proxy；训练关闭近口接触，评估环境独立开启 ContactEval。",
            "产物：训练脚本、基线脚本、评估脚本和论文图表均在 IsaacLab 目录内保存。",
        ],
        6.75,
        1.65,
        5.5,
        3.4,
        size=13,
        gap=0.72,
        bullet_color=CYAN,
    )
    _add_panel(slide, 0.85, 5.45, 11.5, 0.88, fill=RGBColor(239, 246, 255))
    _add_text(slide, "关键任务名：Isaac-Feed-RM65-Waypoint-PPO-v0 / ContactEval-v0", 1.15, 5.65, 6.6, 0.25, size=13, color=INK, bold=True)
    _add_text(slide, "核心入口：scripts/train_feed_rm65.py · scripts/eval_feed_rm65_scoop_metrics.py · park_fsm_isolated / traj_improve_isolated", 1.15, 5.98, 9.8, 0.2, size=9, color=MUTED)
    _add_footer(slide, idx)


def slide_architecture(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "分层控制架构", "高层语义命令定义任务，低层策略学习小幅残差修正")
    nodes = [
        ("环境状态", 0.75, 2.95, 1.45, 0.72, MUTED),
        ("观测拼接\nq, qdot, xcmd, a-1, k", 2.55, 2.8, 1.9, 1.02, BLUE),
        ("Actor-Critic\n2×128 ELU", 4.85, 2.8, 1.75, 1.02, CYAN),
        ("6D 残差 Δx\nclip + scale", 7.0, 2.8, 1.65, 1.02, GREEN),
        ("xdes = xcmd ⊕ Δx", 9.0, 2.8, 1.7, 1.02, ORANGE),
        ("Differential IK\n关节目标", 11.0, 2.8, 1.6, 1.02, RED),
    ]
    for text, left, top, width, height, color in nodes:
        _add_panel(slide, left, top, width, height, fill=RGBColor(255, 255, 255))
        _add_text(slide, text, left + 0.08, top + 0.16, width - 0.16, height - 0.22, size=11, color=color, bold=True, align=PP_ALIGN.CENTER)
    for x1, x2 in [(2.2, 2.55), (4.45, 4.85), (6.6, 7.0), (8.65, 9.0), (10.7, 11.0)]:
        _add_arrow(slide, x1, 3.31, x2, 3.31, color=LINE)
    _add_panel(slide, 2.5, 1.45, 4.4, 0.75, fill=RGBColor(240, 253, 250))
    _add_text(slide, "WaypointPoseCommand：生成 xcmd 与航点索引 k", 2.75, 1.68, 3.85, 0.25, size=13, color=INK, bold=True, align=PP_ALIGN.CENTER)
    _add_arrow(slide, 4.7, 2.2, 3.5, 2.8, color=CYAN)
    _add_arrow(slide, 6.3, 2.2, 9.85, 2.8, color=CYAN)
    _add_panel(slide, 1.2, 5.05, 10.9, 1.0, fill=RGBColor(255, 247, 237))
    _add_text(slide, "关键约束：残差加在命令位姿上，不是网络内部 skip connection；零残差就是语义轨迹跟随。", 1.55, 5.35, 10.2, 0.28, size=15, color=INK, bold=True, align=PP_ALIGN.CENTER)
    _add_footer(slide, idx)


def slide_scoop(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "语义化舀取命令", "把“到达一个舀取点”改造成 entry→insert→sweep→lift 的可解释过程")
    seq = [(IMG_SEQ_A, "entry / 对齐"), (IMG_SEQ_B, "insert / sweep"), (IMG_SEQ_C, "lift / 保留")]
    for i, (path, cap) in enumerate(seq):
        left = 0.8 + i * 4.15
        _add_panel(slide, left, 1.55, 3.7, 2.55)
        _image_or_placeholder(slide, path, left + 0.1, 1.65, 3.5, 2.15)
        _add_text(slide, cap, left + 0.2, 3.82, 3.3, 0.2, size=10, color=MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            _add_arrow(slide, left + 3.82, 2.75, left + 4.05, 2.75, color=GREEN)
    _add_bullets(
        slide,
        [
            "命令模块输出轨迹进度、进度增量、末端到轨迹距离等诊断量，便于奖励塑形与消融分析。",
            "auto-calibration 根据碗坐标系下食物粒子 z 分布调整入碗高度、插入深度和抬起高度。",
            "阶段条件的姿态放松与深度保持用于减少“悬停不入碗”和碗沿碰撞导致的失败。",
        ],
        1.05,
        4.75,
        11.2,
        1.6,
        size=13,
        gap=0.48,
        bullet_color=GREEN,
    )
    _add_footer(slide, idx)


def slide_ppo(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "Residual IK-PPO 方法", "策略围绕语义命令学习小幅 6D 任务空间修正")
    _add_panel(slide, 0.9, 1.55, 5.5, 4.55)
    _add_text(slide, "策略输入与动作", 1.25, 1.85, 2.2, 0.3, size=15, color=INK, bold=True)
    _add_text(slide, "ot = [qt, q̇t, xcmd,t, at-1, kt],  dobs = 26", 1.25, 2.45, 4.7, 0.35, size=15, color=BLUE, bold=True)
    _add_text(slide, "Δx ~ N( μ(ot), diag(σ²) )", 1.25, 3.05, 4.4, 0.3, size=15, color=CYAN, bold=True)
    _add_text(slide, "xdes = xcmd,t ⊕ Δx", 1.25, 3.62, 4.4, 0.3, size=15, color=GREEN, bold=True)
    _add_text(slide, "Differential IK(xdes) → joint targets", 1.25, 4.18, 4.6, 0.3, size=15, color=ORANGE, bold=True)
    _add_text(slide, "Actor/Critic: MLP 128-128, ELU；PPO: γ=0.99, λ=0.95, clip=0.2。", 1.25, 5.15, 4.5, 0.3, size=10, color=MUTED)
    _add_bullets(
        slide,
        [
            "低层学习不直接替代任务规划，而是在命令轨迹附近做接触物理修正。",
            "小动作空间降低探索难度，也保留了高层航点语义的可解释性。",
            "训练中默认使用 cavity_sdf 勺内统计，并按粒子数归一化舀取奖励。",
            "best_model.pt 根据训练日志中的舀取/携带指标自动保存。",
        ],
        7.0,
        1.75,
        5.0,
        3.6,
        size=13,
        gap=0.68,
        bullet_color=BLUE,
    )
    _add_footer(slide, idx)


def slide_metrics(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "奖励与评估指标", "有效性和安全性分开测量，但在同一任务链路中汇总")
    rows = [
        ["类别", "指标", "含义"],
        ["舀取", "yield = Nin / N", "勺内粒子比例，衡量舀起多少"],
        ["舀取", "spill = Nout / N", "碗外粒子比例，衡量洒落风险"],
        ["保持", "retention", "末端/阶段末保留能力"],
        ["递送", "stage2_reached / delivery_ready", "是否进入口部递送阶段"],
        ["安全", "Fmax, J=Σ||F||Δt", "口部/面部接触力与冲量"],
        ["成功", "final_reached ∧ mouth_touched", "触到 mouth_proxy 才算递送成功"],
    ]
    _add_table(slide, rows, 0.9, 1.5, 6.2, 4.75, font_size=10)
    _add_panel(slide, 7.55, 1.6, 4.75, 4.4, fill=RGBColor(240, 253, 244))
    _add_text(slide, "为什么要 ContactEval？", 7.9, 1.95, 2.6, 0.3, size=16, color=INK, bold=True)
    _add_bullets(
        slide,
        [
            "训练时关闭 mouth/face 接触，避免策略利用不稳定碰撞投机。",
            "评估时独立开启 mouth_proxy 与 face_proxy，接触传感器挂在 spoon_tip。",
            "报告 stage2 到达率，防止“没送到嘴所以零碰撞”的伪安全优势。",
        ],
        7.9,
        2.6,
        3.8,
        2.4,
        size=12,
        gap=0.62,
        bullet_color=GREEN,
    )
    _add_footer(slide, idx)


def slide_baselines(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "对比方法与消融", "学习策略和非学习控制器共享同一任务、粒子物理和评估协议")
    rows = [
        ["方法", "控制思想", "对应脚本/目录"],
        ["Park-FSM", "规则式三阶段 FSM + Differential IK；带近口限速和走廊约束", "park_fsm_isolated"],
        ["Traj-Improve", "对 entry/insert/sweep/lift 参数做黑箱搜索，优化 yield/spill", "traj_improve_isolated"],
        ["Residual IK-PPO", "在高层命令位姿上学习 6D 残差", "scripts/train_feed_rm65.py"],
        ["PPO variants", "tight waypoint / gatefix / carry warmup 等训练配置", "logs/rsl_rl/rm65_feed"],
    ]
    _add_table(slide, rows, 0.85, 1.55, 11.7, 3.25, font_size=9)
    _add_bullets(
        slide,
        [
            "实验粒子规模：p300 与 p800；每个统计行使用 50 episodes。",
            "关键输出：Success、Stage2Reached、DeliveryReady、ScoopYieldMax、Retention、Mouth contact metrics。",
            "结果表和图来自 outputs/baselines/paper/，保留 artifact 路径便于追溯。",
        ],
        1.0,
        5.2,
        11.1,
        1.1,
        size=13,
        gap=0.46,
        bullet_color=CYAN,
    )
    _add_footer(slide, idx)


def slide_protocol(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "实验协议", "相同场景、相同粒子统计、相同 ContactEval 输出模式")
    code = (
        "./isaaclab.sh -p scripts/train_feed_rm65.py \\\n"
        "  --task Isaac-Feed-RM65-Waypoint-PPO-v0 \\\n"
        "  --headless --num-envs 256 --max-iters 1500\n\n"
        "export RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf\n"
        "export RM65_FOOD_CAVITY_SDF_PATH=source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz\n\n"
        "./isaaclab.sh -p park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py \\\n"
        "  --task Isaac-Feed-RM65-Waypoint-PPO-v0 --num-episodes 50 --headless"
    )
    _add_panel(slide, 0.85, 1.55, 6.6, 4.8, fill=RGBColor(15, 23, 42))
    _add_text(slide, code, 1.15, 1.9, 6.0, 3.9, size=10, color=RGBColor(226, 232, 240))
    _add_bullets(
        slide,
        [
            "训练入口与评估入口解耦，方便单独复现实验、替换 checkpoint 或切换 ContactEval。",
            "p300/p800 对应不同食物粒子密度，用于检查方法对粒子规模变化的稳定性。",
            "输出 JSON/CSV 同时保留 per-episode 与 summary，论文表格由脚本生成，减少手工统计误差。",
            "评估重点不是单一成功率，而是任务链路分解：舀取、保留、送达、触嘴、接触风险。",
        ],
        8.0,
        1.8,
        4.2,
        3.5,
        size=12,
        gap=0.72,
        bullet_color=ORANGE,
    )
    _add_footer(slide, idx)


def slide_key_table(prs: Presentation, idx: int, stats_rows: list[dict[str, str]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "关键定量结果", "50 episodes，均值±标准差；成功定义包含 mouth_proxy 触碰")
    selected = []
    for r in stats_rows:
        if r.get("Method") in ("Park-FSM", "Traj-Improve", "PPO_gatefix_best", "PPO_carry_warmup") and r.get("Particles") in ("300", "800"):
            selected.append(
                [
                    f"{r.get('Method')}-p{r.get('Particles')}",
                    _fmt_pct(r.get("Success_mean", "")),
                    _fmt_pct(r.get("Stage2Reached_mean", "")),
                    _fmt_pct(r.get("DeliveryReady_mean", "")),
                    _fmt_num(r.get("ScoopYieldMax_mean", ""), 3),
                    _fmt_num(r.get("Retention_mean", ""), 3),
                ]
            )
    rows = [["方法", "Success", "Stage2", "Ready", "YieldMax", "Retention"]] + selected[:8]
    _add_table(slide, rows, 0.85, 1.45, 11.7, 4.65, font_size=9)
    _add_text(slide, "读取自 paper_table_stats_baseline_plus_ppo_20260202.csv。PPO 当前在舀取峰值上有亮点，但端到端成功率仍受阶段推进和触嘴约束限制。", 1.0, 6.35, 11.1, 0.35, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    _add_footer(slide, idx)


def slide_task_results(prs: Presentation, idx: int, summary: dict[str, str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "结果一：任务链路表现", "stage2 / delivery_ready / success 揭示端到端瓶颈")
    _image_or_placeholder(slide, IMG_TASK, 0.75, 1.35, 7.1, 4.75)
    _add_bullets(
        slide,
        [
            f"Traj-Improve-p300 的 stage2 达到 {summary.get('Traj-Improve_300_stage2', 'NA')}，delivery ready 达到 {summary.get('Traj-Improve_300_ready', 'NA')}。",
            f"Park-FSM 递送较保守：p300 ready {summary.get('Park-FSM_300_ready', 'NA')}，但端到端 success 只有 {summary.get('Park-FSM_300_success', 'NA')}。",
            "PPO 变体在成功率上尚未稳定超过规则/轨迹基线，说明阶段推进与触嘴约束仍是主要瓶颈。",
            "ContactEval 让“没到嘴”和“安全触嘴”被清楚区分，避免误读零碰撞结果。",
        ],
        8.25,
        1.65,
        4.2,
        3.6,
        size=12,
        gap=0.68,
        bullet_color=BLUE,
    )
    _add_footer(slide, idx)


def slide_scoop_results(prs: Presentation, idx: int, summary: dict[str, str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "结果二：舀取与保留", "语义轨迹和残差学习主要影响 yield 与 retention")
    _image_or_placeholder(slide, IMG_SCOOP, 0.75, 1.35, 7.1, 4.75)
    _add_bullets(
        slide,
        [
            f"PPO_gatefix_best-p300 的 ScoopYieldMax 为 {summary.get('PPO_gatefix_best_300_yieldmax', 'NA')}，是当前 p300 舀取峰值较高的 PPO 配置。",
            f"Traj-Improve-p300 retention 为 {summary.get('Traj-Improve_300_retention', 'NA')}，体现轨迹参数优化对保留能力的帮助。",
            "p800 中粒子数增加后，yield 与 retention 的方差增大，说明食物粒子物理仍是泛化难点。",
            "下一步应把“舀取峰值高”转化为“递送结束仍保留”，也就是从 scoop yield 过渡到 carry yield。",
        ],
        8.25,
        1.65,
        4.2,
        3.8,
        size=12,
        gap=0.68,
        bullet_color=GREEN,
    )
    _add_footer(slide, idx)


def slide_safety_results(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "结果三：近口安全", "接触力、冲量和接触时间用于判断触嘴是否可接受")
    _image_or_placeholder(slide, IMG_MOUTH, 0.75, 1.35, 7.1, 4.75)
    _add_bullets(
        slide,
        [
            "多数基线/配置 mouth force 为零，往往对应保守、不触嘴或没有进入有效递送。",
            "PPO_gatefix_best-p800 出现 mouth force/impulse，说明策略确实进入接触区域，也暴露了安全塑形需求。",
            "因此论文中同时报告 stage2_reached、delivery_ready、mouth contact metrics，才不会把“未送到”误判为“安全”。",
            "安全优化应在后续加入近口速度、接触力惩罚和终端触嘴姿态约束的联合设计。",
        ],
        8.25,
        1.65,
        4.2,
        3.8,
        size=12,
        gap=0.68,
        bullet_color=RED,
    )
    _add_footer(slide, idx)


def slide_training(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "训练曲线与消融观察", "学习过程稳定性与任务链路成功率并不完全等价")
    _image_or_placeholder(slide, IMG_TRAIN, 0.85, 1.35, 7.0, 4.8)
    _add_bullets(
        slide,
        [
            "训练日志跟踪 scoop_yield、carry_yield、阶段进度等指标，并自动保存 best_model.pt。",
            "消融结果显示：只提升舀取峰值不足以保证最终喂食成功，递送阶段的状态保持同样关键。",
            "项目中还包含 world-model 训练入口，可作为后续提高样本效率和长时序规划能力的扩展方向。",
        ],
        8.25,
        1.9,
        4.1,
        2.4,
        size=12,
        gap=0.72,
        bullet_color=CYAN,
    )
    _image_or_placeholder(slide, IMG_SUCCESS_ALL, 8.35, 4.55, 3.85, 1.75)
    _add_footer(slide, idx)


def slide_discussion(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide)
    _add_title(slide, "讨论：当前结论与局限", "工程框架已经成型，学习策略仍需要围绕端到端链路继续优化")
    left_items = [
        "语义航点和 ContactEval 使失败类型可拆解：舀不上、拿不稳、送不到、碰得重。",
        "Traj-Improve 在阶段推进和递送准备上表现较强，说明显式轨迹结构仍有价值。",
        "PPO 在局部舀取指标上有提升空间，但端到端 success 仍受递送和触嘴约束限制。",
    ]
    right_items = [
        "粒子食物与真实食物的 sim-to-real 差距仍需硬件验证。",
        "mouth/face proxy 简化了人体口部几何，真实舒适性还需要更细的接触模型。",
        "当前结果主要是单场景/固定任务族，OOD 碗位、食物参数和勺具误差需要系统化评估。",
    ]
    _add_panel(slide, 0.9, 1.5, 5.65, 4.65, fill=RGBColor(239, 246, 255))
    _add_text(slide, "可以支撑的结论", 1.25, 1.85, 2.2, 0.32, size=16, color=INK, bold=True)
    _add_bullets(slide, left_items, 1.25, 2.45, 4.75, 2.7, size=12, gap=0.72, bullet_color=BLUE)
    _add_panel(slide, 6.9, 1.5, 5.65, 4.65, fill=RGBColor(255, 247, 237))
    _add_text(slide, "必须说明的局限", 7.25, 1.85, 2.2, 0.32, size=16, color=INK, bold=True)
    _add_bullets(slide, right_items, 7.25, 2.45, 4.75, 2.7, size=12, gap=0.72, bullet_color=ORANGE)
    _add_footer(slide, idx)


def slide_conclusion(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, RGBColor(15, 23, 42))
    _add_text(slide, "总结", 0.85, 0.65, 1.6, 0.45, size=26, color=RGBColor(255, 255, 255), bold=True)
    _add_text(slide, "一个可复现、可诊断、可扩展的机器人辅助喂食研究框架", 0.9, 1.28, 8.5, 0.35, size=16, color=RGBColor(203, 213, 225))
    cards = [
        ("统一任务链路", "预位→舀取→递送，阶段指标和终端成功定义一致。"),
        ("分层控制", "高层语义命令 + 低层 residual IK-PPO，保留可解释性。"),
        ("安全评估", "ContactEval 把到达、触嘴、力和冲量拆开报告。"),
        ("后续方向", "真实平台验证、OOD 场景、近口力控与世界模型规划。"),
    ]
    for i, (title, body) in enumerate(cards):
        left = 0.95 + (i % 2) * 6.0
        top = 2.15 + (i // 2) * 1.85
        _add_panel(slide, left, top, 5.35, 1.25, fill=RGBColor(30, 41, 59))
        _add_text(slide, title, left + 0.28, top + 0.24, 2.3, 0.25, size=15, color=RGBColor(255, 255, 255), bold=True)
        _add_text(slide, body, left + 0.28, top + 0.62, 4.65, 0.32, size=11, color=RGBColor(203, 213, 225))
    _add_text(slide, "Q&A", 5.7, 6.55, 1.8, 0.42, size=24, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    _add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)


def _write_notes(path: Path, summary: dict[str, str]) -> None:
    notes = f"""# RM65 Feeding Conference Talk Notes

## 1. 开场
本报告介绍一个基于 Isaac Lab 的机器人辅助喂食框架。重点不是单一策略，而是任务语义、残差学习和安全评估协议如何形成闭环。

## 2. 核心问题
辅助喂食必须同时满足有效性和安全性。只报告是否碰撞不够，因为没有送到口部也会表现为零碰撞。

## 3. 方法主线
高层 WaypointPoseCommand 输出预位、舀取、递送三个阶段的命令位姿；低层 Residual IK-PPO 只学习命令附近的 6D 位姿残差。

## 4. 舀取
舀取不是单点目标，而是 entry、insert、sweep、lift 的语义过程。这样可以产生轨迹进度、距离、粒子统计等可诊断信号。

## 5. 安全评估
ContactEval 把 mouth_proxy 和 face_proxy 放在独立评估环境中，并通过 spoon_tip 接触传感器统计力、冲量和接触时间。

## 6. 结果讲法
- Traj-Improve-p300: stage2={summary.get('Traj-Improve_300_stage2', 'NA')}, ready={summary.get('Traj-Improve_300_ready', 'NA')}, success={summary.get('Traj-Improve_300_success', 'NA')}.
- Park-FSM-p300: ready={summary.get('Park-FSM_300_ready', 'NA')}, success={summary.get('Park-FSM_300_success', 'NA')}.
- PPO_gatefix_best-p300: yield_max={summary.get('PPO_gatefix_best_300_yieldmax', 'NA')}.

表达时要强调：PPO 在局部舀取指标上有价值，但当前端到端成功率还没有稳定超过规则/轨迹基线。

## 7. 收束
结论是框架贡献：可复现的语义任务、残差控制、ContactEval 安全协议。后续工作是 sim-to-real、OOD 评估和近口力控。
"""
    path.write_text(notes, encoding="utf-8")


def build_deck() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    key_rows = _load_key_rows()
    stats_rows = _load_stats_rows()
    summary = _summary_numbers(stats_rows)

    prs = Presentation()
    prs.slide_width = Inches(W_IN)
    prs.slide_height = Inches(H_IN)

    slide_title(prs, key_rows)
    slide_motivation(prs, 2)
    slide_contributions(prs, 3)
    slide_system(prs, 4)
    slide_architecture(prs, 5)
    slide_scoop(prs, 6)
    slide_ppo(prs, 7)
    slide_metrics(prs, 8)
    slide_baselines(prs, 9)
    slide_protocol(prs, 10)
    slide_key_table(prs, 11, stats_rows)
    slide_task_results(prs, 12, summary)
    slide_scoop_results(prs, 13, summary)
    slide_safety_results(prs, 14)
    slide_training(prs, 15)
    slide_discussion(prs, 16)
    slide_conclusion(prs, 17)

    prs.save(str(OUT_PPTX))
    _write_notes(OUT_NOTES, summary)
    print(f"Wrote {OUT_PPTX}")
    print(f"Wrote {OUT_NOTES}")


if __name__ == "__main__":
    build_deck()
