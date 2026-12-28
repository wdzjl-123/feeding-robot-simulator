#!/usr/bin/env python3
"""Generate an English 10-minute conference-talk deck for the RM65 feeding project."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

import make_rm65_conference_talk_ppt as base


base.FONT = "Arial"

OUT_PPTX = base.OUT_DIR / "rm65_feeding_conference_talk_10min_en.pptx"
OUT_NOTES = base.OUT_DIR / "rm65_feeding_conference_talk_10min_en_notes.md"


def _footer(slide, idx: int) -> None:
    base._add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=base.MUTED, align=PP_ALIGN.RIGHT)
    base._add_text(slide, "10-minute conference talk | RM65 Feeding", 0.65, 7.05, 3.4, 0.2, size=8, color=base.MUTED)


def _small_note(slide, text: str, top: float = 6.45) -> None:
    base._add_text(slide, text, 0.95, top, 11.4, 0.28, size=9, color=base.MUTED, align=PP_ALIGN.CENTER)


def title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide, RGBColor(243, 246, 250))
    if base.IMG_HERO.exists():
        base._crop_fill(slide, base.IMG_HERO, 0, 0, base.W_IN, base.H_IN)
        overlay = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(base.W_IN), Inches(base.H_IN))
        overlay.fill.solid()
        overlay.fill.fore_color.rgb = RGBColor(2, 6, 23)
        overlay.fill.transparency = 35
        overlay.line.fill.background()
    base._add_text(
        slide,
        "A Hierarchical Control and Safety Evaluation Framework for Robot-Assisted Feeding",
        0.82,
        1.15,
        11.6,
        0.95,
        size=27,
        color=RGBColor(255, 255, 255),
        bold=True,
    )
    base._add_text(
        slide,
        "Semantic scooping, Residual IK-PPO, and ContactEval in Isaac Lab",
        0.88,
        2.25,
        9.8,
        0.35,
        size=16,
        color=RGBColor(226, 232, 240),
    )
    base._add_tag(slide, "10 min · 11 slides · RM65 feeding task", 8.78, 6.42, 3.35, color=base.CYAN)


def problem_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Problem: Feeding Requires Both Effectiveness and Safety")
    base._add_bullets(
        slide,
        [
            "Assisted feeding is a chained task: approach the bowl, scoop food, transport it, and make safe mouth contact.",
            "Optimizing scooping and delivery separately can hide failures at the task boundary.",
            "Real-world near-mouth trials are expensive, difficult to reproduce, and safety-critical.",
            "We need a reproducible benchmark that reports where the pipeline fails, not just whether a run looks safe.",
        ],
        0.85,
        1.55,
        6.15,
        3.6,
        size=15,
        gap=0.78,
        bullet_color=base.ORANGE,
    )
    base._add_panel(slide, 7.6, 1.55, 4.65, 4.55)
    base._add_text(slide, "Task Chain", 7.95, 1.9, 2.0, 0.25, size=15, color=base.INK, bold=True)
    stages = [("Pre-position", base.BLUE), ("Scoop", base.GREEN), ("Deliver", base.RED)]
    x = 7.95
    for i, (name, color) in enumerate(stages):
        base._add_panel(slide, x, 2.75, 1.18, 0.78, fill=RGBColor(239, 246, 255))
        base._add_text(slide, name, x + 0.07, 2.98, 1.04, 0.18, size=10, color=color, bold=True, align=PP_ALIGN.CENTER)
        if i < 2:
            base._add_arrow(slide, x + 1.25, 3.14, x + 1.72, 3.14, color=base.LINE, width=1.2)
        x += 1.72
    base._add_text(
        slide,
        "A zero-contact episode is not necessarily safe: the robot may simply never reach the mouth.",
        7.95,
        4.35,
        3.8,
        0.52,
        size=13,
        color=base.TEXT,
        bold=True,
    )
    _footer(slide, idx)


def contributions_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Contributions and 10-Minute Roadmap")
    cards = [
        ("1", "Semantic task command", "Explicit waypoints and a staged scooping command expose the task structure.", base.BLUE),
        ("2", "Residual IK-PPO", "The policy learns a small 6D pose correction around a command trajectory.", base.CYAN),
        ("3", "ContactEval", "Mouth and face proxy contacts are evaluated separately from training.", base.RED),
        ("4", "Comparable baselines", "Rule-based FSM, trajectory improvement, and PPO variants share the same metrics.", base.GREEN),
    ]
    for i, (num, title, body, color) in enumerate(cards):
        left = 0.8 + (i % 2) * 6.1
        top = 1.55 + (i // 2) * 1.78
        base._add_panel(slide, left, top, 5.55, 1.22)
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left + 0.25), Inches(top + 0.28), Inches(0.48), Inches(0.48))
        badge.fill.solid()
        badge.fill.fore_color.rgb = color
        badge.line.fill.background()
        base._add_text(slide, num, left + 0.25, top + 0.37, 0.48, 0.16, size=11, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
        base._add_text(slide, title, left + 0.92, top + 0.22, 3.8, 0.22, size=14, color=base.INK, bold=True)
        base._add_text(slide, body, left + 0.92, top + 0.58, 4.25, 0.35, size=11, color=base.TEXT)
    timing = [
        ["Section", "Slides", "Time"],
        ["Problem and contributions", "1-3", "2:00"],
        ["Method", "4-7", "3:30"],
        ["Experiments and results", "8-10", "3:30"],
        ["Takeaways", "11", "1:00"],
    ]
    base._add_table(slide, timing, 2.15, 5.25, 9.0, 1.18, font_size=9)
    _footer(slide, idx)


def system_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "System Setup in Isaac Lab")
    base._image_or_placeholder(slide, base.IMG_SCENE, 0.8, 1.45, 5.35, 3.45)
    base._add_bullets(
        slide,
        [
            "Robot: RM65 arm with a spoon tool; Differential IK converts target poses to joint commands.",
            "Food: PhysX PBD particles, evaluated at 300 and 800 particle settings.",
            "Counting: spoon yield uses a stricter cavity-SDF proxy rather than a loose box heuristic.",
            "Scene: bowl, face, mouth proxy, and face proxy are all reproducible simulation assets.",
        ],
        6.75,
        1.6,
        5.35,
        3.2,
        size=13,
        gap=0.68,
        bullet_color=base.CYAN,
    )
    base._add_panel(slide, 0.9, 5.35, 11.55, 0.85, fill=RGBColor(239, 246, 255))
    base._add_text(
        slide,
        "Main task: Isaac-Feed-RM65-Waypoint-PPO-v0 · Evaluation task: ContactEval-v0",
        1.15,
        5.58,
        10.8,
        0.22,
        size=13,
        color=base.INK,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _footer(slide, idx)


def method_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Method Overview: Semantic Command + Residual Policy")
    nodes = [
        ("State", 0.75, 3.0, 1.2, 0.68, base.MUTED),
        ("Observation\nq, qdot, xcmd, a-1, k", 2.25, 2.82, 1.9, 1.02, base.BLUE),
        ("Actor-Critic\n2×128 ELU", 4.55, 2.82, 1.7, 1.02, base.CYAN),
        ("Residual Δx\nclip + scale", 6.65, 2.82, 1.55, 1.02, base.GREEN),
        ("xdes = xcmd ⊕ Δx", 8.6, 2.82, 1.7, 1.02, base.ORANGE),
        ("Differential IK\njoint targets", 10.72, 2.82, 1.7, 1.02, base.RED),
    ]
    for text, left, top, width, height, color in nodes:
        base._add_panel(slide, left, top, width, height)
        base._add_text(slide, text, left + 0.08, top + 0.16, width - 0.16, height - 0.22, size=10, color=color, bold=True, align=PP_ALIGN.CENTER)
    for x1, x2 in [(1.95, 2.25), (4.15, 4.55), (6.25, 6.65), (8.2, 8.6), (10.3, 10.72)]:
        base._add_arrow(slide, x1, 3.33, x2, 3.33, color=base.LINE)
    base._add_panel(slide, 2.35, 1.45, 4.25, 0.72, fill=RGBColor(240, 253, 250))
    base._add_text(slide, "WaypointPoseCommand produces xcmd and stage index k", 2.62, 1.68, 3.7, 0.2, size=12, color=base.INK, bold=True, align=PP_ALIGN.CENTER)
    base._add_arrow(slide, 4.55, 2.17, 3.2, 2.82, color=base.CYAN)
    base._add_arrow(slide, 6.25, 2.17, 9.45, 2.82, color=base.CYAN)
    base._add_panel(slide, 1.35, 5.05, 10.7, 0.86, fill=RGBColor(255, 247, 237))
    base._add_text(
        slide,
        "The residual is added to the commanded end-effector pose; it is not a neural-network skip connection.",
        1.65,
        5.32,
        10.1,
        0.24,
        size=14,
        color=base.INK,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _footer(slide, idx)


def scooping_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Semantic Scooping: From a Point Target to a Process")
    seq = [(base.IMG_SEQ_A, "entry"), (base.IMG_SEQ_B, "insert / sweep"), (base.IMG_SEQ_C, "lift / retain")]
    for i, (path, cap) in enumerate(seq):
        left = 0.8 + i * 4.15
        base._add_panel(slide, left, 1.5, 3.7, 2.55)
        base._image_or_placeholder(slide, path, left + 0.1, 1.6, 3.5, 2.15)
        base._add_text(slide, cap, left + 0.25, 3.78, 3.2, 0.18, size=10, color=base.MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            base._add_arrow(slide, left + 3.82, 2.73, left + 4.05, 2.73, color=base.GREEN)
    base._add_bullets(
        slide,
        [
            "The command exposes progress, progress delta, and distance-to-path diagnostics.",
            "Food particle statistics can auto-calibrate entry height, insertion depth, and lift height.",
            "Scoop quality is measured by yield, spill, and retention rather than visual impression alone.",
        ],
        1.0,
        4.72,
        11.25,
        1.45,
        size=13,
        gap=0.46,
        bullet_color=base.GREEN,
    )
    _footer(slide, idx)


def contacteval_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "ContactEval: Separating Delivery Success from Apparent Safety")
    rows = [
        ["Metric group", "Definition", "Why it matters"],
        ["Scooping", "yield = Nin / N, spill = Nout / N", "Measures functional food transfer"],
        ["Delivery", "stage2_reached, delivery_ready", "Prevents false safety from not reaching the mouth"],
        ["Contact", "mouth / face force, impulse, time", "Quantifies near-mouth physical risk"],
        ["Success", "final_reached AND mouth_touched", "Requires real mouth-proxy contact"],
    ]
    base._add_table(slide, rows, 0.9, 1.45, 6.5, 3.55, font_size=9)
    base._add_panel(slide, 7.85, 1.55, 4.25, 3.95, fill=RGBColor(240, 253, 244))
    base._add_text(slide, "Protocol", 8.2, 1.9, 1.6, 0.25, size=16, color=base.INK, bold=True)
    base._add_bullets(
        slide,
        [
            "Training disables mouth/face contact.",
            "Evaluation enables reproducible mouth and face proxy geometry.",
            "The spoon-tip contact sensor logs force, impulse, contact time, and events.",
        ],
        8.2,
        2.45,
        3.3,
        2.0,
        size=12,
        gap=0.6,
        bullet_color=base.GREEN,
    )
    _small_note(slide, "Key point: no contact is only meaningful after the robot has actually reached the delivery region.", top=6.25)
    _footer(slide, idx)


def experiment_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Experimental Design")
    rows = [
        ["Method", "Control idea", "Implementation"],
        ["Park-FSM", "Rule-based three-stage FSM + Differential IK", "park_fsm_isolated"],
        ["Traj-Improve", "Black-box search over semantic trajectory parameters", "traj_improve_isolated"],
        ["Residual IK-PPO", "6D pose residual around the semantic command", "scripts/train_feed_rm65.py"],
        ["PPO variants", "tight waypoint, gate fix, carry warmup", "logs/rsl_rl/rm65_feed"],
    ]
    base._add_table(slide, rows, 0.85, 1.45, 11.65, 3.25, font_size=9)
    base._add_bullets(
        slide,
        [
            "Particle settings: p300 and p800.",
            "Evaluation budget: 50 episodes per reported row.",
            "Artifacts: JSON summaries, per-episode records, CSV tables, and generated paper plots.",
        ],
        1.0,
        5.15,
        10.9,
        1.2,
        size=13,
        gap=0.46,
        bullet_color=base.CYAN,
    )
    _footer(slide, idx)


def results_task_slide(prs: Presentation, idx: int, summary: dict[str, str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Results: Task-Chain Performance")
    base._image_or_placeholder(slide, base.IMG_TASK, 0.75, 1.35, 7.05, 4.7)
    base._add_bullets(
        slide,
        [
            f"Traj-Improve-p300 reaches stage 2 in {summary.get('Traj-Improve_300_stage2', 'NA')} of episodes and is delivery-ready in {summary.get('Traj-Improve_300_ready', 'NA')}.",
            f"Park-FSM-p300 is delivery-ready in {summary.get('Park-FSM_300_ready', 'NA')} but succeeds in {summary.get('Park-FSM_300_success', 'NA')}.",
            "PPO variants do not yet dominate end-to-end success, even when they improve local scooping metrics.",
            "The chain metrics reveal whether failures come from scooping, carrying, delivery, or contact.",
        ],
        8.2,
        1.55,
        4.35,
        3.55,
        size=12,
        gap=0.68,
        bullet_color=base.BLUE,
    )
    _footer(slide, idx)


def results_quality_slide(prs: Presentation, idx: int, summary: dict[str, str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "Results: Scooping Quality and Contact Safety")
    base._image_or_placeholder(slide, base.IMG_SCOOP, 0.75, 1.3, 5.85, 3.05)
    base._image_or_placeholder(slide, base.IMG_MOUTH, 0.75, 4.38, 5.85, 1.95)
    base._add_bullets(
        slide,
        [
            f"PPO_gatefix_best-p300 has a high ScoopYieldMax of {summary.get('PPO_gatefix_best_300_yieldmax', 'NA')}.",
            f"Traj-Improve-p300 has stronger retention ({summary.get('Traj-Improve_300_retention', 'NA')}), showing the value of explicit trajectory tuning.",
            "Most zero-force results correspond to conservative or incomplete delivery, so they must be read together with stage2 and delivery-ready rates.",
            "The next optimization target is carry yield: keeping food in the spoon until the mouth-contact event.",
        ],
        7.2,
        1.55,
        5.0,
        3.35,
        size=12,
        gap=0.68,
        bullet_color=base.GREEN,
    )
    base._image_or_placeholder(slide, base.IMG_TRAIN, 7.35, 5.1, 4.65, 1.2)
    _footer(slide, idx)


def takeaway_slide(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide, RGBColor(15, 23, 42))
    base._add_text(slide, "Takeaways", 0.85, 0.7, 2.5, 0.45, size=27, color=RGBColor(255, 255, 255), bold=True)
    cards = [
        ("Framework", "A reproducible Isaac Lab pipeline for assisted feeding."),
        ("Method", "Semantic waypoints reduce the burden on Residual IK-PPO."),
        ("Evaluation", "ContactEval avoids confusing incomplete delivery with safe delivery."),
        ("Next steps", "Improve carry yield, add force-aware delivery shaping, and validate sim-to-real."),
    ]
    for i, (title, body) in enumerate(cards):
        left = 0.95 + (i % 2) * 6.0
        top = 1.85 + (i // 2) * 1.75
        base._add_panel(slide, left, top, 5.35, 1.18, fill=RGBColor(30, 41, 59))
        base._add_text(slide, title, left + 0.28, top + 0.22, 2.2, 0.22, size=15, color=RGBColor(255, 255, 255), bold=True)
        base._add_text(slide, body, left + 0.28, top + 0.58, 4.7, 0.28, size=11, color=RGBColor(203, 213, 225))
    base._add_text(slide, "Thank you", 5.28, 6.35, 2.8, 0.42, size=24, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    base._add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)


def write_notes(path: Path, summary: dict[str, str]) -> None:
    path.write_text(
        f"""# RM65 Feeding 10-Minute English Talk Notes

Recommended slide count: **11 slides**.

Timing plan:
1. Title: 0:30
2. Problem: 0:55
3. Contributions and roadmap: 0:55
4. System setup: 0:55
5. Method overview: 1:05
6. Semantic scooping: 0:55
7. ContactEval: 0:55
8. Experimental design: 0:50
9. Task-chain results: 1:20
10. Scooping and safety results: 1:20
11. Takeaways: 1:00

Core result lines:
- Traj-Improve-p300: stage2={summary.get('Traj-Improve_300_stage2', 'NA')}, delivery-ready={summary.get('Traj-Improve_300_ready', 'NA')}, success={summary.get('Traj-Improve_300_success', 'NA')}.
- Park-FSM-p300: delivery-ready={summary.get('Park-FSM_300_ready', 'NA')}, success={summary.get('Park-FSM_300_success', 'NA')}.
- PPO_gatefix_best-p300: ScoopYieldMax={summary.get('PPO_gatefix_best_300_yieldmax', 'NA')}.

Suggested emphasis:
Do not overclaim PPO as the final winner. The stronger contribution is the reproducible hierarchical framework and the ContactEval protocol, which make failures diagnosable.
""",
        encoding="utf-8",
    )


def build_deck() -> None:
    base.OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats_rows = base._load_stats_rows()
    summary = base._summary_numbers(stats_rows)

    prs = Presentation()
    prs.slide_width = Inches(base.W_IN)
    prs.slide_height = Inches(base.H_IN)

    title_slide(prs)
    problem_slide(prs, 2)
    contributions_slide(prs, 3)
    system_slide(prs, 4)
    method_slide(prs, 5)
    scooping_slide(prs, 6)
    contacteval_slide(prs, 7)
    experiment_slide(prs, 8)
    results_task_slide(prs, 9, summary)
    results_quality_slide(prs, 10, summary)
    takeaway_slide(prs, 11)

    prs.save(str(OUT_PPTX))
    write_notes(OUT_NOTES, summary)
    print(f"Wrote {OUT_PPTX}")
    print(f"Wrote {OUT_NOTES}")


if __name__ == "__main__":
    build_deck()
