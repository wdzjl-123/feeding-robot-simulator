#!/usr/bin/env python3
"""
Make a PowerPoint deck from RM65 plot PNGs.

Designed for IsaacLab's kit python:
  ./_isaac_sim/python.sh scripts/make_rm65_plots_ppt.py \\
    --plots-dir outputs/baselines/paper/plots \\
    --out outputs/baselines/paper/rm65_plots.pptx
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


@dataclass(frozen=True)
class ImageFit:
    left_in: float
    top_in: float
    width_in: float
    height_in: float


def _fit_image(*, img_w: int, img_h: int, box_w_in: float, box_h_in: float) -> tuple[float, float]:
    if img_w <= 0 or img_h <= 0:
        return box_w_in, box_h_in
    img_ar = float(img_w) / float(img_h)
    box_ar = float(box_w_in) / float(box_h_in) if box_h_in > 0 else img_ar
    if img_ar >= box_ar:
        w = box_w_in
        h = w / img_ar
        if h > box_h_in:
            h = box_h_in
            w = h * img_ar
    else:
        h = box_h_in
        w = h * img_ar
        if w > box_w_in:
            w = box_w_in
            h = w / img_ar
    return w, h


def _add_title(slide, text: str, *, slide_w_in: float) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(slide_w_in - 1.2), Inches(0.6))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(24)
    run.font.bold = True
    p.alignment = PP_ALIGN.LEFT


def _add_caption(slide, text: str, *, left_in: float, top_in: float, width_in: float) -> None:
    box = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(width_in), Inches(0.35))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(12)
    p.alignment = PP_ALIGN.CENTER


def _safe_stem(path: Path) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-zA-Z0-9_]+", "_", path.stem)).strip("_")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a PPTX from RM65 plot PNGs.")
    p.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("outputs/baselines/paper/plots"),
        help="Directory containing plot PNGs (expects per_metric/ + train_curves.png).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/baselines/paper/rm65_plots.pptx"),
        help="Output PPTX path.",
    )
    p.add_argument("--title", type=str, default="RM65 Results", help="Deck title.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    per_metric_dir = args.plots_dir / "per_metric"
    if not per_metric_dir.is_dir():
        raise FileNotFoundError(f"Expected per-metric plots dir: {per_metric_dir}")

    baseline_imgs = sorted(per_metric_dir.glob("*__baselines_vs_ppo_full.png"))
    ablation_imgs = sorted(per_metric_dir.glob("*__ablations_vs_ppo_full.png"))
    all_imgs = sorted(per_metric_dir.glob("*__all_methods.png"))
    train_curves = args.plots_dir / "train_curves.png"

    # Match by metric slug (stem prefix).
    base_map = {p.name.split("__", 1)[0]: p for p in baseline_imgs}
    abl_map = {p.name.split("__", 1)[0]: p for p in ablation_imgs}
    all_map = {p.name.split("__", 1)[0]: p for p in all_imgs}
    metric_slugs = sorted(set(base_map.keys()) | set(abl_map.keys()) | set(all_map.keys()))

    prs = Presentation()
    # 16:9 widescreen
    slide_w_in = 13.333
    slide_h_in = 7.5
    prs.slide_width = Inches(slide_w_in)
    prs.slide_height = Inches(slide_h_in)

    blank = prs.slide_layouts[6]

    # Title slide
    s0 = prs.slides.add_slide(blank)
    _add_title(s0, args.title, slide_w_in=slide_w_in)
    subtitle = s0.shapes.add_textbox(Inches(0.6), Inches(1.1), Inches(slide_w_in - 1.2), Inches(0.4))
    tf = subtitle.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = f"Source: {args.plots_dir}"
    run.font.size = Pt(14)
    p.alignment = PP_ALIGN.LEFT

    # Per-metric slides:
    # - If both baseline/ablation plots exist: show side-by-side.
    # - Else if an all-method plot exists: show a single full-width plot.
    margin_in = 0.55
    gap_in = 0.35
    title_h_in = 0.9
    caption_h_in = 0.42
    top_in = 0.95
    box_top_in = top_in + title_h_in
    box_h_in = slide_h_in - box_top_in - margin_in - caption_h_in
    box_w_in = (slide_w_in - 2 * margin_in - gap_in) / 2.0

    for slug in metric_slugs:
        base = base_map.get(slug, None)
        abl = abl_map.get(slug, None)
        all_plot = all_map.get(slug, None)
        if base is None and abl is None and all_plot is None:
            continue

        slide = prs.slides.add_slide(blank)
        _add_title(slide, slug.replace("_", " "), slide_w_in=slide_w_in)

        # Single-image slide (all methods)
        if (base is None and abl is None) and (all_plot is not None):
            box_left = margin_in
            box_top = box_top_in
            box_w = slide_w_in - 2 * margin_in
            box_h = box_h_in
            with Image.open(all_plot) as im:
                w, h = _fit_image(img_w=im.width, img_h=im.height, box_w_in=box_w, box_h_in=box_h)
            x = box_left + (box_w - w) / 2.0
            y = box_top + (box_h - h) / 2.0
            slide.shapes.add_picture(str(all_plot), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
            _add_caption(
                slide,
                "All methods",
                left_in=box_left,
                top_in=box_top_in + box_h_in,
                width_in=box_w,
            )
            continue

        # Left: baselines vs PPO-Full
        if base is not None:
            with Image.open(base) as im:
                w, h = _fit_image(img_w=im.width, img_h=im.height, box_w_in=box_w_in, box_h_in=box_h_in)
            x = margin_in + (box_w_in - w) / 2.0
            y = box_top_in + (box_h_in - h) / 2.0
            slide.shapes.add_picture(str(base), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
            _add_caption(
                slide,
                "Baselines vs PPO-Full",
                left_in=margin_in,
                top_in=box_top_in + box_h_in,
                width_in=box_w_in,
            )

        # Right: ablations vs PPO-Full
        if abl is not None:
            with Image.open(abl) as im:
                w, h = _fit_image(img_w=im.width, img_h=im.height, box_w_in=box_w_in, box_h_in=box_h_in)
            x0 = margin_in + box_w_in + gap_in
            x = x0 + (box_w_in - w) / 2.0
            y = box_top_in + (box_h_in - h) / 2.0
            slide.shapes.add_picture(str(abl), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
            _add_caption(
                slide,
                "Ablations vs PPO-Full",
                left_in=x0,
                top_in=box_top_in + box_h_in,
                width_in=box_w_in,
            )

    # Training curve slide (single image)
    if train_curves.is_file():
        slide = prs.slides.add_slide(blank)
        _add_title(slide, "Training curves", slide_w_in=slide_w_in)

        box_top = 1.3
        box_left = 0.55
        box_w = slide_w_in - 2 * box_left
        box_h = slide_h_in - box_top - 0.55
        with Image.open(train_curves) as im:
            w, h = _fit_image(img_w=im.width, img_h=im.height, box_w_in=box_w, box_h_in=box_h)
        x = box_left + (box_w - w) / 2.0
        y = box_top + (box_h - h) / 2.0
        slide.shapes.add_picture(str(train_curves), Inches(x), Inches(y), width=Inches(w), height=Inches(h))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(args.out))

    # Also write a small manifest for traceability.
    manifest = args.out.with_suffix(".manifest.txt")
    lines = [
        f"pptx={args.out}",
        f"plots_dir={args.plots_dir}",
        f"metrics={len(metric_slugs)}",
        f"has_train_curves={train_curves.is_file()}",
    ]
    manifest.write_text("\\n".join(lines) + "\\n")


if __name__ == "__main__":
    main()
