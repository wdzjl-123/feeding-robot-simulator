#!/usr/bin/env python3
"""Render simple 3-view PNG previews for STL and STEP mesh assets."""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: E402
from OCP.IFSelect import IFSelect_RetDone  # noqa: E402
from OCP.STEPControl import STEPControl_Reader  # noqa: E402
from OCP.StlAPI import StlAPI_Writer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render preview PNGs for STL/STEP files.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input STL/STEP file paths.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for PNG outputs. Defaults to the input file directory.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=120000,
        help="Maximum number of sampled points used for plotting.",
    )
    parser.add_argument(
        "--linear-deflection-mm",
        type=float,
        default=0.8,
        help="Meshing deflection used when a STEP file is converted to temporary STL.",
    )
    parser.add_argument(
        "--angular-deflection-rad",
        type=float,
        default=0.35,
        help="Meshing angular deflection used when a STEP file is converted to temporary STL.",
    )
    return parser.parse_args()


def _load_points_from_stl(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        data = f.read()
    if len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        expected_size = 84 + tri_count * 50
        if expected_size == len(data):
            raw = np.frombuffer(data, dtype=np.uint8, offset=84)
            if tri_count == 0:
                return np.empty((0, 3), dtype=np.float32)
            records = raw.reshape((tri_count, 50))
            vertices = np.empty((tri_count * 3, 3), dtype=np.float32)
            for i in range(tri_count):
                base = 12
                for j in range(3):
                    start = base + j * 12
                    vertices[i * 3 + j] = struct.unpack("<fff", records[i, start : start + 12].tobytes())
            return vertices

    vertices = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices:
        raise RuntimeError(f"Failed to parse STL vertices: {path}")
    return np.asarray(vertices, dtype=np.float32)


def _step_to_temp_stl(
    step_path: Path, *, linear_deflection_mm: float, angular_deflection_rad: float
) -> Path:
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP: {step_path} (status={status})")
    if reader.TransferRoots() == 0:
        raise RuntimeError(f"Failed to transfer STEP roots: {step_path}")
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, False, angular_deflection_rad, True).Perform()

    tmp = tempfile.NamedTemporaryFile(prefix=step_path.stem + "_", suffix=".stl", delete=False)
    tmp.close()
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(shape, str(tmp.name))
    return Path(tmp.name)


def _sample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx]


def _render_points(points: np.ndarray, out_path: Path, title: str) -> None:
    if len(points) == 0:
        raise RuntimeError(f"No points to render for: {title}")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=220)
    views = [("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)]
    color = points[:, 2]
    for ax, (name, i, j) in zip(axes, views):
        ax.scatter(points[:, i], points[:, j], s=0.06, c=color, cmap="viridis", alpha=0.75, linewidths=0)
        ax.set_title(name)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_file(
    input_path: Path,
    *,
    out_dir: Path | None,
    max_points: int,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
) -> Path:
    ext = input_path.suffix.lower()
    temp_stl: Path | None = None
    try:
        if ext == ".stl":
            stl_path = input_path
        elif ext in {".step", ".stp"}:
            temp_stl = _step_to_temp_stl(
                input_path,
                linear_deflection_mm=linear_deflection_mm,
                angular_deflection_rad=angular_deflection_rad,
            )
            stl_path = temp_stl
        else:
            raise ValueError(f"Unsupported extension: {input_path}")

        points = _sample_points(_load_points_from_stl(stl_path), max_points=max_points)
        target_dir = out_dir if out_dir is not None else input_path.parent
        out_path = target_dir / f"{input_path.name}.png"
        _render_points(points, out_path, title=input_path.name)
        return out_path
    finally:
        if temp_stl is not None and temp_stl.exists():
            os.unlink(temp_stl)


def main() -> None:
    args = parse_args()
    for input_path in args.inputs:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input not found: {input_path}")
        out_path = _render_file(
            input_path,
            out_dir=args.out_dir,
            max_points=args.max_points,
            linear_deflection_mm=args.linear_deflection_mm,
            angular_deflection_rad=args.angular_deflection_rad,
        )
        print(f"[preview] {input_path} -> {out_path}")


if __name__ == "__main__":
    main()
