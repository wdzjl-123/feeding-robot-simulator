#!/usr/bin/env python3
"""Export the full RM65 arm + spoon assembly from the IGES source.

The current IGES file loads as 673 free-shapes:
  - 1..672: anonymous FACE entries that together form the robot/tool geometry
  - 673: a duplicate aggregate COMPOUND with a misleading global bounding box

For stable export we therefore build the assembly from free-shapes 1..672.
OCCT is noticeably more stable here when exporting one variant per process, so
this script writes a single requested frame per invocation:
  - global: preserves the original IGES assembly placement
  - link6: translated so the measured Link6 point F is the origin

No rotation is applied here. This keeps the exported mesh faithful to the IGS
while still providing a link6-anchored variant for downstream fitting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Bnd import Bnd_Box
from OCP.IGESCAFControl import IGESCAFControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopoDS import TopoDS_Compound
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Trsf, gp_Vec


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IGS = REPO_ROOT / "IsaacLab" / "rm65-6f0001.igs"
DEFAULT_OUT_DIR = REPO_ROOT / "RM65" / "urdf" / "rm_65_6f_description" / "meshes"

# Measured on the current IGES model, unit: mm.
POINT_F_MM = (-170.0, -340.0, -745.0)
POINT_C_MM = (-110.0, -410.0, -655.0)
POINT_S_MM = (140.0, -410.0, -800.0)

# Free-shapes 1..672 are the useful assembly faces. 673 is a duplicate compound.
FULL_ASSEMBLY_FACE_IDS = range(1, 673)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RM65 full assembly from IGES.")
    parser.add_argument("--igs", type=Path, default=DEFAULT_IGS, help="Source IGES file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Export directory.")
    parser.add_argument(
        "--frame",
        choices=("global", "link6"),
        default="global",
        help="Which assembly frame to export in this process.",
    )
    parser.add_argument(
        "--linear-deflection-mm",
        type=float,
        default=0.8,
        help="Meshing linear deflection in millimetres for STL export.",
    )
    parser.add_argument(
        "--angular-deflection-rad",
        type=float,
        default=0.35,
        help="Meshing angular deflection in radians for STL export.",
    )
    parser.add_argument("--skip-step", action="store_true", help="Skip STEP export.")
    return parser.parse_args()


def _load_xcaf_document(igs_path: Path):
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("rm65_full_assembly_export"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    reader = IGESCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(igs_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read IGES: {igs_path} (status={status})")
    if not reader.Transfer(doc):
        raise RuntimeError(f"Failed to transfer IGES into XCAF document: {igs_path}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free_shapes = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_shapes)
    return shape_tool, free_shapes


def _make_compound(shape_tool, free_shapes, free_shape_ids):
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for idx in free_shape_ids:
        builder.Add(compound, shape_tool.GetShape_s(free_shapes.Value(int(idx))))
    return compound


def _shape_bbox(shape):
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "min_mm": [float(xmin), float(ymin), float(zmin)],
        "max_mm": [float(xmax), float(ymax), float(zmax)],
        "size_mm": [float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)],
        "center_mm": [float((xmin + xmax) * 0.5), float((ymin + ymax) * 0.5), float((zmin + zmax) * 0.5)],
    }


def _translate_into_link6_frame(shape):
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(-POINT_F_MM[0], -POINT_F_MM[1], -POINT_F_MM[2]))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _write_stl(shape, path: Path, linear_deflection_mm: float, angular_deflection_rad: float) -> None:
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, False, angular_deflection_rad, True).Perform()
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(shape, str(path))


def _write_step(shape, path: Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to write STEP: {path} (status={status})")


def _export_variant(
    shape,
    *,
    stem: str,
    out_dir: Path,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
    skip_step: bool,
):
    stl_path = out_dir / f"{stem}.stl"
    step_path = out_dir / f"{stem}.step"
    _write_stl(shape, stl_path, linear_deflection_mm, angular_deflection_rad)
    if not skip_step:
        _write_step(shape, step_path)
    return {
        "stl_path": str(stl_path),
        "step_path": None if skip_step else str(step_path),
        "bbox": _shape_bbox(shape),
    }


def main() -> None:
    args = parse_args()
    if not args.igs.is_file():
        raise FileNotFoundError(f"IGES not found: {args.igs}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    shape_tool, free_shapes = _load_xcaf_document(args.igs)
    if free_shapes.Length() < 672:
        raise RuntimeError(f"Unexpected free-shape count: {free_shapes.Length()} (expected at least 672)")

    global_shape = _make_compound(shape_tool, free_shapes, FULL_ASSEMBLY_FACE_IDS)
    export_shape = global_shape if args.frame == "global" else _translate_into_link6_frame(global_shape)
    stem = (
        "rm65_full_assembly_global_from_igs"
        if args.frame == "global"
        else "rm65_full_assembly_link6_frame_from_igs"
    )

    metadata = {
        "source_igs": str(args.igs),
        "selection_note": "Exported from free-shapes 1..672; free-shape 673 is skipped as duplicate aggregate compound.",
        "free_shape_count": int(free_shapes.Length()),
        "selected_free_shape_ids": [1, 672],
        "link6_origin_mm": list(POINT_F_MM),
        "camera_point_mm": list(POINT_C_MM),
        "spoon_tip_point_mm": list(POINT_S_MM),
        "link6_to_camera_mm": [POINT_C_MM[i] - POINT_F_MM[i] for i in range(3)],
        "link6_to_spoon_tip_mm": [POINT_S_MM[i] - POINT_F_MM[i] for i in range(3)],
        "camera_to_spoon_tip_mm": [POINT_S_MM[i] - POINT_C_MM[i] for i in range(3)],
        "export_frame": args.frame,
    }

    metadata[stem] = _export_variant(
        export_shape,
        stem=stem,
        out_dir=args.out_dir,
        linear_deflection_mm=args.linear_deflection_mm,
        angular_deflection_rad=args.angular_deflection_rad,
        skip_step=args.skip_step,
    )

    metadata_path = args.out_dir / f"igs_full_assembly_metadata_{args.frame}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[export] {args.frame} -> {metadata[stem]['stl_path']}")
    print(f"[export] metadata -> {metadata_path}")
    sys.stdout.flush()
    sys.stderr.flush()
    # OCCT may crash during interpreter teardown after successful export in this environment.
    os._exit(0)


if __name__ == "__main__":
    main()
