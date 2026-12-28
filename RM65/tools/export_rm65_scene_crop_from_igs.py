#!/usr/bin/env python3
"""Export a cropped RM65 workcell scene from the original IGES assembly.

The vendor IGES file contains a useful root compound in free-shape 673. Unlike
the previous 1..672 face aggregation, this compound also carries the larger
scene around the robot. We crop it spatially to keep the workcell assembly near
the robot while dropping a distant outlier cluster.

Default crop box was chosen from the connected-component analysis of
`igs_shape673_only.stl` and covers:
  - stand / bracket geometry
  - top camera mount geometry
  - robot arm body
  - end-effector tool

Outputs:
  - global scene crop in the original IGES frame
  - link6-frame scene crop translated so measured point F is the origin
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
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Trsf, gp_Vec


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IGS = REPO_ROOT / "IsaacLab" / "rm65-6f0001.igs"
DEFAULT_OUT_DIR = REPO_ROOT / "RM65" / "urdf" / "rm_65_6f_description" / "meshes"

POINT_F_MM = (-170.0, -340.0, -745.0)
POINT_C_MM = (-110.0, -410.0, -655.0)
POINT_S_MM = (140.0, -410.0, -800.0)

# Crop box inferred from the main connected-component cluster of free-shape 673.
# Unit: mm, original IGES frame.
DEFAULT_SCENE_MIN_MM = (-650.0, -650.0, -1300.0)
DEFAULT_SCENE_MAX_MM = (450.0, 450.0, 150.0)
DEFAULT_ROOT_FREE_SHAPE_ID = 673


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export cropped RM65 scene from IGES free-shape 673.")
    parser.add_argument("--igs", type=Path, default=DEFAULT_IGS, help="Source IGES file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Export directory.")
    parser.add_argument(
        "--frame",
        choices=("global", "link6"),
        default="global",
        help="Which frame to export in this process.",
    )
    parser.add_argument(
        "--root-free-shape-id",
        type=int,
        default=DEFAULT_ROOT_FREE_SHAPE_ID,
        help="Root free-shape id that contains the full workcell compound.",
    )
    parser.add_argument(
        "--crop-min-mm",
        nargs=3,
        type=float,
        metavar=("XMIN", "YMIN", "ZMIN"),
        default=DEFAULT_SCENE_MIN_MM,
        help="Crop-box minimum corner in mm, IGES frame.",
    )
    parser.add_argument(
        "--crop-max-mm",
        nargs=3,
        type=float,
        metavar=("XMAX", "YMAX", "ZMAX"),
        default=DEFAULT_SCENE_MAX_MM,
        help="Crop-box maximum corner in mm, IGES frame.",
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
    doc = TDocStd_Document(TCollection_ExtendedString("rm65_scene_crop_export"))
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
    return doc, shape_tool, free_shapes


def _shape_bbox(shape):
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        mins = [float("inf"), float("inf"), float("inf")]
        maxs = [float("-inf"), float("-inf"), float("-inf")]
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        found = False
        while exp.More():
            face_box = Bnd_Box()
            BRepBndLib.Add_s(exp.Current(), face_box)
            if not face_box.IsVoid():
                xmin, ymin, zmin, xmax, ymax, zmax = face_box.Get()
                mins[0] = min(mins[0], float(xmin))
                mins[1] = min(mins[1], float(ymin))
                mins[2] = min(mins[2], float(zmin))
                maxs[0] = max(maxs[0], float(xmax))
                maxs[1] = max(maxs[1], float(ymax))
                maxs[2] = max(maxs[2], float(zmax))
                found = True
            exp.Next()
        if not found:
            raise RuntimeError("Failed to compute bbox: shape and all sub-faces are void.")
        xmin, ymin, zmin = mins
        xmax, ymax, zmax = maxs
    else:
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "min_mm": [float(xmin), float(ymin), float(zmin)],
        "max_mm": [float(xmax), float(ymax), float(zmax)],
        "size_mm": [float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)],
        "center_mm": [float((xmin + xmax) * 0.5), float((ymin + ymax) * 0.5), float((zmin + zmax) * 0.5)],
    }


def _safe_shape_bbox(shape):
    try:
        return _shape_bbox(shape)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _bbox_overlaps(face_bbox, crop_min_mm, crop_max_mm) -> bool:
    face_min = face_bbox["min_mm"]
    face_max = face_bbox["max_mm"]
    for axis in range(3):
        if face_max[axis] < crop_min_mm[axis] or face_min[axis] > crop_max_mm[axis]:
            return False
    return True


def _collect_cropped_faces(root_shape, crop_min_mm, crop_max_mm):
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)

    selected_count = 0
    total_faces = 0
    exp = TopExp_Explorer(root_shape, TopAbs_FACE)
    while exp.More():
        face = exp.Current()
        total_faces += 1
        face_bbox = _shape_bbox(face)
        if _bbox_overlaps(face_bbox, crop_min_mm, crop_max_mm):
            builder.Add(compound, face)
            selected_count += 1
        exp.Next()

    return compound, total_faces, selected_count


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
        "bbox": _safe_shape_bbox(shape),
    }


def main() -> None:
    args = parse_args()
    if not args.igs.is_file():
        raise FileNotFoundError(f"IGES not found: {args.igs}")

    crop_min_mm = tuple(float(v) for v in args.crop_min_mm)
    crop_max_mm = tuple(float(v) for v in args.crop_max_mm)
    if any(crop_min_mm[i] >= crop_max_mm[i] for i in range(3)):
        raise ValueError(f"Invalid crop bounds: min={crop_min_mm}, max={crop_max_mm}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    doc, shape_tool, free_shapes = _load_xcaf_document(args.igs)
    if args.root_free_shape_id < 1 or args.root_free_shape_id > free_shapes.Length():
        raise RuntimeError(
            f"root free-shape id {args.root_free_shape_id} out of range 1..{free_shapes.Length()}"
        )

    root_shape = shape_tool.GetShape_s(free_shapes.Value(args.root_free_shape_id))
    cropped_global_shape, total_faces, selected_faces = _collect_cropped_faces(
        root_shape, crop_min_mm, crop_max_mm
    )
    export_shape = cropped_global_shape if args.frame == "global" else _translate_into_link6_frame(cropped_global_shape)
    stem = (
        "rm65_scene_crop_from_igs"
        if args.frame == "global"
        else "rm65_scene_crop_link6_frame_from_igs"
    )

    metadata = {
        "source_igs": str(args.igs),
        "root_free_shape_id": args.root_free_shape_id,
        "root_free_shape_bbox_mm": _safe_shape_bbox(root_shape),
        "crop_min_mm": list(crop_min_mm),
        "crop_max_mm": list(crop_max_mm),
        "crop_rule": "Keep every face from free-shape 673 whose face bbox overlaps the crop box.",
        "free_shape_count_total": int(free_shapes.Length()),
        "total_faces_in_root": total_faces,
        "selected_faces_after_crop": selected_faces,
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

    metadata_path = args.out_dir / f"igs_scene_crop_metadata_{args.frame}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[export] root free-shape={args.root_free_shape_id} faces={selected_faces}/{total_faces}")
    print(f"[export] {args.frame} -> {metadata[stem]['stl_path']}")
    print(f"[export] metadata -> {metadata_path}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
