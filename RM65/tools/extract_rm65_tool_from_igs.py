#!/usr/bin/env python3
"""Extract the RM65 spoon tool assembly from the Creo IGES export.

The current IGES file does not preserve part names; after inspection it loads as
hundreds of anonymous surfaces. This script therefore uses a face-range
heuristic that isolates the spoon head and the mounting tail near the measured
tool region.

Outputs are written in the Link6-origin CAD frame:
  - origin_mm = measured Link6 reference point F
  - +XYZ axes = original IGES/global CAD axes

This is intentionally only an initial CAD frame. The final Link6->tool
orientation still needs to be corrected from sim/real measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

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

# Measured from the current IGES model in millimetres.
POINT_F_MM = (-170.0, -340.0, -745.0)
POINT_C_MM = (-110.0, -410.0, -655.0)
POINT_S_MM = (140.0, -410.0, -800.0)

# Face ranges found by scanning the anonymous IGES surfaces:
# - 592..600: spoon head / bowl
# - 601..623: mounting tail / adapter near Link6
FACE_GROUPS = {
    "spoon_from_igs": range(592, 601),
    "ee_tool_mount_from_igs": range(601, 624),
    "tool_assembly_from_igs": range(592, 624),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract RM65 spoon tool meshes from an IGES file.")
    parser.add_argument("--igs", type=Path, default=DEFAULT_IGS, help="Source IGES file.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for exported mesh assets.",
    )
    parser.add_argument(
        "--linear-deflection-mm",
        type=float,
        default=0.6,
        help="Meshing linear deflection in millimetres for STL export.",
    )
    parser.add_argument(
        "--angular-deflection-rad",
        type=float,
        default=0.35,
        help="Meshing angular deflection in radians for STL export.",
    )
    parser.add_argument(
        "--skip-step",
        action="store_true",
        help="Skip STEP export and only write STL files.",
    )
    return parser.parse_args()


def _load_xcaf_document(igs_path: Path):
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("rm65_tool_extract"))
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


def _make_compound(shape_tool, free_shapes, face_indices: Iterable[int]):
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for face_idx in face_indices:
        builder.Add(compound, shape_tool.GetShape_s(free_shapes.Value(int(face_idx))))
    return compound


def _translate_into_link6_cad_frame(shape):
    # Shift the anonymous assembly faces into a local frame whose origin is the
    # measured Link6 point F. Axes stay in the original IGES/global CAD frame.
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(-POINT_F_MM[0], -POINT_F_MM[1], -POINT_F_MM[2]))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _shape_bbox(shape):
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "min_mm": [float(xmin), float(ymin), float(zmin)],
        "max_mm": [float(xmax), float(ymax), float(zmax)],
        "size_mm": [float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)],
    }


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


def main() -> None:
    args = parse_args()
    if not args.igs.is_file():
        raise FileNotFoundError(f"IGES not found: {args.igs}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shape_tool, free_shapes = _load_xcaf_document(args.igs)

    metadata = {
        "source_igs": str(args.igs),
        "link6_origin_mm": list(POINT_F_MM),
        "camera_point_mm": list(POINT_C_MM),
        "spoon_tip_point_mm": list(POINT_S_MM),
        "link6_to_camera_mm": [POINT_C_MM[i] - POINT_F_MM[i] for i in range(3)],
        "link6_to_spoon_tip_mm": [POINT_S_MM[i] - POINT_F_MM[i] for i in range(3)],
        "camera_to_spoon_tip_mm": [POINT_S_MM[i] - POINT_C_MM[i] for i in range(3)],
        "face_groups": {},
    }

    for stem, face_indices in FACE_GROUPS.items():
        face_indices = list(face_indices)
        compound = _make_compound(shape_tool, free_shapes, face_indices)
        local_shape = _translate_into_link6_cad_frame(compound)

        stl_path = args.out_dir / f"{stem}.stl"
        _write_stl(local_shape, stl_path, args.linear_deflection_mm, args.angular_deflection_rad)

        step_path = args.out_dir / f"{stem}.step"
        if not args.skip_step:
            _write_step(local_shape, step_path)

        metadata["face_groups"][stem] = {
            "face_indices": face_indices,
            "local_bbox": _shape_bbox(local_shape),
            "stl_path": str(stl_path),
            "step_path": str(step_path) if not args.skip_step else None,
        }
        print(f"[extract] {stem}: faces={face_indices[0]}..{face_indices[-1]} -> {stl_path}")

    metadata_path = args.out_dir / "igs_tool_extract_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[extract] metadata -> {metadata_path}")
    sys.stdout.flush()
    sys.stderr.flush()
    # OCP/OCCT can crash during interpreter teardown after successful export in
    # this environment. Exit immediately once files are written.
    os._exit(0)


if __name__ == "__main__":
    main()
