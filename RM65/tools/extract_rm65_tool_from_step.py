#!/usr/bin/env python3
"""Extract RM65 tool meshes from the named SolidWorks STEP assembly.

This extractor uses the preserved assembly/product names in `双臂机器人.STEP`
instead of the older anonymous-face heuristic from IGES. The exported meshes are
written in the current RM65 tool frame used by the repo: the reference frame is
the STEP part named `6f`, which matches the shipped `Link6` mesh scale/extent
used by the existing URDF/USD asset.

Outputs:
  - `ee_tool_mount_from_step.*`: end flange / connector in the current Link6 CAD frame
  - `spoon_from_step.*`: spoon mesh in the same frame
  - `tool_assembly_from_step.*`: combined connector + spoon mesh in the same frame
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Bnd import Bnd_Box
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopoDS import TopoDS_Compound
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDataStd import TDataStd_Name


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STEP = REPO_ROOT / "IsaacLab" / "双臂机器人.STEP"
DEFAULT_OUT_DIR = REPO_ROOT / "RM65" / "urdf" / "rm_65_6f_description" / "meshes"

DEFAULT_ARM_ASSEMBLY_NAME = "RM65-6FB机械臂"
DEFAULT_REFERENCE_PART_NAME = "6f"
STEP_PARTS = {
    "ee_tool_mount_from_step": "连接法兰件",
    "spoon_from_step": "勺子",
}

# Keep the measured spoon tip frame used by the current repo/tooling.
POINT_SPOON_TIP_MM = (310.0, -70.0, -55.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract RM65 spoon tool meshes from named STEP assembly.")
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP, help="Source STEP file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for exported assets.")
    parser.add_argument(
        "--arm-assembly-name",
        type=str,
        default=DEFAULT_ARM_ASSEMBLY_NAME,
        help="Assembly name for the single RM65 arm inside the STEP tree.",
    )
    parser.add_argument(
        "--reference-part-name",
        type=str,
        default=DEFAULT_REFERENCE_PART_NAME,
        help="Part name used as the exported tool-frame reference.",
    )
    parser.add_argument(
        "--linear-deflection-mm",
        type=float,
        default=0.5,
        help="Meshing linear deflection in millimetres for STL export.",
    )
    parser.add_argument(
        "--angular-deflection-rad",
        type=float,
        default=0.25,
        help="Meshing angular deflection in radians for STL export.",
    )
    parser.add_argument("--skip-step", action="store_true", help="Skip STEP export and only write STL files.")
    return parser.parse_args()


def _load_xcaf_document(step_path: Path):
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("rm65_step_tool_extract"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP: {step_path} (status={status})")
    if not reader.Transfer(doc):
        raise RuntimeError(f"Failed to transfer STEP into XCAF document: {step_path}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free_shapes = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_shapes)
    return doc, shape_tool, free_shapes


def _label_name(label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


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


def _rotation_matrix(trsf):
    matrix = trsf.VectorialPart()
    return [[float(matrix.Value(i + 1, j + 1)) for j in range(3)] for i in range(3)]


def _rpy_from_matrix(matrix):
    sy = math.sqrt(matrix[0][0] * matrix[0][0] + matrix[1][0] * matrix[1][0])
    singular = sy < 1.0e-9
    if not singular:
        roll = math.atan2(matrix[2][1], matrix[2][2])
        pitch = math.atan2(-matrix[2][0], sy)
        yaw = math.atan2(matrix[1][0], matrix[0][0])
    else:
        roll = math.atan2(-matrix[1][2], matrix[1][1])
        pitch = math.atan2(-matrix[2][0], sy)
        yaw = 0.0
    return [float(roll), float(pitch), float(yaw)]


def _trsf_metadata(trsf):
    translation = trsf.TranslationPart()
    matrix = _rotation_matrix(trsf)
    return {
        "translation_mm": [float(translation.X()), float(translation.Y()), float(translation.Z())],
        "rotation_matrix": matrix,
        "rotation_rpy_rad": _rpy_from_matrix(matrix),
    }


def _find_first_arm_assembly(shape_tool, root_label, assembly_name: str):
    """Find the first referenced assembly whose referred product name matches."""

    def walk(label):
        target = label
        if shape_tool.IsReference_s(label):
            referred = TDF_Label()
            if not shape_tool.GetReferredShape_s(label, referred):
                return None
            if _label_name(referred) == assembly_name and shape_tool.IsAssembly_s(referred):
                return referred
            target = referred
        else:
            if _label_name(label) == assembly_name and shape_tool.IsAssembly_s(label):
                return label

        components = TDF_LabelSequence()
        if shape_tool.GetComponents_s(target, components):
            for idx in range(1, components.Length() + 1):
                found = walk(components.Value(idx))
                if found is not None:
                    return found
        return None

    return walk(root_label)


def _arm_part_refs(shape_tool, arm_label):
    components = TDF_LabelSequence()
    if not shape_tool.GetComponents_s(arm_label, components):
        raise RuntimeError(f"Assembly '{_label_name(arm_label)}' has no components.")

    refs = {}
    for idx in range(1, components.Length() + 1):
        component_label = components.Value(idx)
        if not shape_tool.IsReference_s(component_label):
            continue
        referred = TDF_Label()
        if not shape_tool.GetReferredShape_s(component_label, referred):
            continue
        refs[_label_name(referred)] = {
            "component_label": component_label,
            "referred_label": referred,
        }
    return refs


def _make_compound(shapes):
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for shape in shapes:
        builder.Add(compound, shape)
    return compound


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


def _export_shape(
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
        "bbox_mm": _shape_bbox(shape),
    }


def main() -> None:
    args = parse_args()
    if not args.step.is_file():
        raise FileNotFoundError(f"STEP not found: {args.step}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    doc, shape_tool, free_shapes = _load_xcaf_document(args.step)
    if free_shapes.Length() < 1:
        raise RuntimeError(f"No free-shapes found in STEP: {args.step}")

    root_label = free_shapes.Value(1)
    arm_label = _find_first_arm_assembly(shape_tool, root_label, args.arm_assembly_name)
    if arm_label is None:
        raise RuntimeError(f"Failed to find assembly named '{args.arm_assembly_name}' in STEP tree.")

    part_refs = _arm_part_refs(shape_tool, arm_label)
    required_names = {args.reference_part_name, *STEP_PARTS.values()}
    missing = sorted(name for name in required_names if name not in part_refs)
    if missing:
        raise RuntimeError(f"Missing required named parts in arm assembly: {missing}")

    reference_component = part_refs[args.reference_part_name]["component_label"]
    reference_trsf = shape_tool.GetLocation_s(reference_component).Transformation()

    transformed_shapes = {}
    transforms = {}
    for stem, part_name in STEP_PARTS.items():
        component_label = part_refs[part_name]["component_label"]
        referred_label = part_refs[part_name]["referred_label"]
        relative_trsf = reference_trsf.Inverted().Multiplied(shape_tool.GetLocation_s(component_label).Transformation())
        local_shape = shape_tool.GetShape_s(referred_label)
        transformed_shape = BRepBuilderAPI_Transform(local_shape, relative_trsf, True).Shape()
        transformed_shapes[stem] = transformed_shape
        transforms[part_name] = _trsf_metadata(relative_trsf)

    tool_assembly_shape = _make_compound(transformed_shapes.values())

    metadata = {
        "source_step": str(args.step),
        "root_free_shape_name": _label_name(root_label),
        "selected_arm_assembly_name": _label_name(arm_label),
        "reference_part_name": args.reference_part_name,
        "reference_frame_note": "All exported meshes are expressed in the STEP part frame named '6f', which matches the current RM65 Link6 mesh frame used by this repo.",
        "free_shape_count_total": int(free_shapes.Length()),
        "measured_spoon_tip_in_reference_frame_mm": list(POINT_SPOON_TIP_MM),
        "part_transforms_in_reference_frame": transforms,
        "exports": {},
    }

    for stem, shape in transformed_shapes.items():
        metadata["exports"][stem] = _export_shape(
            shape,
            stem=stem,
            out_dir=args.out_dir,
            linear_deflection_mm=args.linear_deflection_mm,
            angular_deflection_rad=args.angular_deflection_rad,
            skip_step=args.skip_step,
        )
        print(f"[extract] {stem} -> {metadata['exports'][stem]['stl_path']}")

    metadata["exports"]["tool_assembly_from_step"] = _export_shape(
        tool_assembly_shape,
        stem="tool_assembly_from_step",
        out_dir=args.out_dir,
        linear_deflection_mm=args.linear_deflection_mm,
        angular_deflection_rad=args.angular_deflection_rad,
        skip_step=args.skip_step,
    )
    print(f"[extract] tool_assembly_from_step -> {metadata['exports']['tool_assembly_from_step']['stl_path']}")

    metadata_path = args.out_dir / "step_tool_extract_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[extract] metadata -> {metadata_path}")
    sys.stdout.flush()
    sys.stderr.flush()
    # OCCT can crash during interpreter teardown in this environment.
    os._exit(0)


if __name__ == "__main__":
    main()
