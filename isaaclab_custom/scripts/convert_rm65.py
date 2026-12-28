"""Convert the RM65 URDF into a USD.

If the URDF already contains ``ee_tool`` / ``spoon_tip`` links, the converter
keeps that tool chain as-is. Otherwise it falls back to the older behavior of
attaching the default Isaac Lab spoon USD under ``Link6``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

# [关键修改 1] 只在顶层导入 AppLauncher，不要导入其他 isaaclab 模块
from isaaclab.app import AppLauncher

# 定义路径常量
# 注意：这里使用绝对路径，确保指向你实际的 URDF 位置
DEFAULT_URDF = Path("/home/ps/PycharmProjects/mycobot_ros2/RM65/urdf/rm_65_6f_description/urdf/rm65_matlab.urdf")
OUTPUT_USD = REPO_ROOT / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd"
SPOON_USD = REPO_ROOT / "source/isaaclab_assets/data/props/spoon/spoon.usd"


def convert_rm65(urdf_path: Path, output_usd: Path):
    # [关键修改 2] 所有的 isaaclab 和 pxr 导入必须放在函数内部
    # 此时 SimulationApp 已经启动，omni.* 模块才可用
    from isaaclab.sim.converters.urdf_converter import UrdfConverter
    from isaaclab.sim.converters.urdf_converter_cfg import UrdfConverterCfg
    from pxr import Gf, Sdf, Usd, UsdGeom

    # ---------------------------------------------------------
    # 辅助函数定义
    # ---------------------------------------------------------
    def _find_prim(stage: Usd.Stage, name: str) -> Sdf.Path | None:
        """Return the first prim path whose name matches."""
        for prim in stage.Traverse():
            if prim.GetName() == name:
                return prim.GetPath()
        return None

    def _ensure_writable(stage: Usd.Stage, prim_path: Sdf.Path) -> None:
        """Disable instancing on prims along the path so we can author children."""
        current = prim_path
        while current != Sdf.Path.absoluteRootPath:
            prim = stage.GetPrimAtPath(current)
            if prim and prim.IsValid() and prim.IsInstanceable():
                prim.SetInstanceable(False)
            current = current.GetParentPath()

    def _cleanup_previous_outputs(target_usd: Path) -> None:
        """Remove stale generated layers so the converter cannot reuse broken config."""
        config_dir = target_usd.parent / "configuration"
        for path in [
            target_usd,
            target_usd.parent / ".asset_hash",
            target_usd.parent / "config.yaml",
        ]:
            if path.exists():
                path.unlink()
        if config_dir.exists():
            for suffix in ("_base.usd", "_physics.usd", "_robot.usd", "_sensor.usd"):
                path = config_dir / f"{target_usd.stem}{suffix}"
                if path.exists():
                    path.unlink()

    def _mesh_extent_points(mesh_prim: Usd.Prim) -> list[Gf.Vec3d]:
        """Return corner points for a mesh extent (fallback to raw points if needed)."""
        mesh = UsdGeom.Mesh(mesh_prim)
        extent = mesh.GetExtentAttr().Get()
        if extent and len(extent) == 2:
            mn = extent[0]
            mx = extent[1]
            corners: list[Gf.Vec3d] = []
            for x in (float(mn[0]), float(mx[0])):
                for y in (float(mn[1]), float(mx[1])):
                    for z in (float(mn[2]), float(mx[2])):
                        corners.append(Gf.Vec3d(x, y, z))
            return corners
        points = mesh.GetPointsAttr().Get() or []
        return [Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])) for p in points]

    def _relative_xform(parent_prim: Usd.Prim, child_prim: Usd.Prim) -> Gf.Matrix4d:
        """Return transform that maps child-local points into parent-local coordinates."""
        time = Usd.TimeCode.Default()
        matrix = Gf.Matrix4d(1.0)
        prim = child_prim
        while prim and prim.IsValid() and prim.GetPath() != parent_prim.GetPath():
            xformable = UsdGeom.Xformable(prim)
            if xformable:
                result = xformable.GetLocalTransformation(time)
                if isinstance(result, tuple):
                    local_m = result[0]
                    resets = bool(result[1]) if len(result) > 1 else False
                else:
                    local_m = result
                    resets = False
                matrix = local_m * matrix
                if resets:
                    break
            prim = prim.GetParent()
        if (not prim) or (not prim.IsValid()) or prim.GetPath() != parent_prim.GetPath():
            raise RuntimeError(f"Failed to compute relative transform: {child_prim.GetPath()} -> {parent_prim.GetPath()}")
        return matrix

    def _remove_empty_tool_refs(stage_path: Path) -> None:
        """Drop empty ee_tool/spoon visual/collision refs when tool mesh is baked into Link6."""
        if not stage_path.exists():
            return
        tool_stage = Usd.Stage.Open(str(stage_path))
        if tool_stage is None:
            raise RuntimeError(f"Failed to open generated layer for cleanup: {stage_path}")

        root_prim = tool_stage.GetDefaultPrim()
        if not root_prim or not root_prim.IsValid():
            raise RuntimeError(f"Generated layer has no default prim: {stage_path}")

        root_path = root_prim.GetPath()
        for link_name in ("ee_tool", "spoon"):
            for child_name in ("visuals", "collisions"):
                prim_path = root_path.AppendChild(link_name).AppendChild(child_name)
                if tool_stage.GetPrimAtPath(prim_path).IsValid():
                    tool_stage.RemovePrim(prim_path)
        tool_stage.GetRootLayer().Save()

    def _find_tool_mesh_prim(stage: Usd.Stage, mesh_tokens: tuple[str, ...]) -> Usd.Prim | None:
        """Find the baked tool mesh that lives on Link6 visuals/colliders."""
        preferred: list[Usd.Prim] = []
        fallback: list[Usd.Prim] = []
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path_str = str(prim.GetPath())
            if not any(token in path_str for token in mesh_tokens):
                continue
            if "/visuals/" in path_str and "/Link6/" in path_str:
                preferred.append(prim)
            else:
                fallback.append(prim)
        if preferred:
            return preferred[0]
        if fallback:
            return fallback[0]
        return None

    def _set_or_create_translate(xformable: UsdGeom.Xformable, value: Gf.Vec3f) -> None:
        """Set the first translate op or create one when absent."""
        for op in xformable.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(value)
                return
        translate_op = xformable.AddTranslateOp()
        translate_op.Set(value)

    def _align_spoon_tip_to_tool_mesh(stage: Usd.Stage) -> None:
        """Move spoon_tip onto the distal end of the baked Link6 tool assembly."""
        root_prim = stage.GetDefaultPrim()
        if not root_prim or not root_prim.IsValid():
            raise RuntimeError("Generated USD has no default prim")

        root_path = root_prim.GetPath()
        link6_prim = stage.GetPrimAtPath(root_path.AppendChild("Link6"))
        spoon_tip_prim = stage.GetPrimAtPath(root_path.AppendChild("spoon_tip"))
        joint_prim = stage.GetPrimAtPath(root_path.AppendChild("joints").AppendChild("spoon_tip_fixed_joint"))
        if not link6_prim.IsValid() or not spoon_tip_prim.IsValid() or not joint_prim.IsValid():
            print("[WARNING] Skipping spoon tip alignment because Link6/spoon_tip/joint prims are incomplete.")
            return

        tool_mesh_prim = _find_tool_mesh_prim(stage, ("tool_assembly_from_step", "tool_assembly_from_igs"))
        if tool_mesh_prim is None or not tool_mesh_prim.IsValid():
            print("[WARNING] Skipping spoon tip alignment because the baked tool mesh was not found.")
            return

        corners = _mesh_extent_points(tool_mesh_prim)
        if not corners:
            print("[WARNING] Skipping spoon tip alignment because the baked tool mesh has no extent/points.")
            return

        mesh_to_link6 = _relative_xform(link6_prim, tool_mesh_prim)
        mins = [float("inf"), float("inf"), float("inf")]
        maxs = [float("-inf"), float("-inf"), float("-inf")]
        for corner in corners:
            point = mesh_to_link6.Transform(corner)
            mins[0] = min(mins[0], float(point[0]))
            mins[1] = min(mins[1], float(point[1]))
            mins[2] = min(mins[2], float(point[2]))
            maxs[0] = max(maxs[0], float(point[0]))
            maxs[1] = max(maxs[1], float(point[1]))
            maxs[2] = max(maxs[2], float(point[2]))

        axis_lengths = [maxs[i] - mins[i] for i in range(3)]
        long_axis = max(range(3), key=lambda idx: axis_lengths[idx])
        tip_axis_value = mins[long_axis] if abs(mins[long_axis]) >= abs(maxs[long_axis]) else maxs[long_axis]
        tip_local = [0.5 * (mins[i] + maxs[i]) for i in range(3)]
        tip_local[long_axis] = tip_axis_value

        pos0_attr = joint_prim.GetAttribute("physics:localPos0")
        if not pos0_attr or not pos0_attr.IsValid():
            raise RuntimeError("spoon_tip_fixed_joint is missing physics:localPos0")
        pos0_attr.Set(Gf.Vec3f(*[float(v) for v in tip_local]))

        link6_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(link6_prim)
        tip_world = link6_world.Transform(Gf.Vec3d(*tip_local))
        spoon_tip_xform = UsdGeom.Xformable(spoon_tip_prim)
        _set_or_create_translate(
            spoon_tip_xform,
            Gf.Vec3f(float(tip_world[0]), float(tip_world[1]), float(tip_world[2])),
        )

        print(
            "[INFO] Aligned spoon_tip to baked tool mesh:",
            f"mesh={tool_mesh_prim.GetPath()}",
            f"mins={tuple(round(v, 6) for v in mins)}",
            f"maxs={tuple(round(v, 6) for v in maxs)}",
            f"local_tip={tuple(round(v, 6) for v in tip_local)}",
            flush=True,
        )

    def attach_spoon(stage: Usd.Stage, link6_path: Sdf.Path) -> Sdf.Path:
        """Create an ee_tool/ToolTip rigid body chain under Link6 and reference the spoon asset."""
        _ensure_writable(stage, link6_path)
        
        # 创建挂载点 ee_tool
        ee_tool_path = link6_path.AppendChild("ee_tool")
        ee_tool = UsdGeom.Xform.Define(stage, ee_tool_path)
        prim = ee_tool.GetPrim()
        refs = prim.GetReferences()
        refs.ClearReferences()
        refs.AddReference(str(SPOON_USD))

        # [重要] 添加 ToolTip 节点（勺子尖端），用于后续 Reward/Command 追踪
        tooltip_path = ee_tool_path.AppendChild("ToolTip")
        tooltip = UsdGeom.Xform.Define(stage, tooltip_path)
        
        # 设置位姿：
        # 1. 挂载点 ee_tool：使用最新观测到的平移/旋转/缩放参数（旋转转为单一四元数 OrientOp）
        translate_op = ee_tool.AddTranslateOp()
        translate_op.Set(Gf.Vec3f(0.01801, 0.03281, 0.0991))

        # 直接使用提取的四元数（w, x, y, z）
        q = Gf.Quatf(-0.2598, Gf.Vec3f(-0.55798, -0.38106, 0.6899))
        orient_op = ee_tool.AddOrientOp()
        orient_op.Set(q)

        scale_op = ee_tool.AddScaleOp()
        scale_op.Set(Gf.Vec3f(2.0, 2.0, 2.0))
        ee_tool.SetXformOpOrder([translate_op, orient_op, scale_op])

        # 2. 勺子尖端 ToolTip：根据勺子模型尺寸微调（假设勺长约10cm）
        # 这一步是为了让 RL 能够追踪勺子尖端而不是手腕
        tip_translate = tooltip.AddTranslateOp()
        # 注意：这里的坐标系是相对于 ee_tool 的
        # 如果勺子沿 Y 轴延伸，这里就设 Y；如果是 Z 就设 Z。通常勺子模型如果是竖着的，这里设 Z=0.10
        tip_translate.Set(Gf.Vec3f(0.0, 0.0, 0.10))

        return ee_tool_path

    # ---------------------------------------------------------
    # 转换逻辑
    # ---------------------------------------------------------
    output_usd.parent.mkdir(parents=True, exist_ok=True)
    _cleanup_previous_outputs(output_usd)
    
    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(output_usd.parent),
        usd_file_name=output_usd.name,
        force_usd_conversion=True,
        fix_base=True,
        merge_fixed_joints=False,
        make_instanceable=False,
        # 明确给出关节驱动 PD 增益以满足配置校验要求（仅用于导入，不影响控制策略）。
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    )
    converter = UrdfConverter(cfg=cfg)

    config_dir = output_usd.parent / "configuration"
    _remove_empty_tool_refs(config_dir / f"{output_usd.stem}_base.usd")
    _remove_empty_tool_refs(config_dir / f"{output_usd.stem}_physics.usd")

    print(f"[INFO] Opening generated base stage: {converter.usd_path}")
    stage = Usd.Stage.Open(converter.usd_path)
    if stage is None:
        raise RuntimeError(f"Failed to open generated stage: {converter.usd_path}")

    # 寻找末端连杆 Link6
    link6_path = _find_prim(stage, "Link6")
    if link6_path is None:
        # 如果找不到 Link6，尝试找 joint6_flange 或 link_6
        print("[WARNING] 'Link6' not found, trying 'link_6'...")
        link6_path = _find_prim(stage, "link_6")
        if link6_path is None:
            raise RuntimeError("Link6/link_6 not found in the imported USD. Please check URDF link names.")

    print(f"[INFO] Found end-effector at: {link6_path}")
    existing_tool = _find_prim(stage, "ee_tool")
    existing_tip = _find_prim(stage, "spoon_tip")
    if existing_tool is not None and existing_tip is not None:
        spoon_path = existing_tool
        print(f"[INFO] Reusing tool chain from URDF: ee_tool={existing_tool} spoon_tip={existing_tip}")
        _align_spoon_tip_to_tool_mesh(stage)
    else:
        spoon_path = attach_spoon(stage, link6_path)
        print(f"[INFO] Attached fallback spoon USD at: {spoon_path}")
    
    # 导出到带勺子的最终文件，保留干净的 base usd
    stage.GetRootLayer().Export(str(output_usd))
    print("-" * 80)
    print(f"[SUCCESS] USD written to: {output_usd}")
    print(f"[SUCCESS] Spoon attached at: {spoon_path}")
    print("-" * 80)


def main():
    # 1. 启动 Isaac Sim 应用 (必须在任何 isaaclab/pxr 导入之前！)
    # 这是一个转换脚本，我们可以强制 headless=True
    app_launcher = AppLauncher(headless=True)
    simulation_app = app_launcher.app

    # 2. 解析参数 (也可以直接用常量)
    # 简单起见，我们直接调用逻辑，不搞复杂的 argparse 了，因为路径都写死在上面常量里了
    if not DEFAULT_URDF.exists():
        print(f"[ERROR] URDF file not found at: {DEFAULT_URDF}")
        sys.exit(1)
        
    if not SPOON_USD.exists():
        print(f"[ERROR] Spoon USD not found at: {SPOON_USD}")
        print("Please ensure Isaac Lab assets are installed.")
        print("[INFO] This only matters when the URDF does not already contain ee_tool/spoon_tip.")

    # 3. 执行转换
    try:
        convert_rm65(DEFAULT_URDF, OUTPUT_USD)
    except Exception as e:
        print(f"[ERROR] Conversion failed: {e}")
    finally:
        # 4. 关闭应用
        simulation_app.close()


if __name__ == "__main__":
    main()
