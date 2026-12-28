"""
修复 mycobot 勺子碰撞体的 USD 文件：
 - 查找 joint6_flange/collisions/joint7
 - 清理其子节点
 - 写入新的 Cube 碰撞体（约 2cm x 10cm x 1cm 长条），并添加 CollisionAPI
"""

from pxr import Usd, UsdGeom, UsdPhysics, Gf
import os


# 需要处理的文件列表
FILES_TO_FIX = [
    "/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/source/isaaclab_assets/data/robots/mycobot_280_pi/configuration/mycobot_280_pi_physics_with_spoon.usd",
    "/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/source/isaaclab_assets/data/robots/mycobot_280_pi/configuration/mycobot_280_pi_physics_with_spoon_fixed.usd",
]


def find_joint6_flange(stage: Usd.Stage):
    """遍历寻找名为 joint6_flange 的 prim，返回其 Sdf.Path。"""
    for prim in stage.Traverse():
        if prim.GetName() == "joint6_flange":
            return prim.GetPath()
    return None


def ensure_collision_cube(stage: Usd.Stage, joint6_path: Usd.Prim):
    """在 joint6_flange 下创建/重建 collisions/joint7 下的 Cube 碰撞体。"""
    collisions_path = joint6_path.AppendChild("collisions")
    joint7_path = collisions_path.AppendChild("joint7")

    # 如果上层是实例代理，先取消 instanceable（从上到下）
    for path in [joint6_path, collisions_path, joint7_path]:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsInstanceProxy():
            # 需要在定义时就禁用实例化：重新定义为 Xform 并设为非实例化
            UsdGeom.Xform.Define(stage, path)
        if prim and prim.IsInstanceable():
            prim.SetInstanceable(False)

    # 确保 collisions / joint7 存在
    UsdGeom.Xform.Define(stage, collisions_path)
    joint7_xf = UsdGeom.Xform.Define(stage, joint7_path)

    # 删除 joint7 下的所有旧子节点（如损坏的 Scene）
    for child in list(stage.GetPrimAtPath(joint7_path).GetChildren()):
        stage.RemovePrim(child.GetPath())

    # 创建新的 Cube
    cube_path = joint7_path.AppendChild("spoon_collision_cube")
    cube = UsdGeom.Cube.Define(stage, cube_path)
    # 目标尺寸 0.02m x 0.10m x 0.01m（以 size=1，scale 直接给绝对长度）
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(0.02, 0.10, 0.01))
    cube.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.075, 0.0))  # 沿 Y 伸出一半
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    # 设置为 guide，可隐藏渲染
    UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    return cube_path


def fix_file(path: str):
    if not os.path.exists(path):
        print(f"跳过，文件不存在: {path}")
        return
    print(f"处理: {path}")
    stage = Usd.Stage.Open(path)
    if not stage:
        print("  无法打开 stage")
        return
    j6 = find_joint6_flange(stage)
    if not j6:
        print("  未找到 joint6_flange")
        return
    cube_path = ensure_collision_cube(stage, j6)
    stage.GetRootLayer().Save()
    print(f"  已写入新的碰撞体: {cube_path}")


def main():
    for f in FILES_TO_FIX:
        fix_file(f)
    print("完成。")


if __name__ == "__main__":
    main()
