from launch import LaunchDescription
from launch_ros.actions import Node
from pathlib import Path
import subprocess

def read_text(p: Path):
    return p.read_text(encoding="utf-8") if p and p.exists() else ""

def xacro_to_urdf_text(xacro_path: Path) -> str:
    if not xacro_path or not xacro_path.exists():
        return ""
    if xacro_path.suffix == ".xacro":
        return subprocess.check_output(["xacro", str(xacro_path)], text=True)
    return read_text(xacro_path)

def generate_launch_description():
    this_dir = Path(__file__).resolve().parent
    share_dir = this_dir.parent               # .../mycobot_280_moveit2/
    cfg = share_dir / "config"

    # 猜测 URDF(Xacro)/SRDF/控制器配置（按你实际文件名放在 config/ 下即可）
    urdf = next(iter(list(cfg.rglob("*.xacro")) + list(cfg.rglob("*.urdf"))), None)
    srdf = next(iter(cfg.rglob("*.srdf")), None)
    controllers_yaml = (cfg / "moveit_controllers.yaml") if (cfg / "moveit_controllers.yaml").exists() \
                       else (cfg / "controllers.yaml")

    robot_description = {"robot_description": xacro_to_urdf_text(urdf)}
    robot_description_semantic = {"robot_description_semantic": read_text(srdf)}

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            {"use_sim_time": False},
            robot_description,
            robot_description_semantic,
            {"moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager"},
            str(controllers_yaml) if controllers_yaml.exists() else {}
        ],
    )

    rviz_cfg = next(iter(cfg.glob("*.rviz")), None)
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        arguments=(["-d", str(rviz_cfg)] if rviz_cfg else []),
    )

    return LaunchDescription([move_group, rviz])