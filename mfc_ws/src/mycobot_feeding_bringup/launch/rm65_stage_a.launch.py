from __future__ import annotations

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _load_transforms(path_str: str) -> dict:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    transforms = data.get("static_transforms", {})
    if not isinstance(transforms, dict):
        raise RuntimeError(f"Invalid static transform config: {path}")
    return transforms


def _build_static_tf_node(name: str, transform: dict) -> Node:
    xyz = transform.get("translation_xyz_m", [])
    quat = transform.get("rotation_xyzw", [])
    if len(xyz) != 3 or len(quat) != 4:
        raise RuntimeError(f"Static transform '{name}' must define 3 xyz values and 4 quaternion values.")

    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"{name}_static_tf",
        output="screen",
        arguments=[
            "--x",
            str(xyz[0]),
            "--y",
            str(xyz[1]),
            "--z",
            str(xyz[2]),
            "--qx",
            str(quat[0]),
            "--qy",
            str(quat[1]),
            "--qz",
            str(quat[2]),
            "--qw",
            str(quat[3]),
            "--frame-id",
            str(transform["parent"]),
            "--child-frame-id",
            str(transform["child"]),
        ],
    )


def _spawn_static_tf_nodes(context, *args, **kwargs):
    transforms = _load_transforms(LaunchConfiguration("transform_config").perform(context))
    nodes = []
    selected = {
        "camera_base_to_optical": _as_bool(LaunchConfiguration("publish_camera_tf").perform(context)),
        "link6_to_wrist_camera_mount": _as_bool(LaunchConfiguration("publish_wrist_camera_tf").perform(context)),
        "link6_to_spoon_tip": _as_bool(LaunchConfiguration("publish_spoon_tf").perform(context)),
    }
    for name, enabled in selected.items():
        if not enabled:
            continue
        transform = transforms.get(name)
        if transform is None:
            raise RuntimeError(f"Static transform '{name}' not found in transform config.")
        nodes.append(_build_static_tf_node(name, transform))
    return nodes


def generate_launch_description():
    pkg_share = get_package_share_directory("mycobot_feeding_bringup")
    default_system_cfg = os.path.join(pkg_share, "config", "rm65_feeding_system.yaml")
    default_transform_cfg = os.path.join(pkg_share, "config", "rm65_static_transforms.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument("system_config", default_value=default_system_cfg),
            DeclareLaunchArgument("transform_config", default_value=default_transform_cfg),
            DeclareLaunchArgument("arm_launch_file", default_value="rm_65_6f_bringup.launch.py"),
            DeclareLaunchArgument("start_arm", default_value="false"),
            DeclareLaunchArgument("start_camera", default_value="true"),
            DeclareLaunchArgument("camera_namespace", default_value="camera"),
            DeclareLaunchArgument("camera_name", default_value="camera"),
            DeclareLaunchArgument("publish_camera_tf", default_value="true"),
            DeclareLaunchArgument("publish_wrist_camera_tf", default_value="false"),
            DeclareLaunchArgument("publish_spoon_tf", default_value="false"),
            DeclareLaunchArgument("start_food_pipeline", default_value="true"),
            DeclareLaunchArgument("start_mouth_pipeline", default_value="true"),
            DeclareLaunchArgument("start_scoop_executor", default_value="false"),
            DeclareLaunchArgument("start_feed_executor", default_value="false"),
            DeclareLaunchArgument("start_pose_bridge", default_value="false"),
            DeclareLaunchArgument("bridge_mode", default_value="food"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("rm_bringup"), "launch", LaunchConfiguration("arm_launch_file")]
                    )
                ),
                condition=IfCondition(LaunchConfiguration("start_arm")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([FindPackageShare("realsense2_camera"), "launch", "rs_launch.py"])
                ),
                condition=IfCondition(LaunchConfiguration("start_camera")),
                launch_arguments={
                    "camera_namespace": LaunchConfiguration("camera_namespace"),
                    "camera_name": LaunchConfiguration("camera_name"),
                    "align_depth.enable": "true",
                }.items(),
            ),
            OpaqueFunction(function=_spawn_static_tf_nodes),
            Node(
                package="rm_food_scoop",
                executable="rm_food_recognizer",
                name="rm_food_recognizer",
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_food_pipeline")),
                parameters=[LaunchConfiguration("system_config")],
            ),
            Node(
                package="rm_food_scoop",
                executable="rm_scoop_executor",
                name="rm_scoop_executor",
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_scoop_executor")),
                parameters=[LaunchConfiguration("system_config")],
            ),
            Node(
                package="rm_food_scoop",
                executable="rm_mouth_locator",
                name="rm_mouth_locator",
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_mouth_pipeline")),
                parameters=[LaunchConfiguration("system_config")],
            ),
            Node(
                package="rm_food_scoop",
                executable="rm_feed_executor",
                name="rm_feed_executor",
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_feed_executor")),
                parameters=[LaunchConfiguration("system_config")],
            ),
            Node(
                package="rm_isaaclab_deploy",
                executable="rm65_perception_pose_command",
                name="rm65_perception_pose_command",
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_pose_bridge")),
                parameters=[LaunchConfiguration("system_config"), {"mode": LaunchConfiguration("bridge_mode")}],
            ),
        ]
    )
