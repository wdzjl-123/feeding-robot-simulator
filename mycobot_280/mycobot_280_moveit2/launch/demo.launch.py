from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    try:
        pkg_share = Path(get_package_share_directory("mycobot_280_moveit2"))
    except PackageNotFoundError:
        pkg_share = Path(__file__).resolve().parents[1]

    moveit_config = (
        MoveItConfigsBuilder("firefighter", package_name="mycobot_280_moveit2")
        .to_moveit_configs()
    )

    # 最小 OMPL
    ompl_minimal = {
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": (
                "default_planner_request_adapters/AddTimeOptimalParameterization "
                "default_planner_request_adapters/ResolveConstraintFrames "
                "default_planner_request_adapters/FixWorkspaceBounds "
                "default_planner_request_adapters/FixStartStateBounds "
                "default_planner_request_adapters/FixStartStateCollision "
                "default_planner_request_adapters/FixStartStatePathConstraints"
            ),
            "start_state_max_bounds_error": 0.1,
        }
    }

    # ✅ controllers.yaml 双重回退：install/share … 不在就回退到源码 config/
    controllers_yaml_install = pkg_share / "config" / "controllers.yaml"
    controllers_yaml_src = Path(__file__).resolve().parents[1] / "config" / "controllers.yaml"
    controllers_yaml = controllers_yaml_install if controllers_yaml_install.exists() else controllers_yaml_src

    # ✅ 最小 kinematics（避免未加载 kinematics.yaml 时的告警）
    kinematics_minimal = {
        "robot_description_kinematics": {
            "arm_group": {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_search_resolution": 0.005,
                "kinematics_solver_timeout": 0.1,
            }
        }
    }

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            kinematics_minimal,                 # 先塞最小 kinematics
            moveit_config.robot_description_kinematics,  # 若包里自带 kinematics.yaml，会覆盖上面的最小值
            ompl_minimal,
            {"planning_pipelines": ["ompl"]},
            {"default_planning_pipeline": "ompl"},
            str(controllers_yaml),              # ⬅️ 让 controllers.yaml **最后**进来
        ],
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[moveit_config.robot_description],
        output="screen",
    )

    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["0", "0", "0", "0", "0", "0", "world", "g_base"],
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            {"planning_pipelines": ["ompl"]},
            {"default_planning_pipeline": "ompl"},
        ],
        arguments=["-d", str(pkg_share / "config" / "moveit.rviz")],
    )

    return LaunchDescription([static_tf, rsp, move_group, rviz])
