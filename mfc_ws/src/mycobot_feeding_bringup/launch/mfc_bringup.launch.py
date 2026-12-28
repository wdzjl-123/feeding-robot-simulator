from launch import LaunchDescription
from launch_ros.actions import Node, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg = get_package_share_directory('mycobot_feeding_bringup')
    nodes = []
    # 1) myCobot 驱动与 MoveIt2（按你的安装选择官方 launch）
    # nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(...))))

    # 2) 相机（RealSense 或其他）
    # nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(...))))

    # 3) 静态 TF
    nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'static_tf.launch.py'))))

    return LaunchDescription(nodes)
