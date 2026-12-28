from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_demo_launch
import os
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get the path to the new URDF file
    urdf_file = os.path.join(
        get_package_share_directory('mycobot_description'),
        'urdf',
        'mycobot_280_pi',
        'mycobot_280_with_spoon.urdf'
    )

    moveit_config = (
        MoveItConfigsBuilder("mycobot_280", package_name="mycobot_280_moveit2")
        .robot_description(file_path=urdf_file)
        .to_moveit_configs()
    )
    return generate_demo_launch(moveit_config)
