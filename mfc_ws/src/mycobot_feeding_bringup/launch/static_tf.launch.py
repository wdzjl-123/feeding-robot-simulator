from launch import LaunchDescription
from launch_ros.actions import Node
import yaml, os
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('mycobot_feeding_bringup'), 'config', 'static_transforms.yaml')
    with open(cfg, 'r') as f:
        data = yaml.safe_load(f)
    nodes = []
    for tr in data['static_transforms']:
        nodes.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            arguments=[str(tr['translation'][0]), str(tr['translation'][1]), str(tr['translation'][2]),
                       str(tr['rotation_rpy'][0]), str(tr['rotation_rpy'][1]), str(tr['rotation_rpy'][2]),
                       tr['parent'], tr['child']]))
    return LaunchDescription(nodes)
