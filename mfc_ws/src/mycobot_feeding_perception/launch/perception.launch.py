from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='mycobot_feeding_perception',
            executable='pixel_to_3d',
            name='pixel_to_3d',
            output='screen',
            parameters=[{'camera_ns': '/camera'}] # You can change the camera namespace here
        ),
    ])
