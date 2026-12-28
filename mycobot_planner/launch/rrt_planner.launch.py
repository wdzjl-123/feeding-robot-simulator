from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    joint_names = ['joint1','joint2','joint3','joint4','joint5','joint6']
    joint_lower = [-2.9, -1.8, -2.9, -3.0, -2.9, -3.0]
    joint_upper = [ 2.9,  1.8,  2.9,  3.0,  2.9,  3.0]
    goal = [0.5, -0.2, -0.6, 0.3, 0.2, -0.5]

    node = Node(
        package='mycobot_planner',
        executable='rrt_planner_node.py',
        name='rrt_planner_node',
        output='screen',
        parameters=[
            {'joint_names': joint_names},
            {'joint_lower': joint_lower},
            {'joint_upper': joint_upper},
            {'max_joint_vel': 0.6},
            {'goal': goal},
            {'use_moveit_check': True},
            {'follow_action_name': '/follow_joint_trajectory'}
        ]
    )
    return LaunchDescription([node])
