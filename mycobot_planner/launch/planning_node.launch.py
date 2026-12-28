from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # Default parameters for myCobot 280 M5
    # Replace with your robot's specific configuration
    joint_names = ['joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3', 'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6']
    # Limits in radians
    joint_lower = [-2.96, -2.96, -2.96, -2.96, -2.96, -3.14]
    joint_upper = [2.96, 2.96, 2.96, 2.96, 2.96, 3.14]
    max_joint_vel = 1.0 # rad/s

    return LaunchDescription([
        Node(
            package='mycobot_planner',
            executable='planning_node',
            name='planning_node',
            output='screen',
            parameters=[
                {'joint_names': joint_names},
                {'joint_limits.lower': joint_lower},
                {'joint_limits.upper': joint_upper},
                {'max_joint_vel': max_joint_vel},
                {'action_name': '/arm_group_controller/follow_joint_trajectory'},
                # Planner params
                {'planner.step_size': 0.15},
                {'planner.max_iters': 3000},
                {'planner.goal_bias': 0.15},
                {'planner.connect_threshold': 0.06},
            ]
        )
    ])
