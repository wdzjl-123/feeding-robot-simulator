#!/usr/bin/env python3
"""
planning_node.py

A full-featured ROS2 node for joint-space planning and execution.
- Reads configuration from ROS2 parameters.
- Gets start state from /joint_states topic.
- Accepts goal state from /planning_goal topic.
- Plans, smooths, time-parameterizes, and executes the trajectory.
"""
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy # Import QoS classes

import numpy as np

from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory

# Assume joint_planner_controller is in the same python package
# or installed system-wide.
from . import joint_planner_controller as jpc

class PlanningNode(Node):
    def __init__(self):
        super().__init__('planning_node')

        # Declare and get parameters
        self.declare_parameter('joint_names', [f'joint{i+1}' for i in range(6)])
        self.declare_parameter('joint_limits.lower', [-2.9, -1.8, -2.9, -3.0, -2.9, -3.0])
        self.declare_parameter('joint_limits.upper', [2.9, 1.8, 2.9, 3.0, 2.9, 3.0])
        self.declare_parameter('max_joint_vel', 0.5)
        self.declare_parameter('action_name', '/follow_joint_trajectory')
        # Planner params
        self.declare_parameter('planner.step_size', 0.15)
        self.declare_parameter('planner.max_iters', 3000)
        self.declare_parameter('planner.goal_bias', 0.15)
        self.declare_parameter('planner.connect_threshold', 0.06)

        self.joint_names = self.get_parameter('joint_names').value
        self.joint_lower = np.array(self.get_parameter('joint_limits.lower').value)
        self.joint_upper = np.array(self.get_parameter('joint_limits.upper').value)
        self.max_joint_vel = self.get_parameter('max_joint_vel').value
        action_name = self.get_parameter('action_name').value
        
        # Planner params
        self.planner_step_size = self.get_parameter('planner.step_size').value
        self.planner_max_iters = self.get_parameter('planner.max_iters').value
        self.planner_goal_bias = self.get_parameter('planner.goal_bias').value
        self.planner_connect_threshold = self.get_parameter('planner.connect_threshold').value

        self.get_logger().info(f"Joint names: {self.joint_names}")
        self.get_logger().info(f"Action name: {action_name}")

        # State variables
        self.current_joint_state = None

        # Create a QoS profile with Transient Local durability to get the last published state
        qos_profile = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.joint_state_subscription_ = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            qos_profile=qos_profile)

        # Goal subscription
        self.goal_subscription_ = self.create_subscription(
            Float64MultiArray,
            '/planning_goal',
            self.goal_callback,
            10)

        # Action client
        self.traj_client = jpc.TrajectoryActionClient(node_name='planning_node_client_part', action_name=action_name)
        
        self.get_logger().info("PlanningNode has been initialized. Waiting for joint states and a goal...")

    def joint_state_callback(self, msg):
        # Naive: assumes order in joint_states matches our joint_names param.
        # A robust implementation would map names.
        self.current_joint_state = msg

    def goal_callback(self, msg):
        self.get_logger().info("Received a new planning goal.")
        if self.current_joint_state is None:
            self.get_logger().error("Cannot plan, current joint state is not yet received.")
            return

        q_start = np.array(self.current_joint_state.position)
        q_goal = np.array(msg.data)

        if len(q_start) != len(self.joint_names) or len(q_goal) != len(self.joint_names):
            self.get_logger().error(f"Dimension mismatch: start={len(q_start)}, goal={len(q_goal)}, expected={len(self.joint_names)}")
            return

        self.get_logger().info(f"Planning from {q_start} to {q_goal}")

        try:
            # 1. Plan
            planner = jpc.RRTConnectPlanner(
                dim=len(self.joint_names),
                joint_lower=self.joint_lower,
                joint_upper=self.joint_upper,
                step_size=self.planner_step_size,
                max_iters=self.planner_max_iters,
                goal_bias=self.planner_goal_bias,
                connect_threshold=self.planner_connect_threshold
            )
            path = planner.plan(q_start, q_goal)
            self.get_logger().info(f"RRT path found with {len(path)} points.")

            # 2. Smooth
            path_smooth = jpc.shortcut_smooth(path, max_iters=200)
            self.get_logger().info(f"Smoothed path has {len(path_smooth)} points.")

            # 3. Time-parameterize
            timed_points = jpc.time_parameterize(path_smooth, self.max_joint_vel)
            self.get_logger().info(f"Trajectory duration: {timed_points[-1][1]:.2f}s")

            # 4. Execute
            self.get_logger().info("Waiting for action server...")
            if not self.traj_client._client.wait_for_server(timeout_sec=5.0):
                self.get_logger().error("FollowJointTrajectory action server not available after waiting.")
                return
            
            self.get_logger().info("Action server found. Sending trajectory...")
            self.traj_client.send_trajectory(self.joint_names, timed_points)

        except RuntimeError as e:
            self.get_logger().error(f"Planning or execution failed: {e}")
        except Exception as e:
            self.get_logger().error(f"An unexpected error occurred: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()
    # Use a MultiThreadedExecutor to handle callbacks concurrently
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
