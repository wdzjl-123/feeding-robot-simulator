#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from trajectory_msgs.msg import JointTrajectory
from tf_transformations import quaternion_from_euler
import time
import sys
import moveit_commander
from moveit_commander import MoveGroupCommander, RobotCommander
from moveit_commander.conversions import pose_to_list

class FeedingPlanner(Node):
    def __init__(self):
        super().__init__('feeding_planner_node')
        
        # 1. 初始化 moveit_commander
        self.get_logger().info("Initializing moveit_commander...")
        moveit_commander.roscpp_initialize(sys.argv)
        self.robot = RobotCommander()
        
        # 请将 "mycobot_arm" 替换为您的 MoveIt 规划组名称
        self.arm_group_name = "mycobot_arm"
        self.arm = MoveGroupCommander(self.arm_group_name)
        
        # 设置一些规划参数
        self.arm.set_planning_time(5.0) # 增加规划时间
        self.arm.set_num_planning_attempts(10)
        self.arm.set_goal_position_tolerance(0.01)
        self.arm.set_goal_orientation_tolerance(0.01)
        
        self.get_logger().info("MoveIt Commander Initialized.")

        # 2. 创建一个发布器，将规划好的轨迹发给MATLAB
        self.traj_publisher = self.create_publisher(JointTrajectory, "/feeding_trajectory", 10)

        # 3. 延时一小会，等待所有东西都启动
        self.get_logger().info("Planner is ready. Starting planning sequence in 5 seconds...")
        self.create_timer(5.0, self.run_planning_sequence_once)

    def run_planning_sequence_once(self):
        self.run_planning_sequence()
        self.get_logger().info("Planning sequence finished. Shutting down node.")
        self.destroy_node()
        moveit_commander.roscpp_shutdown()
        rclpy.shutdown()

    def plan_and_publish(self, target_pose: PoseStamped, is_cartesian=False):
        """规划到目标姿态，并发布轨迹"""
        self.get_logger().info(f"Planning to pose: {target_pose.pose.position.x}, {target_pose.pose.position.y}, {target_pose.pose.position.z}")
        
        self.arm.set_pose_target(target_pose)
        
        if is_cartesian:
            # 使用笛卡尔路径规划
            (plan, fraction) = self.arm.compute_cartesian_path(
                [target_pose.pose],   # waypoints
                0.01,                # eef_step
                0.0)                 # jump_threshold
            
            if fraction < 0.9:
                 self.get_logger().error(f"Cartesian planning failed! Only {fraction*100:.2f}% of path was computed.")
                 return False
        else:
            # 使用标准的关节空间规划
            plan = self.arm.plan()
            # plan() 返回一个元组 (success, trajectory, planning_time, error_code)
            # 我们需要检查 success 标志
            if not plan[0]:
                self.get_logger().error("Planning failed!")
                return False
            plan = plan[1] # 提取轨迹

        if plan and plan.joint_trajectory and plan.joint_trajectory.points:
            self.get_logger().info("Plan found. Publishing trajectory.")
            self.traj_publisher.publish(plan.joint_trajectory)
            
            trajectory_duration = (plan.joint_trajectory.points[-1].time_from_start.sec +
                                 plan.joint_trajectory.points[-1].time_from_start.nanosec * 1e-9)
            wait_time = trajectory_duration + 2.0
            self.get_logger().info(f"Waiting for MATLAB to simulate... (estimated time: {wait_time:.2f}s)")
            time.sleep(wait_time)
            
            return True
        else:
            self.get_logger().error("Planning failed to produce a valid trajectory!")
            return False

    def run_planning_sequence(self):
        self.get_logger().info("--- Starting Feeding Path Planning ---")
        
        # 定义关键位姿
        pose_above_bowl = PoseStamped()
        pose_above_bowl.header.frame_id = "base_link"
        pose_above_bowl.pose.position.x = 0.25
        pose_above_bowl.pose.position.y = 0.0
        pose_above_bowl.pose.position.z = 0.15
        q_scoop = quaternion_from_euler(0, 1.3, 0)
        pose_above_bowl.pose.orientation.x = q_scoop[0]
        pose_above_bowl.pose.orientation.y = q_scoop[1]
        pose_above_bowl.pose.orientation.z = q_scoop[2]
        pose_above_bowl.pose.orientation.w = q_scoop[3]

        pose_level_spoon = PoseStamped()
        pose_level_spoon.header.frame_id = "base_link"
        pose_level_spoon.pose.position.x = 0.25
        pose_level_spoon.pose.position.y = 0.0
        pose_level_spoon.pose.position.z = 0.18
        q_level = quaternion_from_euler(0, 1.57, 0)
        pose_level_spoon.pose.orientation.x = q_level[0]
        pose_level_spoon.pose.orientation.y = q_level[1]
        pose_level_spoon.pose.orientation.z = q_level[2]
        pose_level_spoon.pose.orientation.w = q_level[3]

        pose_mouth_ready = PoseStamped()
        pose_mouth_ready.header.frame_id = "base_link"
        pose_mouth_ready.pose.position.x = 0.0
        pose_mouth_ready.pose.position.y = -0.25
        pose_mouth_ready.pose.position.z = 0.25
        pose_mouth_ready.pose.orientation = pose_level_spoon.pose.orientation

        pose_at_mouth = PoseStamped()
        pose_at_mouth.header.frame_id = "base_link"
        pose_at_mouth.pose.position.x = 0.0
        pose_at_mouth.pose.position.y = -0.20
        pose_at_mouth.pose.position.z = 0.25
        pose_at_mouth.pose.orientation = pose_level_spoon.pose.orientation

        # --- 执行路径规划序列 ---
        self.get_logger().info("Segment 1: Moving to 'above the bowl'")
        if not self.plan_and_publish(pose_above_bowl): return
        
        self.get_logger().info("SKIPPED: Scooping motion")

        self.get_logger().info("Segment 2: Leveling the spoon")
        if not self.plan_and_publish(pose_level_spoon): return
        
        self.get_logger().info("Segment 3: Moving to 'mouth ready' position")
        if not self.plan_and_publish(pose_mouth_ready): return

        self.get_logger().info("Segment 4: Moving to 'at mouth' position (Cartesian)")
        if not self.plan_and_publish(pose_at_mouth, is_cartesian=True): return

        self.get_logger().info("--- Full Path Sequence Planned Successfully ---")

def main(args=None):
    rclpy.init(args=args)
    node = FeedingPlanner()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
