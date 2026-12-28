#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import rclpy
from rclpy.node import Node
import moveit_commander
from geometry_msgs.msg import Pose, PoseStamped
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject
import numpy as np
from scipy.spatial.transform import Rotation as R

class MatlabInspiredController(Node):
    def __init__(self):
        super().__init__('matlab_inspired_controller')
        
        # 初始化MoveIt
        self.move_group = moveit_commander.MoveGroupCommander("mycobot_arm", namespace='/')
        self.planning_scene_interface = moveit_commander.PlanningSceneInterface(namespace='/')
        self.robot_commander = moveit_commander.RobotCommander(namespace='/')

        self.move_group.set_planning_time(10.0)
        self.move_group.set_planner_id("RRTConnect")
        
        self.get_logger().info("Matlab-Inspired Controller is ready.")

    def add_feeding_scene(self, bowl_position, bowl_radius, bowl_height):
        """向场景中添加一个圆柱体来代表碗"""
        self.get_logger().info("Adding feeding scene...")
        
        # 等待PlanningSceneInterface连接
        rclpy.sleep(2)

        # 清理旧的场景
        self.planning_scene_interface.remove_world_object("bowl")

        # 定义碗的姿态
        bowl_pose = PoseStamped()
        bowl_pose.header.frame_id = self.robot_commander.get_planning_frame()
        bowl_pose.pose.position.x = bowl_position[0]
        bowl_pose.pose.position.y = bowl_position[1]
        # 将圆柱体中心放在碗的底部
        bowl_pose.pose.position.z = bowl_position[2] - bowl_height / 2
        bowl_pose.pose.orientation.w = 1.0

        # 添加碗作为碰撞体
        self.planning_scene_interface.add_cylinder("bowl", bowl_pose, bowl_height, bowl_radius)
        
        self.get_logger().info("Scene is set.")
        rclpy.sleep(1)


    def generate_gaze_trajectory(self, start_pose, end_pos, target_point, steps=30):
        """
        生成'凝视'轨迹，在移动过程中，Z轴始终指向目标点
        """
        self.get_logger().info(f"Generating 'gaze' trajectory towards {target_point}...")
        waypoints = []
        
        start_pos = np.array([start_pose.position.x, start_pose.position.y, start_pose.position.z])
        
        for i in range(steps + 1):
            s = i / steps
            # 1. 线性插值计算当前位置
            current_pos = start_pos * (1 - s) + end_pos * s
            
            # 2. 计算'凝视'姿态的旋转矩阵
            # Z轴从当前点指向目标点
            z_axis = np.array(target_point) - current_pos
            z_axis = z_axis / np.linalg.norm(z_axis)
            
            # X轴可以由世界Y轴和新的Z轴叉乘得到，避免万向节死锁
            x_axis = np.cross(np.array([0, 1, 0]), z_axis)
            if np.linalg.norm(x_axis) < 1e-6:
                x_axis = np.array([1, 0, 0]) # 容错
            x_axis = x_axis / np.linalg.norm(x_axis)
            
            # Y轴由Z和X叉乘得到
            y_axis = np.cross(z_axis, x_axis)
            
            # 构建旋转矩阵并转换为四元数
            rotation_matrix = np.array([x_axis, y_axis, z_axis]).T
            quat = R.from_matrix(rotation_matrix).as_quat()
            
            # 3. 创建位姿点
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = current_pos
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
            waypoints.append(pose)
            
        return waypoints

    def run_simulation(self):
        # --- 步骤1: 从MATLAB脚本中提取关键参数 ---
        bowl_position = np.array([0.2, 0.0, 0.1])
        mouth_position = np.array([0.18, 0.0, 0.28])
        lift_height = 0.12

        # 姿态转换为四元数
        # pi/3 = 60 degrees, pi/2 = 90 degrees
        scoop_approach_quat = R.from_euler('xyz', [0, np.pi/3, 0]).as_quat()
        transport_quat = R.from_euler('xyz', [0, np.pi/2, 0]).as_quat()

        # --- 步骤2: 构建场景 ---
        self.add_feeding_scene(bowl_position, bowl_radius=0.06, bowl_height=0.08)

        # --- 步骤3: 定义所有关键位姿 ---
        self.get_logger().info("Defining key waypoints...")
        
        # A点: Home位姿 (从SRDF中获取)
        self.move_group.set_named_target("home")
        self.move_group.go(wait=True)
        pose_A = self.move_group.get_current_pose().pose

        # B点: 碗上方
        pose_B = Pose()
        pose_B.position.x = bowl_position[0]
        pose_B.position.y = bowl_position[1]
        pose_B.position.z = bowl_position[2] + lift_height
        pose_B.orientation.x, pose_B.orientation.y, pose_B.orientation.z, pose_B.orientation.w = scoop_approach_quat

        # C点: 碗底 (仅位置)
        pos_C = bowl_position

        # D点: 舀取后抬起
        pose_D = Pose()
        pose_D.position.x = bowl_position[0]
        pose_D.position.y = bowl_position[1]
        pose_D.position.z = bowl_position[2] + lift_height
        pose_D.orientation.x, pose_D.orientation.y, pose_D.orientation.z, pose_D.orientation.w = transport_quat

        # E点: 送到嘴边
        pose_E = Pose()
        pose_E.position.x = mouth_position[0]
        pose_E.position.y = mouth_position[1]
        pose_E.position.z = mouth_position[2]
        pose_E.orientation.x, pose_E.orientation.y, pose_E.orientation.z, pose_E.orientation.w = transport_quat

        # --- 步骤4: 生成完整轨迹点列表 ---
        all_waypoints = []
        # 1. Home -> B (碗上方)
        all_waypoints.append(pose_B)
        
        # 2. B -> C (生成'凝视'舀取轨迹)
        gaze_waypoints = self.generate_gaze_trajectory(pose_B, pos_C, target_point=bowl_position)
        all_waypoints.extend(gaze_waypoints)

        # 3. C -> D (抬起)
        all_waypoints.append(pose_D)

        # 4. D -> E (送至嘴边)
        all_waypoints.append(pose_E)

        # 5. E -> B (返回准备点)
        all_waypoints.append(pose_B)

        # --- 步骤5: 规划并执行笛卡尔路径 ---
        self.get_logger().info(f"Planning a Cartesian path through {len(all_waypoints)} waypoints...")
        (plan, fraction) = self.move_group.compute_cartesian_path(
            all_waypoints,   # 路径点列表
            0.01,            # eef_step: 插值步长(米)
            0.0)             # jump_threshold: 跳跃阈值

        if fraction < 0.9:
            self.get_logger().error(f"Failed to plan Cartesian path. Only {fraction*100:.2f}% achieved.")
            return

        self.get_logger().info("Cartesian path planned successfully. Executing...")
        self.move_group.execute(plan, wait=True)

        # --- 步骤6: 返回Home ---
        self.get_logger().info("Sequence finished. Returning home.")
        self.move_group.set_named_target("home")
        self.move_group.go(wait=True)


def main(args=None):
    rclpy.init(args=args)
    moveit_commander.roscpp_initialize(sys.argv)

    controller_node = MatlabInspiredController()

    # 使用独立线程运行spin，避免阻塞主流程
    import threading
    spin_thread = threading.Thread(target=rclpy.spin, args=(controller_node,))
    spin_thread.start()

    # 等待节点完全启动
    rclpy.sleep(2)
    
    # 运行仿真序列
    controller_node.run_simulation()
    
    # 清理
    rclpy.shutdown()
    spin_thread.join()


if __name__ == '__main__':
    main()
