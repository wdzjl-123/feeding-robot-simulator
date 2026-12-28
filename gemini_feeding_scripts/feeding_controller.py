#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
# ROS 2的变化: 导入 rclpy 和 Node
import rclpy
from rclpy.node import Node
import moveit_commander
import tf2_ros
from geometry_msgs.msg import Pose
from rclpy.duration import Duration

# ROS 2的变化: 创建一个节点类
class FeedingControllerNode(Node):
    def __init__(self):
        super().__init__('feeding_controller_node')
        
        # ROS 2的变化: MoveIt Commander的初始化稍有不同
        # RobotCommander需要在节点之外初始化，但其他可以在节点内
        self.group = moveit_commander.MoveGroupCommander("mycobot_arm", namespace='/')
        self.group.set_planning_time(10.0)
        self.group.set_planner_id("RRTConnect")

        # 初始化TF监听器
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        self.get_logger().info("Feeding Controller is ready.")

    def move_to_pose(self, target_pose):
        self.group.set_pose_target(target_pose)
        self.get_logger().info("Planning and moving...")
        success = self.group.go(wait=True)
        self.group.stop()
        self.group.clear_pose_targets()
        return success

    def run_feeding_sequence(self):
        self.get_logger().info("Moving to 'home' position.")
        self.group.set_named_target("home")
        self.group.go(wait=True)
        
        self.get_logger().info("Simulating scooping action...")
        self.create_timer(2.0, lambda: None) # 模拟延时

        try:
            # ROS 2的变化: lookup_transform的调用方式
            trans = self.tf_buffer.lookup_transform('base_link', 'mouth_target', rclpy.time.Time(), timeout=Duration(seconds=4.0))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().error(f"TF lookup failed: {e}. Aborting feeding attempt.")
            return
            
        mouth_pose = Pose()
        mouth_pose.position.x = trans.transform.translation.x
        mouth_pose.position.y = trans.transform.translation.y
        mouth_pose.position.z = trans.transform.translation.z
        
        mouth_pose.orientation.x = 0.0
        mouth_pose.orientation.y = 0.707
        mouth_pose.orientation.z = 0.0
        mouth_pose.orientation.w = 0.707

        self.get_logger().info("Found mouth target. Moving to feed.")
        self.move_to_pose(mouth_pose)
        
        self.create_timer(3.0, lambda: None) # 模拟喂食停留

        self.get_logger().info("Returning to 'home' position.")
        self.group.set_named_target("home")
        self.group.go(wait=True)
        self.get_logger().info("Sequence finished.")


def main(args=None):
    # ROS 2的变化: 初始化
    rclpy.init(args=args)
    moveit_commander.roscpp_initialize(sys.argv)

    # 创建节点
    controller_node = FeedingControllerNode()

    # 单独的线程来运行spinning，避免阻塞
    import threading
    spin_thread = threading.Thread(target=rclpy.spin, args=(controller_node,))
    spin_thread.start()

    # 等待用户输入来开始
    input("============ Press `Enter` to start the feeding sequence ============")
    controller_node.run_feeding_sequence()
    
    # 清理
    controller_node.destroy_node()
    rclpy.shutdown()
    spin_thread.join()


if __name__ == '__main__':
    main()