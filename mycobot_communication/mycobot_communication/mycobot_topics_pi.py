#!/usr/bin/env python3
import time
import os
import sys
import signal
import threading
import math  # Import math for conversion

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy # Import QoS classes

from sensor_msgs.msg import JointState
from mycobot_interfaces.msg import (
    MycobotAngles,
    MycobotCoords,
    MycobotSetAngles,
    MycobotSetCoords,
    MycobotGripperStatus,
    MycobotPumpStatus,
)

import pymycobot
from packaging import version

MAX_REQUIRE_VERSION = '3.5.3'
current_verison = pymycobot.__version__
if version.parse(current_verison) > version.parse(MAX_REQUIRE_VERSION):
    raise RuntimeError(f'The version of pymycobot library must be less than {MAX_REQUIRE_VERSION}.')
else:
    from pymycobot import MyCobotSocket

class Watcher:
    def __init__(self):
        self.child = os.fork()
        if self.child == 0: return
        else: self.watch()
    def watch(self):
        try: os.wait()
        except KeyboardInterrupt: self.kill()
        sys.exit()
    def kill(self):
        try: os.kill(self.child, signal.SIGKILL)
        except OSError: pass

class MycobotTopics(Node):
    def __init__(self):
        super().__init__("mycobot_topics_pi")
        self.get_logger().info("start ...")
        self.declare_parameter('port', '192.168.31.183')
        self.declare_parameter('baud', 9000)
        self.declare_parameter('joint_names', ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'])
        ip_address = self.get_parameter("port").get_parameter_value().string_value
        tcp_port = self.get_parameter("baud").get_parameter_value().integer_value
        self.joint_names = self.get_parameter('joint_names').get_parameter_value().string_array_value
        self.get_logger().info(f"Connecting to MyCobot Pi at: {ip_address}:{tcp_port}")
        try:
            self.mc = MyCobotSocket(ip_address, tcp_port)
            self.get_logger().info("Robot connected.")
        except Exception as e:
            self.get_logger().error(f"Failed to connect to robot: {e}")
            self.mc = None
            return
        self.lock = threading.Lock()

        # Create a QoS profile with Transient Local durability
        qos_profile = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.joint_states_pub = self.create_publisher(JointState, "/joint_states", qos_profile=qos_profile)

    def start(self):
        if self.mc:
            pa = threading.Thread(target=self.pub_real_angles)
            pa.daemon = True
            pa.start()
            pa.join()

    def pub_real_angles(self):
        js = JointState()
        js.name = self.joint_names
        while rclpy.ok():
            self.lock.acquire()
            self.get_logger().info("Requesting angles from robot...")
            # Use get_angles() which returns degrees
            angles_deg = self.mc.get_angles()
            self.lock.release()
            self.get_logger().info(f"Received angles (degrees): {angles_deg}")

            if angles_deg:
                try:
                    # Convert degrees to radians for ROS standard
                    angles_rad = [angle * math.pi / 180.0 for angle in angles_deg]

                    js.header.stamp = self.get_clock().now().to_msg()
                    js.position = angles_rad # Use the converted values
                    self.joint_states_pub.publish(js)
                    self.get_logger().info(f"Published joint states (radians): {angles_rad}")
                except Exception as e:
                    self.get_logger().error(f"Error publishing joint states: {e}")
            else:
                self.get_logger().warn("Received no valid angle data from robot.")
            time.sleep(1)

def main(args=None):
    rclpy.init(args=args)
    Watcher()
    mc_topics = MycobotTopics()
    if not hasattr(mc_topics, 'mc') or mc_topics.mc is None:
        print("Exiting due to connection failure.")
        rclpy.shutdown()
        return
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(mc_topics)
    publisher_thread = threading.Thread(target=mc_topics.start)
    publisher_thread.daemon = True
    publisher_thread.start()
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        mc_topics.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
