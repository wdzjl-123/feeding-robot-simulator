
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState

try:
    from pymycobot.mycobot import MyCobot
except Exception:
    MyCobot = None

JOINT_NAMES = [
    'joint2_to_joint1',
    'joint3_to_joint2',
    'joint4_to_joint3',
    'joint5_to_joint4',
    'joint6_to_joint5',
    'joint6output_to_joint6',
]

def reorder_positions(src_names, src_list, target_names=JOINT_NAMES):
    idx = {n: i for i, n in enumerate(src_names)}
    return [src_list[idx[n]] for n in target_names]

class McTrajExec(Node):
    def __init__(self):
        super().__init__('mc_traj_exec')
        # 参数
        self.declare_parameter('port', '/dev/ttyAMA0')
        self.declare_parameter('baud', 1_000_000)
        self.declare_parameter('speed', 40)       # MyCobot 速度 0..100
        self.declare_parameter('lead_sec', 0.0)   # 提前量
        self.declare_parameter('state_rate', 20)  # JointState 发布频率 Hz

        port = self.get_parameter('port').get_parameter_value().string_value
        baud = self.get_parameter('baud').get_parameter_value().integer_value
        self.speed = int(self.get_parameter('speed').get_parameter_value().integer_value)
        self.lead_sec = float(self.get_parameter('lead_sec').get_parameter_value().double_value)
        self.state_rate = max(1, int(self.get_parameter('state_rate').get_parameter_value().integer_value))

        if MyCobot is None:
            self.get_logger().warn('pymycobot 未安装，/joint_states 将发布假数据，无法下发角度。')
            self.mc = None
        else:
            self.mc = MyCobot(port, baud)
            self.get_logger().info(f'MyCobot connected on {port} @ {baud}bps, speed={self.speed}')

        # 订阅轨迹 + 发布关节状态
        self.sub = self.create_subscription(JointTrajectory, '/joint_trajectory', self.cb, 10)
        self.js_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.js_timer = self.create_timer(1.0 / self.state_rate, self.publish_joint_state)
        self.last_positions = [0.0] * 6  # 即使读角失败也能持续发布
        self.get_logger().info('McTrajExec started: subscribing /joint_trajectory & publishing /joint_states')

    def now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def publish_joint_state(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = JOINT_NAMES
        try:
            if self.mc is not None:
                deg = self.mc.get_angles()  # [deg]*6
                if not deg or len(deg) != 6:
                    raise RuntimeError(f'get_angles invalid: {deg}')
                self.last_positions = [math.radians(d) for d in deg]
        except Exception as e:
            # 保持话题活跃：失败也发布上次值
            self.get_logger().warn(f'get_angles failed (publishing last known): {e}')
        js.position = list(self.last_positions)
        self.js_pub.publish(js)

    def cb(self, msg: JointTrajectory):
        if not msg.points:
            self.get_logger().warn('Received empty trajectory')
            return
        names = list(msg.joint_names)
        if set(names) != set(JOINT_NAMES):
            self.get_logger().error(f'Unexpected joint set: {names}')
            return

        start_wall = self.now_sec()
        self.get_logger().info(f'Execute {len(msg.points)} points')
        for pt in msg.points:
            t_target = start_wall + pt.time_from_start.sec + pt.time_from_start.nanosec / 1e9 - self.lead_sec
            while self.now_sec() < t_target:
                rclpy.spin_once(self, timeout_sec=0.002)

            pos = reorder_positions(names, list(pt.positions), JOINT_NAMES)
            deg = [math.degrees(x) for x in pos]
            if self.mc is not None:
                try:
                    self.mc.send_angles(deg, self.speed)
                except Exception as e:
                    self.get_logger().error(f'send_angles error: {e}')
            else:
                self.get_logger().info(f'[dry-run] send_angles {deg} speed={self.speed}')

        self.get_logger().info('Trajectory execution finished')

def main():
    rclpy.init()
    node = McTrajExec()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

