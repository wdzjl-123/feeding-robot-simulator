import math
import rclpy
from rclpy.node import Node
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


class McJointStatePub(Node):
    def __init__(self):
        super().__init__('mc_joint_state_pub')
        self.declare_parameter('port', '/dev/ttyAMA0')
        self.declare_parameter('baud', 1_000_000)
        self.declare_parameter('rate', 20)  # Hz

        port = self.get_parameter('port').get_parameter_value().string_value
        baud = self.get_parameter('baud').get_parameter_value().integer_value
        rate = int(self.get_parameter('rate').get_parameter_value().integer_value)

        if MyCobot is None:
            self.get_logger().warn('pymycobot 未安装，发布将使用假数据（全 0）。')
            self.mc = None
        else:
            self.mc = MyCobot(port, baud)
            self.get_logger().info(f'MyCobot connected on {port} @ {baud}bps, rate={rate}Hz')

        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.timer = self.create_timer(1.0 / max(rate, 1), self.on_timer)

    def on_timer(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = JOINT_NAMES
        try:
            if self.mc is not None:
                deg = self.mc.get_angles()  # [deg]*6, 1..6 顺序
                if not deg or len(deg) != 6:
                    raise RuntimeError(f'get_angles invalid: {deg}')
                js.position = [math.radians(d) for d in deg]
            else:
                js.position = [0.0] * 6
        except Exception as e:
            self.get_logger().warn(f'get_angles failed: {e}')
            return
        self.pub.publish(js)


def main():
    rclpy.init()
    node = McJointStatePub()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()