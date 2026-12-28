import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from moveit_msgs.srv import GetPositionIK

class MotionIK(Node):
    def __init__(self):
        super().__init__('motion_node_ik')
        self.sub = self.create_subscription(PoseStamped, 'feeder/target_pose', self.on_goal, 10)
        self.cli = self.create_client(GetPositionIK, 'compute_ik')
        self.joint_pub = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)
        self.joint_names = ['joint1','joint2','joint3','joint4','joint5','joint6']  # 按实际命名

    def on_goal(self, goal: PoseStamped):
        if not self.cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().error('compute_ik service not available')
            return
        req = GetPositionIK.Request()
        req.ik_request.group_name = 'manipulator'
        req.ik_request.pose_stamped = goal
        req.ik_request.timeout.sec = 1
        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        if not future.result() or future.result().error_code.val != 1:
            self.get_logger().warn('IK failed')
            return
        positions = list(future.result().solution.joint_state.position[:6])
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = positions
        pt.time_from_start.sec = 2
        traj.points.append(pt)
        self.joint_pub.publish(traj)
        self.get_logger().info('Sent trajectory via IK')


def main():
    rclpy.init()
    node = MotionIK()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
