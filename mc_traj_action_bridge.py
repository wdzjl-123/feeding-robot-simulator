import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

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


class McTrajActionBridge(Node):
    def __init__(self):
        super().__init__('mc_traj_bridge')
        self.pub = self.create_publisher(JointTrajectory, '/joint_trajectory', 10)
        self.server = ActionServer(
            self,
            FollowJointTrajectory,
            '/follow_joint_trajectory',
            execute_callback=self.execute_cb,
            goal_callback=self.goal_cb,
            cancel_callback=self.cancel_cb,
            handle_accepted_callback=None,
        )
        self.get_logger().info('McTrajActionBridge started: /follow_joint_trajectory -> /joint_trajectory')

    def goal_cb(self, goal_request: FollowJointTrajectory.Goal):
        names = list(goal_request.trajectory.joint_names)
        if len(names) == len(JOINT_NAMES) and set(names) == set(JOINT_NAMES):
            self.get_logger().info(f'Goal ACCEPT: joints={names}')
            return GoalResponse.ACCEPT
        self.get_logger().warn(f'Goal REJECT: unexpected joint set: {names}')
        return GoalResponse.REJECT

    def cancel_cb(self, goal_handle):
        # 仅转发，不跟踪执行，取消直接接受（上层可据此停止继续发送）
        self.get_logger().info('Cancel request accepted')
        return CancelResponse.ACCEPT

    async def execute_cb(self, goal_handle):
        req = goal_handle.request
        src_names = list(req.trajectory.joint_names)

        traj = JointTrajectory()
        traj.header = req.trajectory.header
        traj.joint_names = JOINT_NAMES

        for pt in req.trajectory.points:
            new_pt = JointTrajectoryPoint()
            # 按名字重排（vel/acc/effort 如存在也一起重排）
            new_pt.positions = reorder_positions(src_names, list(pt.positions)) if pt.positions else []
            new_pt.velocities = reorder_positions(src_names, list(pt.velocities)) if pt.velocities else []
            new_pt.accelerations = reorder_positions(src_names, list(pt.accelerations)) if pt.accelerations else []
            new_pt.effort = reorder_positions(src_names, list(pt.effort)) if pt.effort else []
            new_pt.time_from_start = pt.time_from_start
            traj.points.append(new_pt)

        # 发布到执行器订阅的话题
        self.pub.publish(traj)
        self.get_logger().info(f'Forwarded trajectory: {len(traj.points)} points')

        # 立即返回成功（桥不阻塞等待真实执行）
        goal_handle.succeed()
        result = FollowJointTrajectory.Result()
        # 某些发行版包含 error_code / error_string 字段，这里尽量兼容
        if hasattr(result, 'error_code'):
            result.error_code = 0
        if hasattr(result, 'error_string'):
            result.error_string = ''
        return result


def main():
    rclpy.init()
    node = McTrajActionBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()