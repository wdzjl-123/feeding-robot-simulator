import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from builtin_interfaces.msg import Duration
from moveit.planning import MoveItPy

class MotionNode(Node):
    def __init__(self):
        super().__init__('motion_node')
        self.mover = MoveItPy(node_name='moveit_py')
        self.arm = self.mover.get_planning_component('manipulator')  # 依据你的 MoveIt 配置命名
        self.sub = self.create_subscription(PoseStamped, 'feeder/target_pose', self.on_goal, 10)

    def on_goal(self, goal: PoseStamped):
        self.arm.set_goal_state(pose_stamped_msg=goal, pose_link='tool_flange')
        plan = self.arm.plan()
        if plan and len(plan.trajectory) > 0:
            result = self.arm.execute()
            self.get_logger().info('Executed feeding segment')
        else:
            self.get_logger().warn('Planning failed')

def main():
    rclpy.init()
    node = MotionNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
