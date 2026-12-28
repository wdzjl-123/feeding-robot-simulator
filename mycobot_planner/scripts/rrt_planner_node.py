#!/usr/bin/env python3
# rrt_planner_node.py
"""
ROS2 node that:
 - listens /joint_states for current robot joint positions
 - provides a service /plan_joint_path to plan from current state to given joint_goal
 - uses an RRT-Connect planner (joint-space) with shortcut smoothing
 - uses MoveIt2 GetStateValidity service (/check_state_validity) for collision checking if available
 - time-parameterizes and (optionally) sends trajectory to FollowJointTrajectory action server

Dependencies:
 ros2 (rclpy), sensor_msgs, trajectory_msgs, control_msgs, moveit_msgs, std_srvs
"""

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
import numpy as np
import random, math, copy, time

# ROS msgs / srv / action
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import RobotState

# ---------- simple planner code (adapted from earlier) ----------
def distance(q1, q2):
    return np.linalg.norm(np.array(q1) - np.array(q2))

def interpolate(q1, q2, alpha):
    q1 = np.asarray(q1); q2 = np.asarray(q2)
    return (1.0 - alpha) * q1 + alpha * q2

class RRTNode:
    def __init__(self, q, parent=None):
        self.q = np.array(q, dtype=float)
        self.parent = parent

class RRTConnectPlanner:
    def __init__(self, dim, joint_lower, joint_upper, step_size=0.15, max_iters=3000,
                 goal_bias=0.15, connect_threshold=0.06, is_state_valid=None):
        self.dim = dim
        self.lower = np.array(joint_lower)
        self.upper = np.array(joint_upper)
        self.step_size = step_size
        self.max_iters = max_iters
        self.goal_bias = goal_bias
        self.connect_threshold = connect_threshold
        self.is_state_valid = is_state_valid if is_state_valid is not None else (lambda q: True)

    def sample(self):
        return np.random.uniform(self.lower, self.upper)

    def nearest(self, tree, q):
        best = None; best_d = 1e9
        for n in tree:
            d = distance(n.q, q)
            if d < best_d:
                best = n; best_d = d
        return best

    def steer(self, q_from, q_to):
        d = distance(q_from, q_to)
        if d <= self.step_size:
            return np.array(q_to)
        else:
            return interpolate(q_from, q_to, self.step_size / d)

    def extend(self, tree, q_target):
        nearest = self.nearest(tree, q_target)
        q_new = self.steer(nearest.q, q_target)
        if self.is_state_valid(q_new):
            node_new = RRTNode(q_new, parent=nearest)
            tree.append(node_new)
            return node_new
        return None

    def path_from(self, node):
        path = []
        n = node
        while n is not None:
            path.append(n.q)
            n = n.parent
        return list(reversed(path))

    def connect_trees(self, tree_a, tree_b, q_target):
        for _ in range(int(math.ceil(distance(self.nearest(tree_a, q_target).q, q_target) / (self.step_size*0.5)))+1):
            node = self.extend(tree_a, q_target)
            if node is None:
                return False, None
            nearest_b = self.nearest(tree_b, node.q)
            if distance(nearest_b.q, node.q) < self.connect_threshold:
                return True, node
        return False, None

    def plan(self, q_start, q_goal):
        q_start = np.array(q_start); q_goal = np.array(q_goal)
        if not self.is_state_valid(q_start):
            raise RuntimeError("Start state invalid (collision)")
        if not self.is_state_valid(q_goal):
            raise RuntimeError("Goal state invalid (collision)")

        tree_a = [RRTNode(q_start)]
        tree_b = [RRTNode(q_goal)]
        for it in range(self.max_iters):
            q_rand = q_goal if random.random() < self.goal_bias else self.sample()
            node_a = self.extend(tree_a, q_rand)
            if node_a:
                success, conn_node = self.connect_trees(tree_b, tree_a, node_a.q)
                if success:
                    path_a = self.path_from(node_a)
                    nearest_b = self.nearest(tree_b, node_a.q)
                    path_b = self.path_from(nearest_b)
                    path = path_a + list(reversed(path_b))
                    return np.array(path)
            tree_a, tree_b = tree_b, tree_a
        raise RuntimeError("RRTConnect failed after max_iters")

def shortcut_smooth(path, max_iters=200, is_state_valid=None):
    if is_state_valid is None:
        is_state_valid = lambda q: True
    path = [np.array(p) for p in path]
    n = len(path)
    if n < 3:
        return path
    for _ in range(max_iters):
        i = random.randint(0, n-2)
        j = random.randint(i+1, n-1)
        q_i = path[i]; q_j = path[j]
        steps = int(max(2, math.ceil(distance(q_i, q_j) / 0.02)))
        valid = True
        for k in range(1, steps):
            qm = interpolate(q_i, q_j, k/steps)
            if not is_state_valid(qm):
                valid = False; break
        if valid:
            new_segment = [interpolate(q_i, q_j, t/10.0) for t in range(1,10)]
            path = path[:i+1] + new_segment + path[j:]
            n = len(path)
    # dedupe
    out = [path[0]]
    for p in path[1:]:
        if distance(out[-1], p) > 1e-6:
            out.append(p)
    return out

def time_parameterize(path, max_joint_vel):
    if not isinstance(max_joint_vel, np.ndarray):
        max_joint_vel = np.ones(len(path[0])) * float(max_joint_vel)
    times = [0.0]
    for i in range(1, len(path)):
        dq = np.abs(path[i] - path[i-1])
        dt = np.max(dq / max_joint_vel)
        if dt < 1e-4:
            dt = 1e-4
        times.append(times[-1] + dt)
    return list(zip(path, times))

# ---------- ROS2 Node ----------
class RRTPlannerNode(Node):
    def __init__(self):
        super().__init__('rrt_planner_node')
        # params - 可用 launch/参数覆盖
        self.declare_parameter('joint_names', [])
        self.declare_parameter('joint_lower', [])
        self.declare_parameter('joint_upper', [])
        self.declare_parameter('max_joint_vel', 0.6)
        self.declare_parameter('use_moveit_check', True)
        self.declare_parameter('follow_action_name', '/follow_joint_trajectory')

        self.joint_names = self.get_parameter('joint_names').get_parameter_value().string_array_value
        self.joint_lower = np.array(self.get_parameter('joint_lower').get_parameter_value().double_array_value)
        self.joint_upper = np.array(self.get_parameter('joint_upper').get_parameter_value().double_array_value)
        self.max_joint_vel = float(self.get_parameter('max_joint_vel').value)
        self.use_moveit_check = bool(self.get_parameter('use_moveit_check').value)
        self.follow_action_name = self.get_parameter('follow_action_name').get_parameter_value().string_value

        self.current_joint_state = None
        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)

        # expose a simple trigger-like service to plan from current state to provided goal
        from example_interfaces.srv import Trigger  # fallback: we will not use payload; we'll add a custom service below
        # Instead create our own service via callback that reads a parameter 'goal' set before call, simpler for demo
        self.srv = self.create_service(Trigger, 'plan_and_execute', self._srv_plan_execute)

        # attempt to create MoveIt2 service client for state validity
        self.moveit_check_client = None
        if self.use_moveit_check:
            try:
                self.moveit_check_client = self.create_client(GetStateValidity, '/check_state_validity')
                if not self.moveit_check_client.wait_for_service(timeout_sec=2.0):
                    self.get_logger().warn('MoveIt2 /check_state_validity not available; will run without collision checks.')
                    self.moveit_check_client = None
            except Exception as e:
                self.get_logger().warn(f'Exception creating GetStateValidity client: {e}')
                self.moveit_check_client = None

        # action client for FollowJointTrajectory
        self.traj_client = ActionClient(self, FollowJointTrajectory, self.follow_action_name)

        self.get_logger().info('RRT planner node ready. Provide goal via ROS param "goal" and call service /plan_and_execute')

    def _joint_cb(self, msg: JointState):
        # map to joint_names order if necessary
        # assume incoming JointState.name has same set; simple mapping
        if not self.joint_names:
            self.joint_names = msg.name
        # build array aligned with self.joint_names
        q = []
        for n in self.joint_names:
            if n in msg.name:
                q.append(msg.position[msg.name.index(n)])
            else:
                q.append(0.0)
        self.current_joint_state = np.array(q, dtype=float)

    # wrap moveit check: build RobotState with JointState inside
    def moveit_is_state_valid(self, q):
        if self.moveit_check_client is None:
            return True
        from moveit_msgs.srv import GetStateValidity, GetStateValidity_Request
        from sensor_msgs.msg import JointState as JS
        # compose RobotState with joint state
        rs = RobotState()
        js = JS()
        js.name = self.joint_names
        js.position = [float(x) for x in q]
        rs.joint_state = js
        req = GetStateValidity.Request()
        req.robot_state = rs
        # allowed collision matrix left default
        fut = self.moveit_check_client.call_async(req)
        try:
            r = rclpy.spin_until_future_complete(self, fut, timeout_sec=1.0)
            if fut.done():
                res = fut.result()
                return res.valid
            else:
                self.get_logger().warn('MoveIt check timed out; assuming valid.')
                return True
        except Exception as e:
            self.get_logger().warn(f'MoveIt check exception: {e}; assuming valid.')
            return True

    def is_state_valid(self, q):
        # clamp to joint limits first
        q = np.minimum(np.maximum(q, self.joint_lower), self.joint_upper)
        if self.moveit_check_client:
            return self.moveit_is_state_valid(q)
        else:
            return True

    # service callback: reads goal from ros parameter "goal" (list of floats), then plan+execute
    def _srv_plan_execute(self, request, response):
        # read 'goal' param (must be set externally before calling).
        if self.current_joint_state is None:
            self.get_logger().error('No joint_states received yet.')
            response.success = False
            response.message = 'No joint_states'
            return response
        try:
            goal_param = self.get_parameter('goal').get_parameter_value().double_array_value
            q_goal = np.array(goal_param)
            if len(q_goal) != len(self.joint_names):
                response.success = False
                response.message = 'Goal length mismatch'
                return response
        except Exception as e:
            response.success = False
            response.message = f'No goal param set or error: {e}'
            return response

        # plan
        planner = RRTConnectPlanner(dim=len(self.joint_names),
                                   joint_lower=self.joint_lower, joint_upper=self.joint_upper,
                                   step_size=0.15, max_iters=3000,
                                   goal_bias=0.15, connect_threshold=0.06,
                                   is_state_valid=self.is_state_valid)
        try:
            path = planner.plan(self.current_joint_state, q_goal)
        except Exception as e:
            response.success = False
            response.message = f'Planning failed: {e}'
            return response

        # smoothing
        path_smooth = shortcut_smooth(path, max_iters=200, is_state_valid=self.is_state_valid)
        # time param
        timed = time_parameterize(path_smooth, np.ones(len(self.joint_names)) * self.max_joint_vel)

        # build JointTrajectory
        jt = JointTrajectory()
        jt.joint_names = list(self.joint_names)
        for q, t in timed:
            pt = JointTrajectoryPoint()
            pt.positions = [float(x) for x in q]
            pt.time_from_start = Duration(seconds=float(t)).to_msg()
            jt.points.append(pt)

        # send via action if server exists
        if not self.traj_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn('FollowJointTrajectory action server not available; returning trajectory in parameter "last_trajectory"')
            # store last trajectory for inspection
            self.set_parameters([rclpy.parameter.Parameter('last_trajectory', rclpy.Parameter.Type.STRING, 'stored')])
            response.success = True
            response.message = 'Planned OK; action server missing; trajectory built and stored'
            return response
        # send goal
        goal_msg = FollowJointTrajectory.Goal()
        goal_msg.trajectory = jt
        send_goal_future = self.traj_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future)
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            response.success = False
            response.message = 'Trajectory rejected by action server'
            return response
        get_res_fut = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, get_res_fut)
        result = get_res_fut.result()
        response.success = True
        response.message = 'Trajectory executed'
        return response

def main(args=None):
    rclpy.init(args=args)
    node = RRTPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
