#!/usr/bin/env python3
"""
joint_planner_controller.py

功能:
 - Joint-space RRT-Connect planner (无碰撞或用户可插入碰撞检测)
 - Shortcut smoothing
 - Time-parameterization (依据关节速度限制)
 - 将轨迹发送到 ROS2 控制 action: control_msgs/FollowJointTrajectory
 - 如果没有真实控制器，提供基于 PD 的简单仿真跟踪器

用法示例:
  ros2 run <your_package> joint_planner_controller.py
或
  python3 joint_planner_controller.py --test

注意:
 - 需要 ROS2 (rclpy) 环境 时，执行发送动作部分会启用 rclpy。
 - 若只想测试 planner，可运行 --test 模式（纯 Python，不依赖 rclpy）。
"""

import math
import time
import argparse
import random
import copy
import numpy as np

# -------------------------
# Planner utilities
# -------------------------
def distance(q1, q2):
    q1 = np.asarray(q1); q2 = np.asarray(q2)
    return np.linalg.norm(q1 - q2)

def interpolate(q1, q2, alpha):
    q1 = np.asarray(q1); q2 = np.asarray(q2)
    return (1.0 - alpha) * q1 + alpha * q2

# Small helper: clamp within limits
def clamp(q, lower, upper):
    q = np.asarray(q)
    return np.minimum(np.maximum(q, lower), upper)

# -------------------------
# RRT-Connect in joint space
# -------------------------
class RRTNode:
    def __init__(self, q, parent=None):
        self.q = np.array(q, dtype=float)
        self.parent = parent

class RRTConnectPlanner:
    def __init__(self, dim, joint_lower, joint_upper, step_size=0.2, max_iters=5000,
                 goal_bias=0.1, connect_threshold=0.05, is_state_valid=None):
        """
        dim: degrees of freedom
        joint_lower/upper: arrays of limits (radians)
        step_size: incremental step in joint-space (Euclidean)
        is_state_valid: function(q)->True if collision-free. If None assumes always valid.
        """
        self.dim = dim
        self.lower = np.array(joint_lower)
        self.upper = np.array(joint_upper)
        self.step_size = step_size
        self.max_iters = max_iters
        self.goal_bias = goal_bias
        self.connect_threshold = connect_threshold
        self.is_state_valid = (is_state_valid if is_state_valid is not None else (lambda q: True))

    def sample(self):
        return np.random.uniform(self.lower, self.upper)

    def nearest(self, tree, q):
        best = None
        best_d = 1e9
        for n in tree:
            d = distance(n.q, q)
            if d < best_d:
                best = n
                best_d = d
        return best

    def steer(self, q_from, q_to):
        d = distance(q_from, q_to)
        if d <= self.step_size:
            return np.array(q_to)
        else:
            return interpolate(q_from, q_to, self.step_size / d)

    def path_from(self, node):
        path = []
        n = node
        while n is not None:
            path.append(n.q)
            n = n.parent
        return list(reversed(path))

    def extend(self, tree, q_target):
        nearest = self.nearest(tree, q_target)
        q_new = self.steer(nearest.q, q_target)
        if self.is_state_valid(q_new):
            node_new = RRTNode(q_new, parent=nearest)
            tree.append(node_new)
            return node_new
        return None

    def connect_trees(self, tree_a, tree_b, q_target):
        # Try to extend tree_a towards q_target repeatedly until cannot
        max_steps = int(math.ceil(distance(self.nearest(tree_a, q_target).q, q_target) / (self.step_size*0.5))) + 1
        for _ in range(max_steps):
            node = self.extend(tree_a, q_target)
            if node is None:
                return False, None
            # check if closest in other tree within threshold
            nearest_b = self.nearest(tree_b, node.q)
            if distance(nearest_b.q, node.q) < self.connect_threshold:
                return True, node
        return False, None

    def plan(self, q_start, q_goal):
        q_start = np.array(q_start); q_goal = np.array(q_goal)
        if not self.is_state_valid(q_start):
            raise RuntimeError("Start state invalid")
        if not self.is_state_valid(q_goal):
            raise RuntimeError("Goal state invalid")

        tree_a = [RRTNode(q_start)]
        tree_b = [RRTNode(q_goal)]
        for it in range(self.max_iters):
            # sample with goal bias
            if random.random() < self.goal_bias:
                q_rand = q_goal
            else:
                q_rand = self.sample()

            # extend tree A towards q_rand, then try to connect B to new node
            node_a = self.extend(tree_a, q_rand)
            if node_a:
                success, conn_node = self.connect_trees(tree_b, tree_a, node_a.q)
                if success:
                    # build path: tree_a start->node_a, then tree_b from conn to goal
                    path_a = self.path_from(node_a)
                    # find corresponding node in tree_b nearest to node_a.q
                    nearest_b = self.nearest(tree_b, node_a.q)
                    path_b = self.path_from(nearest_b)
                    path = path_a + list(reversed(path_b))
                    return np.array(path)
            # swap roles
            tree_a, tree_b = tree_b, tree_a
        raise RuntimeError("RRTConnect failed after max_iters")

# -------------------------
# Shortcut smoothing
# -------------------------
def shortcut_smooth(path, max_iters=100, is_state_valid=None):
    """
    path: list of joint configurations (numpy arrays)
    Attempt to replace two vertices by straight interpolation if valid
    """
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
        # check straight-line interpolation validity
        valid = True
        steps = int(max(2, math.ceil(distance(q_i, q_j) / 0.02)))
        for k in range(1, steps):
            alpha = k / steps
            q_mid = interpolate(q_i, q_j, alpha)
            if not is_state_valid(q_mid):
                valid = False
                break
        if valid:
            # replace segment
            new_path = path[:i+1] + [interpolate(q_i, q_j, t/10.0) for t in range(1,10)] + path[j:]
            path = new_path
            n = len(path)
    # remove near-duplicates
    out = [path[0]]
    for p in path[1:]:
        if distance(out[-1], p) > 1e-4:
            out.append(p)
    return out

# -------------------------
# Time parameterization (simple velocity-limited)
# -------------------------
def time_parameterize(path, max_joint_vel):
    """
    path: list/array of joint vectors
    max_joint_vel: per-joint max velocity (rad/s) array or scalar
    returns: list of (q, time_from_start)
    """
    if not isinstance(max_joint_vel, np.ndarray):
        max_joint_vel = np.ones(len(path[0])) * float(max_joint_vel)
    times = [0.0]
    for i in range(1, len(path)):
        dq = np.abs(path[i] - path[i-1])
        dt = np.max(dq / max_joint_vel)
        if dt < 1e-4:
            dt = 1e-4
        times.append(times[-1] + dt)
    result = list(zip(path, times))
    return result

# -------------------------
# ROS2 action client wrapper (FollowJointTrajectory)
# -------------------------
# Only import rclpy and ROS msgs if available/needed
try:
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from control_msgs.action import FollowJointTrajectory
    ROS2_AVAILABLE = True
except Exception:
    ROS2_AVAILABLE = False

class TrajectoryActionClient(Node if ROS2_AVAILABLE else object):
    def __init__(self, node_name='traj_client', action_name='/follow_joint_trajectory'):
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS2 (rclpy) not available in this Python environment.")
        super().__init__(node_name=node_name)
        self._client = ActionClient(self, FollowJointTrajectory, action_name)

    def send_trajectory(self, joint_names, timed_points, wait_for_result=True):
        """
        joint_names: list of joint names
        timed_points: list of (q_array, time_from_start) where q_array shape = (n_joints,)
        """
        goal_msg = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = joint_names
        for q, t in timed_points:
            pt = JointTrajectoryPoint()
            pt.positions = [float(x) for x in q]
            pt.time_from_start = rclpy.duration.Duration(seconds=float(t)).to_msg()
            traj.points.append(pt)
        goal_msg.trajectory = traj

        # wait for action server
        if not self._client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("FollowJointTrajectory action server not available.")
            return None

        send_goal_future = self._client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future)
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Goal rejected")
            return None
        get_result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, get_result_future)
        result = get_result_future.result()
        self.get_logger().info("Trajectory execution finished")
        return result

# -------------------------
# Simple PD tracker (offline simulation of following)
# -------------------------
class PDTracker:
    def __init__(self, Kp=100.0, Kd=2.0, dt=0.01):
        self.Kp = Kp
        self.Kd = Kd
        self.dt = dt

    def track(self, joint_names, timed_points, q0=None):
        """
        Simulate following the timed trajectory with PD control and log actual trajectory.
        timed_points: list of (q, t)
        returns: list of (time, q_actual)
        """
        if q0 is None:
            q = np.array(timed_points[0][0], dtype=float)
        else:
            q = np.array(q0, dtype=float)
        qd_prev = np.zeros_like(q)
        result = []
        t_end = timed_points[-1][1]
        t = 0.0
        idx_next = 1
        dt = self.dt
        while t <= t_end + 1e-6:
            # compute desired q at time t via linear interpolation between timed_points
            while idx_next < len(timed_points) and t > timed_points[idx_next][1]:
                idx_next += 1
            if idx_next >= len(timed_points):
                q_des = timed_points[-1][0]
                qd_des = np.zeros_like(q_des)
            else:
                q1, t1 = timed_points[idx_next-1]
                q2, t2 = timed_points[idx_next]
                if t2 - t1 < 1e-8:
                    alpha = 0.0
                else:
                    alpha = (t - t1) / (t2 - t1)
                q_des = interpolate(q1, q2, alpha)
                qd_des = (q2 - q1) / max(1e-8, (t2 - t1))

            # PD control on position (simple)
            e = q_des - q
            de = qd_des - qd_prev
            # acceleration-like command (not torque)
            u = self.Kp * e + self.Kd * de
            # integrate as simple velocity update
            qd_prev = u * dt
            q = q + qd_prev * dt

            result.append((t, q.copy()))
            t += dt
        return result

# -------------------------
# High-level helper: plan + smooth + timeparam + send
# -------------------------
def plan_and_execute(q_start, q_goal, joint_lower, joint_upper, joint_names,
                     max_joint_vel=0.5, use_ros=True, is_state_valid=None):
    planner = RRTConnectPlanner(
        dim=len(q_start),
        joint_lower=joint_lower,
        joint_upper=joint_upper,
        step_size=0.15,
        max_iters=3000,
        goal_bias=0.15,
        connect_threshold=0.06,
        is_state_valid=(is_state_valid if is_state_valid is not None else (lambda q: True))
    )
    path = planner.plan(q_start, q_goal)
    path_smooth = shortcut_smooth(path, max_iters=200, is_state_valid=planner.is_state_valid)
    timed = time_parameterize(path_smooth, max_joint_vel)
    # convert to arrays
    timed_points = [(np.array(p), float(t)) for p, t in timed]
    if use_ros and ROS2_AVAILABLE:
        rclpy.init(args=None)
        client = TrajectoryActionClient()
        res = client.send_trajectory(joint_names, timed_points)
        client.destroy_node()
        rclpy.shutdown()
        return res
    else:
        # simulate with PD tracker
        pd = PDTracker(Kp=50.0, Kd=5.0, dt=0.01)
        sim = pd.track(joint_names, timed_points, q0=q_start)
        return sim

# -------------------------
# Standalone testing
# -------------------------
def test_demo():
    # Example: 6-DOF arm with simple joint limits (radians)
    n = 6
    joint_lower = np.array([-2.9, -1.8, -2.9, -3.0, -2.9, -3.0])
    joint_upper = np.array([ 2.9,  1.8,  2.9,  3.0,  2.9,  3.0])
    q_start = np.array([0.0, -0.6, 0.8, 0.0, 0.0, 0.0])
    q_goal  = np.array([0.5, -0.2, -0.6, 0.3, 0.2, -0.5])
    joint_names = [f'joint{i+1}' for i in range(n)]

    print("Planning from", q_start, "to", q_goal)
    sim = plan_and_execute(q_start, q_goal, joint_lower, joint_upper, joint_names,
                           max_joint_vel=0.6, use_ros=False)
    # sim is PD simulation log
    print("Simulation length:", len(sim))
    # Show a few samples
    for t, q in sim[:: max(1, len(sim)//10)]:
        print(f"t={t:.3f} q={q}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Run a standalone planner+sim test')
    args = parser.parse_args()
    if args.test:
        test_demo()
    else:
        print("Run with --test to run a self-contained demo (no ROS required).")
