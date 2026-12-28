#!/usr/bin/env python3
"""
Base controller for MoveIt's whole_body group (MonoPi demo).

MoveIt has no controller for the planar virtual_joint (map -> base_footprint), so whole_body
trajectories executed from RViz fail with "Unable to identify any set of controllers". With
trajectory_execution.control_multi_dof_joint_variables: true (config/move_group.yaml), MoveIt
sends the base part as joints virtual_joint/x, virtual_joint/y, virtual_joint/theta to the
FollowJointTrajectory action /base_controller/follow_joint_trajectory served here. The arm and lift
parts go to their own ros2_control controllers at the same time, as usual.

Tracking, as in whole_body_executor.py: reference pose (linear interpolation of the trajectory) plus
a feed-forward velocity and a proportional correction on the TF pose map -> base_footprint, rotated
into the base frame and published as TwistStamped on /cmd_vel (twist_mux input).
"""
import math
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TwistStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

JOINTS = ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"]


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BaseTrajectoryController(Node):
    def __init__(self):
        super().__init__("base_trajectory_controller")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self._map_frame = p("map_frame", "map")
        self._base_frame = p("base_frame", "base_footprint")
        self._kp_xy, self._kp_theta = p("kp_xy", 1.5), p("kp_theta", 1.5)
        self._max_speed, self._max_omega = p("max_speed", 0.3), p("max_omega", 0.8)
        self._goal_tol_xy, self._goal_tol_theta = p("goal_tolerance_xy", 0.03), p("goal_tolerance_theta", 0.05)
        self._settle_time = p("settle_time", 3.0)
        self._max_tf_age = p("max_tf_age", 0.0)   # s; older poses stop the base (0: not checked)
        # command slew limits (base frame): no velocity steps, also not when stopping
        self._max_accel, self._max_alpha = p("max_accel", 0.3), p("max_alpha", 0.6)
        self._cmd = [0.0, 0.0, 0.0]
        self._last_t = None
        self._tf = Buffer()
        TransformListener(self._tf, self)
        self._pub = self.create_publisher(TwistStamped, p("cmd_vel_topic", "/cmd_vel"), 10)
        self._lock = threading.Lock()
        self._active = None
        ActionServer(self, FollowJointTrajectory, "/base_controller/follow_joint_trajectory",
                     execute_callback=self._execute, goal_callback=self._on_goal,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT,
                     callback_group=ReentrantCallbackGroup())
        self.get_logger().info("base_controller: virtual_joint/{x,y,theta} -> /cmd_vel")

    def _on_goal(self, goal):
        names = list(goal.trajectory.joint_names)
        if not set(names) <= set(JOINTS) or not goal.trajectory.points:
            self.get_logger().error(f"rejecting goal with joints {names}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _pose(self):
        try:
            tf = self._tf.lookup_transform(self._map_frame, self._base_frame, Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if self._max_tf_age > 0.0 and age > self._max_tf_age:
            return None
        return [tf.transform.translation.x, tf.transform.translation.y, _yaw(tf.transform.rotation)]

    def _publish(self, vx, vy, wz):
        """Publishes the command with its change limited to max_accel / max_alpha per second."""
        now = time.monotonic()
        dt = 0.02 if self._last_t is None else min(max(now - self._last_t, 1e-3), 0.1)
        self._last_t = now
        limits = (self._max_accel * dt, self._max_accel * dt, self._max_alpha * dt)
        self._cmd = [c + max(-l, min(l, t - c)) for c, t, l in zip(self._cmd, (vx, vy, wz), limits)]
        vx, vy, wz = self._cmd
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._base_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = vx, vy, wz
        self._pub.publish(msg)

    def _ramp_down(self):
        """Brings the command to zero within the slew limits (no instant stop)."""
        for _ in range(200):
            if max(abs(c) for c in self._cmd) < 1e-3:
                break
            self._publish(0.0, 0.0, 0.0)
            time.sleep(0.02)
        self._publish(0.0, 0.0, 0.0)

    def _execute(self, goal_handle):
        traj = goal_handle.request.trajectory
        idx = {n: i for i, n in enumerate(traj.joint_names)}
        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in traj.points]
        pose0 = None
        while pose0 is None and rclpy.ok():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return FollowJointTrajectory.Result()
            pose0 = self._pose()
            time.sleep(0.05)
        # joints missing from the goal stay where the base is now
        pts = []
        for p in traj.points:
            pts.append([p.positions[idx[j]] if j in idx else pose0[k] for k, j in enumerate(JOINTS)])
        for k in range(1, len(pts)):          # unwrap theta
            pts[k][2] = pts[k - 1][2] + _wrap(pts[k][2] - pts[k - 1][2])

        def ref(t):
            if t <= times[0]:
                return pts[0]
            if t >= times[-1]:
                return pts[-1]
            hi = next(i for i, ti in enumerate(times) if ti >= t)
            a = (t - times[hi - 1]) / max(times[hi] - times[hi - 1], 1e-9)
            return [x0 + a * (x1 - x0) for x0, x1 in zip(pts[hi - 1], pts[hi])]

        clock = self.get_clock()
        start = clock.now()
        result = FollowJointTrajectory.Result()
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._ramp_down()
                goal_handle.canceled()
                return result
            t = (clock.now() - start).nanoseconds * 1e-9
            pose = self._pose()
            if pose is None:
                if self._max_tf_age > 0.0:       # pose lost while driving: stop, do not drive on blind
                    self._ramp_down()
                    self.get_logger().error(f"no fresh {self._map_frame} -> {self._base_frame}: base stopped")
                    result.error_code = FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
                    goal_handle.abort()
                    return result
                time.sleep(0.02)
                continue
            r = ref(t)
            h = 0.05
            ff = [(a - b) / (2 * h) for a, b in zip(ref(t + h), ref(t - h))] if t < times[-1] else [0.0] * 3
            vx = ff[0] + self._kp_xy * (r[0] - pose[0])
            vy = ff[1] + self._kp_xy * (r[1] - pose[1])
            wz = ff[2] + self._kp_theta * _wrap(r[2] - pose[2])
            s = math.hypot(vx, vy)
            if s > self._max_speed:
                vx, vy = vx * self._max_speed / s, vy * self._max_speed / s
            wz = max(-self._max_omega, min(self._max_omega, wz))
            c, sn = math.cos(pose[2]), math.sin(pose[2])
            self._publish(c * vx + sn * vy, -sn * vx + c * vy, wz)
            if t >= times[-1]:
                goal = pts[-1]
                err_xy = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
                err_th = abs(_wrap(goal[2] - pose[2]))
                if err_xy < self._goal_tol_xy and err_th < self._goal_tol_theta:
                    break
                if t > times[-1] + self._settle_time:
                    self._ramp_down()
                    self.get_logger().error(f"base did not settle: {err_xy:.3f} m, {err_th:.3f} rad")
                    result.error_code = FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED
                    goal_handle.abort()
                    return result
            time.sleep(0.02)
        self._ramp_down()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        goal_handle.succeed()
        return result


def main():
    rclpy.init()
    node = BaseTrajectoryController()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
