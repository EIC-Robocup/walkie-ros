#!/usr/bin/env python3
"""
Executes a whole_body MoveIt trajectory (base + lift + both arms) as one coordinated motion.

move_group plans the SRDF group whole_body (planar virtual joint map_frame -> base_frame, the lift
and both arms) but cannot execute it: no controller owns the virtual joint. This node takes the
planned RobotTrajectory (action <name>/execute_trajectory, moveit_msgs/action/ExecuteTrajectory)
and runs it on one trajectory clock:

  base:        the multi-DOF part (virtual joint x, y, theta in map_frame) is tracked in closed
               loop on TF map_frame -> base_frame: feed-forward velocity of the trajectory plus a
               proportional correction, rotated into the base frame and published as TwistStamped
               on cmd_vel_topic (twist_mux input "common", priority below Nav2, joystick, keyboard).
  lift + arms: each FollowJointTrajectory controller of moveit_controllers.yaml gets its joints
               of the trajectory, streamed on <controller>/joint_trajectory: every cycle, the
               point lookahead seconds ahead on the trajectory clock, due in lookahead seconds.

The clock slows down when the base falls behind its reference (position error from slow_error
to stop_error: from full speed down to a halt), so the arms wait for the base and the hands stay
on the planned path in the map frame. At the end the base settles on the final pose (within
goal_tolerance_xy / goal_tolerance_theta) and the joints on theirs (/joint_states within
goal_tolerance_joint), or the goal fails after settle_timeout.

The base command bypasses Nav2's velocity_smoother and collision_monitor (they would stop the
base next to the furniture it has to reach); collisions are MoveIt's: the plan is checked against
the planning scene (octomap and collision objects, e.g. the map obstacles full_body_ik adds).
"""
import math
import os
import threading
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import TwistStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def load_trajectory_controllers(path: str) -> dict:
    """{controller name: [joint names]} of the FollowJointTrajectory controllers in `path`."""
    with open(path) as f:
        config = yaml.safe_load(f)["moveit_simple_controller_manager"]
    return {name: list(config[name]["joints"]) for name in config["controller_names"]
            if config[name].get("type") == "FollowJointTrajectory"}


def _seconds(duration) -> float:
    return duration.sec + duration.nanosec * 1e-9


def _duration(seconds: float) -> Duration:
    return Duration(sec=int(seconds), nanosec=int(seconds % 1 * 1e9))


def _wrap(angle: float) -> float:
    return math.remainder(angle, math.tau)


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Trajectory:
    """Piecewise-linear samples of a RobotTrajectory: joint positions and the base pose (x, y, theta)."""

    def __init__(self, msg, virtual_joint: str):
        jt = msg.joint_trajectory
        self.joint_names = list(jt.joint_names)
        self.joint_times = [_seconds(p.time_from_start) for p in jt.points]
        self.joint_points = [list(p.positions) for p in jt.points]

        mdt = msg.multi_dof_joint_trajectory
        self.base_times, self.base_points = [], []
        if virtual_joint in mdt.joint_names:
            i = list(mdt.joint_names).index(virtual_joint)
            theta = None
            for p in mdt.points:
                tf = p.transforms[i]
                yaw = _yaw(tf.rotation)
                # unwrap, so interpolation never turns the long way round
                theta = yaw if theta is None else theta + _wrap(yaw - theta)
                self.base_times.append(_seconds(p.time_from_start))
                self.base_points.append([tf.translation.x, tf.translation.y, theta])
        self.duration = max(self.joint_times[-1:] + self.base_times[-1:] + [0.0])

    @staticmethod
    def _sample(times, points, t):
        if not points:
            return None
        if t <= times[0]:
            return list(points[0])
        if t >= times[-1]:
            return list(points[-1])
        hi = next(i for i, ti in enumerate(times) if ti >= t)
        t0, t1 = times[hi - 1], times[hi]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return [p0 + a * (p1 - p0) for p0, p1 in zip(points[hi - 1], points[hi])]

    def joints(self, t: float):
        values = self._sample(self.joint_times, self.joint_points, t)
        return None if values is None else dict(zip(self.joint_names, values))

    def base(self, t: float):
        return self._sample(self.base_times, self.base_points, t)


class WholeBodyExecutor(Node):
    def __init__(self):
        super().__init__("whole_body_executor")
        default_file = os.path.join(get_package_share_directory("openarm_bimanual_moveit_config"),
                                    "config", "moveit_controllers.yaml")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        controllers_file = p("controllers_file", default_file)
        self._map_frame = p("map_frame", "map")
        self._base_frame = p("base_frame", "base_footprint")
        self._virtual_joint = p("virtual_joint", "virtual_joint")
        cmd_vel_topic = p("cmd_vel_topic", "/cmd_vel")
        self._rate = p("rate", 50.0)                       # Hz
        self._lookahead = p("lookahead", 0.1)              # s
        self._kp_xy = p("kp_xy", 1.5)                      # 1/s
        self._kp_theta = p("kp_theta", 1.5)                # 1/s
        self._max_speed = p("max_speed", 0.5)              # m/s
        self._max_omega = p("max_omega", 1.0)              # rad/s
        self._slow_error = p("slow_error", 0.05)           # m: the clock starts slowing down
        self._stop_error = p("stop_error", 0.15)           # m: the clock stops
        self._tol_xy = p("goal_tolerance_xy", 0.02)        # m
        self._tol_theta = p("goal_tolerance_theta", 0.02)  # rad
        # the MuJoCo position controllers hold ~0.01 rad of steady-state error, more right after a move
        self._tol_joint = p("goal_tolerance_joint", 0.05)  # rad (m for the lift)
        self._settle_timeout = p("settle_timeout", 5.0)    # s, after the trajectory ends
        self._tf_timeout = p("tf_timeout", 1.0)            # s without the base pose: abort

        self._joint_state = {}                             # name -> position
        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._cmd_pub = self.create_publisher(TwistStamped, cmd_vel_topic, 10)
        self._controllers = load_trajectory_controllers(controllers_file)
        self._controller_pubs = {name: self.create_publisher(JointTrajectory, f"/{name}/joint_trajectory", 10)
                                 for name in self._controllers}
        self._busy = threading.Lock()
        self._server = ActionServer(
            self, ExecuteTrajectory, "~/execute_trajectory", self._execute,
            goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())
        self.get_logger().info(
            f"whole_body_executor: base {self._virtual_joint} -> {cmd_vel_topic} (TF {self._map_frame} -> "
            f"{self._base_frame}); joints -> " + ", ".join(f"/{n}/joint_trajectory" for n in self._controllers))

    def _on_joint_state(self, msg: JointState) -> None:
        self._joint_state.update(zip(msg.name, msg.position))

    # ---- action ----

    def _on_goal(self, goal) -> GoalResponse:
        if self._busy.locked():
            self.get_logger().warn("rejected: a whole-body trajectory is already running")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _execute(self, goal_handle):
        with self._busy:
            code, message = self._run(goal_handle, Trajectory(goal_handle.request.trajectory, self._virtual_joint))
        result = ExecuteTrajectory.Result()
        result.error_code.val = code
        result.error_code.message = message
        result.error_code.source = self.get_name()
        if code == MoveItErrorCodes.SUCCESS:
            goal_handle.succeed()
        elif code == MoveItErrorCodes.PREEMPTED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        if code == MoveItErrorCodes.SUCCESS:
            self.get_logger().info(message)
        else:
            self.get_logger().warn(message)
        return result

    def _run(self, goal_handle, traj: Trajectory):
        """Returns (MoveItErrorCodes value, message)."""
        period = 1.0 / self._rate
        t = 0.0                                  # trajectory clock [s]
        last = self.get_clock().now()
        last_pose_time = time.monotonic()
        end_time = None                          # sim time the trajectory clock reached its end
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._stop(traj, t)
                return MoveItErrorCodes.PREEMPTED, "whole-body trajectory canceled"

            now = self.get_clock().now()
            dt = max(0.0, (now - last).nanoseconds * 1e-9)
            last = now

            pose = self._base_pose()
            if pose is None and traj.base_points:
                self._publish_base(0.0, 0.0, 0.0)
                if time.monotonic() - last_pose_time > self._tf_timeout:
                    self._stop(traj, t)
                    return MoveItErrorCodes.CONTROL_FAILED, (
                        f"no TF {self._map_frame} -> {self._base_frame} for {self._tf_timeout:.1f} s")
                time.sleep(period)
                continue
            last_pose_time = time.monotonic()

            # time scaling: the arms wait while the base is behind its reference
            scale = 1.0
            if pose is not None and traj.base_points:
                ref = traj.base(t)
                error = math.hypot(ref[0] - pose[0], ref[1] - pose[1])
                scale = min(1.0, max(0.0, (self._stop_error - error) / (self._stop_error - self._slow_error)))
            t = min(traj.duration, t + dt * scale)

            self._send_joints(traj, min(traj.duration, t + self._lookahead * scale))
            if pose is not None and traj.base_points:
                self._track_base(traj, t, scale, pose)

            if t >= traj.duration:
                if end_time is None:
                    end_time = now
                base_error = self._base_error(traj, pose)
                joint_error, worst_joint = self._joint_error(traj)
                if (base_error is None or (base_error[0] <= self._tol_xy and base_error[1] <= self._tol_theta)) \
                        and joint_error <= self._tol_joint:
                    self._publish_base(0.0, 0.0, 0.0)
                    return MoveItErrorCodes.SUCCESS, f"whole-body trajectory done ({traj.duration:.1f} s planned)"
                if (now - end_time).nanoseconds * 1e-9 > self._settle_timeout:
                    self._publish_base(0.0, 0.0, 0.0)
                    base = ("" if base_error is None else
                            f"base {base_error[0] * 1000:.0f} mm, {math.degrees(base_error[1]):.1f} deg; ")
                    return MoveItErrorCodes.TIMED_OUT, (
                        f"not settled {self._settle_timeout:.1f} s after the trajectory: {base}"
                        f"{worst_joint} {joint_error:.3f} off")
            time.sleep(period)
        self._publish_base(0.0, 0.0, 0.0)
        return MoveItErrorCodes.FAILURE, "shut down"

    def _stop(self, traj: Trajectory, t: float) -> None:
        """Base to zero, arms held where the trajectory clock is."""
        self._publish_base(0.0, 0.0, 0.0)
        self._send_joints(traj, t)

    # ---- base ----

    def _base_pose(self):
        try:
            tf = self._tf.lookup_transform(self._map_frame, self._base_frame, Time())
        except TransformException:
            return None
        return [tf.transform.translation.x, tf.transform.translation.y, _yaw(tf.transform.rotation)]

    def _base_error(self, traj: Trajectory, pose):
        """(position error [m], heading error [rad]) to the final base pose, or None without a base."""
        if pose is None or not traj.base_points:
            return None
        goal = traj.base(traj.duration)
        return math.hypot(goal[0] - pose[0], goal[1] - pose[1]), abs(_wrap(goal[2] - pose[2]))

    def _joint_error(self, traj: Trajectory):
        """(largest |final position - /joint_states|, its joint) over the trajectory's joints (inf if missing)."""
        goal = traj.joints(traj.duration) or {}
        return max(((abs(v - self._joint_state[j]) if j in self._joint_state else math.inf, j)
                    for j, v in goal.items()), default=(0.0, ""))

    def _track_base(self, traj: Trajectory, t: float, scale: float, pose) -> None:
        ref = traj.base(t)
        # feed-forward: central difference of the reference, at the clock's current speed
        h = 0.05
        ahead, behind = traj.base(min(traj.duration, t + h)), traj.base(max(0.0, t - h))
        span = min(traj.duration, t + h) - max(0.0, t - h)
        ff = [(a - b) / span * scale if span > 0 else 0.0 for a, b in zip(ahead, behind)]

        vx = ff[0] + self._kp_xy * (ref[0] - pose[0])
        vy = ff[1] + self._kp_xy * (ref[1] - pose[1])
        wz = ff[2] + self._kp_theta * _wrap(ref[2] - pose[2])
        speed = math.hypot(vx, vy)
        if speed > self._max_speed:
            vx, vy = vx * self._max_speed / speed, vy * self._max_speed / speed
        wz = max(-self._max_omega, min(self._max_omega, wz))
        c, s = math.cos(pose[2]), math.sin(pose[2])
        self._publish_base(c * vx + s * vy, -s * vx + c * vy, wz)     # map -> base frame

    def _publish_base(self, vx: float, vy: float, wz: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._base_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = vx, vy, wz
        self._cmd_pub.publish(msg)

    # ---- lift + arms ----

    def _send_joints(self, traj: Trajectory, t: float) -> None:
        positions = traj.joints(t)
        if positions is None:
            return
        for controller, joints in self._controllers.items():
            if not all(j in positions for j in joints):
                continue
            self._controller_pubs[controller].publish(JointTrajectory(
                joint_names=joints,
                points=[JointTrajectoryPoint(positions=[positions[j] for j in joints],
                                             time_from_start=_duration(self._lookahead))]))


def main():
    rclpy.init()
    node = WholeBodyExecutor()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
