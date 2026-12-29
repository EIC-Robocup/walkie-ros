#!/usr/bin/env python3
"""
Lightweight compatibility bridge from legacy /lift/cmd and /lift/stop topics to
the ros2_control lift_controller (JointTrajectoryController).

No CAN bus access and no external Python venv required.
- /lift/cmd (std_msgs/Float64MultiArray): [pos_cm, vel_cm_s?, acc_cm_s2?]
  Clamps velocity to max_velocity_cm_s and sends a single-point trajectory
  to lift_controller/follow_joint_trajectory paced to reach pos_cm safely.
- /lift/stop (std_msgs/Empty): cancels the active goal (if any) and sends a
  short hold trajectory at the current measured lift_joint position.
"""

import math
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint


class LiftCmdBridgeNode(Node):

    def __init__(self):
        super().__init__('lift_cmd_bridge')

        self.declare_parameter('joint_name', 'lift_joint')
        self.declare_parameter('action_name', 'lift_controller/follow_joint_trajectory')
        self.declare_parameter('topic_position_commands', 'lift/cmd')
        self.declare_parameter('topic_stop', 'lift/stop')
        self.declare_parameter('lift_min_cm', 8.0)
        self.declare_parameter('lift_max_cm', 74.35)
        self.declare_parameter('max_velocity_cm_s', 3.0)
        self.declare_parameter('min_duration_s', 0.2)

        self.joint_name = self.get_parameter('joint_name').value
        self.action_name = self.get_parameter('action_name').value
        self.topic_pos_cmds = self.get_parameter('topic_position_commands').value
        self.topic_stop = self.get_parameter('topic_stop').value
        self.lift_min_cm = float(self.get_parameter('lift_min_cm').value)
        self.lift_max_cm = float(self.get_parameter('lift_max_cm').value)
        self.max_vel_cms = float(self.get_parameter('max_velocity_cm_s').value)
        self.min_duration_s = float(self.get_parameter('min_duration_s').value)

        self._current_pos_m = None
        self._active_goal_handle = None

        self._action_client = ActionClient(self, FollowJointTrajectory, self.action_name)
        self._js_sub = self.create_subscription(JointState, '/joint_states', self._js_cb, 10)
        self._cmd_sub = self.create_subscription(
            Float64MultiArray, self.topic_pos_cmds, self._cmd_cb, 10
        )
        self._stop_sub = self.create_subscription(Empty, self.topic_stop, self._stop_cb, 10)

        self.get_logger().info(
            f"Bridging '{self.topic_pos_cmds}' & '{self.topic_stop}' -> '{self.action_name}'"
        )

    def _js_cb(self, msg: JointState):
        try:
            idx = msg.name.index(self.joint_name)
        except ValueError:
            return
        if idx < len(msg.position) and math.isfinite(msg.position[idx]):
            self._current_pos_m = float(msg.position[idx])

    def _send_target(self, target_m: float, duration_s: float):
        if not self._action_client.server_is_ready():
            self.get_logger().warn(
                f"Action server '{self.action_name}' not ready — dropping lift command"
            )
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [self.joint_name]

        point = JointTrajectoryPoint()
        point.positions = [target_m]
        point.velocities = [0.0]
        sec = int(duration_s)
        nsec = int((duration_s - sec) * 1e9)
        point.time_from_start = Duration(sec=sec, nanosec=nsec)
        goal.trajectory.points = [point]

        future = self._action_client.send_goal_async(goal)
        future.add_done_callback(self._goal_response_cb)

    def _goal_response_cb(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f'Failed to send lift trajectory goal: {exc}')
            return
        if not handle.accepted:
            self.get_logger().warn('Lift trajectory goal rejected by lift_controller')
            return
        self._active_goal_handle = handle

    def _cmd_cb(self, msg: Float64MultiArray):
        data = list(msg.data)
        if not data:
            self.get_logger().warn('Empty lift/cmd array — ignoring')
            return

        pos_cm = float(data[0])
        if pos_cm < self.lift_min_cm or pos_cm > self.lift_max_cm:
            self.get_logger().error(
                f'pos {pos_cm:.2f}cm outside limits [{self.lift_min_cm:.2f}, {self.lift_max_cm:.2f}] — rejecting'
            )
            return

        vel_cms = abs(float(data[1])) if len(data) > 1 else self.max_vel_cms
        vel_cms = min(vel_cms, self.max_vel_cms)
        if vel_cms <= 0.0:
            self.get_logger().warn(f'vel {vel_cms} non-positive — ignoring')
            return

        target_m = pos_cm * 0.01
        if self._current_pos_m is not None:
            dist_cm = abs(target_m - self._current_pos_m) * 100.0
            duration_s = max(self.min_duration_s, dist_cm / vel_cms)
        else:
            duration_s = max(self.min_duration_s, self.lift_max_cm / vel_cms)

        self.get_logger().info(
            f'lift/cmd -> {pos_cm:.2f}cm @ {vel_cms:.2f}cm/s (duration {duration_s:.2f}s)'
        )
        self._send_target(target_m, duration_s)

    def _stop_cb(self, _msg: Empty):
        if self._active_goal_handle is not None:
            self._active_goal_handle.cancel_goal_async()
            self._active_goal_handle = None
        if self._current_pos_m is not None:
            self.get_logger().warn(
                f'lift/stop -> holding at {self._current_pos_m * 100.0:.1f} cm'
            )
            self._send_target(self._current_pos_m, self.min_duration_s)


def main(args=None):
    rclpy.init(args=args)
    node = LiftCmdBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
