#!/usr/bin/env python3
"""
Smoothly move OpenArm bimanual arms to their home configuration on startup.

Uses the FollowJointTrajectory action interface (not a one-shot topic publish)
so commands are never dropped due to DDS discovery races, waits until valid
joint states are received and the hardware kp soft-ramp has settled, and sends
a quintic-friendly trajectory (zero goal velocity and acceleration) whose
duration scales safely with the actual joint displacement.

Home poses match manipulate/openarm_bimanual_moveit_config/config/openarm_bimanual.srdf:
  left:  [ 0.2618, 0.0, 0.0, 0.2618, 0.0, 0.0, 0.0]
  right: [-0.2618, 0.0, 0.0, 0.2618, 0.0, 0.0, 0.0]  (drops joint2 when right_joint2_fixed)
"""

import math
import sys

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

DEFAULT_HOME_TARGETS = {
    'left': [0.2618, 0.0, 0.0, 0.2618, 0.0, 0.0, 0.0],
    'right': [-0.2618, 0.0, 0.0, 0.2618, 0.0, 0.0, 0.0],
}

# Quintic spline with zero velocity & acceleration at both ends has peak
# velocity 1.875 * delta / T. Scaling T by this factor keeps peak joint speed
# at or below max_speed_rad_s.
QUINTIC_PEAK_VEL_FACTOR = 1.875


def duration_from_seconds(seconds: float) -> Duration:
    seconds = max(0.0, seconds)
    sec = int(math.floor(seconds))
    nanosec = int(round((seconds - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


class OpenArmStartupHome(Node):

    def __init__(self):
        super().__init__('openarm_startup_home')

        self.declare_parameter('arms', ['left', 'right'])
        self.declare_parameter('right_joint2_fixed', False)
        self.declare_parameter('left_target', DEFAULT_HOME_TARGETS['left'])
        self.declare_parameter('right_target', DEFAULT_HOME_TARGETS['right'])
        self.declare_parameter('max_speed_rad_s', 0.3)
        self.declare_parameter('min_duration_s', 5.0)
        self.declare_parameter('fixed_duration_s', 0.0)
        self.declare_parameter('settle_delay_s', 0.6)
        self.declare_parameter('server_timeout_s', 30.0)
        self.declare_parameter('joint_states_timeout_s', 30.0)
        self.declare_parameter('result_timeout_s', 60.0)
        self.declare_parameter('already_home_tol_rad', 0.005)
        self.declare_parameter('joint_states_topic', '/joint_states')
        self.declare_parameter('close_grippers', True)
        self.declare_parameter('gripper_target', 0.0)
        self.declare_parameter('gripper_max_speed_m_s', 0.03)
        self.declare_parameter('gripper_min_duration_s', 1.0)
        self.declare_parameter('gripper_already_closed_tol_m', 0.001)

        self.arms = list(self.get_parameter('arms').value)
        self.right_joint2_fixed = bool(self.get_parameter('right_joint2_fixed').value)
        self.max_speed_rad_s = max(0.01, float(self.get_parameter('max_speed_rad_s').value))
        self.min_duration_s = max(0.5, float(self.get_parameter('min_duration_s').value))
        self.fixed_duration_s = max(0.0, float(self.get_parameter('fixed_duration_s').value))
        self.settle_delay_s = max(0.0, float(self.get_parameter('settle_delay_s').value))
        self.server_timeout_s = max(1.0, float(self.get_parameter('server_timeout_s').value))
        self.js_timeout_s = max(1.0, float(self.get_parameter('joint_states_timeout_s').value))
        self.result_timeout_s = max(5.0, float(self.get_parameter('result_timeout_s').value))
        self.already_home_tol_rad = max(
            0.0, float(self.get_parameter('already_home_tol_rad').value)
        )
        self.close_grippers = bool(self.get_parameter('close_grippers').value)
        self.gripper_target = float(self.get_parameter('gripper_target').value)
        self.gripper_max_speed_m_s = max(
            0.005, float(self.get_parameter('gripper_max_speed_m_s').value)
        )
        self.gripper_min_duration_s = max(
            0.2, float(self.get_parameter('gripper_min_duration_s').value)
        )
        self.gripper_already_closed_tol_m = max(
            0.0, float(self.get_parameter('gripper_already_closed_tol_m').value)
        )
        js_topic = str(self.get_parameter('joint_states_topic').value)

        self._arm_configs = {}
        self._action_clients = {}
        self._gripper_configs = {}
        self._gripper_clients = {}
        for arm in self.arms:
            if arm not in ('left', 'right'):
                raise ValueError(f'Unsupported arm name: {arm!r} (expected left or right)')
            raw_target = [float(v) for v in self.get_parameter(f'{arm}_target').value]
            if len(raw_target) != 7:
                raise ValueError(f'{arm}_target must have 7 values, got {len(raw_target)}')
            joint_names = [f'openarm_{arm}_joint{i}' for i in range(1, 8)]
            target = raw_target
            if arm == 'right' and self.right_joint2_fixed:
                joint_names = [j for j in joint_names if j != 'openarm_right_joint2']
                target = [raw_target[0]] + raw_target[2:]
            action_name = f'/{arm}_joint_trajectory_controller/follow_joint_trajectory'
            self._arm_configs[arm] = (joint_names, target, action_name)
            self._action_clients[arm] = ActionClient(self, FollowJointTrajectory, action_name)

            if self.close_grippers:
                gripper_joint = f'openarm_{arm}_finger_joint1'
                gripper_action = f'/{arm}_gripper_controller/gripper_cmd'
                self._gripper_configs[arm] = (gripper_joint, gripper_action)
                self._gripper_clients[arm] = ActionClient(self, GripperCommand, gripper_action)

        self._joint_positions = {}
        self._js_sub = self.create_subscription(JointState, js_topic, self._js_cb, 10)

    def _js_cb(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            if math.isfinite(pos):
                self._joint_positions[name] = float(pos)

    def _wait_until(self, predicate, timeout_s: float) -> bool:
        deadline = self.get_clock().now().nanoseconds + int(timeout_s * 1e9)
        while rclpy.ok():
            if predicate():
                return True
            if self.get_clock().now().nanoseconds >= deadline:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return False

    def _wait_for_future(self, future, timeout_s: float) -> bool:
        deadline = self.get_clock().now().nanoseconds + int(timeout_s * 1e9)
        while rclpy.ok():
            if future.done():
                return True
            if self.get_clock().now().nanoseconds >= deadline:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return False

    def _smooth_close_grippers(self) -> int:
        if not self.close_grippers:
            return 0

        to_move = {}
        for arm, (joint_name, action_name) in self._gripper_configs.items():
            start_pos = self._joint_positions[joint_name]
            delta = abs(self.gripper_target - start_pos)
            if delta <= self.gripper_already_closed_tol_m:
                self.get_logger().info(
                    f'{arm} gripper already at target ({start_pos:.4f} m), skipping'
                )
                continue
            duration_s = max(
                self.gripper_min_duration_s,
                delta / self.gripper_max_speed_m_s,
            )
            to_move[arm] = (start_pos, duration_s, action_name)
            self.get_logger().info(
                f'Closing {arm} gripper smoothly via {action_name}: '
                f'{start_pos:.4f} -> {self.gripper_target:.4f} m over {duration_s:.2f}s'
            )

        if not to_move:
            return 0

        # GripperActionController writes position directly without internal
        # interpolation, so stream smoothstep waypoints at 10 Hz instead of
        # snapping straight to 0.0 in one step.
        step_period_s = 0.1
        start_ns = self.get_clock().now().nanoseconds
        last_final_futures = {}
        while rclpy.ok():
            elapsed_s = (self.get_clock().now().nanoseconds - start_ns) / 1e9
            all_done = True
            for arm, (start_pos, duration_s, _) in to_move.items():
                if arm in last_final_futures:
                    continue
                alpha = min(1.0, max(0.0, elapsed_s / duration_s))
                smooth = alpha * alpha * (3.0 - 2.0 * alpha)
                pos = start_pos + (self.gripper_target - start_pos) * smooth
                goal = GripperCommand.Goal()
                goal.command.position = pos
                goal.command.max_effort = 0.0
                future = self._gripper_clients[arm].send_goal_async(goal)
                if alpha >= 1.0:
                    last_final_futures[arm] = future
                else:
                    all_done = False

            if all_done:
                break

            next_ns = self.get_clock().now().nanoseconds + int(step_period_s * 1e9)
            self._wait_until(
                lambda: self.get_clock().now().nanoseconds >= next_ns,
                step_period_s + 0.5,
            )

        exit_code = 0
        for arm, send_future in last_final_futures.items():
            if not self._wait_for_future(send_future, 5.0):
                self.get_logger().error(f'{arm} gripper final goal response timed out')
                exit_code = 1
                continue
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                self.get_logger().error(f'{arm} gripper final goal was rejected')
                exit_code = 1
                continue
            result_future = goal_handle.get_result_async()
            if not self._wait_for_future(result_future, 5.0):
                self.get_logger().warn(f'{arm} gripper final result timed out')
            else:
                self.get_logger().info(f'{arm} gripper closed')
        return exit_code

    def run(self) -> int:
        # 1. Wait for every arm's FollowJointTrajectory (and gripper) action server.
        for arm, (_, _, action_name) in self._arm_configs.items():
            self.get_logger().info(f'Waiting for {action_name}...')
            if not self._action_clients[arm].wait_for_server(timeout_sec=self.server_timeout_s):
                self.get_logger().error(
                    f'Timed out waiting for {action_name} after {self.server_timeout_s:.1f}s'
                )
                return 1
        for arm, (_, action_name) in self._gripper_configs.items():
            self.get_logger().info(f'Waiting for {action_name}...')
            if not self._gripper_clients[arm].wait_for_server(timeout_sec=self.server_timeout_s):
                self.get_logger().error(
                    f'Timed out waiting for {action_name} after {self.server_timeout_s:.1f}s'
                )
                return 1

        # 2. Wait for valid measured joint states for every joint we will move.
        required_joints = [
            j for (joint_names, _, _) in self._arm_configs.values() for j in joint_names
        ] + [j for (j, _) in self._gripper_configs.values()]
        self.get_logger().info(
            f'Waiting for valid joint states ({len(required_joints)} joints)...'
        )
        if not self._wait_until(
            lambda: all(j in self._joint_positions for j in required_joints),
            self.js_timeout_s,
        ):
            missing = [j for j in required_joints if j not in self._joint_positions]
            self.get_logger().error(
                f'Timed out waiting for joint states: missing {missing}'
            )
            return 1

        # 3. Allow OpenArm_v10HW startup kp soft-ramp to finish before moving.
        if self.settle_delay_s > 0.0:
            self.get_logger().info(
                f'Holding resting pose for {self.settle_delay_s:.2f}s before homing...'
            )
            end_ns = self.get_clock().now().nanoseconds + int(self.settle_delay_s * 1e9)
            self._wait_until(
                lambda: self.get_clock().now().nanoseconds >= end_ns,
                self.settle_delay_s + 1.0,
            )

        # 4. Dispatch smooth home trajectories to both arms concurrently.
        pending = {}
        max_duration_s = 0.0
        for arm, (joint_names, target, action_name) in self._arm_configs.items():
            current = [self._joint_positions[j] for j in joint_names]
            max_delta = max(abs(t - c) for t, c in zip(target, current))
            if max_delta <= self.already_home_tol_rad:
                self.get_logger().info(
                    f'{arm} arm already at home (max_delta={max_delta:.4f} rad), skipping'
                )
                continue

            if self.fixed_duration_s > 0.0:
                duration_s = self.fixed_duration_s
            else:
                duration_s = max(
                    self.min_duration_s,
                    QUINTIC_PEAK_VEL_FACTOR * max_delta / self.max_speed_rad_s,
                )
            max_duration_s = max(max_duration_s, duration_s)

            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = joint_names
            point = JointTrajectoryPoint()
            point.positions = target
            point.velocities = [0.0] * len(joint_names)
            point.accelerations = [0.0] * len(joint_names)
            point.time_from_start = duration_from_seconds(duration_s)
            goal.trajectory.points = [point]

            self.get_logger().info(
                f'Sending smooth home trajectory to {action_name}: '
                f'max_delta={math.degrees(max_delta):.1f} deg, duration={duration_s:.2f}s'
            )
            pending[arm] = self._action_clients[arm].send_goal_async(goal)

        # 5. Wait for arm goal acceptance so trajectories start moving right away.
        exit_code = 0
        result_futures = {}
        for arm, send_future in pending.items():
            if not self._wait_for_future(send_future, 10.0):
                self.get_logger().error(f'{arm} arm home goal response timed out')
                exit_code = 1
                continue
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                self.get_logger().error(f'{arm} arm home goal was rejected')
                exit_code = 1
                continue
            result_futures[arm] = goal_handle.get_result_async()

        # 6. Smoothly close grippers in parallel while the arms travel home.
        if self._smooth_close_grippers() != 0:
            exit_code = 1

        if not result_futures:
            return exit_code

        # 7. Wait for arm trajectory execution to finish.
        wait_timeout_s = max(self.result_timeout_s, max_duration_s + 15.0)
        for arm, result_future in result_futures.items():
            if not self._wait_for_future(result_future, wait_timeout_s):
                self.get_logger().error(
                    f'{arm} arm home trajectory timed out after {wait_timeout_s:.1f}s'
                )
                exit_code = 1
                continue
            wrapped = result_future.result()
            if wrapped is None:
                self.get_logger().error(f'{arm} arm home trajectory returned no result')
                exit_code = 1
                continue
            res = wrapped.result
            if res.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                self.get_logger().error(
                    f'{arm} arm home trajectory failed (code={res.error_code}): '
                    f'{res.error_string}'
                )
                exit_code = 1
            else:
                self.get_logger().info(f'{arm} arm reached home pose')

        return exit_code


def main(args=None) -> int:
    rclpy.init(args=args)
    node = None
    try:
        node = OpenArmStartupHome()
        return node.run()
    except Exception as exc:
        print(f'[openarm_startup_home] failed: {exc}', file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
