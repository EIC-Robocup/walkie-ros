#!/usr/bin/env python3
"""Stands in for the robot in the commander launch tests: no simulator, no hardware.

Publishes joint states and map -> base_footprint, and serves the arm, lift and gripper controllers
of move_group. A trajectory plays in real time, slowed by /<controller>/speed_scaling_input as
ros2_control's joint_trajectory_controller does. /cmd_vel drives the base without slip.

/stub_robot/reset (std_srvs/Trigger) puts the robot back to its named state home at the map origin.
"""
import bisect
import math
import threading
import time
import xml.etree.ElementTree as ElementTree

from control_msgs.action import FollowJointTrajectory, GripperCommand
from control_msgs.msg import SpeedScalingFactor
from geometry_msgs.msg import TransformStamped, TwistStamped
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

TRAJECTORY_CONTROLLERS = (
    'left_joint_trajectory_controller', 'right_joint_trajectory_controller', 'lift_controller')
GRIPPER_CONTROLLERS = ('left_gripper_controller', 'right_gripper_controller')
PERIOD = 0.02
# A base command older than this no longer drives the base.
COMMAND_TIMEOUT = 0.5


def active_joints(urdf):
    """Return the joints a joint state message has to list, from the URDF text."""
    return [
        joint.get('name') for joint in ElementTree.fromstring(urdf).findall('joint')
        if joint.get('type') != 'fixed' and joint.find('mimic') is None]


def named_state(srdf, state_name, group):
    """Return the joint values of a named SRDF state."""
    for state in ElementTree.fromstring(srdf).findall('group_state'):
        if state.get('name') == state_name and state.get('group') == group:
            return {joint.get('name'): float(joint.get('value')) for joint in state.findall('joint')}
    raise ValueError(f'The SRDF has no state {state_name} for group {group}')


def positions_at(points, times, elapsed):
    """Return the positions of a trajectory at `elapsed` seconds, interpolated linearly."""
    if elapsed <= times[0]:
        return points[0].positions
    if elapsed >= times[-1]:
        return points[-1].positions
    later = bisect.bisect_left(times, elapsed)
    share = (elapsed - times[later - 1]) / (times[later] - times[later - 1])
    return [a + share * (b - a)
            for a, b in zip(points[later - 1].positions, points[later].positions)]


class StubRobot(Node):

    def __init__(self):
        super().__init__('stub_robot')
        urdf = self.declare_parameter('robot_description', '').value
        srdf = self.declare_parameter('robot_description_semantic', '').value
        self.home = dict.fromkeys(active_joints(urdf), 0.0)
        self.home.update(named_state(srdf, 'home', 'both_arms_lift'))
        self.lock = threading.Lock()
        self.factors = dict.fromkeys(TRAJECTORY_CONTROLLERS, 1.0)
        self.on_reset(None, Trigger.Response())

        group = ReentrantCallbackGroup()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joint_states = self.create_publisher(JointState, '/joint_states', 10)
        self.transforms = TransformBroadcaster(self)
        self.create_subscription(TwistStamped, '/cmd_vel', self.on_command, 10, callback_group=group)
        self.create_service(Trigger, '/stub_robot/reset', self.on_reset, callback_group=group)
        self.servers = []
        for name in TRAJECTORY_CONTROLLERS:
            self.create_subscription(
                SpeedScalingFactor, f'/{name}/speed_scaling_input',
                lambda message, name=name: self.factors.update({name: message.factor}),
                latched, callback_group=group)
            self.servers.append(ActionServer(
                self, FollowJointTrajectory, f'/{name}/follow_joint_trajectory',
                execute_callback=lambda handle, name=name: self.follow(handle, name),
                cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group))
        for name in GRIPPER_CONTROLLERS:
            self.servers.append(ActionServer(
                self, GripperCommand, f'/{name}/gripper_cmd',
                execute_callback=self.grip, callback_group=group))
        self.last_tick = time.monotonic()
        self.create_timer(PERIOD, self.tick)

    def on_reset(self, _request, response):
        with self.lock:
            self.joints = dict(self.home)
            self.base = [0.0, 0.0, 0.0]
            self.command = (0.0, 0.0, 0.0)
            self.command_time = 0.0
        response.success = True
        return response

    def on_command(self, message):
        twist = message.twist
        with self.lock:
            self.command = (twist.linear.x, twist.linear.y, twist.angular.z)
            self.command_time = time.monotonic()

    def tick(self):
        now = time.monotonic()
        elapsed, self.last_tick = now - self.last_tick, now
        with self.lock:
            if now - self.command_time < COMMAND_TIMEOUT:
                vx, vy, turn = self.command
                x, y, yaw = self.base
                self.base = [
                    x + (math.cos(yaw) * vx - math.sin(yaw) * vy) * elapsed,
                    y + (math.sin(yaw) * vx + math.cos(yaw) * vy) * elapsed,
                    yaw + turn * elapsed]
            x, y, yaw = self.base
            state = JointState(name=list(self.joints), position=list(self.joints.values()))
        state.header.stamp = self.get_clock().now().to_msg()
        self.joint_states.publish(state)

        transform = TransformStamped()
        transform.header.stamp = state.header.stamp
        transform.header.frame_id = 'map'
        transform.child_frame_id = 'base_footprint'
        transform.transform.translation.x = x
        transform.transform.translation.y = y
        transform.transform.rotation.z = math.sin(yaw / 2.0)
        transform.transform.rotation.w = math.cos(yaw / 2.0)
        self.transforms.sendTransform(transform)

    def follow(self, handle, controller):
        trajectory = handle.request.trajectory
        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points]
        elapsed = 0.0
        last = time.monotonic()
        while times and elapsed < times[-1]:
            if handle.is_cancel_requested:
                handle.canceled()
                return FollowJointTrajectory.Result()
            time.sleep(PERIOD)
            now = time.monotonic()
            elapsed += (now - last) * self.factors[controller]
            last = now
            positions = positions_at(trajectory.points, times, elapsed)
            with self.lock:
                self.joints.update(zip(trajectory.joint_names, positions))
        handle.succeed()
        return FollowJointTrajectory.Result()

    @staticmethod
    def grip(handle):
        handle.succeed()
        return GripperCommand.Result(reached_goal=True)


def main():
    rclpy.init()
    node = StubRobot()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
