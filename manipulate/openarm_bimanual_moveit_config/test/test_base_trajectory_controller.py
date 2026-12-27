"""base_trajectory_controller.py against a simulated base: following, slowing down, failing, stopping.

The simulated base integrates /cmd_vel and publishes map -> base_footprint. The node runs as its own process, as
moveit_only.launch.py starts it.
"""
import math
import os
import signal
import subprocess
import sys
import threading
import time

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import SpeedScalingFactor
from geometry_msgs.msg import TransformStamped, TwistStamped
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectoryPoint

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "base_trajectory_controller.py")
CONTROLLERS = ("left_joint_trajectory_controller", "right_joint_trajectory_controller", "lift_controller")
JOINTS = ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"]
PERIOD = 0.02


class SimulatedBase(Node):
    """The base, and the topics the arms' controllers and move_group listen to."""

    def __init__(self):
        super().__init__("simulated_base")
        self.pose = [1.0, -2.0, 3.0]       # near +-pi, so the heading wraps
        self.gain = 1.0                    # share of the commanded speed the base really drives (0: blocked)
        self.localized = True
        self.command = (0.0, 0.0, 0.0)
        self.commands, self.factors, self.events = [], [], []
        self.tf = TransformBroadcaster(self)
        self.create_subscription(TwistStamped, "/cmd_vel", self.on_command, 10)
        self.create_subscription(String, "/trajectory_execution_event", lambda m: self.events.append(m.data), 10)
        for name in CONTROLLERS:
            self.create_subscription(SpeedScalingFactor, f"/{name}/speed_scaling_input",
                                     lambda m, name=name: self.factors.append((name, m.factor)), 10)
        self.client = ActionClient(self, FollowJointTrajectory, "/base_controller/follow_joint_trajectory")
        self.create_timer(PERIOD, self.step)

    def on_command(self, msg):
        self.command = (msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z)
        self.commands.append(self.command)

    def step(self):
        vx, vy, wz = (self.gain * v for v in self.command)
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose[0] += (c * vx - s * vy) * PERIOD
        self.pose[1] += (s * vx + c * vy) * PERIOD
        self.pose[2] += wz * PERIOD
        if self.localized:
            tf = TransformStamped()
            tf.header.stamp = self.get_clock().now().to_msg()
            tf.header.frame_id, tf.child_frame_id = "map", "base_footprint"
            tf.transform.translation.x, tf.transform.translation.y = self.pose[:2]
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(self.pose[2] / 2), math.cos(self.pose[2] / 2)
            self.tf.sendTransform(tf)

    def left_arm_factors(self):
        return [factor for name, factor in self.factors if name == CONTROLLERS[0]]


def start_controller(node):
    node.process = subprocess.Popen([sys.executable, SCRIPT])


@pytest.fixture
def base(monkeypatch):
    # Not the shell's domain: a robot or simulation there would obey this test's /cmd_vel and "stop".
    monkeypatch.setenv("ROS_DOMAIN_ID", str(60 + os.getpid() % 15))
    rclpy.init()
    node = SimulatedBase()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    start_controller(node)
    try:
        assert node.client.wait_for_server(timeout_sec=20.0), "the action server did not start"
        wait_for(lambda: node.count_publishers("/lift_controller/speed_scaling_input") == 1)
        wait_for(lambda: node.count_subscribers("/tf") >= 1)
        time.sleep(0.5)          # its TF buffer
        node.events.clear()      # the stop at startup
        node.factors.clear()
        yield node
    finally:
        node.process.terminate()
        node.process.wait(timeout=10.0)
        executor.shutdown()
        rclpy.shutdown()
        thread.join(timeout=5.0)


def wait_for(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timeout"
        time.sleep(0.02)


def wait(future, timeout=20.0):
    wait_for(future.done, timeout)
    return future.result()


def send(base, dx, dy, dtheta, duration):
    """Sends a straight motion relative to where the base is; returns the goal handle and the goal pose."""
    start = list(base.pose)
    goal_pose = [start[0] + dx, start[1] + dy, start[2] + dtheta]
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    for t, (x, y, theta) in ((0.0, start), (duration, goal_pose)):
        point = JointTrajectoryPoint(positions=[x, y, math.atan2(math.sin(theta), math.cos(theta))])
        point.time_from_start.sec, point.time_from_start.nanosec = int(t), int((t % 1.0) * 1e9)
        goal.trajectory.points.append(point)
    handle = wait(base.client.send_goal_async(goal))
    assert handle.accepted
    return handle, goal_pose


def test_follows_the_path_and_leaves_the_arms_at_full_speed(base):
    handle, goal = send(base, 0.4, -0.2, 0.5, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert abs(goal[2] - base.pose[2]) < 0.06
    assert min(base.left_arm_factors(), default=1.0) > 0.7
    assert base.events == []


def test_a_slow_base_slows_the_arms(base):
    base.gain = 0.5
    started = time.monotonic()
    handle, goal = send(base, 0.6, 0.0, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert time.monotonic() - started > 3.5
    wait_for(lambda: base.left_arm_factors()[-1] == 1.0)
    assert 0.2 < min(base.left_arm_factors()) < 0.8
    for name in CONTROLLERS:
        assert [f for n, f in base.factors if n == name] == base.left_arm_factors()
    assert base.events == []


def test_a_plan_faster_than_the_base_may_drive_slows_down(base):
    handle, goal = send(base, 1.0, 0.0, 0.0, 1.0)         # 1 m/s, limit 0.5
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert max(math.hypot(vx, vy) for vx, vy, _ in base.commands) < 0.51
    assert min(base.left_arm_factors()) > 0.0


def test_a_blocked_base_stops_the_arms(base):
    base.gain = 0.0
    handle, _ = send(base, 1.0, 0.0, 0.0, 4.0)
    wait_for(lambda: base.events)
    assert base.left_arm_factors()[-1] == 0.0
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert outcome.result.error_code == FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
    assert base.events == ["stop"]
    wait_for(lambda: base.left_arm_factors()[-1] == 1.0)
    assert base.command == (0.0, 0.0, 0.0)


def test_a_failure_keeps_its_error_when_move_group_cancels_on_the_stop(base):
    base.gain = 0.0
    handle, _ = send(base, 1.0, 0.0, 0.0, 4.0)
    wait_for(lambda: base.events)
    wait(handle.cancel_goal_async())      # as move_group cancels every controller of the motion
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert outcome.result.error_code == FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
    assert "base stuck" in outcome.result.error_string


def test_a_lost_pose_stops_the_base(base):
    handle, _ = send(base, 1.0, 0.0, 0.0, 5.0)
    time.sleep(1.5)
    base.localized = False
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "no fresh map -> base_footprint" in outcome.result.error_string
    assert base.events == ["stop"]
    assert base.command == (0.0, 0.0, 0.0)


def test_a_short_pose_gap_only_pauses(base):
    handle, _ = send(base, 0.6, 0.0, 0.0, 3.0)
    time.sleep(1.0)
    base.localized = False
    wait_for(lambda: base.factors and base.left_arm_factors()[-1] == 0.0)
    base.localized = True
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert base.events == []


def test_cancel_brakes_without_a_velocity_step(base):
    handle, _ = send(base, 2.0, 0.0, 0.0, 5.0)
    time.sleep(1.5)
    before = len(base.commands)
    wait(handle.cancel_goal_async())
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_CANCELED
    wait_for(lambda: base.command == (0.0, 0.0, 0.0))
    speeds = [math.hypot(vx, vy) for vx, vy, _ in base.commands[before:]]
    assert max(a - b for a, b in zip(speeds, speeds[1:])) < 0.1
    assert base.events == []


def test_a_new_goal_replaces_the_running_one(base):
    first, _ = send(base, 2.0, 0.0, 0.0, 6.0)
    time.sleep(1.0)
    second, goal = send(base, 0.0, 0.3, 0.0, 2.0)
    assert wait(first.get_result_async()).status == GoalStatus.STATUS_ABORTED
    outcome = wait(second.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert base.events == []              # it would stop the new motion's arms


def test_shutting_down_mid_motion_stops_the_base_and_the_arms(base):
    base.gain = 0.4                       # behind its path, so the arms are slowed down
    send(base, 2.0, 0.0, 0.0, 6.0)
    wait_for(lambda: base.factors and base.left_arm_factors()[-1] < 1.0 and base.command != (0.0, 0.0, 0.0))
    base.process.send_signal(signal.SIGTERM)
    assert base.process.wait(timeout=10.0) == 0
    wait_for(lambda: base.command == (0.0, 0.0, 0.0) and base.left_arm_factors()[-1] == 1.0)
    assert base.events == ["stop"]
    assert base.left_arm_factors()[-2] == 0.0


def test_a_restart_after_a_crash_stops_the_arms(base):
    send(base, 2.0, 0.0, 0.0, 6.0)
    wait_for(lambda: base.command != (0.0, 0.0, 0.0))
    base.process.kill()                   # the arms' controllers run on
    base.process.wait(timeout=10.0)
    assert base.events == []
    start_controller(base)
    wait_for(lambda: base.events == ["stop"], timeout=20.0)
    wait_for(lambda: base.factors and base.left_arm_factors()[-1] == 1.0)


def test_rejects_other_joints(base):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = ["lift_joint"]
    goal.trajectory.points.append(JointTrajectoryPoint(positions=[0.1]))
    assert not wait(base.client.send_goal_async(goal)).accepted
