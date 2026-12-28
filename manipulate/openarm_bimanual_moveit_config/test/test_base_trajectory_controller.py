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
import numpy as np
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectoryPoint

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "base_trajectory_controller.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
from base_trajectory_controller import _clearance, _looked_past  # noqa: E402
CONTROLLERS = ("left_joint_trajectory_controller", "right_joint_trajectory_controller", "lift_controller")
JOINTS = ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"]
PERIOD = 0.02
LIDAR_YAW = 0.7          # rad the lidar is mounted turned to the left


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
        self.obstacle = []                 # points the lidar sees, in the map frame
        self.lidar_works = True
        self.seen_every = 1                # 2: the lidar sees the obstacle only in every second scan
        self.blind_spots = True            # False: it sees everything from 0.3 m around the base's center on
        self.scans = 0
        self.scan =self.create_publisher(LaserScan, "/scan", 10)
        self.create_timer(1.0 / 15.0, self.publish_scan)

    def publish_scan(self):
        if not self.lidar_works:
            return
        self.scans += 1
        scan = LaserScan(angle_min=-math.pi, angle_max=math.pi, angle_increment=0.001, range_min=0.3, range_max=25.0)
        scan.header.stamp, scan.header.frame_id = self.get_clock().now().to_msg(), "lidar"
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        points = np.reshape(self.obstacle if self.scans % self.seen_every == 0 else [], (-1, 2)) - self.pose[:2]
        points = points @ [[c, -s], [s, c]]
        if self.blind_spots:
            points = np.concatenate([self.seen_by_a_lidar(points, 1.0), self.seen_by_a_lidar(points, -1.0)])
        ranges = [math.inf] * 6284
        for ahead, left in points:
            angle, distance = math.atan2(left, ahead) - LIDAR_YAW, math.hypot(ahead, left)
            if distance >= scan.range_min:
                i = int((math.remainder(angle, 2.0 * math.pi) + math.pi) / 0.001)
                ranges[i] = min(ranges[i], distance)
        scan.ranges = ranges
        self.scan.publish(scan)

    @staticmethod
    def seen_by_a_lidar(points, towards):
        """/scan is merged from two lidars, 0.235 m in front of (towards 1.0) and behind (-1.0) the center of the base.

        Each one looks 120 degrees to both sides, sees nothing closer than 0.18 m, and the wall of the room where
        nothing is in the way. Each of the points (in the frame of the base) is 1 cm wide."""
        beams = np.radians(np.arange(-120.0, 121.0))      # one per degree, as in MuJoCo; the real ones have more
        ahead, left = (points * towards - (0.235, 0.0)).T
        distances = np.hypot(ahead, left)
        hit = np.abs(beams[:, None] - np.arctan2(left, ahead)) < np.arctan2(0.005, distances)
        ranges = np.where(hit, distances, 5.0).min(axis=1, initial=5.0)
        beams, ranges = beams[ranges >= 0.18], ranges[ranges >= 0.18]
        return (np.stack([ranges * np.cos(beams), ranges * np.sin(beams)], axis=1) + (0.235, 0.0)) * towards

    def put_leg(self, ahead, left):
        """Stands a table leg (or a person's) that far in front and to the left of the base."""
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        x, y = self.pose[0] + c * ahead - s * left, self.pose[1] + s * ahead + c * left
        self.obstacle = [(x + 0.03 * math.cos(0.05 * i), y + 0.03 * math.sin(0.05 * i)) for i in range(126)]

    def put_thin_leg(self, ahead, left):
        """The same with only as many points as the simulated lidars give, on the side towards the base."""
        self.put_leg(ahead, left)
        self.obstacle = sorted(self.obstacle, key=lambda p: math.dist(p, self.pose[:2]))[:60:6]

    def put_wall(self, ahead):
        """Stands a wall that far in front of the center of the base, across its way."""
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.obstacle = [(self.pose[0] + c * ahead - s * left, self.pose[1] + s * ahead + c * left)
                         for left in (0.005 * i for i in range(-60, 61))]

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
            lidar = TransformStamped()
            lidar.header.stamp = tf.header.stamp
            lidar.header.frame_id, lidar.child_frame_id = "base_footprint", "lidar"
            lidar.transform.translation.z = 0.3
            lidar.transform.rotation.z, lidar.transform.rotation.w = math.sin(LIDAR_YAW / 2), math.cos(LIDAR_YAW / 2)
            self.tf.sendTransform([tf, lidar])

    def left_arm_factors(self):
        return [factor for name, factor in self.factors if name == CONTROLLERS[0]]


# The limits moveit_only.launch.py gives the controller on the robot; the other tests use its own defaults.
REAL_ROBOT = pytest.mark.parametrize(
    "base", [{"max_speed": 0.2, "max_omega": 0.4, "max_accel": 0.3, "max_alpha": 0.6}], ids=["real_robot"],
    indirect=True)


def start_controller(node, limits={}):
    parameters = {"scan_topic": "/scan", **limits}
    node.process = subprocess.Popen([sys.executable, SCRIPT, "--ros-args", *(
        arg for name, value in parameters.items() for arg in ("-p", f"{name}:={value}"))])


@pytest.fixture
def base(monkeypatch, request):
    # Not the shell's domain: a robot or simulation there would obey this test's /cmd_vel and "stop".
    monkeypatch.setenv("ROS_DOMAIN_ID", str(60 + os.getpid() % 15))
    rclpy.init()
    node = SimulatedBase()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    start_controller(node, getattr(request, "param", {}))
    try:
        assert node.client.wait_for_server(timeout_sec=20.0), "the action server did not start"
        wait_for(lambda: node.count_publishers("/lift_controller/speed_scaling_input") == 1)
        wait_for(lambda: node.count_subscribers("/tf") >= 1 and node.count_subscribers("/scan") == 1)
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
    return send_points(base, [(0.0, start), (duration, goal_pose)]), goal_pose


def send_points(base, points):
    """Sends a trajectory of (time, pose in the map frame); returns the goal handle."""
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    for t, (x, y, theta) in points:
        point = JointTrajectoryPoint(positions=[x, y, math.atan2(math.sin(theta), math.cos(theta))])
        point.time_from_start.sec, point.time_from_start.nanosec = int(t), int((t % 1.0) * 1e9)
        goal.trajectory.points.append(point)
    handle = wait(base.client.send_goal_async(goal))
    assert handle.accepted
    return handle


def in_map(pose, ahead, left):
    """The pose that far in front and to the left of another one, with the same heading."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return [pose[0] + c * ahead - s * left, pose[1] + s * ahead + c * left, pose[2]]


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


def drive_towards(base, dx, dy, dtheta, duration):
    """Like send, with dx and dy along the axes of the base."""
    c, s = math.cos(base.pose[2]), math.sin(base.pose[2])
    return send(base, c * dx - s * dy, s * dx + c * dy, dtheta, duration)


def test_an_obstacle_in_the_path_stops_the_base_before_it(base):
    start = list(base.pose)
    base.put_leg(1.2, 0.1)
    handle, _ = drive_towards(base, 1.5, 0.0, 0.0, 4.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string
    assert base.events == ["stop"]
    assert base.command == (0.0, 0.0, 0.0)
    # The front of the base is 0.28 m ahead of its center there, and the leg's near side 1.17 m.
    assert 0.3 < math.dist(start[:2], base.pose[:2]) < 0.87
    # One hold until the end: the base and the arms do not start again while the leg is still there.
    assert base.left_arm_factors().count(0.0) == 1


def test_someone_who_steps_aside_only_pauses_the_motion(base):
    handle, goal = drive_towards(base, 1.0, 0.0, 0.0, 6.0)
    time.sleep(1.5)
    assert base.command[0] > 0.1
    base.put_leg(0.6, 0.0)
    wait_for(lambda: base.command == (0.0, 0.0, 0.0) and base.left_arm_factors()[-1] == 0.0)
    time.sleep(0.5)
    assert base.command == (0.0, 0.0, 0.0)
    base.obstacle = []
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert base.events == []


@pytest.mark.parametrize("leg, motion", [
    ((0.0, 0.32), (0.5, 0.0)),        # 5 cm beside the base, which drives along it
    ((0.15, 0.29), (0.5, 0.0)),       # the same, within the margin
    ((0.345, 0.0), (-0.5, 0.0)),      # 1.5 cm in front, and the base drives away
    ((0.0, 0.62), (0.0, 0.3)),        # the goal is beside it, as beside a table
])
def test_an_obstacle_beside_the_path_does_not_matter(base, leg, motion):
    base.blind_spots = False
    base.put_leg(*leg)
    handle, goal = drive_towards(base, *motion, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert min(base.left_arm_factors(), default=1.0) > 0.0


def test_a_turn_into_an_obstacle_stops(base):
    base.put_leg(0.0, 0.30)
    handle, _ = send(base, 0.0, 0.0, 1.5, 4.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string


@pytest.mark.parametrize("obstacle, motion, duration, room", [
    (("leg", 0.42, 0.0), (0.3, 0.0, 0.0), 15.0, 0.09),       # 2 cm/s, as with speed:=0.1
    (("leg", 0.0, 0.30), (0.0, 0.0, -0.8), 10.0, 0.7),       # a rear corner turns into it
    (("wall", 0.31), (0.019, 0.0, 0.0), 1.0, 0.01),          # a last bit of path that ends in it
    (("leg", -0.321, 0.15), (-0.016, 0.2, 0.0), 6.0, 0.1),   # 6 mm behind a rear corner, 3 mm closer every second
])
def test_a_slow_or_short_motion_into_an_obstacle_stops(base, obstacle, motion, duration, room):
    base.blind_spots = False       # the obstacle is that close from the start
    start = list(base.pose)
    kind, *place = obstacle
    base.put_leg(*place) if kind == "leg" else base.put_wall(*place)
    handle, _ = drive_towards(base, *motion, duration)
    outcome = wait(handle.get_result_async(), timeout=25.0)
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string
    assert math.dist(start[:2], base.pose[:2]) + abs(start[2] - base.pose[2]) < room       # m or rad


def test_a_short_way_forward_before_a_long_one_back_is_checked(base):
    base.blind_spots = False
    start = list(base.pose)
    base.put_wall(0.303)
    time.sleep(0.2)
    handle = send_points(base, [(t, in_map(start, ahead, 0.0)) for t, ahead in [(0.0, 0.0), (0.2, 0.025), (1.5, -0.2)]])
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string
    assert math.dist(start[:2], base.pose[:2]) < 0.003


@pytest.mark.parametrize("leg, path", [
    # The path passes the leg with 4 cm to spare; the base cuts the corner.
    ((0.32, 0.17), [(0.0, 0.0), (2.0, 0.8)]),
    # A short drive, then the lift goes on for a while.
    ((0.34, 0.13), [(0.0, 0.0), (0.5, 0.14), (12.0, 0.14)]),
])
def test_the_way_back_to_the_path_is_checked_too(base, leg, path):
    start = in_map(base.pose, 0.0, -0.14)       # the base stands 14 cm beside its path
    base.put_leg(*leg)
    time.sleep(0.2)
    handle = send_points(base, [(t, in_map(start, ahead, 0.0)) for t, ahead in path])
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string


@REAL_ROBOT
def test_a_goal_just_in_front_of_furniture_is_reached(base):
    """At full speed. The plan brakes with 0.4 m/s2 and the base with 0.3, so it drives 1 to 2 cm too far and back."""
    start, points = list(base.pose), []
    for i in range(64):                         # 0.4 m, ramps of 0.4 s at 0.16 m/s
        t = 0.05 * i
        ramp, rest = min(t, 0.4), min(max(2.9 - t, 0.0), 0.4)
        points.append((t, in_map(start, 0.2 * ramp ** 2 + 0.16 * min(max(t - 0.4, 0.0), 2.1)
                                 + (0.2 * (0.16 - rest ** 2) if t > 2.5 else 0.0), 0.0)))
    goal = points[-1][1]
    base.put_wall(math.dist(start[:2], goal[:2]) + 0.30 + 0.06)
    outcome = wait(send_points(base, points).get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert min(base.left_arm_factors(), default=1.0) > 0.0
    assert math.dist(start[:2], base.pose[:2]) < math.dist(start[:2], goal[:2]) + 0.025


@REAL_ROBOT
def test_someone_behind_the_base_does_not_keep_it_from_driving_on(base):
    """While it held it rolled past the point of its path where it stopped following; it does not go back there."""
    handle, goal = drive_towards(base, 0.6, 0.0, 0.0, 4.0)
    time.sleep(1.5)
    base.put_leg(0.5, 0.0)
    wait_for(lambda: base.command == (0.0, 0.0, 0.0) and base.left_arm_factors()[-1] == 0.0)
    base.put_leg(-0.35, 0.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04


@pytest.mark.parametrize("seen_every", [2, 6])
def test_an_obstacle_that_flickers_does_not_let_the_base_creep_on(base, seen_every):
    base.seen_every = seen_every
    base.put_leg(0.6, 0.0)
    start = list(base.pose)
    handle, _ = drive_towards(base, 1.0, 0.0, 0.0, 4.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string
    assert math.dist(start[:2], base.pose[:2]) < 0.27


@pytest.mark.parametrize("leg, motion, duration", [
    ((-0.137, -0.442), (-0.577, -0.434, 0.0), 7.2),     # to the side: the base drove into this simulated table leg
    ((-0.159, -0.298), (-0.445, -0.114, -0.39), 7.7),   # along it, with a turn
    ((0.60, 0.0), (0.5, 0.0, 0.0), 8.0),                # straight ahead, just in front of a lidar
    ((-0.60, 0.05), (-0.5, 0.0, 0.0), 8.0),             # and backwards
])
def test_an_obstacle_that_leaves_the_lidars_sight_still_holds_the_base(base, leg, motion, duration):
    """Slowly: a fast base holds while the lidar still sees it."""
    base.put_thin_leg(*leg)
    handle, _ = drive_towards(base, *motion, duration)
    outcome = wait(handle.get_result_async(), timeout=25.0)
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "the lidar sees an obstacle" in outcome.result.error_string
    assert base.left_arm_factors().count(0.0) == 1
    assert _clearance(np.array(base.obstacle), base.pose).min() > 0.02


@pytest.mark.parametrize("towards", [1.0, -1.0], ids=["front", "rear"])
def test_someone_who_steps_out_from_right_in_front_of_a_lidar_is_forgotten(base, towards):
    """Also when a wall stands just behind: the lidar sees it past where they stood."""
    base.put_leg(towards * 0.45, 0.0)
    time.sleep(0.3)
    handle, _ = drive_towards(base, towards * 0.06, 0.0, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    legs = list(base.obstacle)                       # now 13 cm from the lidar, which no longer sees them
    handle, _ = drive_towards(base, towards * 0.07, 0.0, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert _clearance(np.array(legs), base.pose).min() > 0.02

    base.put_wall(towards * 0.435)                   # 20 cm from the lidar
    time.sleep(0.3)
    handle, goal = drive_towards(base, towards * 0.05, 0.0, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04


@pytest.mark.parametrize("towards", [1.0, -1.0], ids=["front", "rear"])
@pytest.mark.parametrize("direction", [-60, -55, 0, 30, 58])
def test_a_lidar_must_see_past_all_sides_of_a_point(towards, direction):
    pose = (1.0, -2.0, 2.5)

    def in_front_of_the_lidar(distances, degrees):
        a = np.radians(degrees)
        p = np.stack([0.235 + distances * np.cos(a), distances * np.sin(a)], axis=1) * towards
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return p @ np.array([[c, s], [-s, c]]) + pose[:2]

    point = in_front_of_the_lidar(np.array([0.12]), np.array([direction]))
    beams = np.arange(-120, 121)
    beside = 5 if direction < 0 else -5              # what stands there also covers the beam 5 degrees beside
    for behind, one, gone in [
        (0.2, 0.2, True), (5.0, 5.0, True), (0.14, 0.14, False), (5.0, 0.12, False), (5.0, None, False),
    ]:
        distances = np.where(beams == direction + beside, np.nan if one is None else one, behind)
        seen = in_front_of_the_lidar(distances, beams)[~np.isnan(distances)]
        assert _looked_past(point, seen, pose).tolist() == [gone], (behind, one)


def test_a_few_stray_points_beside_a_blind_spot_do_not_add_up(base):
    """Fewer than count as an obstacle, but there again in every scan."""
    base.blind_spots = False
    base.obstacle = [in_map(base.pose, 0.43, left)[:2] for left in (0.0, 0.01)]
    time.sleep(0.5)
    handle, goal = drive_towards(base, 0.3, 0.0, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert min(base.left_arm_factors(), default=1.0) > 0.0


def test_lone_points_seen_one_after_another_in_a_blind_spot_are_not_remembered(base):
    base.blind_spots = False
    for left in np.arange(-0.05, 0.06, 0.02):
        base.obstacle = [in_map(base.pose, 0.42, left)[:2]]
        time.sleep(0.3)
    base.obstacle = []
    handle, goal = drive_towards(base, 0.3, 0.0, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert min(base.left_arm_factors(), default=1.0) > 0.0


def test_an_obstacle_out_of_the_lidars_sight_counts_for_the_next_goal_too(base):
    base.put_thin_leg(0.0, -0.41)
    handle, _ = drive_towards(base, 0.0, -0.1, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    start = list(base.pose)
    handle, _ = drive_towards(base, 0.0, -0.1, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert math.dist(start[:2], base.pose[:2]) < 0.02
    # Once the base has moved away the lidar sees that place again, and that the leg is gone.
    handle, _ = drive_towards(base, 0.0, 0.2, 0.0, 2.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    base.obstacle = []
    time.sleep(0.2)
    handle, goal = drive_towards(base, 0.0, -0.4, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04


def test_cancel_and_a_new_goal_end_a_hold(base):
    base.put_leg(0.6, 0.0)
    held = lambda: base.factors and base.left_arm_factors()[-1] == 0.0      # noqa: E731
    handle, _ = drive_towards(base, 1.0, 0.0, 0.0, 4.0)
    wait_for(held)
    wait(handle.cancel_goal_async())
    assert wait(handle.get_result_async()).status == GoalStatus.STATUS_CANCELED
    wait_for(lambda: base.left_arm_factors()[-1] == 1.0)

    first, _ = drive_towards(base, 1.0, 0.0, 0.0, 4.0)
    wait_for(held)
    second, goal = drive_towards(base, -0.3, 0.0, 0.0, 2.0)
    assert wait(first.get_result_async()).status == GoalStatus.STATUS_ABORTED
    outcome = wait(second.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string
    assert math.dist(goal[:2], base.pose[:2]) < 0.04
    assert base.events == []


def test_the_base_does_not_drive_without_the_lidar(base):
    base.lidar_works = False
    time.sleep(1.2)
    start = list(base.pose)
    handle, _ = send(base, 0.5, 0.0, 0.0, 3.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_ABORTED
    assert "no lidar scan" in outcome.result.error_string
    assert math.dist(start[:2], base.pose[:2]) < 0.001


def test_a_plan_that_leaves_the_base_does_not_need_the_lidar(base):
    base.lidar_works = False
    time.sleep(1.2)
    handle, _ = send(base, 0.0, 0.0, 0.0, 1.0)
    outcome = wait(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string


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
