#!/usr/bin/env python3
"""
Base controller for MoveIt's whole_body* groups, started by moveit_only.launch.py with a map frame.

MoveIt has no controller for the planar virtual_joint (map -> base_footprint). With
trajectory_execution.control_multi_dof_joint_variables: true it sends the base part of a trajectory as joints
virtual_joint/x, virtual_joint/y, virtual_joint/theta to the FollowJointTrajectory action
/base_controller/follow_joint_trajectory served here. The arm and lift parts go to their own ros2_control
controllers at the same time, as usual.

Tracking: reference pose (linear interpolation of the trajectory) plus a feed-forward velocity and a proportional
correction on the TF pose map -> base_footprint, rotated into the base frame and published as TwistStamped on
/cmd_vel (twist_mux input; not checked by Nav2's collision monitor).

Obstacles: with a scan_topic, the controller simulates where it will drive the base in the next look_ahead seconds, and
for at least LOOK_DISTANCE, and checks the lidar's points against the footprint there. While enough of them come within
scan_margin of it, or while there is no scan, base and arms hold; after blocked_timeout the goal fails. Nav2's collision
monitor is no option here: its fixed zones stop the base beside the furniture that a reach ends at. This check follows
the motion, so driving along or away from an obstacle is free. The lidar sees one plane (0.3 m above the floor): neither
feet nor tabletops, but also the robot's own hand, held object or cable when it hangs that low outside the scan's
range_min. It also has blind spots around the base (_hidden). What was seen before it got into one is remembered until the
base has moved away from it or a lidar sees something behind it; what already stood there when the node started is not
known.

Staying together: the arms do not wait for the base by themselves. The trajectory clock here slows down while the
base is behind its reference (position error from slow_error to stop_error, heading error from slow_error_theta to
stop_error_theta) and where the plan is faster than the base may drive. The same factor goes to every controller in
scaled_controllers as /<controller>/speed_scaling_input (1: planned speed, 0: hold), so all parts stay on one path.
The real lift ignores it.

Failures stop everything: a base that does not catch up within stall_time, no fresh pose for pose_timeout, or a goal
missed after settle_time aborts the goal, and "stop" on /trajectory_execution_event makes move_group stop the arms
and the lift (it does not stop them when only one controller aborts). The same happens when this node shuts down
during a motion, and when it starts: a run that crashed may have left the arms moving on their own. A newer goal
replaces the running one.
"""
import bisect
import math
import signal
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import SpeedScalingFactor
from geometry_msgs.msg import TwistStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

JOINTS = ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"]
PERIOD = 0.02          # s, control period
STOP_HOLD = 0.5        # s the arms stay paused after a failure: time for move_group to cancel them
MOVE_GROUP_WAIT = 2.0  # s to look for a running move_group at startup
FACTOR_STEP = 0.02     # smaller changes of the speed factor are not published
LOOK_STEP = PERIOD     # s, step of the simulated motion that is checked against the scan (longer: brakes too late)
LOOK_DISTANCE = 0.05   # m to look ahead at least, however slow the base is (turns: at its corners)
LOOK_LIMIT = 4.0       # s to look ahead at most for that
LOOK_SPACING = 0.01    # m between the poses that are checked
LOOK_HELD = 2.0        # times as far while holding: a base at rest gets less far in the same time and would go on
CLOSER = 0.02          # m a point must come closer to be in the way: a point beside the base is not
CLOSER_INSIDE = 0.005  # m, the same for a point that ends up inside the footprint
MIN_POINTS = 4         # fewer points in the way are noise, as in Nav2's collision monitor
GONE_INSIDE = 0.02     # m inside the footprint where a point the lidar no longer sees cannot be: the base is there
CLEAR_TIME = 0.3       # s without an obstacle before a held motion goes on: a few scans
# Outline of the base (convex, counterclockwise): FootprintApproach of Nav2's collision monitor.
FOOTPRINT = np.array([
    (0.300, 0.000), (0.275, 0.120), (0.180, 0.210), (0.133, 0.239), (-0.205, 0.239), (-0.285, 0.159),
    (-0.285, -0.159), (-0.205, -0.239), (0.133, -0.239), (0.180, -0.210), (0.275, -0.120)])
FOOTPRINT_RADIUS = 0.35   # m from the base's center to its farthest corner (0.33), and a little more
_EDGES = np.roll(FOOTPRINT, -1, axis=0) - FOOTPRINT
_OUTWARD = np.stack([_EDGES[:, 1], -_EDGES[:, 0]], axis=1) / np.linalg.norm(_EDGES, axis=1)[:, None]
_OFFSETS = np.sum(FOOTPRINT * _OUTWARD, axis=1)
# The two lidars that dual_laser_merger combines into the scan, one looking forward and one backward.
LIDAR_X = 0.235           # m in front of and behind the base's center (front_lidar_link, back_lidar_link)
LIDAR_VIEW = 2.093        # rad to both sides (dual_lidar_config.yml, mujoco_plugins.yaml)
LIDAR_NEAR = 0.18         # m, closest it sees (mujoco_plugins.yaml; the real ones may see closer)
HIDDEN_MARGIN = 0.03      # m the blind spots are taken larger, for errors of pose and range
LOOKED_PAST = 10          # degrees to both sides of a point, 2 cm at 0.1 m from the lidar (_looked_past)
NEIGHBOR = 0.03           # m within which a scan has another point next to one that is remembered: lone ones are noise
REMEMBERED_SPACING = 0.005    # m between remembered points: each scan brings those at the edge again


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _planar(tf):
    """[x, y, yaw] of a TransformStamped."""
    return [tf.transform.translation.x, tf.transform.translation.y, _yaw(tf.transform.rotation)]


def _ramp(error, slow, stop):
    """1 up to `slow`, 0 from `stop`, linear in between."""
    return min(1.0, max(0.0, (stop - error) / (stop - slow)))


def _clearance(points, pose):
    """How far each point (N x 2) is outside the footprint of a base at `pose`, in m; negative inside it.

    The distance to the nearest line through an edge, so up to a few centimetres too small beside a corner."""
    return np.max(_in_base(points, pose) @ _OUTWARD.T - _OFFSETS, axis=1)


def _in_base(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (points - pose[:2]) @ np.array([[c, -s], [s, c]])


def _near(points, others, distance):
    """How many of `others` (M x 2) are within `distance` of each point (N x 2)."""
    if not len(points):
        return np.zeros(0, int)
    others = others[np.all((others > points.min(axis=0) - distance) & (others < points.max(axis=0) + distance), axis=1)]
    return np.count_nonzero(np.sum((points[:, None] - others) ** 2, axis=2) < distance ** 2, axis=1)


def _hidden(points, pose, range_min):
    """Which points (N x 2) are in a blind spot of the scan around a base at `pose`.

    That is closer than range_min to the base's center, too close to a lidar, or beside the base between the fields of
    view of the two: a triangle on each side that reaches 0.41 m from the center, 17 cm beside the base."""
    along, beside = np.abs(_in_base(points, pose)).T       # the blind spots are the same on all four sides
    return (np.hypot(along, beside) < range_min + HIDDEN_MARGIN) \
        | (np.hypot(along - LIDAR_X, beside) < LIDAR_NEAR + HIDDEN_MARGIN) \
        | (beside < (LIDAR_X + HIDDEN_MARGIN - along) * math.tan(math.pi - LIDAR_VIEW))


def _looked_past(points, seen, pose):
    """Which points (N x 2) right in front of a lidar are gone: it has `seen` something farther away behind them.

    It must have in every direction within LOOKED_PAST degrees, so not only past the edge of what stands there. Farther
    to the side than 60 degrees it could have been the other lidar."""
    gone = np.zeros(len(points), bool)
    if not len(points):
        return gone
    window = np.clip(np.arange(121)[:, None] + np.arange(-LOOKED_PAST, LOOKED_PAST + 1), 0, 120)
    for towards in (1.0, -1.0):
        def polar(p):
            ahead, left = (_in_base(p, pose) * towards - (LIDAR_X, 0.0)).T
            directions = np.round(np.degrees(np.arctan2(left, ahead))).astype(int) + 60
            return directions, np.hypot(ahead, left), (directions >= 0) & (directions <= 120)
        directions, distances, in_view = polar(seen)
        nearest = np.full(121, np.inf)
        np.minimum.at(nearest, directions[in_view], distances[in_view])
        nearest[np.isinf(nearest)] = 0.0           # nothing seen there: too close to the lidar, or out of its range
        directions, distances, in_view = polar(points)
        gone[in_view] |= nearest[window].min(axis=1)[directions[in_view]] > distances[in_view] + HIDDEN_MARGIN
    return gone


class BaseTrajectory:
    """The base part of a trajectory, interpolated linearly. Joints missing from it stay at `start`."""

    def __init__(self, traj, start):
        self.start = start
        index = {name: i for i, name in enumerate(traj.joint_names)}
        self.times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in traj.points]
        self.points = [[p.positions[index[j]] if j in index else start[k] for k, j in enumerate(JOINTS)]
                       for p in traj.points]
        for previous, point in zip(self.points, self.points[1:]):
            point[2] = previous[2] + _wrap(point[2] - previous[2])
        self.duration = self.times[-1]
        self.drives = any(math.dist(p[:2], start[:2]) > 0.01 or abs(_wrap(p[2] - start[2])) > 0.01
                          for p in self.points)

    def pose(self, t):
        if t <= self.times[0]:
            return self.points[0]
        if t >= self.duration:
            return self.points[-1]
        hi = bisect.bisect_left(self.times, t)
        a = (t - self.times[hi - 1]) / max(self.times[hi] - self.times[hi - 1], 1e-9)
        return [x0 + a * (x1 - x0) for x0, x1 in zip(self.points[hi - 1], self.points[hi])]

    def velocity(self, t, h=0.05):
        """At planned speed; zero at the end."""
        if t >= self.duration:
            return [0.0, 0.0, 0.0]
        return [(a - b) / (2 * h) for a, b in zip(self.pose(t + h), self.pose(t - h))]

    def error(self, t, pose):
        """How far `pose` is from the reference: (m, rad)."""
        reference = self.pose(t)
        return math.dist(reference[:2], pose[:2]), abs(_wrap(reference[2] - pose[2]))


class BaseTrajectoryController(Node):
    def __init__(self):
        super().__init__("base_trajectory_controller")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self._map_frame = p("map_frame", "map")
        self._base_frame = p("base_frame", "base_footprint")
        self._kp_xy, self._kp_theta = p("kp_xy", 1.5), p("kp_theta", 1.5)
        self._max_speed, self._max_omega = p("max_speed", 0.5), p("max_omega", 1.0)
        self._slow_xy, self._stop_xy = p("slow_error", 0.05), p("stop_error", 0.15)                       # m
        self._slow_theta, self._stop_theta = p("slow_error_theta", 0.1), p("stop_error_theta", 0.3)       # rad
        self._goal_tol_xy, self._goal_tol_theta = p("goal_tolerance_xy", 0.03), p("goal_tolerance_theta", 0.05)
        self._settle_time = p("settle_time", 3.0)
        self._stall_time = p("stall_time", 3.0)
        self._max_tf_age = p("max_tf_age", 0.5)        # s; older poses count as missing (0: not checked)
        self._pose_timeout = p("pose_timeout", 1.0)
        # command slew limits (base frame): no velocity steps, also not when stopping
        self._max_accel, self._max_alpha = p("max_accel", 0.6), p("max_alpha", 1.2)
        self._cmd = [0.0, 0.0, 0.0]
        self._last_t = None
        self._tf = Buffer()
        TransformListener(self._tf, self)
        scan_topic = p("scan_topic", "")               # "": no obstacle check
        self._look_ahead, self._scan_margin = p("look_ahead", 1.0), p("scan_margin", 0.03)       # s, m
        self._scan_timeout, self._blocked_timeout = p("scan_timeout", 1.0), p("blocked_timeout", 5.0)
        self._check_scan = bool(scan_topic)
        self._seen = self._remembered = np.empty((0, 2))   # points in the map frame: of the last scan, in blind spots
        self._scan = None                              # (time it came, both of these) for _obstacle
        if self._check_scan:
            self.create_subscription(LaserScan, scan_topic, self._on_scan, qos_profile_sensor_data)
        self._pub = self.create_publisher(TwistStamped, p("cmd_vel_topic", "/cmd_vel"), 10)
        self._stop_pub = self.create_publisher(String, "/trajectory_execution_event", 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        controllers = p("scaled_controllers",
                        ["left_joint_trajectory_controller", "right_joint_trajectory_controller", "lift_controller"])
        self._factor_pubs = [self.create_publisher(SpeedScalingFactor, f"/{c}/speed_scaling_input", latched)
                             for c in controllers if c]
        self._factor = None
        self._stop_leftovers()
        self._running = threading.Lock()      # held by the goal that drives the base
        self._newest = None                   # goal that may drive the base; older ones give up
        self._closing = False
        ActionServer(self, FollowJointTrajectory, "/base_controller/follow_joint_trajectory",
                     execute_callback=self._execute, goal_callback=self._on_goal,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT,
                     callback_group=ReentrantCallbackGroup())
        self.get_logger().info(f"base_controller: virtual_joint/{{x,y,theta}} in {self._map_frame} -> /cmd_vel")

    def _stop_leftovers(self):
        """Stops a motion that a crashed run left without its base, then lets the arms run at normal speed."""
        self._set_factor(0.0)
        end = time.monotonic() + MOVE_GROUP_WAIT
        while self._stop_pub.get_subscription_count() == 0 and time.monotonic() < end:
            time.sleep(0.05)
        self._stop_pub.publish(String(data="stop"))
        time.sleep(STOP_HOLD)
        self._set_factor(1.0)

    # ---- inputs and outputs ----

    def _on_goal(self, goal):
        names, points = list(goal.trajectory.joint_names), goal.trajectory.points
        if not names or not set(names) <= set(JOINTS) or not points \
                or any(len(p.positions) != len(names) for p in points):
            self.get_logger().error(f"rejecting goal with joints {names} and {len(points)} points")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _pose(self):
        """[x, y, yaw] of the base in the map frame, or None without a fresh one."""
        try:
            tf = self._tf.lookup_transform(self._map_frame, self._base_frame, Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if 0.0 < self._max_tf_age < age:
            return None
        return _planar(tf)

    def _on_scan(self, scan):
        """Keeps the points of a scan in the map frame. Its own frame is level.

        Points of earlier scans that are in a blind spot now are kept until the base has moved away from them, or
        until a lidar sees that they are gone."""
        if self._pose() is None:
            return
        try:
            try:
                tf = self._tf.lookup_transform(self._map_frame, scan.header.frame_id, Time.from_msg(scan.header.stamp))
            except TransformException:       # often the scan is a little ahead of the odometry
                tf = self._tf.lookup_transform(self._map_frame, scan.header.frame_id, Time())
            pose = _planar(self._tf.lookup_transform(self._map_frame, self._base_frame, Time.from_msg(tf.header.stamp)))
        except TransformException:
            return
        x, y, yaw = _planar(tf)
        ranges = np.asarray(scan.ranges)
        angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges)) + yaw
        hit = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        ranges, angles = ranges[hit], angles[hit]
        points = np.array([x, y]) + ranges[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)

        hidden = self._seen[_hidden(self._seen, pose, scan.range_min)]
        hidden = hidden[np.unique(np.round(hidden / REMEMBERED_SPACING), axis=0, return_index=True)[1]]
        hidden = hidden[_near(hidden, self._remembered, REMEMBERED_SPACING) == 0]
        hidden = hidden[_near(hidden, self._seen, NEIGHBOR) > 1]
        known = np.concatenate([self._remembered, hidden])
        known = known[_hidden(known, pose, scan.range_min) & (_clearance(known, pose) > -GONE_INSIDE)]
        self._remembered = known[~_looked_past(known, points, pose)]
        self._seen = points
        self._scan = (self.get_clock().now(), self._seen, self._remembered)

    def _way_ahead(self, trajectory, t, pose, held):
        """The poses the base takes next if nothing stops it: the control law of _run, simulated from `pose` at
        trajectory time t with the present command and factor."""
        def moved(a, b):
            return math.dist(a[:2], b[:2]) + FOOTPRINT_RADIUS * abs(a[2] - b[2])
        far = LOOK_HELD if held else 1.0
        start, way = pose, [pose]
        farthest, turn = 0.0, pose             # m from way[-1], and the pose there
        command, factor, arrived = self._cmd, self._factor, False
        for step in range(1, round(far * LOOK_LIMIT / LOOK_STEP) + 1):
            t = min(trajectory.duration, t + LOOK_STEP * factor)
            factor = self._allowed_factor(trajectory, t, pose)
            arrived = arrived or self._arrived(trajectory, t, pose)
            wanted = (0.0, 0.0, 0.0) if arrived else self._wanted_command(trajectory, t, pose, factor)
            command = self._slewed(command, wanted, LOOK_STEP)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            pose = [pose[0] + (c * command[0] - s * command[1]) * LOOK_STEP,
                    pose[1] + (s * command[0] + c * command[1]) * LOOK_STEP,
                    pose[2] + command[2] * LOOK_STEP]
            gone = moved(pose, way[-1])
            if gone < farthest - 0.001:        # it turned back: check the pose where it did
                way.append(turn)
                gone, farthest = moved(pose, turn), 0.0
            if gone >= LOOK_SPACING:
                way.append(pose)
                farthest = 0.0
            elif gone > farthest:
                farthest, turn = gone, pose
            if arrived and not any(command):
                break
            if step * LOOK_STEP >= far * self._look_ahead and moved(pose, start) >= far * LOOK_DISTANCE:
                break
        return way[1:] + [pose]

    def _obstacle(self, trajectory, t, pose, held=False):
        """What keeps the base from driving on from `pose` at trajectory time t, or None."""
        if not self._check_scan or not trajectory.drives:
            return None
        scan = self._scan
        if scan is None or (self.get_clock().now() - scan[0]).nanoseconds * 1e-9 > self._scan_timeout:
            return f"no lidar scan for {self._scan_timeout:.1f} s"
        points = np.concatenate(scan[1:])
        remembered = np.arange(len(points)) >= len(scan[1])
        way = self._way_ahead(trajectory, t, pose, held)
        # Only the points in reach: checking a whole scan takes most of a control period.
        reach = FOOTPRINT_RADIUS + self._scan_margin + max(math.dist(p[:2], pose[:2]) for p in way)
        reached = np.sum((points - pose[:2]) ** 2, axis=1) < reach ** 2
        points, remembered = points[reached], remembered[reached]
        now = _clearance(points, pose)
        # Measured from the start of the motion too: a slow or slanting approach gains little in one look ahead.
        room = np.maximum(now, _clearance(points, trajectory.start))
        for ahead_pose in way:
            ahead = _clearance(points, ahead_pose)
            in_the_way = np.where(ahead < 0.0, (ahead < now) & (ahead < room - CLOSER_INSIDE),
                                  (ahead < self._scan_margin) & (ahead < now - CLOSER_INSIDE) & (ahead < room - CLOSER))
            # Counted apart: at the edge of a blind spot a point is in both.
            if max(np.bincount(remembered[in_the_way], minlength=1)) >= MIN_POINTS:
                return f"the lidar sees an obstacle in the path, {max(0.0, now[in_the_way].min()):.2f} m from the base"
        return None

    def _set_factor(self, factor):
        """Sends the speed factor to the arm and lift controllers; self._factor is the one they have."""
        if factor == self._factor:
            return
        if self._factor is not None and 0.0 < factor < 1.0 and abs(factor - self._factor) < FACTOR_STEP:
            return
        self._factor = factor
        for pub in self._factor_pubs:
            pub.publish(SpeedScalingFactor(factor=factor))

    def _publish(self, vx, vy, wz):
        """Publishes the command with its change limited to max_accel / max_alpha per second."""
        now = time.monotonic()
        dt = PERIOD if self._last_t is None else min(max(now - self._last_t, 1e-3), 0.1)
        self._last_t = now
        self._cmd = self._slewed(self._cmd, (vx, vy, wz), dt)
        self._send(*self._cmd)

    def _slewed(self, command, wanted, dt):
        """`command` changed towards `wanted` as far as the slew limits allow in dt."""
        limits = (self._max_accel * dt, self._max_accel * dt, self._max_alpha * dt)
        return [c + max(-l, min(l, w - c)) for c, w, l in zip(command, wanted, limits)]

    def _send(self, vx, vy, wz):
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
            time.sleep(PERIOD)
        self._cmd = [0.0, 0.0, 0.0]
        self._send(0.0, 0.0, 0.0)

    # ---- action ----

    def _execute(self, goal_handle):
        self._newest = goal_handle
        with self._running:
            self._last_t = None
            self._set_factor(1.0)
            code, message = self._run(goal_handle)
            failed = code not in (None, FollowJointTrajectory.Result.SUCCESSFUL)
            if failed:
                # The arms hold while the base brakes, and until move_group has cancelled them.
                self._set_factor(0.0)
                self._stop_pub.publish(String(data="stop"))
            self._ramp_down()
            if failed:
                self.get_logger().error(f"{message}; base stopped")
                time.sleep(STOP_HOLD)
            self._set_factor(1.0)
        result = FollowJointTrajectory.Result()
        result.error_string = message
        if code == FollowJointTrajectory.Result.SUCCESSFUL:
            goal_handle.succeed()
        elif failed:               # also when move_group has cancelled the goal on the "stop" above
            result.error_code = code
            goal_handle.abort()
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _run(self, goal_handle):
        """Drives the base along the goal; returns (result code, message), code None if it was told to stop."""
        Result = FollowJointTrajectory.Result
        clock = self.get_clock()
        trajectory = None
        t = 0.0                    # trajectory clock
        last = clock.now()
        without_pose = blocked = clear = stalled = settling = 0.0      # s
        obstacle = None            # what the motion holds for
        error_xy = error_theta = 0.0
        while True:
            if goal_handle.is_cancel_requested:
                return None, "canceled"
            if self._newest is not goal_handle:
                return None, "replaced by a newer goal"
            if self._closing or not rclpy.ok():
                return Result.PATH_TOLERANCE_VIOLATED, "shutting down"
            now = clock.now()
            dt = max(0.0, (now - last).nanoseconds * 1e-9)
            last = now

            pose = self._pose()
            if pose is None:
                # hold instead of driving on blind; continue if the pose comes back in time
                self._set_factor(0.0)
                self._publish(0.0, 0.0, 0.0)
                clear = 0.0        # the scans are not checked meanwhile
                without_pose += dt
                if without_pose > self._pose_timeout:
                    return Result.PATH_TOLERANCE_VIOLATED, (
                        f"no fresh {self._map_frame} -> {self._base_frame} for {self._pose_timeout:.1f} s")
                time.sleep(PERIOD)
                continue
            without_pose = 0.0
            if trajectory is None:
                trajectory = BaseTrajectory(goal_handle.request.trajectory, pose)

            seen = self._obstacle(trajectory, t, pose, held=obstacle is not None)
            if seen:
                if obstacle is None:
                    self.get_logger().warning(f"holding: {seen}")
                obstacle, clear = seen, 0.0
            elif obstacle:
                clear += dt
                if clear > CLEAR_TIME:
                    obstacle = None
            if obstacle:
                # hold; drive on if it leaves in time
                self._set_factor(0.0)
                self._publish(0.0, 0.0, 0.0)
                blocked += dt
                if blocked > self._blocked_timeout:
                    return Result.PATH_TOLERANCE_VIOLATED, f"blocked for {self._blocked_timeout:.1f} s: {obstacle}"
                time.sleep(PERIOD)
                continue
            blocked = max(0.0, blocked - dt)       # not to zero: an obstacle that comes and goes adds up

            # The controllers ran at the factor they had during this period, so the clock advances with the same one.
            t = min(trajectory.duration, t + dt * self._factor)
            # _way_ahead simulates these three steps.
            self._set_factor(self._allowed_factor(trajectory, t, pose))
            self._publish(*self._wanted_command(trajectory, t, pose, self._factor))
            if self._arrived(trajectory, t, pose):
                return Result.SUCCESSFUL, ""

            error_xy, error_theta = trajectory.error(t, pose)
            if t >= trajectory.duration:
                settling += dt
                if settling > self._settle_time:
                    return Result.GOAL_TOLERANCE_VIOLATED, (
                        f"base {error_xy:.3f} m and {error_theta:.3f} rad from its goal after {self._settle_time:.1f} s")
            stalled = stalled + dt if self._factor == 0.0 else 0.0
            if stalled > self._stall_time:
                return Result.PATH_TOLERANCE_VIOLATED, (
                    f"base stuck {error_xy:.3f} m and {error_theta:.3f} rad behind its path for {self._stall_time:.1f} s")
            time.sleep(PERIOD)

    def _arrived(self, trajectory, t, pose):
        error_xy, error_theta = trajectory.error(t, pose)
        return t >= trajectory.duration and error_xy < self._goal_tol_xy and error_theta < self._goal_tol_theta

    def _wanted_command(self, trajectory, t, pose, factor):
        """Velocity in the base frame that follows the trajectory from `pose` at trajectory time t."""
        reference, planned = trajectory.pose(t), trajectory.velocity(t)
        vx = planned[0] * factor + self._kp_xy * (reference[0] - pose[0])
        vy = planned[1] * factor + self._kp_xy * (reference[1] - pose[1])
        wz = planned[2] * factor + self._kp_theta * _wrap(reference[2] - pose[2])
        speed = math.hypot(vx, vy)
        if speed > self._max_speed:
            vx, vy = vx * self._max_speed / speed, vy * self._max_speed / speed
        wz = max(-self._max_omega, min(self._max_omega, wz))
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return c * vx + s * vy, -s * vx + c * vy, wz

    def _allowed_factor(self, trajectory, t, pose):
        """Speed factor for the planned base velocity and the tracking errors; 1 at the end."""
        if t >= trajectory.duration:
            return 1.0
        planned = trajectory.velocity(t)
        error_xy, error_theta = trajectory.error(t, pose)
        factor = min(_ramp(error_xy, self._slow_xy, self._stop_xy),
                     _ramp(error_theta, self._slow_theta, self._stop_theta))
        # Below the speed limits, so that the correction can still catch up.
        speed, omega = math.hypot(planned[0], planned[1]), abs(planned[2])
        if speed > 0.0:
            factor = min(factor, 0.8 * self._max_speed / speed)
        if omega > 0.0:
            factor = min(factor, 0.8 * self._max_omega / omega)
        return factor

    def close(self):
        """Stops a running motion, arms included, and lets the arms run at normal speed again."""
        self._closing = True
        if self._running.acquire(timeout=3.0):
            self._running.release()
        self._send(0.0, 0.0, 0.0)
        self._set_factor(1.0)


def main():
    # Own signal handling: rclpy's would shut the context down before the base gets its zero command.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    node = BaseTrajectoryController()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    while not stop.is_set():
        executor.spin_once(timeout_sec=0.2)
    node.close()
    executor.shutdown(timeout_sec=1.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
