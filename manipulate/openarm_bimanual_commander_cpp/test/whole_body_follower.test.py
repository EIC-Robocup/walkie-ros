"""The real base follower against a simulated base, without move_group.

The test plays everything around the follower: the base, which integrates the commands into
odom -> base_footprint, localization's map -> odom, the commander's heartbeat, the
collision monitor's state and MoveIt's goals. Needs a running Zenoh router, as every launch
test on this workspace does. Exit codes are not asserted: libzenohc can abort during
shutdown.
"""
import collections
import math
import threading
import time
import unittest

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Transform, TransformStamped, Twist, TwistStamped
from launch import LaunchDescription
from launch_ros.actions import Node
import launch_testing
from nav2_msgs.msg import CollisionMonitorState
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import MultiDOFJointTrajectoryPoint

COMMANDER_TIMEOUT = 1.0
START = (0.5, -0.2, 1.0)
SPEED = 0.12
# The follower answers within a few control ticks, and the machine may be loaded.
PROMPT = 1.5
# The follower's default acceleration limits, on each axis of the map.
MAX_LINEAR_ACCELERATION = 0.3
MAX_ANGULAR_ACCELERATION = 0.6


def compose(frame, local):
    """Return the planar pose `local`, given in `frame`, in the parent of `frame`."""
    x, y, yaw = frame
    return [
        x + math.cos(yaw) * local[0] - math.sin(yaw) * local[1],
        y + math.sin(yaw) * local[0] + math.cos(yaw) * local[1],
        yaw + local[2],
    ]


def in_map(command, yaw=START[2]):
    """Return a body-frame command in the map frame, for a base at the plan's heading."""
    vx, vy, vyaw = command
    return (math.cos(yaw) * vx - math.sin(yaw) * vy, math.sin(yaw) * vx + math.cos(yaw) * vy, vyaw)


def planar_transform(stamp, parent, child, pose):
    transform = TransformStamped()
    transform.header.stamp = stamp
    transform.header.frame_id = parent
    transform.child_frame_id = child
    transform.transform.translation.x = pose[0]
    transform.transform.translation.y = pose[1]
    transform.transform.rotation.z = math.sin(pose[2] / 2.0)
    transform.transform.rotation.w = math.cos(pose[2] / 2.0)
    return transform


@pytest.mark.launch_test
def generate_test_description():
    follower = Node(
        package='openarm_bimanual_commander_cpp',
        executable='whole_body_base_follower',
        output='screen',
        parameters=[{'commander_timeout': COMMANDER_TIMEOUT}],
    )
    return LaunchDescription([follower, launch_testing.actions.ReadyToTest()])


def line_goal(start, duration, speed=SPEED):
    """Return a goal along map x from the start pose, at constant speed and heading."""
    goal = FollowJointTrajectory.Goal()
    goal.multi_dof_trajectory.joint_names = ['virtual_joint']
    x, y, yaw = start
    steps = max(1, int(duration / 0.1))
    for step in range(steps + 1):
        time_from_start = duration * step / steps
        transform = Transform()
        transform.translation.x = x + speed * time_from_start
        transform.translation.y = y
        transform.rotation.z = math.sin(yaw / 2.0)
        transform.rotation.w = math.cos(yaw / 2.0)
        velocity = Twist()
        velocity.linear.x = speed if step < steps else 0.0
        point = MultiDOFJointTrajectoryPoint(transforms=[transform], velocities=[velocity])
        point.time_from_start.sec = int(time_from_start)
        point.time_from_start.nanosec = int((time_from_start % 1.0) * 1e9)
        goal.multi_dof_trajectory.points.append(point)
    return goal


class World:
    """Everything around the follower, on its own executor."""

    def __init__(self):
        self.node = rclpy.create_node('whole_body_follower_test')
        self.lock = threading.Lock()
        self.reset()
        self.transforms = TransformBroadcaster(self.node)
        self.heartbeat = self.node.create_publisher(Bool, '/whole_body/commander_alive', 10)
        self.events = self.node.create_publisher(String, '/trajectory_execution_event', 10)
        self.monitor = self.node.create_publisher(
            CollisionMonitorState, '/collision_monitor_state', 10)
        self.node.create_subscription(TwistStamped, '/cmd_vel_smoothed', self.on_command, 50)
        self.node.create_subscription(String, '/trajectory_execution_event', self.on_event, 10)
        self.action = ActionClient(
            self.node, FollowJointTrajectory, '/base_controller/follow_joint_trajectory')
        self.last_tick = time.monotonic()
        self.node.create_timer(0.02, self.tick)
        self.node.create_timer(0.1, self.beat)
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def reset(self):
        with self.lock:
            # odom -> base_footprint, which integrates the commands as the real omni
            # controller does, and map -> odom, which localization moves.
            self.pose = list(START)
            self.map_odom = (0.0, 0.0, 0.0)
            self.twist = (0.0, 0.0, 0.0)
            self.commands = []
            self.command_stamps = []
            self.stops = 0
            self.commander_alive = True
            # Whether the heartbeat reports a running whole-body motion.
            self.commander_executing = False
            # The fraction of each command the base carries out.
            self.command_scale = 1.0
            self.publish_tf = True
            # Seconds by which the published transforms trail the base, with their own
            # stamps, as a loaded odometry or localization pipeline delivers them.
            self.tf_delay = 0.0
            self.history = collections.deque()
            self.follow_commands = True
            # What the real monitor does with a zero command when nothing is in the polygon.
            self.monitor_clears_on_command = False

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()

    def on_command(self, message):
        twist = message.twist
        command = (twist.linear.x, twist.linear.y, twist.angular.z)
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        clear = False
        with self.lock:
            self.commands.append(command)
            self.command_stamps.append(stamp)
            if self.follow_commands:
                self.twist = tuple(self.command_scale * value for value in command)
            clear = self.monitor_clears_on_command
        if clear:
            self.set_monitor(CollisionMonitorState.DO_NOTHING, '')

    def on_event(self, message):
        if message.data == 'stop':
            with self.lock:
                self.stops += 1

    def tick(self):
        now = time.monotonic()
        elapsed = now - self.last_tick
        self.last_tick = now
        stamp = self.node.get_clock().now()
        with self.lock:
            vx, vy, vyaw = self.twist
            yaw = self.pose[2]
            self.pose[0] += (math.cos(yaw) * vx - math.sin(yaw) * vy) * elapsed
            self.pose[1] += (math.sin(yaw) * vx + math.cos(yaw) * vy) * elapsed
            self.pose[2] += vyaw * elapsed
            self.history.append((stamp, self.map_odom, list(self.pose)))
            while len(self.history) > 1 and \
                    (stamp - self.history[1][0]).nanoseconds >= self.tf_delay * 1e9:
                self.history.popleft()
            stamp, map_odom, odom_base = self.history[0]
            publish = self.publish_tf
        if not publish:
            return
        self.transforms.sendTransform([
            planar_transform(stamp.to_msg(), 'map', 'odom', map_odom),
            planar_transform(stamp.to_msg(), 'odom', 'base_footprint', odom_base),
        ])

    def beat(self):
        with self.lock:
            alive = self.commander_alive
            executing = self.commander_executing
        if alive:
            self.heartbeat.publish(Bool(data=executing))

    def set_monitor(self, action_type, polygon):
        self.monitor.publish(CollisionMonitorState(action_type=action_type, polygon_name=polygon))

    def set(self, **values):
        with self.lock:
            for name, value in values.items():
                setattr(self, name, value)

    def get_commands(self):
        with self.lock:
            return list(self.commands)

    def get_stamped_commands(self):
        with self.lock:
            return list(zip(self.command_stamps, self.commands))

    def get_pose(self):
        """Return where localization puts the base in the map."""
        with self.lock:
            return compose(self.map_odom, self.pose)

    def shift_localization(self, dx=0.0, dy=0.0, dyaw=0.0):
        """Move map -> odom so that localization puts the base dx, dy and dyaw further on.

        The base turns about its own centre, as an AMCL correction of its heading does.
        """
        with self.lock:
            x, y, yaw = compose(self.map_odom, self.pose)
            x, y, yaw = x + dx, y + dy, yaw + dyaw
            odom_x, odom_y, odom_yaw = self.pose
            turn = yaw - odom_yaw
            self.map_odom = (
                x - math.cos(turn) * odom_x + math.sin(turn) * odom_y,
                y - math.sin(turn) * odom_x - math.cos(turn) * odom_y,
                turn,
            )

    def get_stops(self):
        with self.lock:
            return self.stops

    def wait_for_commands(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(any(value != 0.0 for value in command) for command in self.get_commands()):
                return True
            time.sleep(0.01)
        return False

    @staticmethod
    def wait(future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert future.done(), f'No answer in {timeout} s'
        return future.result()


class TestWholeBodyFollower(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.world = World()
        assert cls.world.action.wait_for_server(timeout_sec=60.0), 'The follower did not start'
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and \
                cls.world.monitor.get_subscription_count() == 0:
            time.sleep(0.1)
        assert cls.world.monitor.get_subscription_count() > 0
        time.sleep(1.0)

    @classmethod
    def tearDownClass(cls):
        cls.world.close()
        rclpy.try_shutdown()

    def setUp(self):
        self.world.reset()
        self.world.set_monitor(CollisionMonitorState.DO_NOTHING, '')
        # The follower needs a fresh transform and a heartbeat again, and the previous
        # test's last commands have to clear the subscription.
        time.sleep(0.5)
        self.world.set(commands=[], command_stamps=[], stops=0, twist=(0.0, 0.0, 0.0))
        self.handles = []

    def tearDown(self):
        # A failed test can leave a goal running, and the follower takes one at a time.
        for handle in self.handles:
            self.world.wait(handle.cancel_goal_async(), 5.0)
        time.sleep(0.1)

    def send(self, goal):
        handle = self.world.wait(self.world.action.send_goal_async(goal), 10.0)
        if handle.accepted:
            self.handles.append(handle)
        return handle

    def start(self, duration=6.0):
        """Return the handle of a running goal, once the base is really moving."""
        handle = self.send(line_goal(START, duration))
        self.assertTrue(handle.accepted)
        self.assertTrue(self.world.wait_for_commands(), 'The follower sent no command')
        return handle

    def assert_base_halted(self):
        commands = self.world.get_commands()
        self.assertEqual(commands[-1], (0.0, 0.0, 0.0))
        before = self.world.get_pose()
        time.sleep(0.3)
        self.assertLess(math.dist(before[:2], self.world.get_pose()[:2]), 0.002)

    def assert_ramped(self, stamped_commands):
        """Assert that no axis of the map changes faster than the ramp allows, from rest on."""
        # The plans here hold their heading, and the base holds it with them.
        commands = [(stamp, in_map(command)) for stamp, command in stamped_commands]
        # The zero that makes the collision monitor look before the goal starts, and the
        # stop at the end, skip the ramp.
        while commands and commands[0][1] == (0.0, 0.0, 0.0):
            commands.pop(0)
        while commands and commands[-1][1] == (0.0, 0.0, 0.0):
            commands.pop()
        self.assertGreater(len(commands), 10)
        commands.insert(0, (commands[0][0] - 0.02, (0.0, 0.0, 0.0)))
        limits = (MAX_LINEAR_ACCELERATION, MAX_LINEAR_ACCELERATION, MAX_ANGULAR_ACCELERATION)
        for (before_stamp, before), (after_stamp, after) in zip(commands, commands[1:]):
            # The ramp steps by the time since its last tick, which a loaded machine
            # stretches, and a command lost on the way spans two ticks. The stamps differ
            # from the tick times by the work done between, hence the margin.
            span = max(0.02, after_stamp - before_stamp)
            for axis, limit in enumerate(limits):
                self.assertLessEqual(
                    abs(after[axis] - before[axis]), limit * span * 1.1, f'{before} -> {after}')

    def assert_aborted_with_stop(self, handle, reason, timeout=PROMPT):
        outcome = self.world.wait(handle.get_result_async(), timeout)
        self.assertEqual(outcome.status, GoalStatus.STATUS_ABORTED)
        self.assertIn(reason, outcome.result.error_string)
        self.assert_base_halted()
        self.assertGreaterEqual(self.world.get_stops(), 1)

    def test_tracks_the_trajectory_in_the_map_frame(self):
        duration = 3.0
        handle = self.start(duration)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        self.assertEqual(outcome.result.error_code, FollowJointTrajectory.Result.SUCCESSFUL)
        pose = self.world.get_pose()
        self.assertAlmostEqual(pose[0], START[0] + SPEED * duration, delta=0.03)
        self.assertAlmostEqual(pose[1], START[1], delta=0.03)
        self.assertAlmostEqual(pose[2], START[2], delta=0.03)
        self.assert_base_halted()
        self.assertEqual(self.world.get_stops(), 0)

    def test_commands_ramp_into_the_plan(self):
        # The plan starts at full speed, a step the base cannot take.
        duration = 3.0
        handle = self.start(duration)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        self.assert_ramped(self.world.get_stamped_commands())

    def test_takes_up_a_localization_correction_gradually(self):
        duration = 4.0
        handle = self.start(duration)
        time.sleep(1.0)
        # Localization finds the base 12 cm to the side of where odometry put it. Fed back
        # whole at a gain of 1.5, that would ask for about 0.17 m/s across the plan.
        self.world.shift_localization(dy=0.12)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        pose = self.world.get_pose()
        self.assertAlmostEqual(pose[0], START[0] + SPEED * duration, delta=0.025)
        self.assertAlmostEqual(pose[1], START[1], delta=0.025)
        stamped_commands = self.world.get_stamped_commands()
        self.assert_ramped(stamped_commands)
        # The steered pose takes the correction up at max_correction_speed, 0.05 m/s.
        across = max(abs(in_map(command)[1]) for _, command in stamped_commands)
        self.assertLess(across, 0.07)

    def test_takes_up_a_heading_correction_gradually(self):
        duration = 4.0
        handle = self.send(line_goal(START, duration, speed=0.0))
        self.assertTrue(handle.accepted)
        time.sleep(0.5)
        # Fed back whole at a gain of 1.5, this would ask for about 0.29 rad/s.
        self.world.shift_localization(dyaw=0.2)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        self.assertAlmostEqual(self.world.get_pose()[2], START[2], delta=0.035)
        # The steered pose turns toward it at max_correction_yaw_rate, 0.1 rad/s.
        turn = max(abs(command[2]) for command in self.world.get_commands())
        self.assertLess(turn, 0.12)

    def test_a_correction_while_the_base_waits_is_not_a_stall(self):
        # For its first stall window or two the slowed base covers less than a tenth of
        # stall_error, while localization puts it more than stall_error from the plan. The
        # base is doing what it is told, which is to take the correction up slowly.
        self.world.set(command_scale=0.5)
        duration = 4.0
        handle = self.send(line_goal(START, duration, speed=0.0))
        self.assertTrue(handle.accepted)
        time.sleep(0.5)
        self.world.shift_localization(dx=0.07)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        pose = self.world.get_pose()
        self.assertAlmostEqual(pose[0], START[0], delta=0.025)
        self.assertAlmostEqual(pose[1], START[1], delta=0.025)

    def test_judges_the_end_by_a_transform_from_after_the_plan(self):
        # The transforms trail the base by 0.3 s. The base slows to 0.3 of its commands
        # 0.4 s before the plan ends, as the collision monitor's approach polygon slows it
        # near an obstacle. When the plan ends, the last transform still shows the base
        # close to where the plan was 0.3 s before, but the base is 3 cm short of the end.
        self.world.set(tf_delay=0.3)
        time.sleep(0.5)
        duration = 3.0
        handle = self.start(duration)
        time.sleep(duration - 0.4)
        self.world.set(command_scale=0.3)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        # goal_position_tolerance, with room for the stop to arrive.
        self.assertAlmostEqual(self.world.get_pose()[0], START[0] + SPEED * duration, delta=0.022)

    def test_an_error_inside_the_deadband_commands_nothing(self):
        # Localization puts the base 4 mm from a plan that holds still.
        self.world.set(map_odom=(0.004, 0.0, 0.0))
        time.sleep(0.2)
        handle = self.send(line_goal(START, 1.0, speed=0.0))
        self.assertTrue(handle.accepted)
        outcome = self.world.wait(handle.get_result_async(), 1.0 + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        commands = self.world.get_commands()
        self.assertTrue(commands)
        self.assertEqual(set(commands), {(0.0, 0.0, 0.0)})

    def test_refuses_a_goal_without_a_commander(self):
        self.world.set(commander_alive=False)
        time.sleep(COMMANDER_TIMEOUT + 0.3)
        handle = self.send(line_goal(START, 2.0))
        self.assertFalse(handle.accepted)
        self.assertEqual(self.world.get_commands(), [])
        # The commander was idle, so there was nothing to stop.
        self.assertEqual(self.world.get_stops(), 0)

    def test_stops_when_the_commander_goes_silent(self):
        handle = self.start()
        self.world.set(commander_alive=False)
        self.assert_aborted_with_stop(handle, 'commander', COMMANDER_TIMEOUT + PROMPT)

    def test_silent_commander_during_a_motion_sends_one_stop(self):
        # A whole-body motion that keeps the base still sends no goal here, but move_group
        # would run it to the end for a commander that has died.
        self.world.set(commander_executing=True)
        time.sleep(0.5)
        self.world.set(commander_alive=False)
        deadline = time.monotonic() + COMMANDER_TIMEOUT + PROMPT
        while time.monotonic() < deadline and self.world.get_stops() == 0:
            time.sleep(0.05)
        self.assertEqual(self.world.get_stops(), 1)
        time.sleep(1.0)
        self.assertEqual(self.world.get_stops(), 1)

    def test_refuses_a_goal_during_a_monitor_stop(self):
        self.world.set_monitor(CollisionMonitorState.STOP, 'PolygonStop')
        time.sleep(0.3)
        self.assertFalse(self.send(line_goal(START, 2.0)).accepted)
        # The zero command that made the monitor look again.
        self.assertTrue(self.world.get_commands())
        self.assertFalse(self.world.wait_for_commands(0.2))
        self.world.set_monitor(CollisionMonitorState.DO_NOTHING, '')
        time.sleep(0.3)
        handle = self.send(line_goal(START, 0.5))
        self.assertTrue(handle.accepted)
        self.world.wait(handle.get_result_async(), 10.0)

    def test_accepts_a_goal_after_an_old_monitor_stop(self):
        # The monitor reports a change only, and only looks when a command arrives, so a
        # STOP on record may be long over.
        self.world.set_monitor(CollisionMonitorState.STOP, 'PolygonStop')
        time.sleep(0.3)
        self.world.set(monitor_clears_on_command=True)
        handle = self.send(line_goal(START, 0.5))
        self.assertTrue(handle.accepted)
        outcome = self.world.wait(handle.get_result_async(), 10.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)

    def test_aborts_on_a_monitor_stop_during_the_goal(self):
        handle = self.start()
        self.world.set_monitor(CollisionMonitorState.STOP, 'PolygonStop')
        self.assert_aborted_with_stop(handle, 'PolygonStop')

    def test_a_slowdown_does_not_abort(self):
        handle = self.start(2.0)
        self.world.set_monitor(CollisionMonitorState.SLOWDOWN, 'PolygonSlow')
        outcome = self.world.wait(handle.get_result_async(), 7.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)

    def test_stop_event_ends_the_goal(self):
        handle = self.start()
        self.world.events.publish(String(data='stop'))
        self.assert_aborted_with_stop(handle, 'stop')
        # MoveIt heard the same event, so the follower adds none of its own. Each one it
        # sends could reach a later goal, because an event carries no time.
        time.sleep(0.5)
        self.assertEqual(self.world.get_stops(), 1)

    def test_old_stop_event_does_not_end_the_next_goal(self):
        self.world.events.publish(String(data='stop'))
        time.sleep(0.3)
        handle = self.send(line_goal(START, 0.5))
        self.assertTrue(handle.accepted)
        outcome = self.world.wait(handle.get_result_async(), 10.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)

    def test_cancel_ends_with_zero_commands(self):
        handle = self.start()
        self.world.wait(handle.cancel_goal_async(), 5.0)
        outcome = self.world.wait(handle.get_result_async(), PROMPT)
        self.assertEqual(outcome.status, GoalStatus.STATUS_CANCELED)
        self.assert_base_halted()

    def test_stale_transform_aborts(self):
        handle = self.start()
        self.world.set(publish_tf=False)
        self.assert_aborted_with_stop(handle, 'transform')

    def test_refuses_a_trajectory_that_starts_elsewhere(self):
        far_start = (START[0] + 1.0, START[1], START[2])
        self.assertFalse(self.send(line_goal(far_start, 2.0)).accepted)
        self.assertEqual(self.world.get_commands(), [])

    def test_refuses_a_trajectory_that_is_not_finite(self):
        # Every comparison with NaN is false, so no check further on would catch it.
        goal = line_goal(START, 2.0)
        goal.multi_dof_trajectory.points[5].transforms[0].translation.x = math.nan
        self.assertFalse(self.send(goal).accepted)
        self.assertEqual(self.world.get_commands(), [])

    def test_aborts_at_once_when_the_base_does_not_move(self):
        # What a collision monitor stop looks like when its state message never arrived.
        self.world.set(follow_commands=False)
        handle = self.start()
        # One stall window to fall 5 cm behind, and one more if the first ends just short.
        self.assert_aborted_with_stop(handle, 'not moving', 1.0 + PROMPT)

    def test_aborts_when_a_slow_base_falls_behind(self):
        self.world.set(command_scale=0.3)
        handle = self.start()
        # At most 0.075 m/s against 0.12 m/s reaches 0.25 m of error after about 5 s.
        self.assert_aborted_with_stop(handle, 'tracking error', 5.5 + PROMPT)

    def test_a_half_speed_base_is_not_stalled_and_settles(self):
        # The collision monitor's approach polygon can slow the base this much near a table.
        # The base lags by more than stall_error, but it moves, and once the plan ends it
        # closes the lag within goal_settle_time.
        self.world.set(command_scale=0.5)
        duration = 4.0
        handle = self.start(duration)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)

    def test_keeps_up_under_the_shipped_slowdown(self):
        # PolygonSlow scales commands by 0.8 in the Nav2 parameters. 0.17 m/s is the plan's
        # fastest base speed, 0.12 m/s on both axes.
        self.world.set(command_scale=0.8)
        speed = math.hypot(SPEED, SPEED)
        duration = 6.0
        handle = self.send(line_goal(START, duration, speed))
        self.assertTrue(handle.accepted)
        outcome = self.world.wait(handle.get_result_async(), duration + 5.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_SUCCEEDED, outcome.result.error_string)
        self.assertAlmostEqual(self.world.get_pose()[0], START[0] + speed * duration, delta=0.03)
