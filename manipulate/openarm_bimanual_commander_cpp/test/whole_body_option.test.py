"""The whole-body option against stub controllers, on a whole_body bring-up.

Needs a running Zenoh router, as every launch test on this workspace does. Exit codes
are not asserted: move_group and the commander abort in libzenohc during shutdown.
"""
import math
import os
import re
import sys
import time
import unittest

from action_msgs.msg import GoalStatus, GoalStatusArray
from launch import LaunchDescription
import launch_testing
from my_robot_interfaces.srv import GetEEPose
import pytest
from rcl_interfaces.msg import Log
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import SetBool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import whole_body_harness as harness  # noqa: E402

# The QoS of an action status topic.
LATCHED = QoSProfile(
    depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

# The whole_body_weight_rest and whole_body_max_view_angle that commander.launch.py
# starts the commander with.
LAUNCH_REST_WEIGHTS = [0.7, 0.7, 0.5, 0.3, 0.1, 0.1, 0.1]
LAUNCH_MAX_VIEW_ANGLE = 0.61

# zed_head_left_camera_frame, the default whole_body_view_frame, in base_footprint.
HEAD_CAMERA = (0.275, 0.06)


def camera_angle(base, target):
    """The angle between the head camera's axis and the target, for a base pose in map."""
    x, y, yaw = base
    camera_x = x + math.cos(yaw) * HEAD_CAMERA[0] - math.sin(yaw) * HEAD_CAMERA[1]
    camera_y = y + math.sin(yaw) * HEAD_CAMERA[0] + math.cos(yaw) * HEAD_CAMERA[1]
    bearing = math.atan2(target[1] - camera_y, target[0] - camera_x)
    return abs(math.remainder(bearing - yaw, 2.0 * math.pi))


@pytest.mark.launch_test
def generate_test_description():
    return LaunchDescription(
        harness.bringup('whole_body', 'whole_body') + [launch_testing.actions.ReadyToTest()])


class TestWholeBodyOption(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.client = harness.CommanderClient('whole_body_option_test')
        cls.client.wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        rclpy.try_shutdown()

    def setUp(self):
        self.client.reset_world()

    def record_log(self):
        """The commander's whole-body log lines from now until the test ends."""
        lines = []
        prefixes = ('Whole-body goal on', 'Planning without')

        def keep(message):
            if message.msg.startswith(prefixes) or 'No usable full-body IK goal' in message.msg:
                lines.append(message.msg)

        logs = self.client.node.create_subscription(
            Log, '/rosout', keep, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        self.addCleanup(self.client.node.destroy_subscription, logs)
        return lines

    def use_solver(self, solver):
        """Solve whole-body goals with whole_body_ik_solver `solver` until the test ends."""
        self.client.set_parameter('whole_body_ik_solver', solver)
        self.addCleanup(self.client.set_parameter, 'whole_body_ik_solver', 'full_body')

    def logged(self, lines, text):
        """The lines of `lines` that contain `text`, waiting up to 10 s for the first of them."""
        deadline = time.monotonic() + 10.0
        while not any(text in line for line in lines) and time.monotonic() < deadline:
            time.sleep(0.1)
        return [line for line in lines if text in line]

    def chosen_candidate(self, lines):
        """The one line of `lines` that logs the chosen candidate."""
        chosen = self.logged(lines, 'candidate')
        self.assertEqual(len(chosen), 1, lines)
        return chosen[0]

    def full_body_goal(self, group, target, heading):
        """The base goal of a full-body IK goal on `group` for `target` in base_footprint, from `heading`."""
        self.client.reset_world()
        self.client.command(base=[0.0, 0.0, heading])
        lines = self.record_log()
        self.client.settle()
        result = self.client.pose(group, target, frame='base_footprint')
        self.assertTrue(result.success, result.status)
        goals = self.client.base_goals()
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0]['heading_start'], heading, delta=0.05)
        self.assertTrue(self.logged(lines, 'full-body IK from'), lines)
        return goals[0]

    def test_arm_groups_never_command_the_base(self):
        for group, controllers in harness.ARM_GROUPS.items():
            with self.subTest(group=group):
                self.client.clear_events()
                self.assertTrue(self.client.named(group, 'standby').success)
                self.client.settle()
                self.assertTrue(self.client.named(group, 'home').success)
                self.client.settle()
                self.assertLessEqual(controllers, self.client.controllers())
                self.assertEqual(self.client.base_goals(), [])

    def test_far_goal_on_an_arm_group_fails_without_motion(self):
        result = self.client.pose('left_arm_lift', harness.FAR_TARGET)
        self.assertFalse(result.success)
        self.assertEqual(self.client.goals(), [])

    def test_far_whole_body_goal_moves_the_base(self):
        cases = (
            ('whole_body_left', harness.FAR_TARGET, harness.LEFT_ARM),
            ('whole_body_right', harness.FAR_TARGET_RIGHT, harness.RIGHT_ARM),
        )
        for group, target, arm in cases:
            with self.subTest(group=group):
                self.client.reset_world()
                result = self.client.pose(group, target)
                self.assertTrue(result.success, result.status)
                self.assertIn('base travel', result.status)
                self.assertEqual(len(self.client.base_goals()), 1)
                self.assertIn(arm, self.client.controllers())

    def test_far_goal_keeps_the_base_near_the_straight_line(self):
        result = self.client.pose('whole_body_left', harness.FAR_TARGET)
        self.assertTrue(result.success, result.status)
        goals = self.client.base_goals()
        self.assertEqual(len(goals), 1)
        # The first planning box reaches 0.3 m past the start and the end of the move.
        end_x, end_y = goals[0]['base_end'][:2]
        min_x, min_y, max_x, max_y = goals[0]['base_bounds']
        margin = 0.31
        self.assertGreaterEqual(min_x, min(0.0, end_x) - margin)
        self.assertGreaterEqual(min_y, min(0.0, end_y) - margin)
        self.assertLessEqual(max_x, max(0.0, end_x) + margin)
        self.assertLessEqual(max_y, max(0.0, end_y) + margin)

    def test_near_whole_body_goal_keeps_the_base_still(self):
        result = self.client.pose('whole_body_left', harness.NEAR_TARGET, frame='base_footprint')
        self.assertTrue(result.success, result.status)
        self.assertIn('base fixed', result.status)
        self.assertIn(harness.LEFT_ARM, self.client.controllers())
        self.assertEqual(self.client.base_goals(), [])

    def test_turning_the_hand_at_its_height_keeps_the_lift(self):
        # A goal within 0.05 m of the hand's height is solved with the lift held first.
        self.client.command(joints={'lift_joint': 0.62})
        self.client.settle()
        target = (0.45, -0.25, 0.80)
        first = self.client.pose('right_arm', target, frame='base_footprint')
        self.assertTrue(first.success, first.status)
        self.client.settle()
        result = self.client.pose('whole_body_right', target, frame='base_footprint', roll=0.5)
        self.assertTrue(result.success, result.status)
        self.assertIn('base fixed', result.status)
        # The plan ends anywhere within the joint goal tolerance, 1 mm. Freeing the lift
        # first moved it by about 12 mm.
        self.assertAlmostEqual(self.client.joint_position('lift_joint'), 0.62, delta=0.002)

    def test_reaching_well_above_the_hand_raises_the_lift(self):
        # From a low lift, the arm alone reaches this goal only by folding the elbow
        # under the hand. A goal more than 0.05 m above the hand is solved with the lift
        # free first.
        self.client.command(joints={'lift_joint': 0.52})
        self.client.settle()
        result = self.client.pose('whole_body_right', (0.57, -0.21, 0.86), frame='base_footprint')
        self.assertTrue(result.success, result.status)
        self.assertIn('base fixed', result.status)
        self.assertGreater(self.client.joint_position('lift_joint'), 0.60)

    def test_invalid_goal_weights_are_rejected(self):
        cases = (
            ('whole_body_weight_lift', -1.0),
            ('whole_body_weight_base_yaw', math.inf),
            ('whole_body_weight_facing', -0.5),
            ('whole_body_weight_arm_joints', [1.0] * 6),
            ('whole_body_weight_arm_joints', [1.0] * 6 + [-0.1]),
            ('whole_body_weight_rest', -0.1),
            ('whole_body_weight_rest', [0.3] * 6),
            ('whole_body_weight_rest', [0.3] * 6 + [-0.1]),
            ('whole_body_rest_state', 'no_such_state'),
            ('whole_body_candidates', 0),
            ('whole_body_max_view_angle', 0.0),
            ('whole_body_max_view_angle', -0.5),
            ('whole_body_view_frame', ''),
            ('whole_body_ik_solver', 'dls'),
            ('whole_body_ik_solver', ''),
        )
        for name, value in cases:
            with self.subTest(name=name, value=value):
                result = self.client.try_set_parameter(name, value)
                self.assertFalse(result.successful)
                self.assertIn(name, result.reason)

    def test_rest_weight_takes_one_weight_or_one_per_arm_joint(self):
        self.addCleanup(self.client.set_parameter, 'whole_body_weight_rest', LAUNCH_REST_WEIGHTS)
        for value in (0.3, [0.3] * 4 + [0.0] * 3):
            with self.subTest(value=value):
                result = self.client.try_set_parameter('whole_body_weight_rest', value)
                self.assertTrue(result.successful, result.reason)

    def test_far_goal_with_weights_and_a_rest_state(self):
        # The weights rank the sampled base poses.
        self.use_solver('sampled')
        # Each value with the one commander.launch.py starts the commander with.
        settings = {
            'whole_body_weight_base_xy': (1.0, 0.2),
            'whole_body_weight_lift': (3.0, 2.0),
            'whole_body_weight_base_yaw': (0.2, 0.0),
            'whole_body_weight_facing': (0.4, 0.5),
            'whole_body_weight_arm_joints': ([0.1] * 7, [0.5, 0.5, 0.3, 0.15, 0.15, 0.1, 0.1]),
            'whole_body_weight_rest': (0.2, LAUNCH_REST_WEIGHTS),
            # IK starts from the rest state. From 'standby', few base poses had a solution for
            # this target, and in 4 of 28 runs none did.
            'whole_body_rest_state': ('home', 'rest_pose'),
            'whole_body_candidates': (4, 8),
        }
        for name, (value, default) in settings.items():
            self.client.set_parameter(name, value)
            self.addCleanup(self.client.set_parameter, name, default)
        lines = self.record_log()
        self.client.settle()
        result = self.client.pose('whole_body_left', harness.FAR_TARGET)
        self.assertTrue(result.success, result.status)
        self.assertIn('base travel', result.status)
        goals = self.client.base_goals()
        self.assertEqual(len(goals), 1)
        # The commander logs the chosen candidate's motion and its cost. The cost has to be
        # the motion weighted with the values set above.
        chosen = self.chosen_candidate(lines)
        match = re.search(
            r"cost (\S+) \(base (\S+) m (\S+) rad, facing (\S+) rad off the target, (\S+) rad off the camera's axis, "
            r"lift (\S+) m, arm (\S+) rad, (\S+) rad from rest state 'home'\)", chosen)
        self.assertIsNotNone(match, chosen)
        cost, base_xy, base_yaw, facing, camera, lift, arm, rest = (float(v) for v in match.groups())
        self.assertAlmostEqual(
            cost, base_xy + 0.2 * base_yaw + 0.4 * facing + 3.0 * lift + 0.1 * arm + 0.2 * rest, delta=0.005)
        # whole_body_max_view_angle of commander.launch.py: the head camera still sees the
        # target where the base ends, so the commander logs no view warning.
        self.assertLessEqual(camera, LAUNCH_MAX_VIEW_ANGLE + 0.001)
        self.assertLessEqual(camera_angle(goals[0]['base_end'], harness.FAR_TARGET), LAUNCH_MAX_VIEW_ANGLE + 0.01)
        self.assertFalse([line for line in lines if 'past whole_body_max_view_angle' in line], lines)

    def test_goal_that_no_pose_in_view_reaches_still_reaches_with_a_warning(self):
        # No base pose has the target within 1e-9 rad of the camera's axis, so the goal gets
        # only the base poses it got without the limit.
        self.client.set_parameter('whole_body_max_view_angle', 1e-9)
        self.addCleanup(self.client.set_parameter, 'whole_body_max_view_angle', LAUNCH_MAX_VIEW_ANGLE)
        lines = self.record_log()
        self.client.settle()
        result = self.client.pose('whole_body_left', harness.FAR_TARGET)
        self.assertTrue(result.success, result.status)
        goals = self.client.base_goals()
        self.assertEqual(len(goals), 1)
        chosen = self.chosen_candidate(lines)
        match = re.search(r"(\S+) rad off the camera's axis", chosen)
        self.assertIsNotNone(match, chosen)
        self.assertAlmostEqual(
            float(match.group(1)), camera_angle(goals[0]['base_end'], harness.FAR_TARGET), delta=0.01)
        warnings = [line for line in lines if 'past whole_body_max_view_angle' in line]
        self.assertEqual(len(warnings), 1, lines)
        self.assertIn('no base pose in view reached it', warnings[0])
        # The full-body goal leaves the target off the camera's axis as well, so the goal
        # got here by falling back to the sampled base poses.
        self.assertEqual(len(self.logged(lines, 'No usable full-body IK goal')), 1, lines)

    def test_view_frame_without_a_transform_samples_without_the_limit(self):
        self.use_solver('sampled')
        self.client.set_parameter('whole_body_view_frame', 'no_such_frame')
        self.addCleanup(self.client.set_parameter, 'whole_body_view_frame', 'zed_head_left_camera_frame')
        lines = self.record_log()
        self.client.settle()
        result = self.client.pose('whole_body_left', harness.FAR_TARGET)
        self.assertTrue(result.success, result.status)
        self.assertEqual(len(self.client.base_goals()), 1)
        chosen = self.chosen_candidate(lines)
        self.assertNotIn("off the camera's axis", chosen)
        self.assertTrue(self.logged(lines, 'Planning without whole_body_max_view_angle'), lines)

    def test_no_goal_spins_the_base_near_the_heading_seam(self):
        # The sampled base poses. Keeping the target in view also allows turns toward the
        # arm's side, away from the seam, so only the poses without the view limit nearly
        # all lie past -pi.
        self.use_solver('sampled')
        self.client.set_parameter('whole_body_max_view_angle', 4.0)
        self.addCleanup(self.client.set_parameter, 'whole_body_max_view_angle', LAUNCH_MAX_VIEW_ANGLE)
        for heading in (-3.0, -1.5, 1.5, 3.0):
            with self.subTest(heading=heading):
                self.client.reset_world()
                self.client.command(base=[0.0, 0.0, heading])
                self.client.settle()
                result = self.client.pose('whole_body_left', harness.FAR_TARGET, frame='base_footprint')
                self.assertTrue(result.success, result.status)
                goals = self.client.base_goals()
                self.assertEqual(len(goals), 1)
                self.assertAlmostEqual(goals[0]['heading_start'], heading, delta=0.05)
                self.assertLessEqual(goals[0]['turned'], goals[0]['heading_change'] + math.pi)
                if heading == -3.0:
                    # Nearly every sampled heading for this goal lies past -pi, so a
                    # refusal here would mean the base cannot turn across the seam.
                    self.assertGreater(goals[0]['base_end'][2], 0.0, 'The goal did not cross the seam')

    def test_full_body_goal_turns_across_the_heading_seam(self):
        # A target given in base_footprint has the same full-body goal from every heading,
        # rotated with the base. From heading 0 the goal turns the base by `turn`; started
        # half that turn short of +-pi, the same goal ends past the seam, and the base takes
        # the short way there rather than nearly 2 pi the long way round.
        cases = (
            ('whole_body_left', harness.FAR_TARGET),
            ('whole_body_right', harness.FAR_TARGET_RIGHT),
        )
        for group, target in cases:
            with self.subTest(group=group):
                x, y, turn = self.full_body_goal(group, target, 0.0)['base_end']
                self.assertGreater(abs(turn), 0.05)
                heading = math.copysign(math.pi - abs(turn) / 2.0, turn)
                goal = self.full_body_goal(group, target, heading)
                end_x, end_y, end_heading = goal['base_end']
                self.assertLess(end_heading * heading, 0.0, f'The goal did not cross the seam: {goal}')
                self.assertAlmostEqual(math.remainder(end_heading - heading - turn, 2.0 * math.pi), 0.0, delta=0.02)
                self.assertAlmostEqual(end_x, x * math.cos(heading) - y * math.sin(heading), delta=0.01)
                self.assertAlmostEqual(end_y, x * math.sin(heading) + y * math.cos(heading), delta=0.01)
                self.assertLess(goal['turned'], 1.0)

    def test_refused_while_nav2_has_a_goal(self):
        publisher = self.client.node.create_publisher(
            GoalStatusArray, '/navigate_to_pose/_action/status', LATCHED)
        active = GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)])
        # The commander's status subscription can take a moment to match.
        status = ''
        for _ in range(10):
            publisher.publish(active)
            time.sleep(0.5)
            result = self.client.pose('whole_body_left', harness.FAR_TARGET)
            status = result.status
            if 'Nav2 has an active goal' in status:
                break
            self.client.reset_world()
        publisher.publish(GoalStatusArray())
        time.sleep(1.0)
        self.client.node.destroy_publisher(publisher)
        self.assertIn('Nav2 has an active goal', status)

    def refuse_with_a_nav2_server_that_dies(self, topic):
        """Return the refusal a Nav2 server with a running goal causes, after it died."""
        publisher = self.client.node.create_publisher(GoalStatusArray, topic, LATCHED)
        active = GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)])
        status = ''
        for _ in range(10):
            publisher.publish(active)
            time.sleep(0.5)
            status = self.client.pose(
                'whole_body_left', harness.NEAR_TARGET, frame='base_footprint').status
            if 'Nav2 has an active goal' in status:
                break
            self.client.reset_world()
        self.client.node.destroy_publisher(publisher)
        return status

    def clear_nav2_status(self, topic):
        # An EXECUTING status left in the commander would refuse every later test.
        cleanup = self.client.node.create_publisher(GoalStatusArray, topic, LATCHED)
        time.sleep(1.0)
        cleanup.publish(GoalStatusArray())
        time.sleep(1.0)
        self.client.node.destroy_publisher(cleanup)

    def test_status_left_by_a_dead_nav2_server_does_not_refuse(self):
        # A server that dies during a goal never reports its end, so its last status
        # stays EXECUTING in every subscriber.
        topic = '/navigate_through_poses/_action/status'
        status = self.refuse_with_a_nav2_server_that_dies(topic)
        try:
            self.assertIn('Nav2 has an active goal', status)
            # The commander sees the server leave the graph.
            time.sleep(2.0)
            self.client.reset_world()
            result = self.client.pose('whole_body_left', harness.NEAR_TARGET, frame='base_footprint')
            self.assertTrue(result.success, result.status)
        finally:
            self.clear_nav2_status(topic)

    def test_status_left_before_a_nav2_restart_does_not_refuse(self):
        # A restarted server publishes no status before its first goal, so the old one's
        # EXECUTING is all a subscriber has, while the topic has a publisher again.
        topic = '/follow_path/_action/status'
        status = self.refuse_with_a_nav2_server_that_dies(topic)
        restarted = self.client.node.create_publisher(GoalStatusArray, topic, LATCHED)
        try:
            self.assertIn('Nav2 has an active goal', status)
            time.sleep(2.0)
            self.client.reset_world()
            result = self.client.pose('whole_body_left', harness.NEAR_TARGET, frame='base_footprint')
            self.assertTrue(result.success, result.status)
        finally:
            self.client.node.destroy_publisher(restarted)
            self.clear_nav2_status(topic)

    def test_start_repair_only_changes_joints_of_the_group(self):
        # In the home pose the right arm's fingers reach the base below a lift position of
        # about 0.495 m, so this state is in contact with the robot itself.
        self.client.command(joints={'lift_joint': 0.488})
        self.client.settle()
        # left_arm cannot move the lift. A start with the lift raised would describe a
        # robot that is not there, so MoveIt has to see the contact and refuse.
        self.assertFalse(self.client.named('left_arm', 'standby').success)
        self.assertEqual(self.client.goals(), [])
        # left_arm_lift moves the lift, so it plans from the raised lift and the controller
        # closes the difference.
        self.assertTrue(self.client.named('left_arm_lift', 'standby').success)
        self.assertIn(harness.LEFT_ARM, self.client.controllers())

    def test_refused_while_the_base_is_moving(self):
        self.client.command(base_velocity=0.2)
        self.client.settle()
        result = self.client.pose('whole_body_left', harness.FAR_TARGET)
        self.assertFalse(result.success)
        self.assertIn('The base is moving', result.status)
        self.assertEqual(self.client.goals(), [])

    def test_refused_with_collision_checking_off(self):
        services = (
            ('/toggle_all_collision_checking', 'Collision checking is off'),
            ('/toggle_octomap_collision', 'Octomap collision checking is off'),
        )
        for name, reason in services:
            with self.subTest(service=name):
                toggle = self.client.node.create_client(SetBool, name)
                self.assertTrue(toggle.wait_for_service(timeout_sec=30.0))
                self.client.wait(toggle.call_async(SetBool.Request(data=False)), 30.0)
                try:
                    result = self.client.pose('whole_body_left', harness.FAR_TARGET)
                finally:
                    self.client.wait(toggle.call_async(SetBool.Request(data=True)), 30.0)
                self.assertFalse(result.success)
                self.assertIn(reason, result.status)
                self.assertEqual(self.client.goals(), [])

    def test_cartesian_goal_is_refused_with_a_reason(self):
        result = self.client.pose('whole_body_left', harness.FAR_TARGET, cartesian=True)
        self.assertFalse(result.success)
        self.assertIn('Cartesian paths are not supported', result.status)
        self.assertEqual(self.client.goals(), [])

    def test_one_motion_at_a_time_and_cancel_stops_it(self):
        self.client.command(freeze=True)
        first = self.client.wait(self.client.send_pose('whole_body_left', harness.FAR_TARGET), 30.0)
        self.assertTrue(first.accepted)
        self.assertTrue(self.client.wait_for_goal(), 'No goal reached the stub controllers')

        second = self.client.pose('whole_body_left', harness.NEAR_TARGET, frame='base_footprint')
        self.assertFalse(second.success)
        self.assertIn('another motion is in progress', second.status)
        arm = self.client.pose('left_arm_lift', harness.NEAR_TARGET, frame='base_footprint')
        self.assertFalse(arm.success)
        self.assertIn('a whole-body motion is in progress', arm.status)

        self.client.wait(first.cancel_goal_async(), 30.0)
        outcome = self.client.wait(first.get_result_async(), 60.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_CANCELED)
        self.assertEqual(outcome.result.status, 'Canceled')
        self.assertIn(harness.BASE_CONTROLLER, self.client.canceled())

        # The cancel released the motion slot.
        self.client.reset_world()
        result = self.client.pose('left_arm_lift', harness.NEAR_TARGET, frame='base_footprint')
        self.assertTrue(result.success, result.status)

    def test_expired_deadline_stops_a_frozen_controller(self):
        self.client.set_parameter('whole_body_execution_margin', 1.0)
        try:
            self.client.command(freeze=True)
            result = self.client.pose('whole_body_left', harness.NEAR_TARGET, frame='base_footprint')
        finally:
            self.client.set_parameter('whole_body_execution_margin', 15.0)
        self.assertFalse(result.success)
        self.assertIn('Execution deadline', result.status)
        self.assertIn(harness.LEFT_ARM, self.client.canceled())

    def test_end_effector_query_answers_on_a_whole_body_name(self):
        service = self.client.node.create_client(GetEEPose, '/get_ee_pose')
        self.assertTrue(service.wait_for_service(timeout_sec=30.0))
        request = GetEEPose.Request(group_name='whole_body_left', frame_id='map')
        response = self.client.wait(service.call_async(request), 30.0)
        self.assertTrue(response.success, response.status)
