"""The commander's whole_body* groups (arm, lift and base in one motion) against the real move_group.

The base controller and the goal IK are the real ones too; stub_robot.py stands in for the robot.

Exit codes are not asserted: move_group and the commander can abort in the middleware during
shutdown. With rmw_zenoh_cpp the test needs a running router (rmw_zenohd).
"""
import math
import os
import sys
import time
import unittest

from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import Pose, PoseStamped
from launch import LaunchDescription
import launch_testing
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
from my_robot_interfaces.action import GoToBimanualPose, GoToHome, GoToPose, SetJointPosition
import pytest
import rclpy
from rclpy.qos import qos_profile_action_status_default
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Trigger
from walkie_hybrid_planner.srv import SolveIK

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import commander_harness as harness  # noqa: E402

# The commander and the goal IK ask for their checks here, so that a test can hold one back.
VALIDITY_STUB = '/whole_body_test/check_state_validity'
BASE = ('virtual_joint/x', 'virtual_joint/y', 'virtual_joint/theta')
# Out of reach from the map origin, where every test starts: the base has to drive.
FAR = (1.75, 0.15, 1.05)
FAR_RIGHT = (1.75, -0.15, 1.05)
# In reach from there: the base has to stay.
NEAR = (0.5, 0.2, 1.05)
NEAR_RIGHT = (0.5, -0.2, 1.05)
# Only just in reach: the hand could go on for 4 cm, and a grasp's approach needs 14.
EDGE = (0.7, 0.2, 1.05)
APPROACH = 0.14
# The base controller ends within 3 cm and 0.05 rad of its goal, which is up to 5 cm more at the hand.
HAND_TOLERANCE = 0.09
WALL_X = 1.6


@pytest.mark.launch_test
def generate_test_description():
    return LaunchDescription(
        harness.bringup(
            map_frame='map', commander_remappings=[('/check_state_validity', VALIDITY_STUB)])
        + [launch_testing.actions.ReadyToTest()])


def forward(position, frame='map'):
    """Return the pose of a hand at `position` that points along the frame's x axis."""
    pose = PoseStamped()
    pose.header.frame_id = frame
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
    pose.pose.orientation.y = pose.pose.orientation.w = math.sqrt(0.5)
    return pose


def far_goal(**changes):
    goal = GoToPose.Goal(group_name='whole_body_left_arm', frame_id='map', pitch=math.pi / 2.0)
    goal.x, goal.y, goal.z = FAR
    for name, value in changes.items():
        setattr(goal, name, value)
    return goal


def side_grasp(position, **changes):
    """Return the goal of a hand that points along x like `far_goal`, rolled as the arm holds it with ease.

    Rolled the other way, the wrist is at its limits, and the hand cannot go on from anywhere.
    """
    x, y, z = position
    return far_goal(x=x, y=y, z=z, pitch=-math.pi / 2.0, yaw=math.pi, **changes)


class TestWholeBody(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.validity = harness.HeldService(GetStateValidity, '/check_state_validity', VALIDITY_STUB)
        cls.client = harness.CommanderClient('whole_body_test')
        cls.apply_scene = cls.client.node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        cls.client.wait_ready()
        goal_ik = cls.client.node.create_client(SolveIK, '/monopi_ik/solve')
        assert goal_ik.wait_for_service(timeout_sec=60.0), 'The goal IK did not start'

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.validity.close()
        rclpy.try_shutdown()

    def setUp(self):
        self.assertTrue(self.client.call(self.client.reset, Trigger.Request()).success)
        time.sleep(0.5)        # until move_group and the commander see the new state

    def base(self):
        joints = self.client.joints('whole_body_left_arm')
        return [joints[name] for name in BASE]

    def assert_near(self, position, target):
        self.assertLess(math.dist(position, target), HAND_TOLERANCE, f'{position} is not at {target}')

    def assert_base_stands(self):
        before = self.base()
        time.sleep(1.0)
        self.assertLess(math.dist(before, self.base()), 0.01, 'The base still moves')

    def assert_canceled(self, handle):
        outcome = self.client.wait(handle.get_result_async(), 30.0)
        self.assertEqual(outcome.status, GoalStatus.STATUS_CANCELED, outcome.result.status)
        self.assertFalse(outcome.result.success)

    def wait_until_driving(self):
        deadline = time.monotonic() + 60.0
        while self.base()[0] < 0.05:
            self.assertLess(time.monotonic(), deadline, 'The base never moved')
            time.sleep(0.05)

    def set_wall(self, operation):
        """Add or remove a wall between the start and FAR."""
        wall = CollisionObject(id='wall', operation=operation)
        wall.header.frame_id = 'map'
        wall.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.1, 6.0, 2.0])]
        wall.primitive_poses = [Pose()]
        wall.primitive_poses[0].position.x = WALL_X
        wall.primitive_poses[0].position.z = 1.0
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.world.collision_objects = [wall]
        self.assertTrue(
            self.client.call(self.apply_scene, ApplyPlanningScene.Request(scene=scene)).success)

    def test_a_pose_out_of_reach_drives_the_base_there(self):
        result = self.client.run(self.client.go_to_pose, far_goal())
        self.assertTrue(result.success, result.status)
        self.assert_near(self.client.hand('left'), FAR)
        self.assertGreater(self.base()[0], 0.5)

    def test_both_hands_reach_their_poses(self):
        result = self.client.run(self.client.go_to_bimanual_pose, GoToBimanualPose.Goal(
            group_name='whole_body_both_arms', left_pose=forward(FAR), right_pose=forward(FAR_RIGHT)))
        self.assertTrue(result.success, result.status)
        self.assert_near(self.client.hand('left'), FAR)
        self.assert_near(self.client.hand('right'), FAR_RIGHT)

    def test_a_pose_in_reach_leaves_the_base_where_it_is(self):
        result = self.client.run(self.client.go_to_pose, side_grasp(NEAR))
        self.assertTrue(result.success, result.status)
        self.assertLess(math.dist(self.client.hand('left'), NEAR), 0.01)
        self.assertLess(max(map(abs, self.base())), 0.005)

    def test_a_pose_at_the_edge_of_reach_leaves_the_arm_room_to_go_on(self):
        result = self.client.run(self.client.go_to_pose, side_grasp(EDGE))
        self.assertTrue(result.success, result.status)
        self.assert_near(self.client.hand('left'), EDGE)
        base = self.base()
        x, y, z = EDGE
        ahead = (x + APPROACH, y, z)
        result = self.client.run(self.client.go_to_pose, side_grasp(
            ahead, group_name='left_arm_lift', cartesian_path=True))
        self.assertTrue(result.success, result.status)
        self.assertLess(math.dist(self.client.hand('left'), ahead), 0.01)
        self.assertLess(math.dist(base, self.base()), 0.005)

    def test_two_poses_in_reach_leave_the_base_where_it_is(self):
        # No goal lets these hands go on, with or without the base.
        result = self.client.run(self.client.go_to_bimanual_pose, GoToBimanualPose.Goal(
            group_name='whole_body_both_arms', left_pose=forward(NEAR),
            right_pose=forward(NEAR_RIGHT)))
        self.assertTrue(result.success, result.status)
        self.assertLess(math.dist(self.client.hand('left'), NEAR), 0.01)
        self.assertLess(math.dist(self.client.hand('right'), NEAR_RIGHT), 0.01)
        self.assertLess(max(map(abs, self.base())), 0.005)

    def test_a_named_state_leaves_the_base_where_it_is(self):
        before = self.client.joints('whole_body_right_arm')
        result = self.client.run(self.client.go_to_home, GoToHome.Goal(
            group_name='whole_body_right_arm', pose_name='hands_up'))
        self.assertTrue(result.success)
        after = self.client.joints('whole_body_right_arm')
        arm = [name for name in before if name not in BASE]
        self.assertGreater(max(abs(after[name] - before[name]) for name in arm), 0.3)
        self.assertLess(max(abs(after[name] - before[name]) for name in BASE), 0.01)

    def test_a_heading_past_half_a_turn_is_reached_the_short_way(self):
        joints = self.client.joints('whole_body_left_arm')
        joints['virtual_joint/theta'] = 2.0 * math.pi - 0.5
        result = self.client.run(self.client.set_joint_position, SetJointPosition.Goal(
            group_name='whole_body_left_arm', joint_positions=list(joints.values())))
        self.assertTrue(result.success, result.status)
        self.assertAlmostEqual(self.base()[2], -0.5, delta=0.06)

    def test_an_obstacle_on_the_way_stops_the_motion(self):
        handle = self.client.send(self.client.go_to_pose, far_goal())
        self.assertTrue(handle.accepted)
        self.wait_until_driving()
        self.addCleanup(self.set_wall, CollisionObject.REMOVE)
        self.set_wall(CollisionObject.ADD)
        result = self.client.wait(handle.get_result_async(), 30.0).result
        self.assertFalse(result.success)
        self.assertEqual(result.status, 'Execution Failed')
        self.assert_base_stands()
        self.assertLess(self.client.hand('left')[0], WALL_X)

    def test_an_obstacle_that_comes_before_the_motion_counts_as_a_failed_plan(self):
        self.addCleanup(self.validity.release)
        # Hold the path check at its first waypoint (see below), so that the wall comes after planning.
        self.validity.hold_next(
            lambda request: request.robot_state.multi_dof_joint_state.header.frame_id != '')
        handle = self.client.send(self.client.go_to_pose, far_goal())
        self.assertTrue(handle.accepted)
        self.assertTrue(self.validity.wait_held(60.0), 'The commander did not check the path')
        self.addCleanup(self.set_wall, CollisionObject.REMOVE)
        self.set_wall(CollisionObject.ADD)
        self.validity.release()
        result = self.client.wait(handle.get_result_async(), 30.0).result
        self.assertFalse(result.success)
        self.assertEqual(result.status, 'Planning Failed')
        self.assert_base_stands()
        self.assertLess(math.hypot(*self.base()[:2]), 0.01)

    def test_a_cancel_stops_the_base(self):
        handle = self.client.send(self.client.go_to_pose, far_goal())
        self.assertTrue(handle.accepted)
        self.wait_until_driving()
        self.client.wait(handle.cancel_goal_async(), 10.0)
        self.assert_canceled(handle)
        self.assert_base_stands()
        self.assertGreater(math.dist(self.client.hand('left'), FAR), HAND_TOLERANCE)

    def test_a_cancel_between_planning_and_moving_keeps_the_robot_where_it_is(self):
        self.addCleanup(self.validity.release)
        # The goal IK uses this service too, before planning. Only the path check, which comes after
        # planning, names the frame of the base.
        self.validity.hold_next(
            lambda request: request.robot_state.multi_dof_joint_state.header.frame_id != '')
        handle = self.client.send(self.client.go_to_pose, far_goal())
        self.assertTrue(handle.accepted)
        self.assertTrue(self.validity.wait_held(60.0), 'The commander did not check the path')
        self.client.wait(handle.cancel_goal_async(), 10.0)
        self.validity.release()
        self.assert_canceled(handle)
        self.assert_base_stands()
        self.assertLess(math.hypot(*self.base()[:2]), 0.01)

    def test_a_cancel_during_the_goal_ik_ends_the_goal_without_planning(self):
        requests = set()
        status = self.client.node.create_subscription(
            GoalStatusArray, '/move_action/_action/status',
            lambda message: requests.update(bytes(s.goal_info.goal_id.uuid) for s in message.status_list),
            qos_profile_action_status_default)
        self.addCleanup(self.client.node.destroy_subscription, status)
        self.addCleanup(self.validity.release)
        self.assertTrue(self.client.run(self.client.go_to_pose, side_grasp(NEAR)).success)
        self.assertTrue(harness.wait_until(lambda: requests, 5.0), 'The plan request was not seen')
        before = set(requests)
        self.validity.hold_next(
            lambda request: request.robot_state.multi_dof_joint_state.header.frame_id == '')
        handle = self.client.send(self.client.go_to_pose, far_goal())
        self.assertTrue(handle.accepted)
        self.assertTrue(self.validity.wait_held(60.0), 'The goal IK did not check its goal')
        self.client.wait(handle.cancel_goal_async(), 10.0)
        self.validity.release()
        self.assert_canceled(handle)
        time.sleep(0.5)
        self.assertEqual(requests, before, 'The commander planned for a canceled goal')

    def test_goals_the_groups_cannot_take_are_rejected(self):
        for goal in (far_goal(group_name='whole_body_both_arms'), far_goal(cartesian_path=True)):
            self.assertFalse(self.client.send(self.client.go_to_pose, goal).accepted)
        self.assertFalse(self.client.send(self.client.go_to_bimanual_pose, GoToBimanualPose.Goal(
            group_name='whole_body_left_arm', left_pose=forward(FAR),
            right_pose=forward(FAR_RIGHT))).accepted)
