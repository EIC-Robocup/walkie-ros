"""
Tests of which goal monopi_ik_server answers with (the collision check is a stand-in; one test runs the node):

    pixi run python -m pytest manipulate/monopi/walkie_ik/test/test_ik_server.py
"""
import os
import sys
import threading
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetStateValidity
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from sensor_msgs.msg import JointState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from test_goal_ik import _scene, _side_grasp  # noqa: E402
from walkie_ik import WalkieModel, ik_server  # noqa: E402
from walkie_ik.goal_ik import GoalIK  # noqa: E402
from walkie_ik.rotations import euler_ZYX_to_rotmat, rotmat_to_quat  # noqa: E402

GROUP = "whole_body_right_arm"
FAR = [("openarm_right_hand", *_side_grasp(0.0, (1.5, -0.2, 0.9)))]
# The hand rolled over: the wrist is at its limits, and no goal lets the hand go on for 15 cm.
AWKWARD = [("openarm_right_hand", euler_ZYX_to_rotmat(0.0, np.pi / 2, 0.0), np.array([1.5, -0.2, 0.9]))]


@pytest.fixture(scope="module")
def goal():
    return GoalIK(WalkieModel(_scene()))


@pytest.fixture
def server(goal):
    s = ik_server.IKServer.__new__(ik_server.IKServer)      # without __init__: no node
    s.goal, s.check_validity, s.validity_timeout, s.checked, s.waits = goal, True, 1.0, [], []

    def collisions(group, names, values, timeout):
        s.checked.append(values)
        s.waits.append(timeout)
        return s.contacts.pop(0) if s.contacts else []
    s.contacts, s._collisions = [], collisions
    return s


def _solve(server, targets, margin):
    return server._solve_valid(GROUP, dict(server.goal.walkie.home_state), targets, margin)


def test_without_a_margin_the_first_reached_goal_is_the_answer(server, goal):
    r = _solve(server, FAR, 0.0)
    assert r.success and r.reach == 0.0
    assert r.positions == goal.solve(GROUP, dict(goal.walkie.home_state), FAR).positions


def test_with_a_margin_the_base_comes_closer(server):
    close, first = _solve(server, FAR, 0.15), _solve(server, FAR, 0.0)
    assert close.success and close.reach == 0.15
    assert close.positions[0] > first.positions[0] + 0.05


def test_when_the_base_cannot_come_closer_a_goal_with_less_reach_is_the_answer(server):
    first = _solve(server, FAR, 0.0)
    server.contacts = [["table - base_link"], [], *[["table - base_link"]] * 4]
    r = _solve(server, FAR, 0.15)
    assert r.success and r.positions == first.positions
    assert 0.0 <= r.reach < 0.15
    assert "can go on for" in r.message


def test_all_goals_in_collision_fail_with_the_contacts(server):
    server.contacts = [["table - base_link"]] * 6
    r = _solve(server, FAR, 0.15)
    assert not r.success and "table - base_link" in r.message


def test_the_search_for_more_reach_ends_in_time(server, monkeypatch):
    longest = _solve(server, AWKWARD, 0.15)
    assert longest.success and longest.reach < 0.15
    monkeypatch.setattr(ik_server, "REACH_SEARCH_TIME", 0.0)
    server.checked.clear()
    looked = _count_goals(server, monkeypatch)
    r = _solve(server, AWKWARD, 0.15)
    assert r.success and len(looked) == len(server.checked) == 1


def test_the_search_for_a_valid_goal_ends_in_time(server, monkeypatch):
    monkeypatch.setattr(ik_server, "SEARCH_TIME", 0.0)
    server.contacts = [["table - base_link"]] * 6
    looked = _count_goals(server, monkeypatch)
    r = _solve(server, FAR, 0.15)
    assert not r.success and "table - base_link" in r.message
    assert len(looked) == 1


@pytest.mark.parametrize("last_answer", [None, ["table - base_link"]], ids=["unanswered", "answered"])
def test_the_collision_checks_end_in_time(server, monkeypatch, last_answer):
    monkeypatch.setattr(ik_server, "SEARCH_TIME", 60.0)
    server.contacts = [["table - base_link"]] * 2 + [last_answer] + [["table - base_link"]] * 3
    clock = [0.0]
    monkeypatch.setattr(ik_server.time, "monotonic", lambda: clock[0])
    collisions = server._collisions

    def slow(*args):                    # each check takes all the time it gets
        clock[0] += args[-1]
        return collisions(*args)
    server._collisions = slow
    r = _solve(server, FAR, 0.15)
    assert not r.success and "table - base_link" in r.message
    assert server.waits == [1.0, 1.0, 0.5]


def test_an_unanswered_check_does_not_turn_a_collision_into_a_success(server):
    server.contacts = [["table - base_link"], None]
    r = _solve(server, FAR, 0.0)
    assert not r.success and "table - base_link" in r.message
    assert len(server.checked) == 2


def test_without_a_collision_check_the_first_goal_says_that_it_was_not_checked(server):
    server.contacts = [None]
    r = _solve(server, FAR, 0.0)
    assert r.success and "not collision-checked" in r.message
    assert len(server.checked) == 1


def test_the_first_goal_is_checked_however_long_the_search_took(server, monkeypatch):
    monkeypatch.setattr(ik_server, "CHECK_TIME", 0.0)
    r = _solve(server, FAR, 0.0)
    assert r.success and server.waits == [0.1]


def test_requests_that_wait_do_not_keep_a_goal_from_being_checked():
    """The real node, with more requests at once than its executor has threads. With rmw_zenoh_cpp it needs a router."""
    SolveIK = pytest.importorskip("walkie_hybrid_planner.srv").SolveIK
    # A ROS domain of its own: the test publishes /joint_states.
    rclpy.init(args=["--ros-args", "-p", f"model:={_scene()}"], domain_id=80 + os.getpid() % 15)
    server, other = ik_server.IKServer(), rclpy.create_node("other")

    def valid(_, response):
        time.sleep(0.3)                 # the other requests arrive meanwhile
        response.valid = True
        return response
    other.create_service(GetStateValidity, "/check_state_validity", valid)
    joints = other.create_publisher(JointState, "/joint_states", 10)
    names = list(ik_server.WALKIE_JOINTS.values())
    other.create_timer(0.05, lambda: joints.publish(JointState(name=names, position=[0.0] * len(names))))
    client = other.create_client(SolveIK, "/monopi_ik/solve")
    executors = [MultiThreadedExecutor(ik_server.THREADS), SingleThreadedExecutor()]
    for executor, node in zip(executors, (server, other)):
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
    try:
        assert client.wait_for_service(10.0) and server.validity.wait_for_service(10.0)
        assert _wait(lambda: server.js_stamp)
        R, p = _side_grasp(0.0, (0.5, -0.2, 0.9))
        hand = PoseStamped()            # an empty frame_id: base_footprint
        hand.pose.position.x, hand.pose.position.y, hand.pose.position.z = map(float, p)
        q = hand.pose.orientation
        q.w, q.x, q.y, q.z = map(float, rotmat_to_quat(R))
        request = SolveIK.Request(group_name="right_arm_lift", link_names=["openarm_right_hand"], poses=[hand])
        futures = [client.call_async(request) for _ in range(ik_server.THREADS + 1)]
        assert _wait(lambda: all(f.done() for f in futures))
        answers = [f.result() for f in futures]
        assert [a.success for a in answers] == [True] * len(answers), answers[0].message
        assert not [a.message for a in answers if "not collision-checked" in a.message]
    finally:
        for executor in executors:
            executor.shutdown()
        server.destroy_node()
        other.destroy_node()
        rclpy.shutdown()


def test_a_checked_goal_is_kept_when_the_collision_check_stops_answering(server, monkeypatch):
    for limit in ("SEARCH_TIME", "REACH_SEARCH_TIME", "CHECK_TIME"):      # also on a busy computer
        monkeypatch.setattr(ik_server, limit, 60.0)
    # The closer base is blocked, the farther one is valid, and the next closer one gets no answer.
    server.contacts = [["table - base_link"], [], None]
    r = _solve(server, FAR, 0.15)
    assert r.success and r.positions == server.checked[1]
    assert len(server.checked) == 3 and "not collision-checked" not in r.message


def test_a_valid_goal_is_kept_when_the_next_check_gets_no_answer(server, monkeypatch):
    for limit in ("REACH_SEARCH_TIME", "CHECK_TIME"):      # also on a busy computer
        monkeypatch.setattr(ik_server, limit, 60.0)
    goals = server._goals

    def farther_first(*args):
        closer, farther, *_ = goals(*args)
        yield from (farther, closer)
    monkeypatch.setattr(server, "_goals", farther_first)
    server.contacts = [[], None]
    r = _solve(server, FAR, 0.15)
    assert r.success and r.positions == server.checked[0]
    assert len(server.checked) == 2 and "not collision-checked" not in r.message


def _wait(predicate, timeout=30.0):
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        time.sleep(0.02)
    return predicate()


def _count_goals(server, monkeypatch):
    """The goals that the search computes, checked or not."""
    looked, goals = [], server._goals

    def counted(*args):
        for r in goals(*args):
            looked.append(r)
            yield r
    monkeypatch.setattr(server, "_goals", counted)
    return looked
