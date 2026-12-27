"""
Offline tests of which goal monopi_ik_server answers with (no ROS graph; the collision check is a stand-in):

    pixi run python -m pytest manipulate/monopi/walkie_ik/test/test_ik_server.py
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from test_goal_ik import _scene, _side_grasp  # noqa: E402
from walkie_ik import WalkieModel, ik_server  # noqa: E402
from walkie_ik.goal_ik import GoalIK  # noqa: E402
from walkie_ik.rotations import euler_ZYX_to_rotmat  # noqa: E402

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
    s.goal, s.check_validity, s.checked = goal, True, []

    def collisions(group, names, values):
        s.checked.append(values)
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


def test_a_checked_goal_is_kept_when_the_collision_check_stops_answering(server, monkeypatch):
    monkeypatch.setattr(ik_server, "REACH_SEARCH_TIME", 60.0)      # also on a busy computer
    # The closer base is blocked, the farther one is valid, and the next closer one gets no answer.
    server.contacts = [["table - base_link"], [], None]
    r = _solve(server, FAR, 0.15)
    assert r.success and r.positions == server.checked[1]
    assert len(server.checked) == 3 and "not collision-checked" not in r.message


def _count_goals(server, monkeypatch):
    """The goals that the search computes, checked or not."""
    looked, goals = [], server._goals

    def counted(*args):
        for r in goals(*args):
            looked.append(r)
            yield r
    monkeypatch.setattr(server, "_goals", counted)
    return looked
