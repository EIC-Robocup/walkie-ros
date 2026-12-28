"""
Offline tests of GoalIK (no ROS graph):

    pixi run python -m pytest manipulate/monopi/walkie_ik/test/test_goal_ik.py
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from geometry_msgs.msg import Point, Quaternion  # noqa: E402
from walkie_ik import WalkieModel  # noqa: E402
from walkie_ik.goal_ik import GoalIK  # noqa: E402
from walkie_ik.ik_server import _matrix  # noqa: E402
from walkie_ik.rotations import euler_ZYX_to_rotmat, rotmat_to_euler_ZYX, rotmat_to_quat  # noqa: E402


def _scene():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("walkie_description"), "mujoco", "scene.xml")
    except Exception:
        return os.path.join(HERE, "..", "..", "..", "..", "description", "mujoco", "scene.xml")


@pytest.fixture(scope="module")
def goal():
    return GoalIK(WalkieModel(_scene()))


def _hand_target(goal, state, side):
    """Pose of openarm_<side>_hand in the world for the state (from the TCP pose and the fixed offset)."""
    p, R = goal.ik.forward(state)[side]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    T = T @ np.linalg.inv(goal.link_to_tcp(f"openarm_{side}_hand"))
    return T[:3, :3], T[:3, 3]


def _reached(goal, state, side, R, p, link):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    T = T @ goal.link_to_tcp(link)
    q, Rq = goal.ik.forward(state)[side]
    rot = np.arccos(np.clip((np.trace(T[:3, :3].T @ Rq) - 1) / 2, -1, 1))
    return np.linalg.norm(q - T[:3, 3]), rot


def test_a_requested_orientation_is_normalized():
    turned = _matrix(Quaternion(x=0.0, y=0.0, z=2.0, w=2.0), Point(x=1.0, y=2.0, z=3.0))     # 90 deg about z
    np.testing.assert_allclose(turned, [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]], atol=1e-9)


@pytest.mark.parametrize("w", [0.0, float("nan"), float("inf")])
def test_an_orientation_that_is_no_rotation_is_refused(w):
    with pytest.raises(RuntimeError, match="is not a rotation"):
        _matrix(Quaternion(x=0.0, y=0.0, z=0.0, w=w), Point())


def _requested(roll, pitch, yaw):
    """The rotation as the server gets it: from a message's quaternion, so with rounding errors."""
    w, x, y, z = rotmat_to_quat(euler_ZYX_to_rotmat(roll, pitch, yaw))
    return _matrix(Quaternion(x=x, y=y, z=z, w=w), Point())[:3, :3]


@pytest.mark.parametrize("off_level", [0.0, 1e-9, 1e-7, 1e-5, 1e-3, 0.3])
@pytest.mark.parametrize("pitch", [np.pi / 2, -np.pi / 2])
def test_roll_pitch_yaw_keep_the_direction_of_a_level_hand(pitch, off_level):
    for yaw in np.linspace(-np.pi, np.pi, 73):
        for roll in (0.0, 0.7, np.pi):
            R = _requested(roll, pitch + off_level, yaw)
            np.testing.assert_allclose(euler_ZYX_to_rotmat(*rotmat_to_euler_ZYX(R)), R, atol=2e-6)


@pytest.mark.parametrize("heading", [-2.9, -1.3, 0.8, 2.1])
def test_a_side_grasp_reaches_the_requested_direction_from_any_heading(goal, heading):
    """The commander gets the pose in the map; the server turns it into the frame of the base, which stands at heading."""
    home = dict(goal.walkie.home_state)
    R = euler_ZYX_to_rotmat(0.0, 0.0, -heading) @ _requested(0.0, -np.pi / 2, heading - 0.1 + np.pi)
    p = np.array([0.5, -0.2, 0.9])
    r = goal.solve("right_arm_lift", home, [("openarm_right_hand", R, p)])
    assert r.success, r.message
    pe, re = _reached(goal, r.state, "right", R, p, "openarm_right_hand")
    assert pe < 0.006 and re < 0.035


def test_hand_to_tcp_offset(goal):
    for side in ("left", "right"):
        T = goal.link_to_tcp(f"openarm_{side}_hand")
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(T[:3, 3], [0, 0, 0.08], atol=1e-9)
        np.testing.assert_allclose(goal.link_to_tcp(f"openarm_{side}_hand_tcp"), np.eye(4), atol=1e-9)
    with pytest.raises(ValueError):
        goal.link_to_tcp("openarm_left_link3")      # a joint in between


def test_arm_lift_round_trip(goal):
    home = dict(goal.walkie.home_state)
    want = dict(home, lift=home["lift"] - 0.15, q_l1=0.4, q_l2=0.3, q_l4=1.2, q_l6=0.2)
    R, p = _hand_target(goal, want, "left")
    r = goal.solve("left_arm_lift", home, [("openarm_left_hand", R, p)])
    assert r.success, r.message
    assert r.joint_names == ["lift_joint"] + [f"openarm_left_joint{i}" for i in range(1, 8)]
    pe, re = _reached(goal, r.state, "left", R, p, "openarm_left_hand")
    assert pe < 0.006 and re < 0.035
    assert all(r.state[f"q_r{i}"] == home[f"q_r{i}"] for i in range(1, 8))   # other arm untouched
    assert (r.state["x"], r.state["y"], r.state["yaw"]) == (0.0, 0.0, 0.0)


def test_arm_only_keeps_lift(goal):
    home = dict(goal.walkie.home_state)
    want = dict(home, q_r1=-0.3, q_r4=1.0)
    R, p = _hand_target(goal, want, "right")
    r = goal.solve("right_arm", home, [("openarm_right_hand", R, p)])
    assert r.success, r.message
    assert r.state["lift"] == home["lift"]
    assert "lift_joint" not in r.joint_names


def test_rejects_wrong_hand_and_group(goal):
    home = dict(goal.walkie.home_state)
    R, p = _hand_target(goal, home, "right")
    assert not goal.solve("left_arm", home, [("openarm_right_hand", R, p)]).success
    assert not goal.solve("left_gripper", home, [("openarm_left_hand", R, p)]).success


def test_whole_body_moves_base(goal):
    home = dict(goal.walkie.home_state)
    R, p = _hand_target(goal, home, "left")
    p = p + np.array([0.6, 0.3, 0.0])               # beyond the arm's reach from where the base stands
    r = goal.solve("whole_body", home, [("openarm_left_hand", R, p)])
    assert r.success, r.message
    assert r.joint_names[:3] == ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"]
    assert np.hypot(r.positions[0], r.positions[1]) > 0.2


@pytest.mark.parametrize("side, other", [("left", "r"), ("right", "l")])
def test_whole_body_one_arm_keeps_the_other(goal, side, other):
    home = dict(goal.walkie.home_state)
    R, p = _hand_target(goal, home, side)
    p = p + np.array([0.6, 0.0, 0.0])
    r = goal.solve(f"whole_body_{side}_arm", home, [(f"openarm_{side}_hand", R, p)])
    assert r.success, r.message
    assert r.joint_names == ["virtual_joint/x", "virtual_joint/y", "virtual_joint/theta", "lift_joint"] + [
        f"openarm_{side}_joint{i}" for i in range(1, 8)]
    assert all(r.state[f"q_{other}{i}"] == home[f"q_{other}{i}"] for i in range(1, 8))


def _side_grasp(yaw, position):
    """Pose of a hand at position that points along yaw, with the fingers level."""
    return euler_ZYX_to_rotmat(0.0, -np.pi / 2, yaw + np.pi), np.array(position)


@pytest.mark.parametrize("yaw, position", [(0.0, (0.75, -0.2, 0.9)), (0.4, (0.7, 0.1, 0.9)), (-0.3, (0.8, -0.3, 1.0))])
def test_a_settled_whole_body_goal_leaves_room_for_the_approach(goal, yaw, position):
    home = dict(goal.walkie.home_state)
    R, p = _side_grasp(yaw, position)
    targets = [("openarm_right_hand", R, p)]
    assert not goal.solve("right_arm_lift", home, targets).success       # the base has to drive
    first = goal.solve("whole_body_right_arm", home, targets)
    settled = goal.settle("whole_body_right_arm", first)
    pe, re = _reached(goal, settled.state, "right", R, p, "openarm_right_hand")
    assert pe < 0.006 and re < 0.035
    assert settled.position_errors[0] < 0.006
    assert settled.joint_names == first.joint_names and settled.positions != first.positions
    assert goal.reach_on("whole_body_right_arm", settled, 0.15) == 0.15


def test_reach_on_is_what_the_arm_and_lift_can_do_with_the_base_standing(goal):
    home = dict(goal.walkie.home_state)
    R, p = _side_grasp(0.0, (0.5, -0.2, 0.9))
    r = goal.solve("right_arm_lift", home, [("openarm_right_hand", R, p)])
    assert r.success, r.message
    reach = goal.reach_on("whole_body_right_arm", r, 1.0)
    assert 0.1 < reach < 0.6                                              # an arm's length, not a drive
    for ahead, possible in ((reach - 0.02, True), (reach + 0.05, False)):
        further = goal.solve("right_arm_lift", home, [("openarm_right_hand", R, p + ahead * R[:, 2])])
        assert further.success == possible, (ahead, further.message)


def test_reach_on_takes_two_hands_as_far_as_both_can_go(goal):
    home = dict(goal.walkie.home_state)
    near, far = _side_grasp(0.0, (0.45, -0.2, 0.9)), _side_grasp(0.0, (0.6, 0.2, 0.9))
    both = goal.solve("both_arms_lift", home, [("openarm_right_hand", *near), ("openarm_left_hand", *far)])
    alone = goal.solve("left_arm_lift", home, [("openarm_left_hand", *far)])
    assert both.success and alone.success, (both.message, alone.message)
    assert goal.reach_on("both_arms_lift", both, 1.0) == pytest.approx(
        goal.reach_on("left_arm_lift", alone, 1.0), abs=0.03)


def test_whole_body_both_arms_reaches_two_poses(goal):
    home = dict(goal.walkie.home_state)
    shift = np.array([0.6, 0.2, 0.0])
    want = {side: _hand_target(goal, home, side) for side in ("left", "right")}
    r = goal.solve("whole_body_both_arms", home,
                   [(f"openarm_{side}_hand", R, p + shift) for side, (R, p) in want.items()])
    assert r.success, r.message
    assert len(r.joint_names) == 3 + 1 + 14
    for side, (R, p) in want.items():
        pe, re = _reached(goal, r.state, side, R, p + shift, f"openarm_{side}_hand")
        assert pe < 0.006 and re < 0.035
