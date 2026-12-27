"""When octomap_shift_guard.py clears the octomap. The transforms and /clear_octomap are stand-ins; no ROS graph."""
import importlib.util
import math
import os

import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "octomap_shift_guard.py")
spec = importlib.util.spec_from_file_location("octomap_shift_guard", SCRIPT)
guard_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard_module)


class Service:
    def __init__(self):
        self.ready, self.calls = True, 0

    def service_is_ready(self):
        return self.ready

    def call_async(self, _):
        self.calls += 1


@pytest.fixture
def guard():
    rclpy.init()
    node = guard_module.OctomapShiftGuard()
    node.listener.unregister()          # only the transforms of the test
    node.tf, node.client = Buffer(), Service()
    yield node
    node.destroy_node()
    rclpy.shutdown()


def _see(guard, correction, base=(0.0, 0.0, 0.0)):
    """One check with these poses (x, y, yaw) of odom in map and of the base in odom."""
    for parent, child, (x, y, yaw) in (("map", "odom", correction), ("odom", "base_footprint", base)):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        guard.tf.set_transform_static(t, "test")
    guard.check()


def test_a_correction_in_small_steps_clears_once_it_adds_up(guard):
    for i in range(6):                          # up to 0.05 m, 1 cm at a time
        _see(guard, (0.0099 * i, 0.0, 0.0))
    assert guard.client.calls == 0
    _see(guard, (0.06, 0.0, 0.0))
    assert guard.client.calls == 1
    _see(guard, (0.07, 0.0, 0.0))               # counted from the last clear
    assert guard.client.calls == 1


def test_driving_does_not_clear(guard):
    for x in range(5):
        _see(guard, (1.0, 2.0, 0.5), base=(float(x), 0.0, 0.3 * x))
    assert guard.client.calls == 0


def test_a_turn_counts_at_arms_length(guard):
    _see(guard, (0.0, 0.0, math.pi - 0.02))
    _see(guard, (0.0, 0.0, -math.pi + 0.02))    # 0.04 rad across +-pi
    assert guard.client.calls == 0
    _see(guard, (0.0, 0.0, -math.pi + 0.04))
    assert guard.client.calls == 1


def test_a_turn_about_the_base_does_not_count_the_distance_to_the_odom_origin(guard):
    base, turn = (5.0, 0.0, 0.0), 0.03          # odom turns by 0.03 rad about the base, 5 m from its origin
    _see(guard, (0.0, 0.0, 0.0), base)
    _see(guard, (5.0 - 5.0 * math.cos(turn), -5.0 * math.sin(turn), turn), base)
    assert guard.client.calls == 0


def test_the_clear_waits_for_move_group(guard):
    guard.client.ready = False
    _see(guard, (0.0, 0.0, 0.0))
    _see(guard, (0.1, 0.0, 0.0))
    assert guard.client.calls == 0
    guard.client.ready = True
    _see(guard, (0.1, 0.0, 0.0))
    assert guard.client.calls == 1
