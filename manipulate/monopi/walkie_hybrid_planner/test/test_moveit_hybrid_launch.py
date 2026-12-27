"""Which nodes moveit_hybrid.launch.py starts, and with which octomap input. Nothing is run."""
import importlib.util
import os

import launch_ros.actions
import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext

FILTERED = "/move_group/head_cloud_filtered"


@pytest.fixture
def started(monkeypatch):
    """started(argument=value, ...) -> the keyword arguments of every node of the launch file."""
    real_node = launch_ros.actions.Node

    def run(**arguments):
        nodes = []

        def record(*args, **kwargs):
            nodes.append(kwargs)
            return real_node(*args, **kwargs)

        monkeypatch.setattr(launch_ros.actions, "Node", record)
        path = os.path.join(get_package_share_directory("walkie_hybrid_planner"), "launch", "moveit_hybrid.launch.py")
        spec = importlib.util.spec_from_file_location("moveit_hybrid_launch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        context = LaunchContext()
        context.launch_configurations.update({"start_optimizer": "false", "use_rviz": "false", **arguments})
        for entity in module.generate_launch_description().entities:
            entity.visit(context)
        return nodes

    return run


def _parameters(nodes, **match):
    found = [n for n in nodes if all(n.get(k) == v for k, v in match.items())]
    assert len(found) == 1, f"{len(found)} nodes match {match}"
    merged = {}
    for p in found[0]["parameters"]:
        if isinstance(p, dict):
            merged.update(p)
    return merged


def _filters(nodes):
    return [n for n in nodes if n.get("executable") == "ground_filter.py"]


def test_with_a_map_frame_the_octomap_reads_the_cloud_without_the_floor(started):
    nodes = started(hardware_type="mujoco")
    move_group = _parameters(nodes, package="moveit_ros_move_group")
    ground_filter = _parameters(nodes, executable="ground_filter.py")
    assert move_group["head_cloud"]["point_cloud_topic"] == FILTERED
    assert ground_filter["output"] == FILTERED
    assert ground_filter["fixed_frame"] == move_group["octomap_frame"] == "map"
    assert ground_filter["min_z"] == pytest.approx(0.10)
    assert ground_filter["self_margin"] == pytest.approx(0.04)
    assert ground_filter["optical_axes"] is True
    assert ground_filter["use_sim_time"] is True


def test_the_real_robots_cloud_has_body_axes_and_a_wider_robot_margin(started):
    ground_filter = _parameters(started(hardware_type="real_robot", map_frame="odom"), executable="ground_filter.py")
    assert ground_filter["fixed_frame"] == "odom"
    assert ground_filter["optical_axes"] is False
    assert ground_filter["self_margin"] == pytest.approx(0.10)
    assert ground_filter["use_sim_time"] is False


def test_the_cloud_topic_argument_is_the_filters_input(started):
    nodes = started(hardware_type="mujoco", point_cloud_topic="/other/cloud", ground_filter_z="0.25")
    ground_filter = _parameters(nodes, executable="ground_filter.py")
    assert ground_filter["input"] == "/other/cloud"
    assert ground_filter["min_z"] == pytest.approx(0.25)
    assert _parameters(nodes, package="moveit_ros_move_group")["head_cloud"]["point_cloud_topic"] == FILTERED


def test_the_octomap_is_cleared_when_the_localization_moves_the_map(started):
    guard = _parameters(started(hardware_type="mujoco"), executable="octomap_shift_guard.py")
    assert guard["map_frame"] == "map"
    assert guard["use_sim_time"] is True


@pytest.mark.parametrize("map_frame", ["odom", "none"])
def test_without_a_localization_nothing_watches_it(started, map_frame):
    nodes = started(hardware_type="mujoco", map_frame=map_frame)
    assert not [n for n in nodes if n.get("executable") == "octomap_shift_guard.py"]


def test_without_a_map_frame_the_octomap_keeps_the_camera_cloud(started):
    nodes = started(hardware_type="mujoco", map_frame="none")
    assert not _filters(nodes)
    assert _parameters(nodes, package="moveit_ros_move_group")["head_cloud"]["point_cloud_topic"] != FILTERED


def test_without_an_octomap_there_is_no_filter(started):
    assert not _filters(started(hardware_type="mock_components", map_frame="map"))
