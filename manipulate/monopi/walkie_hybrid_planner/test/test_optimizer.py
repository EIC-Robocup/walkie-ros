"""Offline checks of the optimizer (no ROS graph): the model loads from move_group's URDF, the scene field
matches a box, and both stages find a path around a table. Skipped without PyTorch (the package's venv).

    PYTHONPATH=manipulate/monopi/walkie_hybrid_planner/.venv/lib/python3.12/site-packages \
        pixi run python -m pytest manipulate/monopi/walkie_hybrid_planner/test/test_optimizer.py
"""
import math
import os
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ament_index_python.packages import get_package_share_directory  # noqa: E402

from walkie_hybrid_optimizer import sdf as sdf_mod  # noqa: E402
from walkie_hybrid_optimizer.model import DOF, Robot  # noqa: E402
from walkie_hybrid_optimizer.optimizer import HybridOptimizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPEEDS = {"base_xy": 0.5, "base_yaw": 1.0, "lift": 0.15, "arm": 3.0}


@pytest.fixture(scope="module")
def robot():
    moveit = get_package_share_directory("openarm_bimanual_moveit_config")
    urdf = subprocess.run(["xacro", os.path.join(moveit, "config", "openarm_bimanual.urdf.xacro"),
                           "ros2_control:=mock", "add_world_link:=false"],
                          check=True, capture_output=True, text=True).stdout
    share = get_package_share_directory("walkie_hybrid_planner")
    return Robot(urdf, os.path.join(share, "config", "walkie_spheres.json"), SPEEDS, device=DEVICE,
                 compile_check=False)


def table_scene(robot, start, goal):
    lo, hi = sdf_mod.region([start[:2], goal[:2]], 1.3)
    grid = sdf_mod.SceneGrid(lo, hi, DEVICE)
    # table top 0.75 m high, 0.6 m in front of the base
    occ = grid.occupancy([(np.eye(3), np.array([0.9, 0.0, 0.73]), np.array([0.3, 0.5, 0.02]))], ([], []))
    robot.set_scene(grid.field(occ)[None], lo, hi - lo, {})
    return grid, occ


def test_field_matches_box(robot):
    start = robot.default.copy()
    start[:3] = 0
    grid, occ = table_scene(robot, start, start)
    p = torch.tensor([[[0.9, 0.0, 0.9], [0.9, 0.0, 0.73], [2.0, 2.0, 1.0]]], device=DEVICE)
    radius = robot.s_radius
    robot.s_radius = torch.zeros(3, device=DEVICE)
    floor = robot.floor_mask
    robot.floor_mask = torch.zeros(3, dtype=torch.bool, device=DEVICE)
    group = robot.s_group
    robot.s_group = torch.zeros(3, dtype=torch.long, device=DEVICE)
    try:
        d = robot.world_distance(p)[0].cpu().numpy()
    finally:
        robot.s_radius, robot.floor_mask, robot.s_group = radius, floor, group
    res = float(grid.res.max())
    assert abs(d[0] - 0.15) < 1.5 * res        # 15 cm above the top
    assert d[1] < 0                             # inside
    assert d[2] > 0.8


def test_reach_over_table(robot):
    start = np.clip(robot.default.copy(), robot.lower0, robot.upper0)
    start[:3] = 0
    goal = start.copy()
    goal[3] = 0.4
    goal[11:18] = [0.2, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0]       # right arm forward
    active = [3] + list(range(11, 18))
    robot.configure({k: start[k] for k in range(DOF) if k not in active}, {2: (-math.pi, math.pi)})
    table_scene(robot, start, goal)
    robot.relax_for([start, goal], 0.01)
    paths, stage = HybridOptimizer(robot, use_compile=False).plan(start, goal, active)
    assert stage in ("1 seed", "4 seeds")
    for p in paths:
        assert np.allclose(p[0], start, atol=1e-5) and np.allclose(p[-1], goal, atol=1e-5)
        assert robot.path_valid(p)
