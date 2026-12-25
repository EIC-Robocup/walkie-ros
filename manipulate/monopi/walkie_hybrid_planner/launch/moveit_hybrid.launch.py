"""
MoveIt with the planning pipeline "MonoPi" added, and the GPU optimizer it calls.

    pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=mujoco

A drop-in for openarm_bimanual_moveit_config's moveit_only.launch.py: it runs that launch file unchanged (same
arguments, same nodes, same parameters) and only adds the pipeline "MonoPi" to move_group's planning
pipelines, and the named poses of both_arms_lift (home, standby, ...) to group whole_body. The default pipeline stays "ompl"; a request chooses the new one with pipeline_id "MonoPi".
The fallback of MonoPi is that same "ompl" pipeline (its planner configs, RRT-Connect by default).

Extra arguments: start_optimizer (default true) starts hybrid_optimizer_server (launch/hybrid_optimizer.launch.py)
with optimizer_device (cuda); default_pipeline (default ompl) is the pipeline of requests that name none (RViz
preselects it); rviz_config (default: moveit_only's moveit.rviz) is RViz's display config; move_group_params
(default none) is a YAML file merged into move_group's parameters (dicts merged, lists extended), for example a
scene's extra controllers.
"""
import copy
import importlib.util
import os
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

PIPELINE = "MonoPi"


def add_pipeline(params: dict) -> bool:
    """Adds PIPELINE to a move_group parameter dict (as MoveItConfigsBuilder makes it). Adapters and
    start_state_max_bounds_error the pipeline file does not set come from the "ompl" pipeline."""
    if "planning_pipelines" not in params or PIPELINE in params["planning_pipelines"]:
        return False
    share = get_package_share_directory("walkie_hybrid_planner")
    with open(os.path.join(share, "config", "walkie_hybrid_pipeline.yaml")) as f:
        pipeline = yaml.safe_load(f)
    for key in ("request_adapters", "response_adapters", "start_state_max_bounds_error"):
        if key in params.get("ompl", {}):
            pipeline.setdefault(key, params["ompl"][key])
    params[PIPELINE] = pipeline
    params["planning_pipelines"] = list(params["planning_pipelines"]) + [PIPELINE]
    return True


def merge_params(params: dict, extra: dict) -> None:
    """Merges extra into params: nested dicts merged, lists extended (no duplicates), other values replaced."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(params.get(key), dict):
            merge_params(params[key], value)
        elif isinstance(value, list) and isinstance(params.get(key), list):
            params[key] = list(params[key]) + [v for v in value if v not in params[key]]
        else:
            params[key] = value


def add_whole_body_poses(params: dict) -> None:
    """Gives group whole_body the named poses of both_arms_lift (home, standby, ...), which the SRDF defines per
    group. They leave the base out, so picking one keeps the base of the goal state. Poses the SRDF already
    defines for whole_body are kept."""
    srdf = params.get("robot_description_semantic")
    if not isinstance(srdf, str):
        return
    robot = ET.fromstring(srdf)
    if robot.find("group[@name='whole_body']") is None:       # no map frame: no whole_body group
        return
    states = robot.findall("group_state")
    have = {s.get("name") for s in states if s.get("group") == "whole_body"}
    for state in states:
        if state.get("group") == "both_arms_lift" and state.get("name") not in have:
            pose = copy.deepcopy(state)
            pose.set("group", "whole_body")
            robot.append(pose)
    params["robot_description_semantic"] = ET.tostring(robot, encoding="unicode")


def _moveit_only():
    path = os.path.join(get_package_share_directory("openarm_bimanual_moveit_config"), "launch",
                        "moveit_only.launch.py")
    spec = importlib.util.spec_from_file_location("openarm_moveit_only_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_launch_description():
    module = _moveit_only()
    make_node = module.Node
    make_nodes = module._make_nodes
    added = []
    launch_context = {}

    def arg(name):
        return launch_context["ctx"].perform_substitution(LaunchConfiguration(name))

    def node(*args, **kwargs):
        # move_group (and RViz, which gets the same dict) see the extra pipeline
        if kwargs.get("package") == "moveit_ros_move_group":
            for p in kwargs.get("parameters") or []:
                if isinstance(p, dict) and add_pipeline(p):
                    added.append(True)
                    add_whole_body_poses(p)
                    p["default_planning_pipeline"] = arg("default_pipeline")
                    if arg("move_group_params"):
                        with open(arg("move_group_params")) as f:
                            merge_params(p, yaml.safe_load(f) or {})
        if kwargs.get("package") == "rviz2" and arg("rviz_config"):
            rviz_args = list(kwargs.get("arguments") or [])
            if "-d" in rviz_args:
                rviz_args[rviz_args.index("-d") + 1] = arg("rviz_config")
            else:
                rviz_args = ["-d", arg("rviz_config")] + rviz_args
            kwargs["arguments"] = rviz_args
        return make_node(*args, **kwargs)

    def nodes_with_context(context, *args, **kwargs):
        launch_context["ctx"] = context
        return make_nodes(context, *args, **kwargs)

    module.Node = node
    module._make_nodes = nodes_with_context
    # The extra arguments come first: moveit_only's OpaqueFunction reads default_pipeline and the others, and runs
    # where it stands in the description, before any argument declared after it.
    extra_args = [
        DeclareLaunchArgument("start_optimizer", default_value="true",
                              description="start hybrid_optimizer_server (the GPU side of MonoPi)"),
        DeclareLaunchArgument("optimizer_device", default_value="cuda", description="cuda or cpu"),
        DeclareLaunchArgument("default_pipeline", default_value="ompl",
                              description="pipeline of requests without pipeline_id (ompl or MonoPi)"),
        DeclareLaunchArgument("rviz_config", default_value="",
                              description="RViz config file (empty: moveit_only's moveit.rviz)"),
        DeclareLaunchArgument("move_group_params", default_value="",
                              description="YAML file merged into move_group's parameters (empty: none)"),
    ]
    moveit_only = module.generate_launch_description()
    return LaunchDescription(extra_args + list(moveit_only.entities) + [
        LogInfo(msg=f"MoveIt pipelines: the moveit_only ones + '{PIPELINE}' (walkie_hybrid_planner)"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("walkie_hybrid_planner"),
                                                       "launch", "hybrid_optimizer.launch.py")),
            launch_arguments={"device": LaunchConfiguration("optimizer_device")}.items(),
            condition=IfCondition(LaunchConfiguration("start_optimizer")),
        ),
    ])
