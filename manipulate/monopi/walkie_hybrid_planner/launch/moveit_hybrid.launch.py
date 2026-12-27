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
scene's extra controllers; ignore_arm (none, left or right) leaves a broken arm out of everything: no groups, no
controllers, no collision checks (MoveIt and optimizer). Nothing then keeps the robot from hitting that arm.

With a map frame the base is part of the whole_body* plans, and MoveIt checks it against the octomap. The head camera
sees the floor, so the wheels would collide with it wherever they stand. scripts/ground_filter.py therefore takes the
floor (below ground_filter_z) and the robot (within self_margin) out of the camera cloud first. And
scripts/octomap_shift_guard.py clears the octomap when the localization has moved the map under it.
"""
import copy
import importlib.util
import json
import os
import tempfile
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

PIPELINE = "MonoPi"
FILTERED_CLOUD = "/move_group/head_cloud_filtered"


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


def _arm_link(name: str, side: str) -> bool:
    """A moving link of that arm. Its link0 is bolted to the lift and stays an obstacle."""
    return name.startswith(f"openarm_{side}_") and name != f"openarm_{side}_link0"


def ignore_arm(params: dict, side: str) -> None:
    """Leaves arm `side` out of move_group's parameters: its groups (and those of both arms), its controllers and
    its collision checks. Group whole_body keeps the base, the lift and the other arm, as does the other arm's
    own whole_body_<other>_arm."""
    other = {"left": "right", "right": "left"}[side]
    robot = ET.fromstring(params["robot_description_semantic"])
    whole_body = robot.find("group[@name='whole_body']")
    if whole_body is not None:
        whole_body.find("group[@name='both_arms_lift']").set("name", f"{other}_arm_lift")
    gone = {f"{side}_arm", f"{side}_arm_lift", f"{side}_gripper", "both_arms", "both_arms_lift",
            f"whole_body_{side}_arm", "whole_body_both_arms"}
    for el in list(robot):
        if ((el.tag == "group" and el.get("name") in gone) or (el.tag == "group_state" and el.get("group") in gone)
                or (el.tag == "end_effector" and (el.get("group") in gone or el.get("parent_group") in gone))):
            robot.remove(el)
    for link in ET.fromstring(params["robot_description"]).findall("link"):
        if _arm_link(link.get("name"), side):
            ET.SubElement(robot, "disable_default_collisions", link=link.get("name"))
    params["robot_description_semantic"] = ET.tostring(robot, encoding="unicode")
    manager = params["moveit_simple_controller_manager"]
    manager["controller_names"] = [c for c in manager["controller_names"] if not c.startswith(f"{side}_")]


def _spheres_without(side: str) -> str:
    """The optimizer's sphere file without arm `side`."""
    with open(os.path.join(get_package_share_directory("walkie_hybrid_planner"), "config", "walkie_spheres.json")) as f:
        cfg = json.load(f)
    cfg["spheres"] = {link: s for link, s in cfg["spheres"].items() if not _arm_link(link, side)}
    with tempfile.NamedTemporaryFile("w", prefix=f"walkie_spheres_no_{side}_", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
    return f.name


def add_whole_body_poses(params: dict) -> None:
    """Gives every whole_body* group (none without a map frame) the named poses (home, standby, ...) of the arm
    group inside it, which the SRDF defines per group. They leave the base out, so picking one keeps the base of
    the goal state. Poses the SRDF already defines for a whole_body* group are kept."""
    srdf = params.get("robot_description_semantic")
    if not isinstance(srdf, str):
        return
    robot = ET.fromstring(srdf)
    states = robot.findall("group_state")
    for group in robot.findall("group"):
        name = group.get("name")
        if not name.startswith("whole_body"):
            continue
        source = group.find("group").get("name")
        have = {s.get("name") for s in states if s.get("group") == name}
        for state in states:
            if state.get("group") == source and state.get("name") not in have:
                pose = copy.deepcopy(state)
                pose.set("group", name)
                robot.append(pose)
    params["robot_description_semantic"] = ET.tostring(robot, encoding="unicode")


def use_filtered_cloud(params: dict) -> bool:
    """Makes move_group's octomap read ground_filter.py's cloud, if the octomap is on and kept in a map frame."""
    if not isinstance(params.get("head_cloud"), dict) or params.get("octomap_frame") in (None, "base_link"):
        return False
    params["head_cloud"].update({
        "point_cloud_topic": FILTERED_CLOUD,
        "point_subsample": 1,       # ground_filter.py already keeps only every 8th pixel in both directions
        "padding_offset": 0.04,     # MoveIt's robot mask; obstacles closer than this to an arm are not seen
        "max_update_rate": 0.0,     # no limit: the camera sends 5 images/s, and a limit of 5 skips some of them
    })
    return True


def _optimizer(context):
    arguments = {"device": LaunchConfiguration("optimizer_device")}
    side = LaunchConfiguration("ignore_arm").perform(context)
    if side != "none":
        arguments["spheres_file"] = _spheres_without(side)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("walkie_hybrid_planner"),
                                                   "launch", "hybrid_optimizer.launch.py")),
        launch_arguments=arguments.items())]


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
    octomap_nodes = []

    def arg(name):
        return launch_context["ctx"].perform_substitution(LaunchConfiguration(name))

    def ground_filter(move_group_params):
        real = arg("hardware_type") == "real_robot"
        params = {
            "use_sim_time": move_group_params["use_sim_time"],
            "fixed_frame": move_group_params["octomap_frame"],
            "min_z": float(arg("ground_filter_z")),
            "self_margin": float(arg("self_margin") or (0.10 if real else 0.04)),
            "optical_axes": not real,       # the real ZED's cloud has body axes
            "output": FILTERED_CLOUD,
        }
        if arg("point_cloud_topic"):
            params["input"] = arg("point_cloud_topic")
        return make_node(package="walkie_hybrid_planner", executable="ground_filter.py", output="screen",
                         parameters=[params], respawn=True, respawn_delay=1.0)

    def shift_guard(move_group_params):
        params = {"use_sim_time": move_group_params["use_sim_time"], "map_frame": move_group_params["octomap_frame"]}
        return make_node(package="walkie_hybrid_planner", executable="octomap_shift_guard.py", output="screen",
                         parameters=[params], respawn=True, respawn_delay=1.0)

    def node(*args, **kwargs):
        # move_group (and RViz, which gets the same dict) see the extra pipeline
        if kwargs.get("package") == "moveit_ros_move_group":
            for p in kwargs.get("parameters") or []:
                if isinstance(p, dict) and add_pipeline(p):
                    added.append(True)
                    if arg("ignore_arm") != "none":
                        ignore_arm(p, arg("ignore_arm"))
                    add_whole_body_poses(p)
                    p["default_planning_pipeline"] = arg("default_pipeline")
                    if use_filtered_cloud(p):
                        octomap_nodes.append(ground_filter(p))
                        if p["octomap_frame"] != "odom":        # nothing corrects odom
                            octomap_nodes.append(shift_guard(p))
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
        return make_nodes(context, *args, **kwargs) + octomap_nodes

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
        DeclareLaunchArgument("ground_filter_z", default_value="0.10",
                              description="with a map frame: camera points below this height [m] are dropped before "
                                          "the octomap"),
        DeclareLaunchArgument("self_margin", default_value="",
                              description="with a map frame: camera points this close [m] to the robot model are the "
                                          "robot itself, not obstacles (empty: 0.10 on the real robot, else 0.04)"),
    ]
    extra_args.append(DeclareLaunchArgument("ignore_arm", default_value="none", choices=["none", "left", "right"],
                                            description="leave this (broken) arm out of planning, collision checks "
                                                        "and control"))
    moveit_only = module.generate_launch_description()
    return LaunchDescription(extra_args + list(moveit_only.entities) + [
        LogInfo(msg=f"MoveIt pipelines: the moveit_only ones + '{PIPELINE}' (walkie_hybrid_planner)"),
        OpaqueFunction(function=_optimizer, condition=IfCondition(LaunchConfiguration("start_optimizer"))),
    ])
