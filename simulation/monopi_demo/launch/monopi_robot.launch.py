"""
The MonoPi demo's interface on the real robot: MoveIt with the MonoPi pipeline, and RViz with the hand and base
markers (right-click: Plan & Execute, Mode: arm + lift, Mode: whole body). Bring up the robot first
(lift_homing.launch.py, real_omnibot.launch.py); this replaces moveit_only.launch.py / moveit_hybrid.launch.py.

    pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py              # both arms
    pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py arms:=right  # ignore a broken left arm

Differences from monopi_demo.launch.py: no simulation; everything is planned in the wheel odometry frame (odom), so
Nav2 is not needed and AMCL corrections cannot move the goal; slow by default; no automatic lift or head motion;
no motion while an arm motor sends no feedback. The base does not pass Nav2's collision monitor.

How to use it: simulation/monopi_demo/README.md.
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory("walkie_monopi_demo")


def _temp_file(text, suffix):
    with tempfile.NamedTemporaryFile("w", prefix="monopi_robot_", suffix=suffix, delete=False) as f:
        f.write(text)
    return f.name


def _rviz_config(arms):
    with open(os.path.join(SHARE, "rviz", "monopi_demo.rviz")) as f:
        text = f.read()
    if arms == "left":
        text = text.replace("Planning Group: right_arm_lift", "Planning Group: left_arm_lift")
    return _temp_file(text, ".rviz")


def _move_group_params(speed):
    """The demo's move_group parameters with the arm and base limits times `speed`. The lift keeps its limits: its
    driver ignores the planned timing and always moves at its own speed (3 cm/s), so planning it slower only makes the
    arm and base wait. Limits instead of the request's scaling factors, which would slow the lift too."""
    with open(os.path.join(SHARE, "config", "move_group.yaml")) as f:
        params = yaml.safe_load(f)
    with open(os.path.join(get_package_share_directory("openarm_bimanual_moveit_config"), "config",
                           "joint_limits.yaml")) as f:
        limits = yaml.safe_load(f)["joint_limits"]
    for joint, values in params["robot_description_planning"]["joint_limits"].items():
        limits[joint].update(values)
    params["robot_description_planning"]["joint_limits"] = {
        joint: {k: v * speed for k, v in values.items() if k in ("max_velocity", "max_acceleration", "max_deceleration")}
        for joint, values in limits.items() if joint != "lift_joint" and "finger" not in joint}
    return _temp_file(yaml.safe_dump(params), ".yaml")


def _nodes(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    frame, speed = arg("map_frame"), float(arg("speed"))
    arms = arg("arms")
    if not 0.0 < speed <= 1.0:
        raise RuntimeError(f"speed must be in (0, 1], got {speed}")
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("walkie_hybrid_planner"), "launch", "moveit_hybrid.launch.py")),
            launch_arguments={
                "hardware_type": "real_robot",
                "map_frame": frame,                  # planar base joint: group whole_body
                "use_rviz": arg("use_rviz"),
                "optimizer_device": arg("optimizer_device"),
                "default_pipeline": arg("default_pipeline"),
                "rviz_config": _rviz_config(arms),
                "ignore_arm": {"both": "none", "right": "left", "left": "right"}[arms],
                "move_group_params": _move_group_params(speed),
            }.items(),
        ),
        # drives the base part of whole_body trajectories (/cmd_vel -> twist_mux)
        Node(package="walkie_monopi_demo", executable="base_trajectory_controller.py", output="screen",
             parameters=[{"map_frame": frame, "max_speed": 0.2, "max_omega": 0.4, "max_tf_age": 0.5}]),
        Node(package="walkie_monopi_demo", executable="hand_teleop.py", output="screen",
             parameters=[{"map_frame": frame, "arms": arms, "pipeline": arg("default_pipeline"),
                          "auto_unstick": False, "check_motors": arg("check_motors").lower() == "true"}]),
        # floor and robot removed from the ZED cloud (body axes, unlike the simulated one) before the octomap
        Node(package="walkie_monopi_demo", executable="ground_filter.py", output="screen",
             parameters=[{"fixed_frame": frame, "min_z": float(arg("ground_filter_z")),
                          "self_margin": float(arg("self_margin")), "optical_axes": False}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arms", default_value="both", choices=["both", "right", "left"],
                              description="right or left: use only this arm and ignore the other one completely "
                                          "(no motor check, no collision checks, no commands)"),
        DeclareLaunchArgument("speed", default_value="0.1",
                              description="speed and acceleration of the arms and base, 0 to 1 (the lift always "
                                          "moves at its own 3 cm/s); applies to every plan of this move_group"),
        DeclareLaunchArgument("map_frame", default_value="odom",
                              description="planning frame: odom (wheel odometry) or map (needs Nav2's localization)"),
        DeclareLaunchArgument("use_rviz", default_value="true", description="MoveIt's RViz"),
        DeclareLaunchArgument("optimizer_device", default_value="cuda", description="cuda or cpu"),
        DeclareLaunchArgument("default_pipeline", default_value="MonoPi",
                              description="pipeline RViz and requests without pipeline_id use (or ompl)"),
        DeclareLaunchArgument("ground_filter_z", default_value="0.10",
                              description="camera points below this height [m] are dropped before the octomap"),
        DeclareLaunchArgument("self_margin", default_value="0.10",
                              description="camera points this close [m] to the robot model are the robot itself, not "
                                          "obstacles (measured on the real arm: up to 0.07)"),
        DeclareLaunchArgument("check_motors", default_value="true",
                              description="refuse marker motions while an arm motor sends no feedback "
                                          "(false only with fake arm hardware)"),
        OpaqueFunction(function=_nodes),
    ])
