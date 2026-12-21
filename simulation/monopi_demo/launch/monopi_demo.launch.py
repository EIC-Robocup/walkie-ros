"""
MonoPi demo: Walkie in front of a table with a box in MuJoCo, MoveIt with the MonoPi pipeline, and RViz with
hand and base markers to drag. No Nav2: map -> odom comes from MuJoCo's ground truth.

    pixi run ros2 run rmw_zenoh_cpp rmw_zenohd                          # terminal 1
    pixi run ros2 launch walkie_monopi_demo monopi_demo.launch.py       # terminal 2

How to use it: simulation/monopi_demo/README.md.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SHARE = get_package_share_directory("walkie_monopi_demo")


def generate_launch_description():
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("robot_bringup"), "launch", "mujoco_omnibot.launch.py")),
        launch_arguments={
            "world": "table_box",
            "worlds_dir": os.path.join(SHARE, "worlds"),
            "headless": LaunchConfiguration("headless"),
            "use_rviz": "false",          # MoveIt's RViz below
        }.items(),
    )
    # map -> odom from MuJoCo's ground truth (no Nav2 / AMCL in this scene)
    localization = Node(package="walkie_hybrid_planner", executable="ground_truth_localization.py",
                        output="screen")
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("walkie_hybrid_planner"), "launch", "moveit_hybrid.launch.py")),
        launch_arguments={
            "hardware_type": "mujoco",
            "use_rviz": LaunchConfiguration("use_rviz"),
            "optimizer_device": LaunchConfiguration("optimizer_device"),
            # RViz starts on group right_arm_lift (has IK, has controllers) with MonoPi preselected
            "rviz_config": os.path.join(SHARE, "rviz", "monopi_demo.rviz"),
            "default_pipeline": LaunchConfiguration("default_pipeline"),
            # base_controller for group whole_body (see base_trajectory_controller.py)
            "move_group_params": os.path.join(SHARE, "config", "move_group.yaml"),
        }.items(),
    )
    # drives the base part of whole_body trajectories
    base_controller = Node(package="walkie_monopi_demo", executable="base_trajectory_controller.py",
                           parameters=[{"use_sim_time": True}], output="screen")
    # hand and base markers; right-click -> Plan & Execute
    hand_teleop = Node(package="walkie_monopi_demo", executable="hand_teleop.py",
                       parameters=[{"use_sim_time": True, "pipeline": LaunchConfiguration("default_pipeline")}],
                       output="screen")
    # floor and robot removed from the camera cloud before the octomap
    ground_filter = Node(package="walkie_monopi_demo", executable="ground_filter.py",
                         parameters=[{"use_sim_time": True,
                                      "min_z": ParameterValue(LaunchConfiguration("ground_filter_z"), value_type=float)}],
                         output="screen")
    # head camera down onto the table (head_servo_joint: positive = down; 0 = ~9 deg below horizontal)
    head_tilt = ExecuteProcess(
        cmd=["ros2", "topic", "pub", "-w", "1", "-t", "5", "-r", "2", "/head_servo_controller/commands",
             "std_msgs/msg/Float64MultiArray", ["{data: [", LaunchConfiguration("head_tilt"), "]}"]],
        output="log")
    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="false", description="true: no MuJoCo window"),
        DeclareLaunchArgument("start_delay", default_value="15.0",
                              description="seconds between the sim and MoveIt (controllers must be up)"),
        DeclareLaunchArgument("use_rviz", default_value="true", description="MoveIt's RViz"),
        DeclareLaunchArgument("optimizer_device", default_value="cuda", description="cuda or cpu"),
        DeclareLaunchArgument("head_tilt", default_value="0.65",
                              description="head_servo_joint [rad], positive = camera down"),
        DeclareLaunchArgument("ground_filter_z", default_value="0.25",
                              description="camera points below this height [m, map] are dropped before the octomap"),
        DeclareLaunchArgument("default_pipeline", default_value="MonoPi",
                              description="pipeline RViz and requests without pipeline_id use (or ompl)"),
        # Scoped groups: the sim's use_rviz:=false must not reach the MoveIt include.
        GroupAction([sim], scoped=True, forwarding=True),
        localization,
        base_controller,
        ground_filter,
        TimerAction(period=5.0, actions=[head_tilt]),
        TimerAction(period=LaunchConfiguration("start_delay"),
                    actions=[GroupAction([moveit], scoped=True, forwarding=True), hand_teleop]),
    ])
