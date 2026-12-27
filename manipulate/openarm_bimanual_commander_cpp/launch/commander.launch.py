import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def _make_nodes(context):
    use_monopi = LaunchConfiguration("use_monopi").perform(context).lower() == "true"
    use_sim_time = LaunchConfiguration("use_sim_time")
    map_frame = LaunchConfiguration("map_frame").perform(context)
    if map_frame == "none":
        map_frame = ""

    # With map_frame the SRDF has the planar virtual joint and the whole_body* groups.
    moveit_config = (
        MoveItConfigsBuilder("walkie_bot", package_name="openarm_bimanual_moveit_config")
        .robot_description_semantic(
            file_path="config/openarm_bimanual.srdf", mappings={"map_frame": map_frame})
        .to_moveit_configs()
    )

    nodes = [Node(
        package="openarm_bimanual_commander_cpp",
        executable="commander",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {"gripper_speed": LaunchConfiguration("gripper_speed")},
            {"gripper_init_pos": LaunchConfiguration("gripper_init_pos")},
            {"use_monopi": use_monopi},
            {"use_sim_time": ParameterValue(use_sim_time, value_type=bool)},
        ],
    )]
    # The goal IK: for the MonoPi pipeline, and for every pose goal of the whole_body* groups.
    if use_monopi or map_frame:
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory("walkie_ik"), "launch", "ik_server.launch.py")),
            launch_arguments={"use_sim_time": use_sim_time, "map_frame": map_frame or "map"}.items(),
        ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        # Software gripper speed cap (command-position units per second). Lower =
        # gentler; <= 0 disables the ramp. Override with: gripper_speed:=0.4
        DeclareLaunchArgument(
            "gripper_speed",
            default_value="0.1",
            description="Software gripper speed cap (command units/s); <=0 disables ramp",
        ),
        # Resting/open gripper command at startup so the first move also ramps.
        DeclareLaunchArgument(
            "gripper_init_pos",
            default_value="0.0",
            description="Assumed gripper command position at startup (ramp seed)",
        ),
        # MonoPi (manipulate/monopi): plan with the MoveIt pipeline "MonoPi" and its goal IK. Needs move_group
        # from walkie_hybrid_planner's moveit_hybrid.launch.py; starts the goal IK service (walkie_ik).
        DeclareLaunchArgument(
            "use_monopi",
            default_value="false",
            description="Plan with the MonoPi pipeline (GPU optimizer, OMPL fallback) and start its goal IK",
        ),
        DeclareLaunchArgument(
            "map_frame",
            default_value="none",
            description="Fixed frame of the base pose, for the whole_body* groups (arm, lift and base together). "
                        "Must be the map_frame move_group runs with; none: no such groups.",
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description="Use /clock, for a simulated robot",
        ),
        OpaqueFunction(function=_make_nodes),
    ])
