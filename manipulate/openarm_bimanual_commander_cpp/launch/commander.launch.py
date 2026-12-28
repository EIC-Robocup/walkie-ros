import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("walkie_bot", package_name="openarm_bimanual_moveit_config")
        .to_moveit_configs()
    )

    # Software gripper speed cap (command-position units per second). Lower =
    # gentler; <= 0 disables the ramp. Override with: gripper_speed:=0.4
    gripper_speed = LaunchConfiguration("gripper_speed")
    declare_gripper_speed = DeclareLaunchArgument(
        "gripper_speed",
        default_value="0.1",
        description="Software gripper speed cap (command units/s); <=0 disables ramp",
    )

    # Resting/open gripper command at startup so the first move also ramps.
    gripper_init_pos = LaunchConfiguration("gripper_init_pos")
    declare_gripper_init_pos = DeclareLaunchArgument(
        "gripper_init_pos",
        default_value="0.0",
        description="Assumed gripper command position at startup (ramp seed)",
    )

    # MonoPi (manipulate/monopi): plan with the MoveIt pipeline "MonoPi" and its goal IK. Needs move_group
    # from walkie_hybrid_planner's moveit_hybrid.launch.py; starts the goal IK service (walkie_ik).
    use_monopi = LaunchConfiguration("use_monopi")
    declare_use_monopi = DeclareLaunchArgument(
        "use_monopi",
        default_value="false",
        description="Plan with the MonoPi pipeline (GPU optimizer, OMPL fallback) and start its goal IK",
    )
    monopi_ik = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("walkie_ik"), "launch", "ik_server.launch.py")),
        condition=IfCondition(use_monopi),
    )

    commander_node = Node(
        package="openarm_bimanual_commander_cpp",
        executable="commander",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {"gripper_speed": gripper_speed},
            {"gripper_init_pos": gripper_init_pos},
            {"use_monopi": ParameterValue(use_monopi, value_type=bool)},
        ],
    )

    return LaunchDescription(
        [declare_gripper_speed, declare_gripper_init_pos, declare_use_monopi, monopi_ik, commander_node]
    )
