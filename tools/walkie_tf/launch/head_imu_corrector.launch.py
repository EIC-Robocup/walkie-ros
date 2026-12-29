import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    mode = LaunchConfiguration("mode", default="relay")
    imu_topic = LaunchConfiguration("imu_topic", default="/zed_head/zed_node/imu/data")
    joint_states_in = LaunchConfiguration("joint_states_in", default="/joint_states_raw")
    joint_states_out = LaunchConfiguration("joint_states_out", default="/joint_states")
    urdf_origin_offset = LaunchConfiguration("urdf_origin_offset", default="0.157079633")
    additional_offset = LaunchConfiguration("additional_offset", default="0.0")
    filter_alpha = LaunchConfiguration("filter_alpha", default="0.15")

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="relay", description="Mode: 'relay', 'monitor', 'standalone', or 'command' (mock head joint only)"),
        DeclareLaunchArgument("imu_topic", default_value="/zed_head/zed_node/imu/data", description="IMU topic"),
        DeclareLaunchArgument("joint_states_in", default_value="/joint_states_raw", description="Incoming JointState topic"),
        DeclareLaunchArgument("joint_states_out", default_value="/joint_states", description="Outgoing JointState topic"),
        DeclareLaunchArgument("urdf_origin_offset", default_value="0.157079633", description="URDF origin tilt pitch offset (rad)"),
        DeclareLaunchArgument("additional_offset", default_value="0.0", description="Additional calibration offset (rad)"),
        DeclareLaunchArgument("filter_alpha", default_value="0.15", description="Low-pass filter alpha [0.01-1.0]"),

        Node(
            package="walkie_tf",
            executable="head_imu_corrector",
            name="head_imu_corrector",
            output="screen",
            parameters=[{
                "mode": mode,
                "imu_topic": imu_topic,
                "joint_states_in": joint_states_in,
                "joint_states_out": joint_states_out,
                "urdf_origin_offset": urdf_origin_offset,
                "additional_offset": additional_offset,
                "filter_alpha": filter_alpha,
            }],
        ),
    ])
