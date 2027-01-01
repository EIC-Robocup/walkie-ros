"""Freedrive as a state of the robot: joystick circle or /freedrive/set (std_srvs/SetBool).

The state is on /freedrive/state. It needs a running ros2_control; /joy comes from joy_interface.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sound = os.path.join(get_package_share_directory("walkie_freedrive"), "sounds", "helios_weii.mp3")
    return LaunchDescription([
        DeclareLaunchArgument("arms", default_value="both", choices=["both", "left", "right"]),
        DeclareLaunchArgument("joy_button", default_value="1", description="1 = circle (PS) / B (Xbox)"),
        DeclareLaunchArgument("sound", default_value=sound,
                              description="Played when the arms enter freedrive, empty = none"),
        Node(
            package="walkie_freedrive",
            executable="freedrive.py",
            arguments=["--joy", "--arms", LaunchConfiguration("arms"),
                       "--joy-button", LaunchConfiguration("joy_button"),
                       ["--sound=", LaunchConfiguration("sound")]],
            output="screen",
            emulate_tty=True,
        ),
    ])
