import os, subprocess, sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
HERE = os.path.dirname(os.path.abspath(__file__))
def nodes(ctx):
    urdf = subprocess.check_output([sys.executable, os.path.join(HERE, "make_urdf.py"), LaunchConfiguration("left").perform(ctx)], text=True)
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": urdf}]),
        Node(package="controller_manager", executable="ros2_control_node", output="screen",
             parameters=[os.path.join(HERE, "controllers.yaml")]),
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_broad", "left_joint_trajectory_controller", "right_joint_trajectory_controller",
                        "left_gripper_controller"]),
    ]
def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("left", default_value="ok"), OpaqueFunction(function=nodes)])
