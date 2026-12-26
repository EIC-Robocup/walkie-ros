"""
The goal IK service of the MonoPi pipeline: /monopi_ik/solve (walkie_hybrid_planner/srv/SolveIK).

    pixi run ros2 launch walkie_ik ik_server.launch.py [use_sim_time:=true] [map_frame:=map]

openarm_bimanual_commander_cpp's commander.launch.py starts it with use_monopi:=true.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    map_frame = LaunchConfiguration("map_frame")
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("map_frame", default_value="map",
                              description="Frame of group whole_body's base pose"),
        Node(package="walkie_ik", executable="monopi_ik_server", name="monopi_ik", output="screen",
             parameters=[{"use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                          "map_frame": map_frame}]),
    ])
