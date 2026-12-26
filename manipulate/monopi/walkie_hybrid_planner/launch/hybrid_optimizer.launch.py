"""
GPU optimizer of the MoveIt pipeline "MonoPi" (hybrid_optimizer_server).

    pixi run ros2 launch walkie_hybrid_planner hybrid_optimizer.launch.py [device:=cuda] [compile:=true]

Start it next to move_group (any order): it reads move_group's robot_description, then compiles for the GPU
(the first start takes minutes, later starts reuse PyTorch's kernel cache). Until it is ready, and whenever it
is not running, the pipeline plans with its OMPL fallback.

PyTorch comes from this package's venv (manipulate/monopi/walkie_hybrid_planner/.venv, see README.md), found next to
the source of this file (colcon build --symlink-install) or at $WALKIE_HYBRID_VENV.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

_pkg_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_venv = os.environ.get("WALKIE_HYBRID_VENV", os.path.join(_pkg_dir, ".venv"))
_site = os.path.join(_venv, "lib", "python3.12", "site-packages")
# compiled kernels survive reboots here (PyTorch's default is /tmp): later starts take seconds, not minutes
_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR",
                        os.path.join(os.path.expanduser("~"), ".cache", "walkie_hybrid_planner", "torchinductor"))


def generate_launch_description():
    if not os.path.isdir(_site):
        raise RuntimeError(f"no venv at {_venv}: create it (see walkie_hybrid_planner/README.md) or set "
                           "WALKIE_HYBRID_VENV")
    pythonpath = os.pathsep.join(p for p in (_site, os.environ.get("PYTHONPATH", "")) if p)
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="cuda", description="cuda or cpu (cpu: slow, no compile)"),
        DeclareLaunchArgument("compile", default_value="true", description="torch.compile the cost (cuda only)"),
        DeclareLaunchArgument("move_group_node", default_value="/move_group"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("spheres_file", default_value=os.path.join(_pkg_dir, "config", "walkie_spheres.json"),
                              description="collision spheres of the robot model"),
        Node(
            package="walkie_hybrid_planner",
            executable="hybrid_optimizer_server",
            output="screen",
            additional_env={"PYTHONPATH": pythonpath, "TORCHINDUCTOR_CACHE_DIR": _cache},
            parameters=[{
                "device": LaunchConfiguration("device"),
                "compile": ParameterValue(LaunchConfiguration("compile"), value_type=bool),
                "move_group_node": LaunchConfiguration("move_group_node"),
                "spheres_file": LaunchConfiguration("spheres_file"),
                "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
            }],
        ),
    ])
