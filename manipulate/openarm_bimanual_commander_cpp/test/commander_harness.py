"""Shared bring-up and client of the commander launch tests.

The bring-up runs the real move_group and commander (with a map frame also the base controller and
the goal IK) against stub_robot.py.
"""
import os
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap
from moveit_configs_utils import MoveItConfigsBuilder
from my_robot_interfaces.action import GoToBimanualPose, GoToHome, GoToPose, SetJointPosition
from my_robot_interfaces.srv import GetEEPose, GetJointStates
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger
import yaml


def _launch_file(package, name, **arguments):
    path = os.path.join(get_package_share_directory(package), 'launch', name)
    return GroupAction([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path), launch_arguments=arguments.items())])


def _stub_robot(moveit_config):
    """Run stub_robot.py from the source tree, with the robot model in a parameter file."""
    parameters = {**moveit_config.robot_description, **moveit_config.robot_description_semantic}
    path = os.path.join(os.environ.get('ROS_LOG_DIR', '/tmp'), f'stub_robot_{os.getpid()}.yaml')
    with open(path, 'w') as file:
        yaml.safe_dump({'stub_robot': {'ros__parameters': parameters}}, file)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stub_robot.py')
    return ExecuteProcess(
        cmd=[sys.executable, script, '--ros-args', '--params-file', path], output='screen')


def bringup(map_frame='none', commander_remappings=()):
    """Return the launch actions. The commander waits for move_group by itself.

    map_frame: 'map' for the whole_body* groups, 'none' to plan in the robot frame.
    commander_remappings: (from, to) name pairs for the commander alone, for example to
    put a test's stub between the commander and a move_group service.
    """
    moveit_config = (
        MoveItConfigsBuilder('openarm', package_name='openarm_bimanual_moveit_config')
        .robot_description(file_path='config/openarm_bimanual.urdf.xacro')
        .to_moveit_configs()
    )
    commander = _launch_file(
        'openarm_bimanual_commander_cpp', 'commander.launch.py', map_frame=map_frame)
    return [
        _stub_robot(moveit_config),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
             parameters=[moveit_config.robot_description]),
        _launch_file('openarm_bimanual_moveit_config', 'moveit_only.launch.py',
                     hardware_type='mock_components', map_frame=map_frame, use_rviz='false'),
        # Scoped, so that move_group keeps its names.
        GroupAction([SetRemap(src=a, dst=b) for a, b in commander_remappings] + [commander]),
    ]


class CommanderClient:
    """Sends goals to the commander and reads the robot's state back through it."""

    def __init__(self, name):
        self.node = rclpy.create_node(name)
        self.go_to_pose = ActionClient(self.node, GoToPose, '/go_to_pose')
        self.go_to_bimanual_pose = ActionClient(self.node, GoToBimanualPose, '/go_to_bimanual_pose')
        self.go_to_home = ActionClient(self.node, GoToHome, '/go_to_home')
        self.set_joint_position = ActionClient(self.node, SetJointPosition, '/set_joint_position')
        self.parameters = self.node.create_client(
            SetParameters, '/bimanual_commander/set_parameters')
        self.joint_states = self.node.create_client(GetJointStates, '/get_joint_states')
        self.ee_pose = self.node.create_client(GetEEPose, '/get_ee_pose')
        self.reset = self.node.create_client(Trigger, '/stub_robot/reset')
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()

    def wait_ready(self, timeout=120.0):
        """Wait for the commander, which offers its actions once move_group is up."""
        assert self.go_to_pose.wait_for_server(timeout_sec=timeout), (
            'The commander did not start. With rmw_zenoh_cpp, is a router running (rmw_zenohd)?')
        self.call(self.joint_states, GetJointStates.Request(group_name='left_arm'))

    @staticmethod
    def wait(future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert future.done(), f'No answer in {timeout} s'
        return future.result()

    def call(self, client, request, timeout=30.0):
        assert client.wait_for_service(timeout_sec=timeout), f'{client.srv_name} is not available'
        return self.wait(client.call_async(request), timeout)

    def send(self, action, goal):
        """Return the goal handle."""
        assert action.wait_for_server(timeout_sec=30.0)
        return self.wait(action.send_goal_async(goal), 30.0)

    def run(self, action, goal, timeout=120.0):
        """Return the result of an accepted goal."""
        handle = self.send(action, goal)
        assert handle.accepted, 'The commander rejected the goal'
        return self.wait(handle.get_result_async(), timeout).result

    def set_parameter(self, name, value):
        request = SetParameters.Request(
            parameters=[Parameter(name, value=value).to_parameter_msg()])
        result = self.call(self.parameters, request).results[0]
        assert result.successful, result.reason

    def joints(self, group):
        """Return the group's variables by name, the base pose of a whole-body group included."""
        answer = self.call(self.joint_states, GetJointStates.Request(group_name=group))
        assert answer.success, answer.status
        return dict(zip(answer.joint_names, answer.joint_positions))

    def hand(self, side, frame='map'):
        """Return the position of a hand's end-effector link."""
        answer = self.call(
            self.ee_pose, GetEEPose.Request(group_name=f'{side}_arm', frame_id=frame))
        assert answer.success, answer.status
        return answer.x, answer.y, answer.z
