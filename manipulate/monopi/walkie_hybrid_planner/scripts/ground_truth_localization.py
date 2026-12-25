#!/usr/bin/env python3
"""
Simulation only: publish TF map -> odom from MuJoCo's ground-truth robot pose, in place of AMCL.

With it, MoveIt, the octomap and whole_body_executor see the robot exactly where MuJoCo has it, so a test of a
planner is not mixed up with localization error (AMCL in the Chula world is 10 to 15 cm off after a 2 m drive).

Needs mujoco_omnibot.launch.py (no Nav2, so nothing else publishes map -> odom) and the plugin `ground_truth`
of bringup/config/mujoco/mujoco_plugins.yaml, which publishes /ground_truth/free_joint_states. The MuJoCo world
frame of a named world is its map frame. map -> odom is planar (x, y, yaw): the odometry's z, roll and pitch are
kept.
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from mujoco_ros2_control_msgs.msg import FreeJointStateArray
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import Buffer, TransformBroadcaster, TransformListener


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class GroundTruthLocalization(Node):
    def __init__(self):
        super().__init__("ground_truth_localization",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.body = self.declare_parameter("body", "base_footprint").value
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.base_frame = self.declare_parameter("base_frame", "base_footprint").value
        self.topic = self.declare_parameter("topic", "/ground_truth/free_joint_states").value
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(FreeJointStateArray, self.topic, self.on_state, 10)
        self.warned = False
        self.get_logger().info(f"publishing {self.map_frame} -> {self.odom_frame} from {self.topic} ({self.body})")

    def on_state(self, msg):
        gt = next((f.pose for f in msg.free_joints if f.name == self.body), None)
        if gt is None:
            if not self.warned:
                self.get_logger().warn(f"{self.topic} has no body {self.body!r}")
                self.warned = True
            return
        try:
            odom = self.tf.lookup_transform(self.odom_frame, self.base_frame, rclpy.time.Time()).transform
        except Exception:  # noqa: BLE001 - odometry not up yet
            return
        # map->base (ground truth) = map->odom * odom->base, so map->odom = map->base * inverse(odom->base)
        gx, gy, gyaw = gt.pose.position.x, gt.pose.position.y, _yaw(gt.pose.orientation)
        ox, oy, oyaw = odom.translation.x, odom.translation.y, _yaw(odom.rotation)
        yaw = gyaw - oyaw
        c, s = math.cos(yaw), math.sin(yaw)
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id, t.child_frame_id = self.map_frame, self.odom_frame
        t.transform.translation.x = gx - (c * ox - s * oy)
        t.transform.translation.y = gy - (s * ox + c * oy)
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.broadcaster.sendTransform(t)


def main():
    rclpy.init()
    node = GroundTruthLocalization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
