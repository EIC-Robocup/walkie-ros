#!/usr/bin/env python3
"""
Clears MoveIt's octomap when the localization has moved the map under it.
launch/moveit_hybrid.launch.py starts it when the octomap is kept in a map frame.

A voxel stays where it was written in the map frame. When the localization corrects map -> odom, everything the
camera sees afterwards is shifted against the old voxels, and these remain as obstacles that are not there.
A correction often comes in many small steps, so the node does not compare one sample with the next. It compares
map -> odom with its value at the last clear:

    shift = distance that the correction moves the robot's base + turn [rad] * reach

that is, how far an old voxel at arm's length is off at most. Above max_shift it calls /clear_octomap. The octomap then
also forgets what the camera does not see now. Wheel slip that the localization does not correct is not noticed.
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener


def planar(transform):
    """(x, y, yaw) of a geometry_msgs Transform."""
    q, t = transform.rotation, transform.translation
    return t.x, t.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def shift(before, now, base, reach):
    """How far [m] things within `reach` of the base move in the map when map -> odom changes from `before` to `now`.
    `base` is the pose of the base in odom; all three are (x, y, yaw)."""
    def in_map(correction):
        x, y, yaw = correction
        return (x + math.cos(yaw) * base[0] - math.sin(yaw) * base[1],
                y + math.sin(yaw) * base[0] + math.cos(yaw) * base[1])
    turn = math.remainder(now[2] - before[2], 2.0 * math.pi)
    return math.dist(in_map(before), in_map(now)) + abs(turn) * reach


class OctomapShiftGuard(Node):
    def __init__(self):
        super().__init__("octomap_shift_guard")
        p = lambda n, d: self.declare_parameter(n, d).value  # noqa: E731
        self.map, self.odom, self.base = p("map_frame", "map"), p("odom_frame", "odom"), p("base_frame", "base_footprint")
        self.max_shift = p("max_shift", 0.05)
        self.reach = p("reach", 1.0)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.client = self.create_client(Empty, "/clear_octomap")
        self.cleared_at = None          # map -> odom at the last clear
        self.create_timer(0.2, self.check)

    def check(self):
        try:
            now = planar(self.tf.lookup_transform(self.map, self.odom, Time()).transform)
            base = planar(self.tf.lookup_transform(self.odom, self.base, Time()).transform)
        except TransformException:
            return
        if self.cleared_at is None:
            self.cleared_at = now
            return
        moved = shift(self.cleared_at, now, base, self.reach)
        if moved <= self.max_shift:
            return
        if not self.client.service_is_ready():      # move_group is not up; the shift is still there next time
            return
        self.get_logger().info(f"{self.map} -> {self.odom} moved the octomap by {moved:.3f} m, clearing it")
        self.client.call_async(Empty.Request())
        self.cleared_at = now


def main():
    rclpy.init()
    node = OctomapShiftGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
