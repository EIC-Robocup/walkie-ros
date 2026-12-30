#!/usr/bin/env python3
"""Mock person at a typed map coordinate, to watch how FollowPerson steers the robot.

Start it after the robot bringup and Nav2, on the same ROS_DOMAIN_ID:

    pixi run python scripts/look_at_test.py            # add --sim in simulation

It publishes the TF map -> detected_human at the point and selects the FollowPerson
controller (LookAtCritic). The robot moves only after face, come or go.
"""
import argparse
import math
import signal
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

KEEP_DISTANCE = 1.2  # m to the point after "come", as in human_follower_node.py
HELP = """
  X Y       set the point to look at (map frame, metres); the robot does not move
  face      turn toward the point (it can drift 0.2-0.3 m while turning)
  come      drive to 1.2 m before the point, facing it
  go X Y    drive to X Y while looking at the point
  s         STOP: cancel the goal (Enter alone does the same)
  w         where: robot pose, distance and heading error to the point
  q         cancel the goal, restore FollowPath and quit
"""


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class LookAtTest(Node):
    def __init__(self, sim):
        super().__init__("look_at_test",
                         parameter_overrides=[Parameter("use_sim_time", value=sim)])
        self.point = None
        self.goal_handle = None  # goal that is running
        self.request_id = 0     # newest request; older ones are cancelled when accepted
        self.lock = threading.Lock()
        self.tf_out = TransformBroadcaster(self)
        self.tf_in = Buffer()
        self.listener = TransformListener(self.tf_in, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.controller_pub = self.create_publisher(String, "controller_selector", latched)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(0.05, self.publish_point)
        self.create_timer(1.0, self.report_moving)

    def select(self, controller):
        self.controller_pub.publish(String(data=controller))

    def publish_point(self):
        point = self.point
        if point is None:
            return
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "map", "detected_human"
        t.transform.translation.x, t.transform.translation.y = point
        t.transform.rotation.w = 1.0
        self.tf_out.sendTransform(t)

    def robot(self):
        """Robot x, y, yaw in the map, or None without a recent transform."""
        try:
            t = self.tf_in.lookup_transform("map", "base_footprint", Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds / 1e9
        if age > 1.0:
            return None
        p, q = t.transform.translation, t.transform.rotation
        return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))

    def where(self):
        r = self.robot()
        if r is None:
            return "No recent robot pose (TF map -> base_footprint): is Nav2 localized?"
        text = f"robot ({r[0]:.2f}, {r[1]:.2f}) yaw {math.degrees(r[2]):.0f} deg"
        if self.point:
            dx, dy = self.point[0] - r[0], self.point[1] - r[1]
            error = math.degrees(wrap(math.atan2(dy, dx) - r[2]))
            text += f" | point {math.hypot(dx, dy):.2f} m away, heading error {error:+.0f} deg"
        return text

    def report_moving(self):
        if self.goal_handle:
            print("  " + self.where(), flush=True)

    def drive(self, mode, x=0.0, y=0.0):
        if self.point is None:
            return print("Set the point to look at first: X Y")
        r = self.robot()
        if r is None:
            return print(self.where())
        if not self.nav.wait_for_server(timeout_sec=2.0):
            return print("Nav2 is not available (/navigate_to_pose).")
        px, py = self.point
        if mode != "go":
            x, y = r[:2]
            d = math.hypot(px - x, py - y)
            if mode == "come" and d > KEEP_DISTANCE:
                x, y = px - KEEP_DISTANCE * (px - x) / d, py - KEEP_DISTANCE * (py - y) / d
        # On the point itself there is no direction to it: keep the heading
        yaw = math.atan2(py - y, px - x) if math.hypot(px - x, py - y) > 0.05 else r[2]
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        self.select("FollowPerson")
        with self.lock:
            self.request_id += 1
            request = self.request_id
        print(f"Goal ({x:.2f}, {y:.2f}), final yaw {math.degrees(yaw):.0f} deg")
        self.nav.send_goal_async(goal).add_done_callback(lambda f: self.accepted(f, request))

    def accepted(self, future, request):
        handle = future.result()
        if not handle.accepted:
            return print("Nav2 rejected the goal.", flush=True)
        with self.lock:
            current = request == self.request_id
            if current:
                self.goal_handle = handle
        if not current:     # stopped or replaced before Nav2 answered
            handle.cancel_goal_async()
            return
        handle.get_result_async().add_done_callback(lambda f: self.finished(f, handle))

    def finished(self, future, handle):
        with self.lock:
            if handle is not self.goal_handle:
                return      # replaced by a newer goal
            self.goal_handle = None
        result = future.result()
        text = {GoalStatus.STATUS_SUCCEEDED: "Reached", GoalStatus.STATUS_CANCELED: "Cancelled",
                GoalStatus.STATUS_ABORTED: "Nav2 gave up"}.get(result.status, "Ended")
        print(f"{text}. {result.result.error_msg}\n  {self.where()}", flush=True)

    def stop(self):
        """Cancel the goal; True when Nav2 confirmed it or nothing was running."""
        with self.lock:
            self.request_id += 1
            handle = self.goal_handle
        if handle is None:
            return True
        done = threading.Event()
        handle.cancel_goal_async().add_done_callback(lambda _: done.set())
        ok = done.wait(3.0)
        print("Stop sent." if ok else "NO ANSWER FROM NAV2: stop the robot by hand!", flush=True)
        return ok


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def numbers(words):
    values = [float(w) for w in words]
    if len(values) != 2 or not all(map(math.isfinite, values)):
        raise ValueError
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="use the simulation clock")
    args = parser.parse_args()
    # Own signal handling: the goal must still be cancelled after Ctrl+C
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = LookAtTest(args.sim)
    spinner = threading.Thread(target=spin, args=(node,), daemon=True)
    spinner.start()
    print(HELP)
    try:
        print("Waiting for the robot pose ...", flush=True)
        for _ in range(100):    # up to 20 s: discovery takes a few seconds
            if node.robot():
                break
            time.sleep(0.2)
        print(node.where())
        while True:
            words = input("> ").replace(",", " ").lower().split()
            try:
                if not words or words == ["s"]:
                    node.stop()
                elif words == ["q"]:
                    break
                elif words == ["w"]:
                    print(node.where())
                elif words in (["face"], ["come"]):
                    node.drive(words[0])
                elif words[0] == "go":
                    node.drive("go", *numbers(words[1:]))
                else:
                    node.point = tuple(numbers(words))
                    print("Looking at (%.2f, %.2f). Move with: face, come, go X Y" % node.point)
            except ValueError:
                print(HELP)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        node.stop()
        node.select("FollowPath")
        time.sleep(0.5)     # let the messages go out
        rclpy.shutdown()
        spinner.join(3.0)


if __name__ == "__main__":
    main()
