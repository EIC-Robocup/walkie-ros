#!/usr/bin/env python3
"""Send one Nav2 goal in the narrow_passages world and measure how the robot drives.

Needs nav_mujoco_omnibot.launch.py running with world:=narrow_passages spawn:=<scenario>.

    pixi run python simulation/mujoco/worlds/narrow_passages/authoring/run_scenario.py doors
    pixi run python ... run_scenario.py side_door --csv /tmp/side_door.csv

Recorded at 20 Hz:
- the robot pose (TF map -> base_footprint),
- "crab": the direction of travel in the robot frame, from the wheel odometry twist
  (0 = driving forward, 90 = sideways); empty below 0.03 m/s,
- MPPI's command (cmd_vel_controller) and the command after the collision monitor (cmd_vel_nav).

The summary lists, per passage (door or narrow section), the largest and mean crab angle
while the robot centre is inside it, and how far the collision monitor cut the command.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer, TransformListener

# goal (x, y, yaw_deg) and passages: name -> (x0, x1, y0, y1, heading_deg): the robot centre
# inside the box, and the heading of driving straight through it
SCENARIOS = {
    "doors": {
        "goal": (10.5, 1.5, 0.0),
        "passages": {"door 0.80 m (x=4)": (3.7, 4.3, 0.5, 2.5, 0), "door 0.65 m (x=8)": (7.7, 8.3, 0.5, 2.5, 0)},
    },
    "side_door": {
        "goal": (6.0, 6.2, 90.0)   # below the room wall at y=7,
        "passages": {"corridor before the door": (3.0, 5.0, 4.0, 5.1, 0), "side door 0.80 m": (5.4, 6.6, 4.85, 5.45, 90)},
    },
}


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Recorder(Node):
    def __init__(self):
        super().__init__("narrow_passages_recorder")
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.cmd_mppi = (0.0, 0.0, 0.0)
        self.cmd_out = (0.0, 0.0, 0.0)
        for topic, attr in (("cmd_vel_controller", "cmd_mppi"), ("cmd_vel_nav", "cmd_out")):
            self._sub_twist(topic, attr)
        self.odom = (0.0, 0.0, 0.0)
        self.create_subscription(Odometry, "/omni_wheel_drive_controller/odom", self._odom, 10)
        self.rows: list[dict] = []
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def _sub_twist(self, topic, attr):
        # The command topics may be Twist or TwistStamped depending on the node; accept both.
        def cb_t(m: Twist):
            setattr(self, attr, (m.linear.x, m.linear.y, m.angular.z))

        def cb_s(m: TwistStamped):
            setattr(self, attr, (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))

        types = dict(self.get_topic_names_and_types())
        name = "/" + topic
        if "geometry_msgs/msg/TwistStamped" in types.get(name, []):
            self.create_subscription(TwistStamped, topic, cb_s, qos_profile_sensor_data)
        else:
            self.create_subscription(Twist, topic, cb_t, qos_profile_sensor_data)

    def _odom(self, m: Odometry):
        self.odom = (m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z)

    def pose(self):
        try:
            t = self.tf.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--csv", help="write every sample to this file")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="another goal than the scenario's (e.g. with spawn_pose:=...)")
    args = ap.parse_args()
    sc = SCENARIOS[args.scenario]

    rclpy.init()
    node = Recorder()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    t0 = time.time()
    while node.pose() is None or not node.client.wait_for_server(timeout_sec=0.5):
        if time.time() - t0 > 120:
            print("no TF map->base_footprint or no navigate_to_pose server", file=sys.stderr)
            return 2
        time.sleep(0.5)
    time.sleep(3.0)   # let AMCL and the costmaps settle

    gx, gy, gyaw = args.goal or sc["goal"]
    goal = NavigateToPose.Goal()
    goal.pose = PoseStamped()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = gx, gy
    goal.pose.pose.orientation.z = math.sin(math.radians(gyaw) / 2)
    goal.pose.pose.orientation.w = math.cos(math.radians(gyaw) / 2)
    send = node.client.send_goal_async(goal)
    while not send.done():
        time.sleep(0.05)
    handle = send.result()
    if not handle.accepted:
        print("goal rejected", file=sys.stderr)
        return 2
    result = handle.get_result_async()
    print(f"{args.scenario}: goal ({gx}, {gy}, {gyaw} deg) sent", flush=True)

    t_start = time.time()
    while not result.done() and time.time() - t_start < args.timeout:
        p = node.pose()
        now = time.time() - t_start
        if p is not None:
            x, y, yaw = p
            vx, vy, wz = node.odom
            speed = math.hypot(vx, vy)
            crab = math.degrees(math.atan2(vy, vx)) if speed > 0.03 else float("nan")
            node.rows.append({
                "t": round(now, 3), "x": round(x, 4), "y": round(y, 4), "yaw_deg": round(math.degrees(yaw), 2),
                "speed": round(speed, 4), "wz": round(wz, 4), "crab_deg": round(crab, 2) if crab == crab else "",
                "mppi_vx": round(node.cmd_mppi[0], 4), "mppi_vy": round(node.cmd_mppi[1], 4),
                "mppi_wz": round(node.cmd_mppi[2], 4),
                "out_vx": round(node.cmd_out[0], 4), "out_vy": round(node.cmd_out[1], 4),
                "out_wz": round(node.cmd_out[2], 4),
            })
        time.sleep(0.05)

    status = result.result().status if result.done() else None
    if status is None:
        handle.cancel_goal_async()
    names = {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
             GoalStatus.STATUS_CANCELED: "CANCELED"}
    print(f"result: {names.get(status, 'TIMEOUT' if status is None else status)} "
          f"in {time.time() - t_start:.1f} s")

    rows = node.rows
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"samples: {args.csv}")

    print(f"{'passage':28s} {'time s':>7s} {'max |yaw err|':>13s} {'max |crab|':>10s} "
          f"{'mean |crab|':>11s} {'mppi speed':>10s} {'out/mppi':>8s}")
    for name, (x0, x1, y0, y1, heading) in sc["passages"].items():
        inside = [r for r in rows if x0 <= r["x"] <= x1 and y0 <= r["y"] <= y1]
        crabs = [abs(r["crab_deg"]) for r in inside if r["crab_deg"] != ""]
        if not inside:
            print(f"{name:28s} not reached")
            continue
        m = [math.hypot(r["mppi_vx"], r["mppi_vy"]) for r in inside]
        o = [math.hypot(r["out_vx"], r["out_vy"]) for r in inside]
        ratio = sum(o) / sum(m) if sum(m) > 1e-6 else float("nan")
        yaw_err = max(abs(math.degrees(wrap(math.radians(r["yaw_deg"] - heading)))) for r in inside)
        print(f"{name:28s} {inside[-1]['t'] - inside[0]['t']:7.1f} {yaw_err:13.1f} "
              f"{max(crabs) if crabs else float('nan'):10.1f} "
              f"{sum(crabs) / len(crabs) if crabs else float('nan'):11.1f} "
              f"{sum(m) / len(m):10.3f} {ratio:8.2f}")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if status == GoalStatus.STATUS_SUCCEEDED else 1


if __name__ == "__main__":
    sys.exit(main())
