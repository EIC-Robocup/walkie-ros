#!/usr/bin/env python3
"""Walk a stand-in person (TF map -> detected_human) through the world and measure how the
robot follows it.

Needs nav_mujoco_omnibot.launch.py with world:=narrow_passages spawn:=doors (spawn:=side_door
for --route diagonal) and the follower:

    pixi run ros2 run robot_navigation human_follower_node.py --ros-args -p use_sim_time:=true
    pixi run python simulation/mujoco/worlds/narrow_passages/authoring/run_follow.py

The person is the red sphere "person" in MuJoCo: the script also publishes its pose on
/mujoco/mocap/person/pose (walkie_mujoco_plugins/MocapPosePlugin moves the sphere). It has
no collisions, so the robot cannot bump into it.

Routes (--route):
  tour (default)  through the 0.80 m and the 0.65 m door, up the east gap, west along the
                  side corridor, through the side door into the big room, then a loop
                  around the room's middle wall
  short           through the 0.80 m door, step sideways, walk back diagonally
  doors           through the 0.80 m and the 0.65 m door only
  click           you walk the person: in RViz, pick "Publish Point" and click on the map;
                  the person walks to each clicked point in turn (through walls: it has
                  no collisions). Runs until Ctrl+C, then prints the summary.
  diagonal        (spawn:=side_door) through the side door, then off to the side of it, so
                  the robot reaches the door while the person stands diagonally to it
  home_loop       world:=home_arena: a loop through the four 0.75 m openings, repeated
                  until Ctrl+C (about 75 s a lap); the door report is per lap

Printed per phase: the robot's heading error toward the person (only while the person is
more than 0.5 m away) and the distance to the person; per door the robot passed, how far it
was turned from straight through.
"""

from __future__ import annotations

import argparse
import csv
import math
import signal
import sys
import threading
import time

import rclpy
import rclpy.signals
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

# (phase, x, y, seconds to wait there); the person walks to each point at WALK m/s
ROUTES = {
    "short": [
        ("start", 2.9, 1.5, 4.0),
        ("through the door", 6.0, 1.5, 5.0),
        ("step sideways", 6.0, 2.6, 6.0),
        ("walk back diagonally", 5.0, 0.6, 6.0),
    ],
    "doors": [
        ("start", 2.9, 1.5, 4.0),
        ("0.80 m door", 5.2, 1.5, 0.0),
        ("0.65 m door", 9.2, 1.5, 0.0),
        ("past the doors", 10.6, 1.5, 6.0),
    ],
    "diagonal": [
        ("start", 3.0, 4.575, 4.0),
        ("to the side door", 6.0, 4.575, 0.0),
        ("through the side door", 6.0, 5.9, 0.0),
        ("off to the east", 9.0, 6.0, 12.0),
        ("across to the west", 3.0, 6.2, 8.0),
    ],
    "tour": [
        ("start", 2.9, 1.5, 4.0),
        ("0.80 m door", 5.2, 1.5, 0.0),
        ("0.65 m door", 9.2, 1.5, 0.0),
        ("to the east gap", 11.4, 1.5, 0.0),
        ("up the east gap", 11.4, 4.575, 0.0),
        ("side corridor", 6.0, 4.575, 0.0),
        ("side door", 6.0, 6.1, 6.0),
        ("room: east, below the wall", 10.4, 6.1, 0.0),
        ("room: round the east end", 10.4, 8.0, 0.0),
        ("room: west, above the wall", 1.1, 8.0, 0.0),
        ("room: round the west end", 1.1, 6.1, 0.0),
        ("room: back below the wall", 6.0, 6.1, 6.0),
    ],
}
# world home_arena (simulation/mujoco/worlds/home_arena): repeated from its second point on
ROUTES["home_loop"] = [
    ("start", 2.45, 1.2, 4.0),
    ("to the bottom opening", 3.4, 1.05, 0.0),
    ("through the bottom opening", 4.6, 1.05, 0.0),
    ("bottom-right room", 6.6, 1.9, 0.0),
    ("through the right opening", 6.6, 3.1, 0.0),
    ("top-right room", 4.6, 4.85, 0.0),
    ("through the top opening", 3.4, 4.85, 0.0),
    ("top-left room", 1.8, 3.9, 0.0),
    ("through the left opening", 1.8, 1.9, 0.0),
    ("back to the start", 2.45, 1.2, 0.0),
]
LOOP_ROUTES = {"home_loop"}
WALK = 0.2   # below the robot speed in narrow places (0.8 x 0.3 m/s under PolygonSlow)
PERSON_Z = 1.7   # sphere height, as in make_world.py
# (name, x0, x1, y0, y1, straight-through heading in degrees): robot centre inside = in the door
DOORS = [
    ("0.80 m door", 3.7, 4.3, 0.5, 2.5, 0.0),
    ("0.65 m door", 7.7, 8.3, 0.5, 2.5, 0.0),
    ("side door", 5.4, 6.6, 4.95, 5.35, 90.0),
]
HOME_OPENING = 0.90   # home_arena opening width (OPENING in its make_world.py)
_HO = HOME_OPENING / 2
HOME_DOORS = [   # home_arena: the four openings, straight = the loop's direction
    ("bottom opening", 3.7, 4.3, 1.05 - _HO, 1.05 + _HO, 0.0),
    ("right opening", 6.6 - _HO, 6.6 + _HO, 2.2, 2.8, 90.0),
    ("top opening", 3.7, 4.3, 4.85 - _HO, 4.85 + _HO, 180.0),
    ("left opening", 1.8 - _HO, 1.8 + _HO, 2.2, 2.8, -90.0),
]


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Person(Node):
    def __init__(self, route):
        super().__init__("stand_in_person", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.br = TransformBroadcaster(self)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.px, self.py = route[0][1], route[0][2]
        self.phase = route[0][0]
        self.pose_pub = self.create_publisher(PoseStamped, "/mujoco/mocap/person/pose", 10)
        self.create_timer(0.05, self.publish)
        self.clicks: list[tuple[float, float]] = []
        self.create_subscription(PointStamped, "/clicked_point", self.on_click, 10)

    def on_click(self, msg: PointStamped):
        # RViz publishes in its fixed frame; the mujoco_nav config uses map
        if msg.header.frame_id not in ("map", ""):
            self.get_logger().warning(f"clicked point in frame '{msg.header.frame_id}', expected map; ignored")
            return
        self.clicks.append((msg.point.x, msg.point.y))
        print(f"person walks to ({msg.point.x:.2f}, {msg.point.y:.2f})", flush=True)

    def publish(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id = "detected_human"
        t.transform.translation.x, t.transform.translation.y = self.px, self.py
        t.transform.rotation.w = 1.0
        self.br.sendTransform(t)
        p = PoseStamped()
        p.header = t.header
        p.pose.position.x, p.pose.position.y, p.pose.position.z = self.px, self.py, PERSON_Z
        p.pose.orientation.w = 1.0
        self.pose_pub.publish(p)

    def robot(self):
        try:
            t = self.tf.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--route", choices=sorted(ROUTES) + ["click"], default="tour")
    ap.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"),
                    help="--route click: where the person starts (default 1.4 m ahead of the robot)")
    args = ap.parse_args()
    route = ROUTES.get(args.route, [("start", 0.0, 0.0, 0.0)])
    # Ctrl+C must reach this script (it ends --route click), not shut rclpy down under it
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = Person(route)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    t0 = time.time()
    while node.robot() is None:
        if time.time() - t0 > 120:
            print("no TF map->base_footprint", file=sys.stderr)
            return 2
        time.sleep(0.5)

    if args.route == "click":
        if args.start:
            node.px, node.py = args.start
        else:
            x, y, yaw = node.robot()
            node.px, node.py = x + 1.4 * math.cos(yaw), y + 1.4 * math.sin(yaw)
        print(f"person at ({node.px:.2f}, {node.py:.2f}). In RViz, pick Publish Point and click "
              "where it should walk; Ctrl+C ends.", flush=True)

    rows = []
    lap = [1]

    def sample():
        r = node.robot()
        if r is None:
            return
        x, y, yaw = r
        d = math.hypot(node.px - x, node.py - y)
        err = math.degrees(wrap(math.atan2(node.py - y, node.px - x) - yaw)) if d > 0.5 else float("nan")
        rows.append({"t": round(time.time() - t0, 2), "lap": lap[0], "phase": node.phase, "x": round(x, 3), "y": round(y, 3),
                     "yaw_deg": round(math.degrees(yaw), 1), "px": round(node.px, 3), "py": round(node.py, 3),
                     "dist": round(d, 3), "face_err_deg": round(err, 1) if err == err else ""})

    def hold(seconds):
        end = time.time() + seconds
        while time.time() < end:
            sample()
            time.sleep(0.05)

    def walk(gx, gy):
        sx, sy = node.px, node.py
        n = max(1, int(math.hypot(gx - sx, gy - sy) / WALK / 0.05))
        for k in range(1, n + 1):
            node.px, node.py = sx + (gx - sx) * k / n, sy + (gy - sy) * k / n
            sample()
            time.sleep(0.05)

    if args.route == "click":
        node.phase = "clicked"
        route = [("clicked", 0.0, 0.0, 0.0)]
        try:
            while True:
                if node.clicks:
                    walk(*node.clicks.pop(0))
                else:
                    hold(0.05)
        except KeyboardInterrupt:
            # the terminal sends Ctrl+C to pixi as well, which passes it on: ignore the repeat
            signal.signal(signal.SIGINT, signal.SIG_IGN)
    elif args.route in LOOP_ROUTES:
        print("the person loops until Ctrl+C", flush=True)
        try:
            hold(route[0][3])
            first = True
            while True:
                for i, (name, gx, gy, wait) in enumerate(route[1:]):
                    # a new lap starts when the person enters the first opening again, so the
                    # robot, a little behind, has left the last opening of the lap before
                    if i == 1 and not first:
                        print(f"lap {lap[0]} done", flush=True)
                        lap[0] += 1
                    node.phase = name
                    walk(gx, gy)
                    hold(wait)
                first = False
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)   # as for click
    else:
        hold(route[0][3])
        for name, gx, gy, wait in route[1:]:
            node.phase = name
            walk(gx, gy)
            hold(wait)

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.route != "click" and args.route not in LOOP_ROUTES:
        hold(10.0)   # let the robot catch up at the end
    print(f"{'phase':22s} {'mean |face err|':>15s} {'max |face err|':>14s} {'dist min':>8s} {'dist max':>8s}")
    for name, *_ in route:
        ph = [r for r in rows if r["phase"] == name]
        errs = [abs(r["face_err_deg"]) for r in ph if r["face_err_deg"] != ""]
        if not ph:
            continue
        print(f"{name:22s} {sum(errs) / len(errs) if errs else float('nan'):15.1f} "
              f"{max(errs) if errs else float('nan'):14.1f} {min(r['dist'] for r in ph):8.2f} "
              f"{max(r['dist'] for r in ph):8.2f}")
    if args.route in LOOP_ROUTES:
        # each pass of the robot's centre through an opening, in time order: how long
        # it took and how far the robot was turned from straight through
        passes = []
        for name, x0, x1, y0, y1, straight in HOME_DOORS:
            seg = []
            for r in rows + [None]:
                inside = r is not None and x0 <= r["x"] <= x1 and y0 <= r["y"] <= y1
                if inside and seg and r["t"] - seg[-1]["t"] > 1.0:
                    passes.append((name, straight, seg))
                    seg = []
                if inside:
                    seg.append(r)
                elif seg:
                    passes.append((name, straight, seg))
                    seg = []
        passes.sort(key=lambda p: p[2][0]["t"])
        print(f"{'pass':>4s} {'opening':16s} {'at t':>7s} {'time in it':>10s} {'max |yaw err| from straight':>28s}")
        for i, (name, straight, seg) in enumerate(passes, 1):
            worst = max(abs(math.degrees(wrap(math.radians(r["yaw_deg"] - straight)))) for r in seg)
            print(f"{i:4d} {name:16s} {seg[0]['t']:6.1f}s {seg[-1]['t'] - seg[0]['t']:9.1f}s {worst:27.1f} deg")
        node.destroy_node()
        rclpy.shutdown()
        return 0
    for name, x0, x1, y0, y1, straight in DOORS:
        door = [r for r in rows if x0 <= r["x"] <= x1 and y0 <= r["y"] <= y1]
        if door and args.route == "diagonal":
            print(f"in the {name}: from t={door[0]['t']:.1f} s to t={door[-1]['t']:.1f} s")
        if door:
            worst = max(abs(math.degrees(wrap(math.radians(r["yaw_deg"] - straight)))) for r in door)
            print(f"in the {name}: max |yaw err| from straight {worst:.1f} deg")
        elif args.route != "click" and (
                args.route == "tour" or (args.route == "diagonal") == (name == "side door")
                and (args.route != "short" or name == "0.80 m door")):
            print(f"the robot did not pass the {name}")
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
