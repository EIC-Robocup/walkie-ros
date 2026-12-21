#!/usr/bin/env python3
"""
Chula PAT14-6 demo of the MoveIt pipeline MonoPi: whole-body plans (base + lift + both arms, SRDF group
whole_body) to the water bottle on the kitchen table and back, executed by whole_body_executor in MuJoCo.

Four terminals, from the repository root (see full_body_ik/walkie_hybrid_planner/README.md):

    pixi run ros2 run rmw_zenoh_cpp rmw_zenohd
    pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py world:=chula_pat14_6 spawn_pose:="2.4 -6.6 180"
    pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=mujoco
    pixi run ros2 run walkie_hybrid_planner chula_demo.py

Steps (each one plan + execute):
  1. reach    drive about 2 m along the kitchen table and reach over it to the bottle (pre-grasp, right hand)
  2. retract  arms back to the travel pose, base stays
  3. return   drive back to where the demo started
Options: --pipeline ompl (the same steps with plain OMPL, to compare), --steps reach,retract, --loop, --scaling,
--scene world|sensors.

Planning scene (--scene):
  world    (default, simulation only) the furniture and objects of the MuJoCo world, read from the world.xml that
           nav_mujoco_omnibot.launch.py wrote, become MoveIt collision objects (one per body, exact boxes, cylinders
           and spheres, at their start positions) and every link ignores the octomap. This tests the planner with
           perfect perception.
  sensors  what the robot would have: before each plan the Nav2 map's occupied cells near the robot become the
           collision object nav2_map (0.05 to 0.45 m high) and the base links ignore the octomap (the head camera's
           octomap covers the arms' workspace), as full_body_ik's whole-body execute does. The Nav2 map has no
           kitchen furniture and the octomap sees only what the head camera saw, so the robot can hit stools.
"""
import argparse
import math
import os
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (AllowedCollisionEntry, CollisionObject, Constraints, JointConstraint,
                             MotionPlanRequest, MoveItErrorCodes, PlanningScene, PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener

GROUP = "whole_body"
BASE = "virtual_joint"
ARM = {s: [f"openarm_{s}_joint{i}" for i in range(1, 8)] for s in ("left", "right")}
# travel pose (full_body_ik's ARM_TRAVEL_POSE): arms folded in front of the body
TRAVEL = {"left": [0.69, -0.25, 0.11, 1.92, 0.0, 0.0, -1.57], "right": [-0.60, 0.25, -0.11, 1.92, 0.0, 0.0, 1.57]}
LEFT_STANDBY = [0.6458, 0.0, 0.0, 2.0769, 0.0, 0.0, -1.5708]
# pre-grasp of the water bottle (task_water_bottle_1 at x 0.94, y -5.57) with the right hand, from the side of the
# table: base x, y [m], yaw [rad], lift [m], right arm joints 1..7 [rad]. The lift is 3 cm above the IK solution
# (0.6035 m): MuJoCo's arm sags about 2 cm under gravity, which put the hand on the table edge.
REACH = {"base": (0.4676, -5.9946, 0.6566), "lift": 0.6335,
         "left": LEFT_STANDBY, "right": [0.1934, 0.0123, -0.2555, 1.4164, 0.0717, 0.3650, -0.0319]}
MAP_OBJECT = "nav2_map"
OCTOMAP = "<octomap>"
LIFT_LINK_PREFIXES = ("openarm_", "lift_", "head_", "zed_head_")   # links that the octomap is checked against
WORKSPACE_MARGIN = 0.5
MAP_Z = (0.05, 0.45)
MAP_CLEAR_RADIUS = 0.35
STATUS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
          GoalStatus.STATUS_CANCELED: "canceled"}
ERRORS = {v: k for k, v in vars(MoveItErrorCodes).items() if k.isupper() and isinstance(v, int)}


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Demo(Node):
    def __init__(self, args):
        super().__init__("walkie_hybrid_chula_demo")
        self.args = args
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.map = None
        self.create_subscription(OccupancyGrid, "/map", self._on_map,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.move_group = ActionClient(self, MoveGroup, "/move_action")
        self.executor_client = ActionClient(self, ExecuteTrajectory, "/whole_body_executor/execute_trajectory")
        self.get_scene = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.clear_octomap = self.create_client(Empty, "/clear_octomap")
        self.apply_scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.joints = {}
        from sensor_msgs.msg import JointState
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.acm = None

    def _on_map(self, msg):
        self.map = msg

    def _on_joints(self, msg):
        self.joints.update(zip(msg.name, msg.position))

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def wait(future, timeout=None):
        t0 = time.monotonic()
        while not future.done():
            if timeout is not None and time.monotonic() - t0 > timeout:
                return None
            time.sleep(0.01)
        return future.result()

    def base_pose(self):
        t = self.tf.lookup_transform("map", "base_footprint", rclpy.time.Time())
        return t.transform.translation.x, t.transform.translation.y, _yaw(t.transform.rotation)

    def wait_ready(self):
        self.get_logger().info("waiting for TF map -> base_footprint, /joint_states, move_group and the executor ...")
        while rclpy.ok():
            try:
                self.base_pose()
                if self.joints and self.move_group.server_is_ready() and self.executor_client.server_is_ready():
                    return
            except Exception:  # noqa: BLE001 - TF not there yet
                pass
            time.sleep(0.5)

    def fetch_acm(self):
        """move_group's ACM with the base links allowed to touch the octomap."""
        if not self.get_scene.wait_for_service(timeout_sec=5.0):
            return None
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        res = self.wait(self.get_scene.call_async(req), 10.0)
        if res is None:
            return None
        acm = res.scene.allowed_collision_matrix
        names = list(acm.entry_names)
        if not names or OCTOMAP in names:
            return acm
        base = [not n.startswith(LIFT_LINK_PREFIXES) for n in names]
        for entry, allowed in zip(acm.entry_values, base):
            entry.enabled = list(entry.enabled) + [allowed]
        acm.entry_names = names + [OCTOMAP]
        acm.entry_values = list(acm.entry_values) + [AllowedCollisionEntry(enabled=base + [False])]
        return acm

    def fetch_acm_world(self):
        """move_group's ACM with every link allowed to touch the octomap (the world objects replace it)."""
        if not self.get_scene.wait_for_service(timeout_sec=5.0):
            return None
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        res = self.wait(self.get_scene.call_async(req), 10.0)
        if res is None:
            return None
        acm = res.scene.allowed_collision_matrix
        names = list(acm.entry_names)
        if not names or OCTOMAP in names:
            return acm
        for entry in acm.entry_values:
            entry.enabled = list(entry.enabled) + [True]
        acm.entry_names = names + [OCTOMAP]
        acm.entry_values = list(acm.entry_values) + [AllowedCollisionEntry(enabled=[True] * len(names) + [False])]
        return acm

    def add_world_objects(self):
        """The MuJoCo world's bodies (all but the robot and the floor) as collision objects, in the map frame."""
        import mujoco  # pixi's mujoco: world.xml needs its lidar extension

        ros_home = os.environ.get("ROS_HOME", os.path.expanduser("~/.ros"))
        path = os.path.join(ros_home, "mujoco_worlds", self.args.world, self.args.variant, "world.xml")
        if not os.path.isfile(path):
            raise SystemExit(f"{path} not found: start nav_mujoco_omnibot.launch.py world:={self.args.world} first")
        m = mujoco.MjModel.from_xml_path(path)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        robot = m.jnt_bodyid[m.joint("floating_base_joint").id]

        def top(b):
            while m.body_parentid[b] != 0:
                b = m.body_parentid[b]
            return b

        objects = {}
        for g in range(m.ngeom):
            body = top(m.geom_bodyid[g])
            if body == robot or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            t, size = int(m.geom_type[g]), m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(2 * size))
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                prim = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[2 * size[1], size[0]])
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:   # covering cylinder
                prim = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[2 * (size[1] + size[0]), size[0]])
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                prim = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[size[0]])
            else:                                     # plane (floor), meshes: none in the Chula world
                continue
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.geom_xmat[g])
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in d.geom_xpos[g])
            pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z = (float(v) for v in q)
            name = m.body(body).name or f"body_{body}"
            obj = objects.setdefault(name, CollisionObject(id=name, operation=CollisionObject.ADD))
            obj.header.frame_id = "map"
            obj.primitives.append(prim)
            obj.primitive_poses.append(pose)
        if not self.apply_scene.wait_for_service(timeout_sec=10.0):
            raise SystemExit("no /apply_planning_scene")
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = list(objects.values())
        scene.robot_state.is_diff = True
        self.wait(self.apply_scene.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        n = sum(len(o.primitives) for o in objects.values())
        self.get_logger().info(f"planning scene: {len(objects)} world objects ({n} shapes) from {path}; "
                               "the octomap is ignored")

    def add_map_obstacles(self, box, start_xy):
        """The map's occupied cells inside box (x0, y0, x1, y1) as collision object MAP_OBJECT."""
        grid = self.map
        if grid is None or not self.apply_scene.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn("no /map or /apply_planning_scene: planning with the octomap only")
            return
        res, o = grid.info.resolution, grid.info.origin
        yaw = _yaw(o.orientation)
        c, s = math.cos(yaw), math.sin(yaw)
        cells = np.asarray(grid.data, np.int16).reshape(grid.info.height, grid.info.width)
        obj = CollisionObject(id=MAP_OBJECT, operation=CollisionObject.ADD)
        obj.header.frame_id = grid.header.frame_id or "map"
        h = MAP_Z[1] - MAP_Z[0]
        cols = np.arange(grid.info.width)
        for row in range(grid.info.height):
            occ = cells[row] >= 65
            if not occ.any():
                continue
            lx, ly = (cols + 0.5) * res, (row + 0.5) * res
            mx, my = o.position.x + c * lx - s * ly, o.position.y + s * lx + c * ly
            keep = (occ & (mx >= box[0]) & (mx <= box[2]) & (my >= box[1]) & (my <= box[3])
                    & (np.hypot(mx - start_xy[0], my - start_xy[1]) > MAP_CLEAR_RADIUS))
            col = 0
            while col < grid.info.width:
                if not keep[col]:
                    col += 1
                    continue
                end = col
                while end + 1 < grid.info.width and keep[end + 1]:
                    end += 1
                cx = (col + end + 1) / 2 * res
                pose = Pose()
                pose.position.x = o.position.x + c * cx - s * ly
                pose.position.y = o.position.y + s * cx + c * ly
                pose.position.z = MAP_Z[0] + h / 2
                pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                obj.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[(end - col + 1) * res, res, h]))
                obj.primitive_poses.append(pose)
                col = end + 1
        if not obj.primitives:
            obj = CollisionObject(id=MAP_OBJECT, operation=CollisionObject.REMOVE, header=obj.header)
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [obj]
        scene.robot_state.is_diff = True
        self.wait(self.apply_scene.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)

    # ------------------------------------------------------------------ one step

    def step(self, name, base, lift, arms):
        start = self.base_pose()
        box = (min(start[0], base[0]) - WORKSPACE_MARGIN, min(start[1], base[1]) - WORKSPACE_MARGIN,
               max(start[0], base[0]) + WORKSPACE_MARGIN, max(start[1], base[1]) + WORKSPACE_MARGIN)
        if self.args.scene == "sensors":
            self.add_map_obstacles(box, start[:2])
        if self.acm is None:
            self.acm = self.fetch_acm_world() if self.args.scene == "world" else self.fetch_acm()
        goal = {f"{BASE}/x": base[0], f"{BASE}/y": base[1], f"{BASE}/theta": base[2], "lift_joint": lift}
        for side in ("left", "right"):
            goal.update(zip(ARM[side], arms[side]))
        req = MotionPlanRequest(group_name=GROUP, pipeline_id=self.args.pipeline, num_planning_attempts=4,
                                allowed_planning_time=self.args.planning_time,
                                max_velocity_scaling_factor=self.args.scaling,
                                max_acceleration_scaling_factor=self.args.scaling)
        req.start_state.is_diff = True
        ws = req.workspace_parameters
        ws.header.frame_id = "map"
        ws.min_corner.x, ws.min_corner.y, ws.min_corner.z = box[0], box[1], -1.0
        ws.max_corner.x, ws.max_corner.y, ws.max_corner.z = box[2], box[3], 3.0
        req.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
            for j, v in goal.items()])]
        msg = MoveGroup.Goal(request=req)
        msg.planning_options.plan_only = True
        msg.planning_options.planning_scene_diff.is_diff = True
        msg.planning_options.planning_scene_diff.robot_state.is_diff = True
        if self.acm is not None:
            msg.planning_options.planning_scene_diff.allowed_collision_matrix = self.acm

        self.get_logger().info(f"[{name}] planning with pipeline '{self.args.pipeline}' ...")
        handle = self.wait(self.move_group.send_goal_async(msg), 30.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"[{name}] plan request rejected")
            return False
        result = self.wait(handle.get_result_async())
        code = result.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            self.get_logger().error(f"[{name}] planning failed: {ERRORS.get(code, code)}")
            return False
        traj = result.result.planned_trajectory
        pts = traj.joint_trajectory.points
        dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9 if pts else 0.0
        self.get_logger().info(f"[{name}] planned in {result.result.planning_time:.2f} s: {len(pts)} waypoints, "
                               f"{dur:.1f} s of motion (move_group's log says whether the optimizer or the "
                               "fallback made it)")
        handle = self.wait(self.executor_client.send_goal_async(ExecuteTrajectory.Goal(trajectory=traj)), 30.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"[{name}] execution rejected")
            return False
        result = self.wait(handle.get_result_async())
        ok = result.status == GoalStatus.STATUS_SUCCEEDED
        self.get_logger().info(f"[{name}] execution {STATUS.get(result.status, result.status)}"
                               + ("" if ok else f": {result.result.error_code.val}"))
        return ok

    def run(self):
        self.wait_ready()
        if self.args.scene == "world":
            self.add_world_objects()
        x0, y0, yaw0 = self.base_pose()
        steps = {
            "reach": (REACH["base"], REACH["lift"], {"left": REACH["left"], "right": REACH["right"]}),
            "retract": (None, 0.3, TRAVEL),
            "return": ((x0, y0, yaw0), 0.3, TRAVEL),
        }
        while rclpy.ok():
            for name in self.args.steps.split(","):
                base, lift, arms = steps[name]
                if base is None:
                    base = self.base_pose()
                if name == "return" and self.args.scene == "sensors" and self.clear_octomap.wait_for_service(timeout_sec=2.0):
                    # The MuJoCo head camera's depth reads ~15 % short: it leaves phantom voxels where the
                    # robot stood, which the return pose would touch (README: Known issues).
                    self.get_logger().info("[return] clearing the octomap (phantom voxels of the sim's camera)")
                    self.wait(self.clear_octomap.call_async(Empty.Request()), 5.0)
                if not self.step(name, base, lift, arms):
                    return
                time.sleep(1.0)
            if not self.args.loop:
                return


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pipeline", default="MonoPi", help="MoveIt pipeline (MonoPi or ompl)")
    ap.add_argument("--steps", default="reach,retract,return", help="comma-separated: reach, retract, return")
    ap.add_argument("--loop", action="store_true", help="repeat the steps until Ctrl-C")
    ap.add_argument("--scaling", type=float, default=0.5, help="velocity and acceleration scaling")
    ap.add_argument("--scene", choices=("world", "sensors"), default="world",
                    help="world: the MuJoCo world's objects (simulation only); sensors: Nav2 map + octomap")
    ap.add_argument("--world", default="chula_pat14_6", help="MuJoCo world name (--scene world)")
    ap.add_argument("--variant", default="lowpoly", help="MuJoCo world variant (--scene world)")
    ap.add_argument("--planning-time", type=float, default=15.0, help="allowed planning time [s]")
    args = ap.parse_args()
    rclpy.init()
    node = Demo(args)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
