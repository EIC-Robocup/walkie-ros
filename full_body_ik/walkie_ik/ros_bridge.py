"""
ROS 2 side of the full-body IK: reads the robot state and sends an IK solution for execution.

In:   /joint_states (lift + arm joints), TF map -> base_footprint (base pose; Nav2's frames).
Out:  lift + both arms -> MoveIt, as one joint goal for the planning group both_arms_lift:
      by default to hybrid planning, HybridPlanner action /run_hybrid_planning (global plan, then
      the local planner follows it and holds when the octomap or a collision object blocks the
      path); with hybrid=False to move_group, MoveGroup action /move_action (plan and execute);
      x, y, yaw -> Nav2, NavigateToPose action /navigate_to_pose, as a goal pose in map.
Both goals are sent at the same time, so the base drives while the arms and lift move.

Whole body (default; moveit_only.launch.py with a map frame): when the base has to move, the base,
lift and arms are planned together instead, as one MoveIt plan of the SRDF group whole_body
(planar virtual joint map -> base_footprint, x/y limited to a box around the base's start and
goal), with move_group's MoveGroup action /move_action in plan-only mode; whole_body_executor runs
the plan (action /whole_body_executor/execute_trajectory: base through cmd_vel, arms and lift on
the same trajectory clock). That is used when the base goal is within whole_body_radius (0.75 m)
of the base. Farther away, Nav2 first drives the base to an approach pose
WHOLE_BODY_APPROACH (0.5 m) from the goal, with the goal's heading: on the line from the base to
the goal if the map is free there (APPROACH_CLEARANCE), else the free point on that circle
closest to it, while the arms go to ARM_TRAVEL_POSE (lift held) through MoveIt as above; once
both have finished, the whole-body plan does the rest. Before every whole-body plan, the
occupied cells of the Nav2 map (/map) around the base's path are added to MoveIt's planning
scene as low boxes (collision object MAP_OBJECT_ID), so the base keeps clear of walls and
furniture the head camera does not see. The base links are not checked against the octomap in
that plan (the camera's floor voxels touch the wheels); the lift, arms and head are.

The walkie Nav2 default goal checker (general_goal_checker) stops within 0.1 m, too coarse for
the arms. While an IK base goal runs, its behavior tree is switched to precise_goal_checker
(0.02 m, 0.01 rad) through its goal_checker_selector topic, and back to the default afterwards.

The node spins in its own thread; every public method is thread-safe.
"""
import math
import threading

import numpy as np

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, HybridPlanner, MoveGroup
from moveit_msgs.msg import (AllowedCollisionEntry, CollisionObject, Constraints, JointConstraint, MotionPlanRequest,
                             MotionSequenceItem, MoveItErrorCodes, PlanningScene, PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .full_body_ik import ARM_TRAVEL_POSE
from .rotations import yaw_from_quat
from .walkie_model import WALKIE_JOINTS

MAP_FRAME = "map"
BASE_FRAME = "base_footprint"
MOVEIT_GROUP = "both_arms_lift"       # also the local planner's group_name in hybrid_planner.yaml
MOVEIT_PIPELINE = "ompl"
WHOLE_BODY_GROUP = "whole_body"     # SRDF group: virtual_joint (base) + both_arms_lift
VIRTUAL_JOINT = "virtual_joint"
WHOLE_BODY_EXECUTOR = "whole_body_executor/execute_trajectory"
WHOLE_BODY_RADIUS = 0.75            # m: base goals this close are planned whole-body directly
WHOLE_BODY_APPROACH = 0.5           # m: farther goals: Nav2 first drives to this distance from the goal
APPROACH_CLEARANCE = 0.3           # m of free map cells around an approach pose (robot radius + margin)
APPROACH_SEARCH_STEP = math.radians(20)   # around the goal, from the base's direction
WORKSPACE_MARGIN = 0.5              # m: base x/y box of the whole-body plan, around the start and the goal
# Nav2 map obstacles in MoveIt's planning scene (whole body): occupied cells as boxes over the base's
# height, so the arms can still reach over tables whose legs or edges the map marks
MAP_OBJECT_ID = "nav2_map"
MAP_OCCUPIED = 65                   # occupancy value from which a cell is an obstacle
MAP_OBSTACLE_Z = (0.05, 0.45)       # m, bottom and top of the boxes
MAP_CLEAR_RADIUS = 0.35             # m: cells this close to the base's start are left out (localization error)
OCTOMAP_ID = "<octomap>"            # MoveIt's collision object name of the octomap
# links that move with the lift (checked against the octomap); every other link is the base
LIFT_LINK_PREFIXES = ("openarm_", "lift_", "head_", "zed_head_")
MOVEIT_JOINT_TOLERANCE = 1e-3       # rad / m
# a base move smaller than this is not sent to Nav2 (it would only run its goal checker)
NAV_MIN_TRANSLATION = 0.01          # m
NAV_MIN_ROTATION = math.radians(1.0)
# goal checkers of robot_navigation's nav2_mppi_walkie_params.yaml, selected through the BT's
# GoalCheckerSelector (topic goal_checker_selector)
PRECISE_GOAL_CHECKER = "precise_goal_checker"
DEFAULT_GOAL_CHECKER = "general_goal_checker"

GOAL_STATUS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
               GoalStatus.STATUS_CANCELED: "canceled"}
MOVEIT_ERRORS = {v: k for k, v in vars(MoveItErrorCodes).items() if k.isupper() and isinstance(v, int)}


class RobotBridge:
    def __init__(self, velocity_scaling: float = 0.5, acceleration_scaling: float = 0.3,
                 planning_time: float = 5.0, precise_base: bool = True, hybrid: bool = True,
                 whole_body: bool = True, whole_body_radius: float = WHOLE_BODY_RADIUS,
                 pipeline: str = MOVEIT_PIPELINE):
        self.velocity_scaling = velocity_scaling
        self.acceleration_scaling = acceleration_scaling
        self.planning_time = planning_time
        self.precise_base = precise_base
        self.hybrid = hybrid
        self.whole_body = whole_body
        self.whole_body_radius = whole_body_radius
        self.pipeline = pipeline                            # move_group pipeline: "ompl" or "MonoPi"

        # rclpy's own SIGINT/SIGTERM handlers would stop ROS but leave the GUI open; the
        # entry script handles the signals by closing the GUI instead
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("full_body_ik", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self._lock = threading.Lock()
        self._joints = {}                                   # walkie joint name -> position
        self._status = {"MoveIt": "idle", "Nav2": "idle"}
        self._goal_handles = {}                             # "MoveIt"/"Nav2" -> active goal handle
        # far goal: {"command": whole-body command, "waiting": {"Nav2", "MoveIt"}} until the approach and
        # the arms' travel pose are done
        self._approach = None
        self._map = None                                    # latest OccupancyGrid
        self._generation = 0                                # bumped by execute() and cancel()

        self.node.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self.node)
        self._moveit = (ActionClient(self.node, HybridPlanner, "run_hybrid_planning") if hybrid
                        else ActionClient(self.node, MoveGroup, "move_action"))
        self._nav = ActionClient(self.node, NavigateToPose, "navigate_to_pose")
        self._move_group = self._moveit if not hybrid else ActionClient(self.node, MoveGroup, "move_action")
        self._wb_executor = ActionClient(self.node, ExecuteTrajectory, WHOLE_BODY_EXECUTOR)
        self._apply_scene = self.node.create_client(ApplyPlanningScene, "apply_planning_scene")
        self._get_scene = self.node.create_client(GetPlanningScene, "get_planning_scene")
        self._acm = None                                    # move_group's ACM with base links vs octomap allowed
        # latched like the selector's subscription, so the selection also reaches a BT started later
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._goal_checker = self.node.create_publisher(String, "goal_checker_selector", latched)
        self.node.create_subscription(OccupancyGrid, "/map", self._on_map, latched)

        self._executor = MultiThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._executor.shutdown(timeout_sec=2.0)
        self._thread.join(timeout=2.0)          # spin must have returned before the node goes
        self.node.destroy_node()
        rclpy.try_shutdown()

    # ---- robot state ----

    def _on_map(self, msg: OccupancyGrid) -> None:
        with self._lock:
            self._map = msg

    def _on_joint_state(self, msg: JointState) -> None:
        with self._lock:
            self._joints.update(zip(msg.name, msg.position))

    def robot_state(self):
        """{IK joint name: value} of the robot now, or (None, reason) while something is missing."""
        with self._lock:
            joints = dict(self._joints)
        missing = [w for w in WALKIE_JOINTS.values() if w not in joints]
        if missing:
            return None, f"waiting for /joint_states ({len(missing)} joints missing)"
        try:
            tf = self._tf.lookup_transform(MAP_FRAME, BASE_FRAME, Time())
        except TransformException:
            return None, f"waiting for TF {MAP_FRAME} -> {BASE_FRAME}"
        t, q = tf.transform.translation, tf.transform.rotation
        state = {"x": t.x, "y": t.y, "yaw": yaw_from_quat(q.x, q.y, q.z, q.w)}
        state.update({name: float(joints[w]) for name, w in WALKIE_JOINTS.items()})
        return state, None

    # ---- execution ----

    def status_text(self) -> str:
        with self._lock:
            return "\n".join(f"{k}: {v}" for k, v in self._status.items())

    def _set_status(self, who: str, text: str) -> None:
        with self._lock:
            self._status[who] = text
        self.node.get_logger().info(f"{who}: {text}")

    def execute(self, command: dict, robot: dict) -> None:
        """
        Execute `command` (IK joints, base pose in map). robot: the robot state now.

        Base (almost) at the goal: lift + arms to MoveIt (hybrid planning or move_group) only.
        Otherwise, with whole_body: one whole-body plan when the base goal is within
        whole_body_radius, else Nav2 to an approach pose first and the whole-body plan from there.
        Without whole_body: lift + arms to MoveIt and the base pose to Nav2, at once.
        """
        with self._lock:
            self._approach = None
            self._generation += 1
        distance = math.hypot(command["x"] - robot["x"], command["y"] - robot["y"])
        if (distance < NAV_MIN_TRANSLATION
                and abs(math.remainder(command["yaw"] - robot["yaw"], math.tau)) < NAV_MIN_ROTATION):
            self._send_moveit(command)
            self._set_status("Nav2", "base already at the goal, not sent")
        elif not self.whole_body:
            self._send_moveit(command)
            self._send_nav(command)
        elif distance <= self.whole_body_radius:
            self._set_status("Nav2", f"not used (base goal {distance:.2f} m away: whole-body plan)")
            self._send_whole_body(command, robot)
        else:
            approach = dict(command, **self._approach_point(command, robot))
            travel = dict(robot, **ARM_TRAVEL_POSE)         # arms to the travel pose, lift held
            with self._lock:
                self._approach = {"command": command, "waiting": {"Nav2", "MoveIt"}}
            self._send_nav(approach, precise=False)
            if not self._send_moveit(travel, "arms to travel pose: "):
                self._approach_done("MoveIt")

    def cancel(self) -> None:
        with self._lock:
            handles = list(self._goal_handles.items())
        with self._lock:
            pending, self._approach = self._approach, None
            self._generation += 1
        for who, handle in handles:
            handle.cancel_goal_async()
            self._set_status(who, "cancel requested")
        if pending is not None and not any(who == "MoveIt" for who, _ in handles):
            self._set_status("MoveIt", "whole-body plan canceled")

    def _send_moveit(self, command: dict, label: str = "") -> bool:
        """Lift + arm joints of `command` to MoveIt; `label` prefixes the status. False if not sent."""
        if not self._moveit.server_is_ready():
            self._set_status("MoveIt", "/run_hybrid_planning not available (is moveit_only.launch.py "
                                       "running with hybrid_planning?)" if self.hybrid else
                                       "/move_action not available (is move_group running?)")
            return False
        req = MotionPlanRequest()
        req.group_name = MOVEIT_GROUP
        req.pipeline_id = self.pipeline
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = self.velocity_scaling
        req.max_acceleration_scaling_factor = self.acceleration_scaling
        req.start_state.is_diff = True                      # plan from the planner's current state
        req.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=walkie_name, position=float(command[name]),
                            tolerance_above=MOVEIT_JOINT_TOLERANCE, tolerance_below=MOVEIT_JOINT_TOLERANCE,
                            weight=1.0)
            for name, walkie_name in WALKIE_JOINTS.items()])]
        if self.hybrid:
            goal = HybridPlanner.Goal(planning_group=MOVEIT_GROUP)
            goal.motion_sequence.items = [MotionSequenceItem(req=req)]
        else:
            goal = MoveGroup.Goal(request=req)
            goal.planning_options.plan_only = False
            goal.planning_options.planning_scene_diff.is_diff = True
            goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        self._set_status("MoveIt", label + "planning...")
        future = self._moveit.send_goal_async(goal)
        future.add_done_callback(lambda f: self._on_accepted("MoveIt", f, self._on_moveit_result, label))
        return True

    def _send_nav(self, command: dict, precise: bool = True) -> None:
        if not self._nav.server_is_ready():
            self._set_status("Nav2", "/navigate_to_pose not available (is Nav2 running?)")
            return
        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = MAP_FRAME
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(command["x"]), float(command["y"])
        pose.pose.orientation.z = math.sin(command["yaw"] / 2)
        pose.pose.orientation.w = math.cos(command["yaw"] / 2)
        goal.pose = pose
        if self.precise_base and precise:
            self._goal_checker.publish(String(data=PRECISE_GOAL_CHECKER))
        elif self.precise_base:
            self._goal_checker.publish(String(data=DEFAULT_GOAL_CHECKER))

        self._set_status("Nav2", f"goal x {command['x']:+.3f} y {command['y']:+.3f} "
                                 f"yaw {math.degrees(command['yaw']):+.1f} deg sent")
        future = self._nav.send_goal_async(goal)
        future.add_done_callback(lambda f: self._on_accepted("Nav2", f, self._on_nav_result))

    def _on_accepted(self, who: str, future, on_result, label: str = "") -> None:
        handle = future.result()
        if not handle.accepted:
            self._set_status(who, label + "goal rejected")
            if who == "Nav2":
                self._restore_goal_checker()
            self._approach_done(who, succeeded=False)
            return
        with self._lock:
            self._goal_handles[who] = handle
        if who == "MoveIt":
            self._set_status(who, label + ("hybrid planning + executing..." if self.hybrid
                                           else "planning + executing..."))
        else:
            self._set_status(who, "navigating...")
        handle.get_result_async().add_done_callback(lambda f: on_result(handle, f))

    def _finish(self, who: str, handle, text: str) -> None:
        with self._lock:
            if self._goal_handles.get(who) is handle:
                del self._goal_handles[who]
        self._set_status(who, text)

    def _on_moveit_result(self, handle, future) -> None:
        response = future.result()
        code = response.result.error_code.val
        if code == MoveItErrorCodes.SUCCESS:
            text = "succeeded"
        else:
            text = f"failed: {MOVEIT_ERRORS.get(code, code)}"
            if getattr(response.result, "error_message", ""):     # HybridPlanner only
                text += f" ({response.result.error_message})"
        with self._lock:
            travel = self._approach is not None and "MoveIt" in self._approach["waiting"]
        self._finish("MoveIt", handle, ("arms to travel pose: " if travel else "") + text)
        self._approach_done("MoveIt")

    def _on_nav_result(self, handle, future) -> None:
        response = future.result()
        text = GOAL_STATUS.get(response.status, f"status {response.status}")
        error = getattr(response.result, "error_code", 0)
        if error:
            text += f" (error {error}: {getattr(response.result, 'error_msg', '')})"
        self._finish("Nav2", handle, text)
        self._restore_goal_checker()
        self._approach_done("Nav2", succeeded=response.status == GoalStatus.STATUS_SUCCEEDED)

    def _approach_done(self, who: str, succeeded: bool = True) -> None:
        """Far goal: `who` ("Nav2" or "MoveIt", the travel pose) has finished. The whole-body plan starts once
        both have; a failed Nav2 approach ends it (a failed travel pose does not: the plan starts from where the arms are)."""
        with self._lock:
            approach = self._approach
            if approach is None or who not in approach["waiting"]:
                return
            approach["waiting"].discard(who)
            if who == "Nav2" and not succeeded:
                self._approach = None
            elif approach["waiting"]:
                return
            else:
                self._approach = None
        if who == "Nav2" and not succeeded:
            self._set_status("MoveIt", "whole-body plan not started (Nav2 approach did not succeed)")
            return
        command = approach["command"]
        robot, wait = self.robot_state()
        if robot is None:
            self._set_status("MoveIt", f"whole-body plan not started: {wait}")
            return
        self._send_whole_body(command, robot)

    def _restore_goal_checker(self) -> None:
        with self._lock:
            nav_active = "Nav2" in self._goal_handles
        if self.precise_base and not nav_active:
            self._goal_checker.publish(String(data=DEFAULT_GOAL_CHECKER))

    # ---- whole body ----

    def _send_whole_body(self, command: dict, robot: dict) -> None:
        """Plan base + lift + arms (group whole_body, plan only), then run it on whole_body_executor."""
        if not self._move_group.server_is_ready():
            self._set_status("MoveIt", "/move_action not available (is move_group running?)")
            return
        if not self._wb_executor.server_is_ready():
            self._set_status("MoveIt", f"/{WHOLE_BODY_EXECUTOR} not available (is moveit_only.launch.py "
                                       "running with a map frame?)")
            return
        corners = (min(robot["x"], command["x"]) - WORKSPACE_MARGIN, min(robot["y"], command["y"]) - WORKSPACE_MARGIN,
                   max(robot["x"], command["x"]) + WORKSPACE_MARGIN, max(robot["y"], command["y"]) + WORKSPACE_MARGIN)
        with self._lock:
            generation = self._generation
        self._set_status("MoveIt", "whole-body: adding map obstacles...")
        scene_future = self._update_map_obstacles(corners, (robot["x"], robot["y"]))

        def fetch_acm(_=None):
            if self._acm is not None or not self._get_scene.service_is_ready():
                self._plan_whole_body(command, corners, generation)
                return
            req = GetPlanningScene.Request()
            req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            self._get_scene.call_async(req).add_done_callback(
                lambda f: (self._store_acm(f.result()), self._plan_whole_body(command, corners, generation)))

        if scene_future is None:
            fetch_acm()
        else:
            scene_future.add_done_callback(fetch_acm)

    def _store_acm(self, response) -> None:
        """move_group's ACM plus an OCTOMAP_ID entry that allows the base links (see LIFT_LINK_PREFIXES)."""
        if response is None:
            return
        acm = response.scene.allowed_collision_matrix
        names = list(acm.entry_names)
        if not names or OCTOMAP_ID in names:
            return
        base = [not name.startswith(LIFT_LINK_PREFIXES) for name in names]
        for entry, allowed in zip(acm.entry_values, base):
            entry.enabled = list(entry.enabled) + [allowed]
        acm.entry_names = names + [OCTOMAP_ID]
        acm.entry_values = list(acm.entry_values) + [AllowedCollisionEntry(enabled=base + [False])]
        self._acm = acm

    def _approach_point(self, command: dict, robot: dict) -> dict:
        """{"x", "y"}: WHOLE_BODY_APPROACH from the goal, towards the robot, or the nearest free map point on that circle."""
        towards_robot = math.atan2(robot["y"] - command["y"], robot["x"] - command["x"])
        candidates = [towards_robot + sign * k * APPROACH_SEARCH_STEP
                      for k in range(int(math.pi / APPROACH_SEARCH_STEP) + 1) for sign in ((1,) if k == 0 else (1, -1))]
        points = [{"x": command["x"] + WHOLE_BODY_APPROACH * math.cos(a),
                   "y": command["y"] + WHOLE_BODY_APPROACH * math.sin(a)} for a in candidates]
        with self._lock:
            grid = self._map
        if grid is None:
            return points[0]
        res, o = grid.info.resolution, grid.info.origin
        map_yaw = yaw_from_quat(o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w)
        c, s = math.cos(map_yaw), math.sin(map_yaw)
        cells = np.asarray(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
        r = int(math.ceil(APPROACH_CLEARANCE / res))
        for point in points:
            dx, dy = point["x"] - o.position.x, point["y"] - o.position.y
            col, row = int((c * dx + s * dy) / res), int((-s * dx + c * dy) / res)
            if r <= col < grid.info.width - r and r <= row < grid.info.height - r:
                window = cells[row - r:row + r + 1, col - r:col + r + 1]
                # free (0 <= v < MAP_OCCUPIED) within the clearance circle; unknown counts as blocked
                yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
                inside = np.hypot(xx, yy) <= r
                if np.all((window[inside] >= 0) & (window[inside] < MAP_OCCUPIED)):
                    return point
        self.node.get_logger().warn("no free approach pose on the map around the goal; using the direct one")
        return points[0]

    def _update_map_obstacles(self, corners, start_xy):
        """Replace MAP_OBJECT_ID in the planning scene with the map's occupied cells inside `corners`
        (x_min, y_min, x_max, y_max); returns the service future, or None if there is nothing to send."""
        with self._lock:
            grid = self._map
        if grid is None:
            self.node.get_logger().warn("no /map: the whole-body plan sees only the octomap")
            return None
        if not self._apply_scene.service_is_ready():
            self.node.get_logger().warn("/apply_planning_scene not available: map obstacles not added")
            return None
        obj = CollisionObject(id=MAP_OBJECT_ID, operation=CollisionObject.ADD)
        obj.header.frame_id = grid.header.frame_id or MAP_FRAME
        res = grid.info.resolution
        o = grid.info.origin
        map_yaw = yaw_from_quat(o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w)
        c, s = math.cos(map_yaw), math.sin(map_yaw)
        cells = np.asarray(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
        height = MAP_OBSTACLE_Z[1] - MAP_OBSTACLE_Z[0]
        for row in range(grid.info.height):
            occupied = cells[row] >= MAP_OCCUPIED
            if not occupied.any():
                continue
            # cell centres in map, keep those in the box and away from the base's start
            cols = np.arange(grid.info.width)
            lx, ly = (cols + 0.5) * res, (row + 0.5) * res
            mx = o.position.x + c * lx - s * ly
            my = o.position.y + s * lx + c * ly
            keep = (occupied & (mx >= corners[0]) & (mx <= corners[2]) & (my >= corners[1]) & (my <= corners[3])
                    & (np.hypot(mx - start_xy[0], my - start_xy[1]) > MAP_CLEAR_RADIUS))
            # one box per run of kept cells along the row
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
                pose.position.z = MAP_OBSTACLE_Z[0] + height / 2
                pose.orientation.z, pose.orientation.w = math.sin(map_yaw / 2), math.cos(map_yaw / 2)
                obj.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX,
                                                     dimensions=[(end - col + 1) * res, res, height]))
                obj.primitive_poses.append(pose)
                col = end + 1
        if not obj.primitives:
            obj = CollisionObject(id=MAP_OBJECT_ID, operation=CollisionObject.REMOVE)
            obj.header.frame_id = grid.header.frame_id or MAP_FRAME
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [obj]
        scene.robot_state.is_diff = True
        return self._apply_scene.call_async(ApplyPlanningScene.Request(scene=scene))

    def _plan_whole_body(self, command: dict, corners, generation: int) -> None:
        with self._lock:
            if self._generation != generation:    # canceled, or a newer Execute, while the scene was updated
                return
        req = MotionPlanRequest()
        req.group_name = WHOLE_BODY_GROUP
        req.pipeline_id = self.pipeline
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = self.velocity_scaling
        req.max_acceleration_scaling_factor = self.acceleration_scaling
        req.start_state.is_diff = True                      # base from TF, joints from /joint_states
        # the planar joint's x/y range: OMPL samples the base only inside this box
        ws = req.workspace_parameters
        ws.header.frame_id = MAP_FRAME
        ws.min_corner.x, ws.min_corner.y, ws.min_corner.z = corners[0], corners[1], -1.0
        ws.max_corner.x, ws.max_corner.y, ws.max_corner.z = corners[2], corners[3], 3.0
        goal = {walkie_name: command[name] for name, walkie_name in WALKIE_JOINTS.items()}
        goal.update({f"{VIRTUAL_JOINT}/x": command["x"], f"{VIRTUAL_JOINT}/y": command["y"],
                     f"{VIRTUAL_JOINT}/theta": command["yaw"]})
        req.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=joint, position=float(value), tolerance_above=MOVEIT_JOINT_TOLERANCE,
                            tolerance_below=MOVEIT_JOINT_TOLERANCE, weight=1.0)
            for joint, value in goal.items()])]
        goal_msg = MoveGroup.Goal(request=req)
        goal_msg.planning_options.plan_only = True
        goal_msg.planning_options.planning_scene_diff.is_diff = True
        goal_msg.planning_options.planning_scene_diff.robot_state.is_diff = True
        if self._acm is not None:       # replaces the ACM for this plan only
            goal_msg.planning_options.planning_scene_diff.allowed_collision_matrix = self._acm
        else:
            self.node.get_logger().warn("no ACM from /get_planning_scene: the base is checked against the octomap")

        self._set_status("MoveIt", "whole-body planning...")
        self._move_group.send_goal_async(goal_msg).add_done_callback(
            lambda f: self._on_accepted_whole_body(f, self._on_whole_body_plan))

    def _on_accepted_whole_body(self, future, on_result) -> None:
        handle = future.result()
        if not handle.accepted:
            self._set_status("MoveIt", "whole-body goal rejected")
            return
        with self._lock:
            self._goal_handles["MoveIt"] = handle
        handle.get_result_async().add_done_callback(lambda f: on_result(handle, f))

    def _on_whole_body_plan(self, handle, future) -> None:
        response = future.result()
        code = response.result.error_code.val
        if response.status == GoalStatus.STATUS_CANCELED:
            self._finish("MoveIt", handle, "whole-body planning canceled")
            return
        if code != MoveItErrorCodes.SUCCESS:
            self._finish("MoveIt", handle, f"whole-body planning failed: {MOVEIT_ERRORS.get(code, code)}")
            return
        trajectory = response.result.planned_trajectory
        points = trajectory.joint_trajectory.points
        duration = points[-1].time_from_start.sec + points[-1].time_from_start.nanosec * 1e-9 if points else 0.0
        with self._lock:
            if self._goal_handles.get("MoveIt") is not handle:      # canceled meanwhile
                return
        self._set_status("MoveIt", f"whole-body executing ({duration:.1f} s planned)...")
        self._wb_executor.send_goal_async(ExecuteTrajectory.Goal(trajectory=trajectory)).add_done_callback(
            lambda f: self._on_accepted_whole_body(f, self._on_whole_body_result))

    def _on_whole_body_result(self, handle, future) -> None:
        response = future.result()
        result = response.result
        if response.status == GoalStatus.STATUS_SUCCEEDED:
            text = "whole-body succeeded"
        else:
            text = f"whole-body {GOAL_STATUS.get(response.status, f'status {response.status}')}"
            if result.error_code.message:
                text += f" ({result.error_code.message})"
        self._finish("MoveIt", handle, text)
