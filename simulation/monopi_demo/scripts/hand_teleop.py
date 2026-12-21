#!/usr/bin/env python3
"""
Hand and base markers of the MonoPi demo: drag a goal in RViz, then Plan & Execute.

IK: full_body_ik's null-space DLS solver (walkie_ik.WalkieIK, the one of run_full_body_ik.py), then two plainer
DLS solvers if it stops short of the target (walkie_ik/cascade.py): base x/y/yaw,
lift and arm joints in one damped-least-squares problem; the base is damped harder (the arms do the work
first), the arms drift toward ARM_REST_POSE and the base toward where it is now in the null space, joint limits
are weighted. The arm that is not dragged is left out of the IK, so it holds still. Tool point: the MJCF's
openarm_<side>_hand_tcp (where the marker sits).

Markers (InteractiveMarkers display, namespace /hand_teleop):

    right_hand, left_hand   arrows -> world (map) axes: "up" is always straight up (absolute position)
                            rings  -> the gripper's own axes (relative orientation)
    base                    arrows x/y in world axes, ring about z: where the base should be

Goals add up: every marker you drag is a target until the next motion or Reset (drag the right hand, then the
left hand, then the base; the preview shows all of them). The IK solves all targets together; a hand you did
not drag holds still, a base you dragged is fixed there. One Plan & Execute moves everything at once.

Right-click any marker (the sphere / the disc) for the menu:

    Plan & Execute         solve the IK again from the robot's state now, plan with MonoPi, execute
                           (group: <side>_arm_lift for one hand, both_arms_lift for two, whole_body when the
                           base moves)
    Reset to current       markers back onto the robot, targets dropped
    Mode: arm + lift       (default) the IK moves lift and arms; the base stays (unless you drag it)
    Mode: whole body       the IK may also move the base to reach the hand targets

While dragging, the IK result is shown on /hand_teleop/goal_state (RobotState display "Hand goal"): green when
the IK reached every target (5 mm, 0.03 rad) and MoveIt finds no collision; orange when the IK reached them but
the goal collides (e.g. a finger in the base, or octomap voxels); red when none of the IK solvers can reach; the red
ghost is the closest they got, and the text above the marker (/hand_teleop/status) says how far off the hand is and
which joint is at its limit. Plan & Execute refuses orange and red goals and logs why.
"""
import math
import os
import sys
import threading

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Transform, Vector3
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from interactive_markers.menu_handler import MenuHandler
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import MoveGroup
from trajectory_msgs.msg import JointTrajectoryPoint
from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import (Constraints, DisplayRobotState, JointConstraint, MotionPlanRequest, MoveItErrorCodes,
                             ObjectColor, RobotState)
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, Empty
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback, Marker, \
    MarkerArray

# walkie_ik is a folder of the repository, not a ROS package. The installed script is a symlink into the source tree
# (pixi run build uses --symlink-install), so the repository root is three folders up from the real file.
_FULL_BODY_IK = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "full_body_ik")
if not os.path.isdir(os.path.join(_FULL_BODY_IK, "walkie_ik")):
    sys.exit("hand_teleop: full_body_ik/walkie_ik not found; build the workspace with pixi run build (--symlink-install)")
sys.path.insert(0, _FULL_BODY_IK)
from walkie_ik import Target, WalkieModel, rotations  # noqa: E402
from walkie_ik.cascade import NAMES as SOLVERS, CascadeIK  # noqa: E402
from walkie_ik.walkie_model import ARM_JOINTS, WALKIE_JOINTS  # noqa: E402

MAP = "map"
SIDES = ("right", "left")
POS_TOL, ROT_TOL = 0.005, 0.03
LIMIT_MARGIN = 0.002    # rad, m: goals stay this far inside the joint limits
LIFT_MAX = 0.73         # m, just below the lift's upper limit (0.7435)
HOLD_TOL_LIFT = 0.03   # m: within this of the last command, the lift counts as at the command
HOLD_TOL_ARM = 0.05    # rad, the same for the arm joints
JOINT_PART = {1: "shoulder", 2: "shoulder", 3: "upper arm", 4: "elbow", 5: "forearm", 6: "wrist", 7: "wrist"}
BASE_GROUPS_OF = {"arm_lift": ("lift",), "whole_body": ("xy", "yaw", "lift")}


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _quat(R):
    w, x, y, z = rotations.rotmat_to_quat(R)
    return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))


def _rotmat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _axis_q(axis):
    s = math.sqrt(0.5)
    return {"x": Quaternion(x=s, y=0.0, z=0.0, w=s), "y": Quaternion(x=0.0, y=0.0, z=s, w=s),
            "z": Quaternion(x=0.0, y=s, z=0.0, w=s)}[axis]


class HandTeleop(Node):
    def __init__(self):
        super().__init__("hand_teleop")
        self.pipeline = self.declare_parameter("pipeline", "MonoPi").value
        self.planning_time = self.declare_parameter("planning_time", 5.0).value
        model = self.declare_parameter(
            "model", os.path.join(get_package_share_directory("walkie_description"), "mujoco", "scene.xml")).value
        self.ik = CascadeIK(WalkieModel(model), POS_TOL, ROT_TOL, LIMIT_MARGIN)
        cb = ReentrantCallbackGroup()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.js = {}
        self.create_subscription(JointState, "/joint_states", lambda m: self.js.update(zip(m.name, m.position)), 10,
                                 callback_group=cb)
        self.move = ActionClient(self, MoveGroup, "/move_action", callback_group=cb)
        self.lift = ActionClient(self, FollowJointTrajectory, "/lift_controller/follow_joint_trajectory",
                                 callback_group=cb)
        self.validity = self.create_client(GetStateValidity, "/check_state_validity", callback_group=cb)
        self.goal_pub = self.create_publisher(DisplayRobotState, "/hand_teleop/goal_state", 1)
        self.status_pub = self.create_publisher(MarkerArray, "/hand_teleop/status", 1)
        # RViz's MotionPlanning display (MoveIt_Allow_External_Program): goal state := robot now
        self.rviz_goal_pub = self.create_publisher(Empty, "/rviz/moveit/update_goal_state", 1)
        self.server = InteractiveMarkerServer(self, "hand_teleop")
        self.mode = "arm_lift"
        self.target = {s: None for s in SIDES}       # Pose of the dragged marker
        self.base_target = None                      # Pose of the base marker
        self.lock = threading.Lock()
        self.held = {}         # joint -> value of the last executed goal
        self._sent = {}
        self.menus = {}
        self.why = {}          # side -> why the last IK goal is red
        self.running = False
        self.ready = False
        self.create_timer(0.5, self._init_markers, callback_group=cb)
        self.create_timer(1.0, self._follow_robot, callback_group=cb)

    # ---- robot state <-> IK state ----

    def _state(self, measured=False):
        """IK joint state {x, y, yaw, lift, q_l1.., q_r1..} of the robot now, or None.
        measured=True: the joint values as measured, without the hold on the last command."""
        try:
            t = self.tf.lookup_transform(MAP, "base_footprint", Time()).transform
        except TransformException:
            return None
        if not all(w in self.js for w in WALKIE_JOINTS.values()):
            return None
        s = {"x": t.translation.x, "y": t.translation.y, "yaw": _yaw(t.rotation)}
        s.update({n: self.js[w] for n, w in WALKIE_JOINTS.items()})
        # Lift and arm joints: the value last commanded, while the measured value is within the
        # sim's tracking error of it. Without this every goal holds the joints where they sagged
        # to, so the lift crept down a few mm per motion until the hands touched the base.
        for n, v in ({} if measured else self.held).items():
            if abs(s[n] - v) < (HOLD_TOL_LIFT if n == "lift" else HOLD_TOL_ARM):
                s[n] = v
        return s

    def _tcp_pose(self, state, side):
        pos, R = self.ik.forward(state)[side]
        return Pose(position=Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])), orientation=_quat(R))

    def _why_red(self, res):
        """{side: text} for the hands the IK did not bring to their target."""
        why = {}
        for side, (p, r) in res.errors.items():
            if p < POS_TOL and r < ROT_TOL:
                continue
            text = f"{side} hand: {p * 100:.1f} cm, {math.degrees(r):.0f} deg off"
            for n, lim in self.ik.at_limit(res.state, side):
                if n == "lift":
                    text += f"\nlift at its limit ({lim:.2f} m)"
                else:
                    i = int(n[-1])
                    text += f"\njoint {i} ({JOINT_PART[i]}) at its limit ({math.degrees(lim):.0f} deg)"
            why[side] = text
        return why

    def _hint(self):
        if self.base_target is not None:
            return "base is held at its marker: Reset to current frees it"
        return "try Mode: whole body" if self.mode == "arm_lift" else "drag closer"

    def _why_text(self):
        return "; ".join(t.replace("\n", ", ") for t in self.why.values()) + ". " + self._hint()

    def _show_status(self, why):
        """Text above each hand marker that is out of reach; removes the others."""
        arr = MarkerArray()
        for i, side in enumerate(SIDES):
            m = Marker(ns="status", id=i, type=Marker.TEXT_VIEW_FACING, action=Marker.DELETE)
            m.header.frame_id = MAP
            if side in why and self.target[side] is not None:
                m.action = Marker.ADD
                m.text = why[side] + "\n" + self._hint()
                p = self.target[side].position
                m.pose.position = Point(x=p.x, y=p.y, z=p.z + 0.36)      # above the marker's name
                m.pose.orientation.w = 1.0
                m.scale.z = 0.03          # letter height
                m.scale.x = 0.01          # width of a space; RViz's default is for 1 m tall letters
                m.color = ColorRGBA(r=1.0, g=0.85, b=0.3, a=1.0)
            arr.markers.append(m)
        self.status_pub.publish(arr)

    def _goal(self, start):
        """IK goal for all current targets from the robot state start: (state, reached, base_moves)."""
        s = dict(start)
        groups = BASE_GROUPS_OF[self.mode]
        if self.base_target is not None:          # base fixed where the base marker is
            p = self.base_target
            s.update(x=p.position.x, y=p.position.y, yaw=_yaw(p.orientation))
            groups = ("lift",)
        tgt = {}
        for side in SIDES:
            pose = self.target[side]
            if pose is not None:
                tgt[side] = Target(np.array([pose.position.x, pose.position.y, pose.position.z]),
                                   np.array(rotations.rotmat_to_euler_ZYX(_rotmat(pose.orientation))))
        if tgt:
            res = self.ik.solve(s, tgt, base_groups=groups, desired_base={"x": s["x"], "y": s["y"], "yaw": s["yaw"]})
            s, ok = res.state, res.reached
            self.why = {} if ok else self._why_red(res)
            if ok and res.solver != SOLVERS[0]:
                self.get_logger().debug(f"IK reached by solver '{res.solver}'")
        else:
            ok, self.why = True, {}
        moves = math.hypot(s["x"] - start["x"], s["y"] - start["y"]) > 0.005 or abs(
            math.atan2(math.sin(s["yaw"] - start["yaw"]), math.cos(s["yaw"] - start["yaw"]))) > 0.01
        return s, ok, moves

    # ---- markers ----

    def _init_markers(self):
        if self.ready:
            return
        state = self._state()
        if state is None:
            return
        self.ready = True
        for side in SIDES:
            self.server.insert(self._hand_marker(side, self._tcp_pose(state, side)), feedback_callback=self._on_feedback)
        self.server.insert(self._base_marker(state), feedback_callback=self._on_feedback)
        menu = MenuHandler()
        menu.insert("Plan & Execute", callback=lambda fb: self._plan_execute())
        menu.insert("Reset to current", callback=lambda fb: self._reset_all())
        m_arm = menu.insert("Mode: arm + lift", callback=lambda fb: self._set_mode("arm_lift"))
        m_wb = menu.insert("Mode: whole body", callback=lambda fb: self._set_mode("whole_body"))
        menu.setCheckState(m_arm, MenuHandler.CHECKED)
        menu.setCheckState(m_wb, MenuHandler.UNCHECKED)
        self.menus = (menu, m_arm, m_wb)
        for name in ("right_hand", "left_hand", "base"):
            menu.apply(self.server, name)
        self.server.applyChanges()
        self.get_logger().info("markers ready (InteractiveMarkers /hand_teleop): right_hand, left_hand, base; "
                               "right-click for the menu")

    def _hand_marker(self, side, pose):
        im = InteractiveMarker(name=f"{side}_hand", description=f"{side} hand", scale=0.2, pose=pose)
        im.header.frame_id = MAP
        grab = InteractiveMarkerControl(interaction_mode=InteractiveMarkerControl.MENU, always_visible=True)
        grab.markers.append(Marker(type=Marker.SPHERE, scale=Vector3(x=0.05, y=0.05, z=0.05),
                                   color=ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.7)))
        im.controls.append(grab)
        for axis in "xyz":
            im.controls.append(InteractiveMarkerControl(
                name=f"move_{axis}", orientation=_axis_q(axis), orientation_mode=InteractiveMarkerControl.FIXED,
                interaction_mode=InteractiveMarkerControl.MOVE_AXIS))
            im.controls.append(InteractiveMarkerControl(
                name=f"rotate_{axis}", orientation=_axis_q(axis), orientation_mode=InteractiveMarkerControl.INHERIT,
                interaction_mode=InteractiveMarkerControl.ROTATE_AXIS))
        return im

    def _base_marker(self, state):
        pose = Pose(position=Point(x=state["x"], y=state["y"], z=0.02),
                    orientation=Quaternion(z=math.sin(state["yaw"] / 2), w=math.cos(state["yaw"] / 2)))
        im = InteractiveMarker(name="base", description="base", scale=0.7, pose=pose)
        im.header.frame_id = MAP
        grab = InteractiveMarkerControl(interaction_mode=InteractiveMarkerControl.MENU, always_visible=True)
        grab.markers.append(Marker(type=Marker.CYLINDER, scale=Vector3(x=0.4, y=0.4, z=0.01),
                                   color=ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.35)))
        im.controls.append(grab)
        for axis in "xy":
            im.controls.append(InteractiveMarkerControl(
                name=f"move_{axis}", orientation=_axis_q(axis), orientation_mode=InteractiveMarkerControl.FIXED,
                interaction_mode=InteractiveMarkerControl.MOVE_AXIS))
        im.controls.append(InteractiveMarkerControl(
            name="rotate_z", orientation=_axis_q("z"), orientation_mode=InteractiveMarkerControl.FIXED,
            interaction_mode=InteractiveMarkerControl.ROTATE_AXIS))
        return im

    def _set_mode(self, mode):
        self.mode = mode
        menu, m_arm, m_wb = self.menus
        menu.setCheckState(m_arm, MenuHandler.CHECKED if mode == "arm_lift" else MenuHandler.UNCHECKED)
        menu.setCheckState(m_wb, MenuHandler.CHECKED if mode == "whole_body" else MenuHandler.UNCHECKED)
        menu.reApply(self.server)
        self.server.applyChanges()
        self.get_logger().info(f"mode {mode}")
        self._preview()

    def _reset_all(self):
        """All markers back onto the robot; dragged goals dropped."""
        state = self._state()
        if state is None:
            return
        for side in SIDES:
            self.server.setPose(f"{side}_hand", self._tcp_pose(state, side))
            self.target[side] = None
        self.server.setPose("base", self._base_marker(state).pose)
        self.base_target = None
        self.server.applyChanges()
        self._show(state, True)

    def _follow_robot(self):
        """Markers back onto the robot after a motion that was not theirs (a named pose from the MotionPlanning
        panel), unless a goal is dragged."""
        if not self.ready or self.running or self.base_target is not None or any(self.target.values()):
            return
        state = self._state()
        if state is None:
            return
        poses = {f"{side}_hand": self._tcp_pose(state, side) for side in SIDES}
        poses["base"] = self._base_marker(state).pose
        for name, now in poses.items():
            old = self.server.get(name).pose
            turned = 2 * math.acos(min(1.0, abs(sum(getattr(now.orientation, k) * getattr(old.orientation, k)
                                                    for k in "xyzw"))))
            if math.dist((now.position.x, now.position.y, now.position.z),
                         (old.position.x, old.position.y, old.position.z)) > 0.02 or turned > 0.1:
                self._reset_all()
                return

    # ---- drag ----

    def _on_feedback(self, fb):
        if fb.event_type not in (InteractiveMarkerFeedback.POSE_UPDATE, InteractiveMarkerFeedback.MOUSE_UP):
            return
        if fb.marker_name == "base":
            self.base_target = fb.pose
        else:
            self.target[fb.marker_name.split("_")[0]] = fb.pose
        self._preview(wait=fb.event_type == InteractiveMarkerFeedback.MOUSE_UP)

    def _preview(self, wait=True):
        if not self.lock.acquire(blocking=wait):
            return                              # an IK is running; the next update or MOUSE_UP catches up
        try:
            start = self._state()
            if start is None:
                return
            goal, ok, _ = self._goal(start)
            contacts = self._contacts(goal) if (ok and wait) else []
            self._show(goal, ok, bool(contacts))
            if contacts:
                self.get_logger().warn(f"goal collides: {', '.join(contacts[:4])}")
            if wait and not ok:
                self.get_logger().warn("out of reach: " + self._why_text())
        finally:
            self.lock.release()

    def _contacts(self, state):
        """Contacts of the goal state in MoveIt's planning scene ([] = free), or None if the check failed."""
        if not self.validity.service_is_ready():
            return None
        fut = self.validity.call_async(GetStateValidity.Request(robot_state=self._robot_state(state),
                                                                group_name="whole_body"))
        ev = threading.Event()
        fut.add_done_callback(lambda _f: ev.set())
        if not ev.wait(2.0) or fut.result() is None:
            return None
        r = fut.result()
        if r.valid:
            return []
        pairs = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in r.contacts})
        return [f"{a} - {b}" for a, b in pairs] or ["constraint or bounds violation"]

    def _show(self, state, ok, collides=False):
        msg = DisplayRobotState(state=self._robot_state(state))
        if not ok:
            color = ColorRGBA(r=0.95, g=0.2, b=0.2, a=0.6)
        elif collides:
            color = ColorRGBA(r=1.0, g=0.55, b=0.0, a=0.6)
        else:
            color = ColorRGBA(r=0.2, g=0.9, b=0.2, a=0.6)
        msg.highlight_links = [ObjectColor(id=link, color=color) for link in _LINKS]
        self.goal_pub.publish(msg)
        self._show_status({} if ok else self.why)

    def _robot_state(self, state):
        values = dict(self.js)
        values.update({w: state[n] for n, w in WALKIE_JOINTS.items()})
        rs = RobotState(joint_state=JointState(name=list(values), position=list(values.values())))
        rs.multi_dof_joint_state.joint_names = ["virtual_joint"]
        t = Transform()
        t.translation.x, t.translation.y = state["x"], state["y"]
        t.rotation = Quaternion(z=math.sin(state["yaw"] / 2), w=math.cos(state["yaw"] / 2))
        rs.multi_dof_joint_state.transforms = [t]
        return rs

    # ---- plan & execute ----

    def _plan_execute(self):
        if self.running:
            self.get_logger().warn("a motion is still running; wait for it to finish")
            return
        sides = [side for side in SIDES if self.target[side] is not None]
        if not sides and self.base_target is None:
            self.get_logger().warn("drag a marker first")
            return
        if not self._unstick():
            return
        start = self._state()
        if start is None:
            return
        # solved again from the robot's state NOW, so nothing that moved since the drag is put back
        with self.lock:
            goal, ok, base_moves = self._goal(start)
        if not ok:
            self._show(goal, ok)
            self.get_logger().warn("not executed, out of reach (red): " + self._why_text())
            return
        contacts = self._contacts(goal)
        self._show(goal, ok, bool(contacts))
        if contacts:
            self.get_logger().warn(f"goal collides (orange): {', '.join(contacts[:4])}; move the marker away")
            return
        if not sides and not base_moves:
            self.get_logger().warn("the base marker is where the base is: nothing to do")
            return
        if base_moves:
            group, names = "whole_body", ["x", "y", "yaw", "lift"] + ARM_JOINTS["left"] + ARM_JOINTS["right"]
        elif len(sides) == 2:
            group, names = "both_arms_lift", ["lift"] + ARM_JOINTS["left"] + ARM_JOINTS["right"]
        else:
            group, names = f"{sides[0]}_arm_lift", ["lift"] + ARM_JOINTS[sides[0]]
        who = "+".join([f"{side} hand" for side in sides] + (["base"] if base_moves else []))
        joints = {}
        for n in names:
            key = {"x": "virtual_joint/x", "y": "virtual_joint/y", "yaw": "virtual_joint/theta"}.get(n, WALKIE_JOINTS.get(n))
            joints[key] = goal[n]
        if group == "whole_body":     # theta goal next to the current heading (no extra turn)
            joints["virtual_joint/theta"] = start["yaw"] + math.atan2(math.sin(goal["yaw"] - start["yaw"]),
                                                                      math.cos(goal["yaw"] - start["yaw"]))
        req = MotionPlanRequest(group_name=group, pipeline_id=self.pipeline, num_planning_attempts=1,
                                allowed_planning_time=self.planning_time,
                                max_velocity_scaling_factor=1.0, max_acceleration_scaling_factor=1.0)
        req.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
            for j, v in joints.items()])]
        self.running = True
        self._sent = {n: goal[n] for n in WALKIE_JOINTS}
        self.get_logger().info(f"{who}: Plan & Execute, group {group}, pipeline {self.pipeline}")
        fut = self.move.send_goal_async(MoveGroup.Goal(request=req))
        fut.add_done_callback(lambda f: self._on_accepted(f, who))

    def _unstick(self):
        """If the robot as measured rests on its own base (a hanging hand on the base cover after the sim's lift
        sagged a few mm), MoveIt refuses to plan from it (START_STATE_IN_COLLISION). Raise the lift 2 cm
        directly first. Returns False if the robot is stuck in some other way."""
        now = self._state(measured=True)
        contacts = self._contacts(now) if now is not None else None
        if not contacts:
            return True
        own = all(c.split(" - ")[0] in ("base_link", "lift_link") or c.split(" - ")[1] in ("base_link", "lift_link")
                  for c in contacts) and not any("octomap" in c for c in contacts)
        if not own:
            self.get_logger().warn(f"the robot is in collision now: {', '.join(contacts[:4])}; "
                                   "for <octomap>, press Clear octomap in the MotionPlanning panel")
            return True       # let MoveIt report it
        lift = min(now["lift"] + 0.02, LIFT_MAX)
        self.get_logger().info(f"start touches the robot's own body ({contacts[0]}): lift up 2 cm first")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [WALKIE_JOINTS["lift"]]
        goal.trajectory.points = [JointTrajectoryPoint(positions=[lift], time_from_start=DurationMsg(sec=1))]
        ev = threading.Event()
        self.lift.send_goal_async(goal).add_done_callback(
            lambda f: f.result().get_result_async().add_done_callback(lambda _r: ev.set()) if f.result().accepted
            else ev.set())
        ev.wait(6.0)
        if "lift" in self.held:
            self.held["lift"] = lift
        return True

    def _on_accepted(self, fut, who):
        handle = fut.result()
        if not handle.accepted:
            self.running = False
            self.get_logger().error(f"{who}: move_group rejected the request")
            return
        handle.get_result_async().add_done_callback(lambda f: self._on_result(f, who))

    def _on_result(self, fut, who):
        self.running = False
        code = fut.result().result.error_code.val
        names = {v: k for k, v in MoveItErrorCodes.__dict__.items() if isinstance(v, int) and k.isupper()}
        if code == MoveItErrorCodes.SUCCESS:
            self.held = self._sent
            self.get_logger().info(f"{who}: executed")
            if "base" in who:
                # else a named pose picked next for whole_body would drive the base back to the panel's old goal
                self.rviz_goal_pub.publish(Empty())
        else:
            # keep the targets, so a stopped or failed motion can be retried with Plan & Execute
            self.get_logger().error(f"{who}: failed: {names.get(code, code)} (move_group's terminal says why); "
                                    "markers kept: Plan & Execute to retry, or Reset to current")
            return
        self._reset_all()


# links tinted in the goal display
_LINKS = ([f"openarm_{s}_link{i}" for s in SIDES for i in range(0, 8)]
          + [f"openarm_{s}_hand" for s in SIDES]
          + [f"openarm_{s}_{f}_finger" for s in SIDES for f in ("left", "right")]
          + ["lift_link", "base_link"])


def main():
    rclpy.init()
    node = HandTeleop()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
