#!/usr/bin/env python3
"""
Hand and base markers of the MonoPi demo: drag a goal in RViz, then Plan & Execute.

IK: the null-space DLS solver of package walkie_ik (walkie_ik.WalkieIK), then two plainer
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
                           base moves); stopped when something gets in the way
    Plan only              the same without moving: RViz loops the planned path
    Execute plan           run the path of the last Plan only. Refused when the robot has moved since, or when
                           something is in the way now; stopped when something gets in the way
    Reset to current       markers back onto the robot, targets dropped
    Mode: arm + lift       (default) the IK moves lift and arms; the base stays (unless you drag it)
    Mode: whole body       the IK may also move the base to reach the hand targets
    Mode: arm only         (only with parameter arms = right or left) lift and base stay

Parameter arms (both, right, left): with one arm, the other one has no marker and is never planned, checked or
commanded; move_group must run with ignore_arm (moveit_hybrid.launch.py).

While dragging, the IK result is shown on /hand_teleop/goal_state (RobotState display "Hand goal"): green when
the IK reached every target (5 mm, 0.03 rad) and MoveIt finds no collision; orange when the IK reached them but
the goal collides (e.g. a finger in the base, or octomap voxels); red when none of the IK solvers can reach; the red
ghost is the closest they got, and the text above the marker (/hand_teleop/status) says how far off the hand is and
which joint is at its limit. Plan & Execute refuses orange and red goals and logs why.
"""
import math
import os
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Transform, Vector3
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from interactive_markers.menu_handler import MenuHandler
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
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
from std_msgs.msg import ColorRGBA, Empty, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback, Marker, \
    MarkerArray

from walkie_ik import Target, WalkieModel, rotations
from walkie_ik.cascade import NAMES as SOLVERS, CascadeIK
from walkie_ik.walkie_model import ARM_JOINTS, WALKIE_JOINTS

SIDES = ("right", "left")
POS_TOL, ROT_TOL = 0.005, 0.03
LIMIT_MARGIN = 0.002    # rad, m: goals stay this far inside the joint limits
LIFT_MAX = 0.73         # m, just below the lift's upper limit (0.7435)
HOLD_TOL_LIFT = 0.03   # m: within this of the last command, the lift counts as at the command
HOLD_TOL_ARM = 0.05    # rad, the same for the arm joints
PLAN_TOL_M, PLAN_TOL_RAD = 0.02, 0.04     # a stored plan runs only this close to the state it was made from
JOINT_PART = {1: "shoulder", 2: "shoulder", 3: "upper arm", 4: "elbow", 5: "forearm", 6: "wrist", 7: "wrist"}
BASE_GROUPS_OF = {"arm": (), "arm_lift": ("lift",), "whole_body": ("xy", "yaw", "lift")}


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
        self.map_frame = self.declare_parameter("map_frame", "map").value      # MoveIt's planning frame
        # raise the lift by itself when the robot rests on its own base (the sim's arms sag); off on the real robot
        self.auto_unstick = self.declare_parameter("auto_unstick", True).value
        arms = self.declare_parameter("arms", "both").value
        if arms not in ("both",) + SIDES:
            raise ValueError(f"arms must be both, right or left, got '{arms}'")
        self.sides = SIDES if arms == "both" else (arms,)
        # real robot: refuse to move while an arm motor sends no feedback (see _silent_joints)
        self.check_motors = self.declare_parameter("check_motors", False).value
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
        self.run = ActionClient(self, ExecuteTrajectory, "/execute_trajectory", callback_group=cb)
        self.stop_pub = self.create_publisher(String, "/trajectory_execution_event", 1)
        self.lift = ActionClient(self, FollowJointTrajectory, "/lift_controller/follow_joint_trajectory",
                                 callback_group=cb)
        self.validity = self.create_client(GetStateValidity, "/check_state_validity", callback_group=cb)
        self.goal_pub = self.create_publisher(DisplayRobotState, "/hand_teleop/goal_state", 1)
        self.status_pub = self.create_publisher(MarkerArray, "/hand_teleop/status", 1)
        # RViz's MotionPlanning display (MoveIt_Allow_External_Program): goal state := robot now
        self.rviz_goal_pub = self.create_publisher(Empty, "/rviz/moveit/update_goal_state", 1)
        self.server = InteractiveMarkerServer(self, "hand_teleop")
        self.mode = "arm_lift"
        self.plan = None       # (planned RobotTrajectory, {joint: start value}, group, who, IK goal) of Plan only
        self.target = {s: None for s in self.sides}       # Pose of the dragged marker
        self.base_target = None                      # Pose of the base marker
        self.lock = threading.Lock()
        self.held = {}         # joint -> value of the last executed goal
        self._sent = {}
        self.menus = {}
        self.why = {}          # side -> why the last IK goal is red
        self.running = False
        self.init_started = False
        self.ready = False     # all markers exist (_follow_robot runs in another thread)
        self.create_timer(0.5, self._init_markers, callback_group=cb)
        self.create_timer(1.0, self._follow_robot, callback_group=cb)
        if self.check_motors:
            self.create_timer(1.0, self._show_silent, callback_group=cb)

    def _silent_joints(self):
        """Arm joints whose motor has never answered. ros2_control reports them as exactly 0.0; a motor that answers
        never does (16 bit position over +-12.5 rad: the values next to zero are +-0.00019). MoveIt would plan from
        an arm pose that is not the real one."""
        if not self.check_motors:
            return []
        return [WALKIE_JOINTS[n] for side in self.sides for n in ARM_JOINTS[side] if self.js.get(WALKIE_JOINTS[n]) == 0.0]

    def _show_silent(self):
        """Red text over the robot while arm motors are silent."""
        silent = self._silent_joints()
        m = Marker(ns="motors", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD if silent else Marker.DELETE)
        m.header.frame_id = "base_footprint"
        m.text = "NO MOTOR FEEDBACK, motion disabled:\n" + "\n".join(silent) if silent else ""
        m.pose.position.z, m.pose.orientation.w = 1.8, 1.0
        m.scale.z, m.scale.x = 0.05, 0.015
        m.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)
        self.status_pub.publish(MarkerArray(markers=[m]))

    # ---- robot state <-> IK state ----

    def _state(self, measured=False):
        """IK joint state {x, y, yaw, lift, q_l1.., q_r1..} of the robot now, or None.
        measured=True: the joint values as measured, without the hold on the last command."""
        try:
            t = self.tf.lookup_transform(self.map_frame, "base_footprint", Time()).transform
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
        if self.mode == "arm":
            return "try Mode: arm + lift"
        return "try Mode: whole body" if self.mode == "arm_lift" else "drag closer"

    def _why_text(self):
        return "; ".join(t.replace("\n", ", ") for t in self.why.values()) + ". " + self._hint()

    def _show_status(self, why):
        """Text above each hand marker that is out of reach; removes the others."""
        arr = MarkerArray()
        for i, side in enumerate(self.sides):
            m = Marker(ns="status", id=i, type=Marker.TEXT_VIEW_FACING, action=Marker.DELETE)
            m.header.frame_id = self.map_frame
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
            groups = tuple(g for g in groups if g == "lift")
        tgt = {}
        for side in self.sides:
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
        if self.init_started:
            return
        state = self._state()
        if state is None or self.init_started:
            return
        self.init_started = True
        for side in self.sides:
            self.server.insert(self._hand_marker(side, self._tcp_pose(state, side)), feedback_callback=self._on_feedback)
        self.server.insert(self._base_marker(state), feedback_callback=self._on_feedback)
        menu = MenuHandler()
        menu.insert("Plan & Execute", callback=lambda fb: self._plan_execute())
        menu.insert("Plan only", callback=lambda fb: self._plan_execute(plan_only=True))
        menu.insert("Execute plan", callback=lambda fb: self._execute_plan())
        menu.insert("Reset to current", callback=lambda fb: self._reset_all())
        m_arm = menu.insert("Mode: arm + lift", callback=lambda fb: self._set_mode("arm_lift"))
        m_wb = menu.insert("Mode: whole body", callback=lambda fb: self._set_mode("whole_body"))
        self.menus = (menu, {"arm_lift": m_arm, "whole_body": m_wb})
        if len(self.sides) == 1:
            self.menus[1]["arm"] = menu.insert("Mode: arm only", callback=lambda fb: self._set_mode("arm"))
        for mode, entry in self.menus[1].items():
            menu.setCheckState(entry, MenuHandler.CHECKED if mode == self.mode else MenuHandler.UNCHECKED)
        for name in [f"{side}_hand" for side in self.sides] + ["base"]:
            menu.apply(self.server, name)
        self.server.applyChanges()
        self.ready = True
        self.get_logger().info(f"markers ready (InteractiveMarkers /hand_teleop): {', '.join(self.sides)} hand, base; "
                               "right-click for the menu")

    def _hand_marker(self, side, pose):
        im = InteractiveMarker(name=f"{side}_hand", description=f"{side} hand", scale=0.2, pose=pose)
        im.header.frame_id = self.map_frame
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
        im.header.frame_id = self.map_frame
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
        menu, entries = self.menus
        for m, entry in entries.items():
            menu.setCheckState(entry, MenuHandler.CHECKED if m == mode else MenuHandler.UNCHECKED)
        menu.reApply(self.server)
        self.server.applyChanges()
        self.plan = None
        self.get_logger().info(f"mode {mode}")
        self._preview()

    def _reset_all(self):
        """All markers back onto the robot; dragged goals and a stored plan dropped."""
        self.plan = None
        state = self._state()
        if state is None:
            return
        for side in self.sides:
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
        poses = {f"{side}_hand": self._tcp_pose(state, side) for side in self.sides}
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
        self.plan = None                        # it was for another goal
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
        return self._state_contacts(self._robot_state(state))

    def _state_contacts(self, robot_state):
        """_contacts() for a RobotState message."""
        fut = self.validity.call_async(GetStateValidity.Request(robot_state=robot_state, group_name="whole_body"))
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
        msg.highlight_links = [ObjectColor(id=link, color=color) for link in _LINKS
                               if not any(link.startswith(f"openarm_{s}_") for s in SIDES if s not in self.sides)]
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

    def _plan_execute(self, plan_only=False):
        if self.running:
            self.get_logger().warn("a motion is still running; wait for it to finish")
            return
        silent = self._silent_joints()
        if silent:
            self.get_logger().error(f"not executed: no feedback from the motors of {', '.join(silent)}. The arm is not "
                                    "where MoveIt thinks it is; check the arm's power and CAN cables")
            return
        sides = [side for side in self.sides if self.target[side] is not None]
        if not sides and self.base_target is None:
            self.get_logger().warn("drag a marker first")
            return
        if self.auto_unstick and not plan_only and not self._unstick():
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
            group, names = "whole_body", ["x", "y", "yaw", "lift"] + [n for s in self.sides for n in ARM_JOINTS[s]]
        elif len(sides) == 2:
            group, names = "both_arms_lift", ["lift"] + ARM_JOINTS["left"] + ARM_JOINTS["right"]
        elif self.mode == "arm":
            group, names = f"{sides[0]}_arm", list(ARM_JOINTS[sides[0]])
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
        self.plan = None
        self._sent = {n: goal[n] for n in WALKIE_JOINTS}
        self.get_logger().info(f"{who}: {'Plan only' if plan_only else 'Plan & Execute'}, group {group}, "
                               f"pipeline {self.pipeline}")
        request = MoveGroup.Goal(request=req)
        # Also for Plan & Execute. move_group would watch the path by the planned time, but the motion takes longer
        # when the base slows it down (base_trajectory_controller.py), so the plan runs like a stored one.
        request.planning_options.plan_only = True
        self.move.send_goal_async(request).add_done_callback(
            lambda f: self._on_accepted(f, who, lambda r: self._on_planned(r, group, who, execute=not plan_only)))

    def _on_planned(self, fut, group, who, execute):
        result = fut.result().result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.running = False
            self.get_logger().error(f"{who}: no plan: {self._error_name(result.error_code.val)} "
                                    "(move_group's terminal says why); markers kept")
            return
        traj = result.planned_trajectory
        if execute:
            self._run_plan(traj, who)
            return
        self.plan = (traj, self._state(measured=True), group, who, self._sent)
        self.running = False
        self.get_logger().info(f"{who}: planned, {self._seconds(self._points(traj)[-1]):.1f} s. RViz shows the path; "
                               "right-click -> Execute plan to run it")

    @staticmethod
    def _points(traj):
        """The waypoints of a RobotTrajectory: of its joints, or of the base if it moves no joints."""
        return traj.joint_trajectory.points or traj.multi_dof_joint_trajectory.points

    @staticmethod
    def _seconds(point):
        return point.time_from_start.sec + point.time_from_start.nanosec * 1e-9

    def _waypoint(self, traj, i):
        """RobotState of waypoint i of a RobotTrajectory; joints it does not have stay as they are now."""
        values = dict(self.js)
        if traj.joint_trajectory.points:
            values.update(zip(traj.joint_trajectory.joint_names, traj.joint_trajectory.points[i].positions))
        rs = RobotState(joint_state=JointState(name=list(values), position=[float(v) for v in values.values()]))
        base = traj.multi_dof_joint_trajectory
        if base.points:
            rs.multi_dof_joint_state.joint_names = base.joint_names
            rs.multi_dof_joint_state.transforms = base.points[i].transforms
            rs.multi_dof_joint_state.header.frame_id = self.map_frame
        else:
            rs.is_diff = True          # base where the planning scene has it
        return rs

    def _reached(self, traj, first, elapsed):
        """The waypoint closest to where the robot is, from `first` up to where the plan would be `elapsed` s after
        the start. The motion can fall behind the plan but never runs ahead of it, so a path that crosses itself
        cannot make the search skip a part that is still to come."""
        now = self._state(measured=True)
        if now is None:
            return first
        joints, base = traj.joint_trajectory, traj.multi_dof_joint_trajectory.points

        def distance(i):
            d = 0.0
            if joints.points:
                d += sum(abs(v - self.js[n]) for n, v in zip(joints.joint_names, joints.points[i].positions)
                         if n in self.js)
            if base:
                t = base[i].transforms[0]
                d += math.hypot(t.translation.x - now["x"], t.translation.y - now["y"])
                d += abs(math.remainder(_yaw(t.rotation) - now["yaw"], 2 * math.pi))
            return d

        points = self._points(traj)
        return min((i for i in range(first, len(points)) if i == first or self._seconds(points[i]) <= elapsed),
                   key=distance)

    def _blocked(self, traj, first=0):
        """Why the waypoints from index `first` on cannot be run now ("" = they can). Checks at most 26 of them."""
        left = list(range(first, len(self._points(traj))))
        for i in left[::max(1, math.ceil(len(left) / 25))] + left[-1:]:
            contacts = self._state_contacts(self._waypoint(traj, i))
            if contacts is None:
                return "MoveIt did not answer the collision check"
            if contacts:
                return ", ".join(contacts[:4])
        return ""

    def _execute_plan(self):
        if self.running:
            self.get_logger().warn("a motion is still running; wait for it to finish")
            return
        if self.plan is None:
            self.get_logger().warn("no plan to execute: choose Plan only first (dragging a marker, changing the mode or "
                                   "moving the robot drops the plan)")
            return
        silent = self._silent_joints()
        if silent:
            self.get_logger().error(f"not executed: no feedback from the motors of {', '.join(silent)}")
            return
        traj, start, group, who, sent = self.plan
        now = self._state(measured=True)
        moved = [] if now is None else [n for n in now if abs(math.remainder(now[n] - start[n], 2 * math.pi)
                                                               if n == "yaw" else now[n] - start[n])
                                        > (PLAN_TOL_M if n in ("x", "y", "lift") else PLAN_TOL_RAD)]
        if now is None or moved:
            self.plan = None
            self.get_logger().warn(f"not executed: the robot has moved since the plan ({', '.join(moved) or 'no pose'}); "
                                   "plan again")
            return
        self.running = True
        self.plan = None
        self._sent = sent
        self.get_logger().info(f"{who}: Execute plan, group {group}")
        self._run_plan(traj, who)

    def _run_plan(self, traj, who):
        """Run a planned path unless something is in its way now. self.running is already True."""
        why = self._blocked(traj)
        if why:
            self.running = False
            self.get_logger().warn(f"{who}: not executed, something is in the way now: {why}; plan again")
            return
        finished = threading.Event()       # this motion's own: self.running may already belong to the next one

        def on_result(fut):
            finished.set()
            self._on_result(fut, who)

        self.run.send_goal_async(ExecuteTrajectory.Goal(trajectory=traj)).add_done_callback(
            lambda f: self._on_accepted(f, who, on_result, lambda handle: self._watch(handle, traj, who, finished)))

    def _watch(self, handle, traj, who, finished):
        """Stops a running plan when the rest of its path becomes blocked. move_group's execute_trajectory action
        does not look at the scene."""
        clock = self.get_clock()           # the plan's times are in the robot's time, simulated or real
        t0 = clock.now()
        reached = 0
        stopping = False
        while not finished.is_set() and rclpy.ok():
            if not stopping:
                reached = self._reached(traj, reached, (clock.now() - t0).nanoseconds * 1e-9)
                why = self._blocked(traj, reached + 1)
                if why and not finished.is_set():
                    self.get_logger().warn(f"{who}: stopping, the path is blocked: {why}")
                    handle.cancel_goal_async()
                    stopping = True
            if stopping and not finished.is_set():
                # execute_trajectory handles a cancel request only after the motion, so stop it through move_group's
                # trajectory execution manager. That one forgets a "stop" that arrives before the motion has started,
                # so repeat it until the result is here.
                self.stop_pub.publish(String(data="stop"))
            finished.wait(0.2)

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

    def _on_accepted(self, fut, who, done, watch=None):
        handle = fut.result()
        if not handle.accepted:
            self.running = False
            self.get_logger().error(f"{who}: move_group rejected the request")
            return
        handle.get_result_async().add_done_callback(done)
        if watch is not None:
            threading.Thread(target=watch, args=(handle,), daemon=True).start()

    @staticmethod
    def _error_name(code):
        names = {v: k for k, v in MoveItErrorCodes.__dict__.items() if isinstance(v, int) and k.isupper()}
        return names.get(code, code)

    def _on_result(self, fut, who):
        self.running = False
        code = fut.result().result.error_code.val
        if code == MoveItErrorCodes.SUCCESS:
            self.held = self._sent
            self.get_logger().info(f"{who}: executed")
            if "base" in who:
                # else a named pose picked next for whole_body would drive the base back to the panel's old goal
                self.rviz_goal_pub.publish(Empty())
        else:
            # keep the targets, so a stopped or failed motion can be retried with Plan & Execute
            self.get_logger().error(f"{who}: failed: {self._error_name(code)} (move_group's terminal says why); "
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
