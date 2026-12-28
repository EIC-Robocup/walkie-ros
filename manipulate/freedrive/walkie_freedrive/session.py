"""Switch real OpenArms into freedrive and back (used by scripts/freedrive.py, later the joystick).

Start, per arm: stop MoveIt / commander / MonoPi motions, switch <side>_joint_trajectory_controller
-> <side>_freedrive_controller, call ~/enable, then keep sending ~/heartbeat.
Stop: ~/enable false (the controller ramps back to position gains holding where the arm is), wait
for POSITION, switch back to the trajectory controller, which starts from that pose and holds it
until MoveIt (e.g. through the commander) sends the next trajectory.

Gripper: <side>_gripper_controller is swapped for <side>_gripper_freedrive_controller, which starts
from the torque the gripper applies at that moment. Gripper goals are not cancelled, because
cancelling makes GripperActionController stop squeezing. While an object is gripped, stop() leaves
the gripper freedrive controller running (GripperActionController starts without any squeeze).

An arm is usable only if its hardware exports kp/kd (OpenArm_v10HW, not mock hardware), its
trajectory controller is loaded, and every motor answers (a joint that reads exactly 0.0 never did).

Held object: weigh() estimates its mass from the torques of the resting arm (payload.py), before
anybody touches the arm; start() gives it to the freedrive controller. When the gripper lets go, the
heartbeat timer sets it back to 0, so that the arm does not rise.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import yaml
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from controller_manager_msgs.srv import ListControllers, ListHardwareInterfaces, SwitchController
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from std_srvs.srv import SetBool

from walkie_freedrive.payload import ArmGravity, Payload, estimate

SIDES = ("left", "right")
CM = "/controller_manager"
GRIP_EFFORT = 0.25        # N.m at the gripper motor: it squeezes something (GripperParams::contact_torque)
GRIP_OPENING = 0.002      # m, fingers closer than this squeeze each other
STILL = 0.01              # rad a joint may move while the arm is weighed
# Actions whose goals can move an arm (MoveIt, the commander, MonoPi). Missing ones are skipped.
MOTION_ACTIONS = (
    "/execute_trajectory",
    "/move_action",
    "/go_to_pose",
    "/go_to_pose_quat",
    "/go_to_pose_relative",
    "/go_to_home",
    "/set_joint_position",
    "/whole_body_executor/execute_trajectory",   # MonoPi whole-body executor
    "/run_hybrid_planning",                      # MoveIt hybrid planning (MonoPi, MuJoCo)
    "/base_controller/follow_joint_trajectory",  # MonoPi base part of whole_body plans
)


def jtc(side):
    return f"{side}_joint_trajectory_controller"


def fdc(side):
    return f"{side}_freedrive_controller"


def gripper_ctrl(side):
    return f"{side}_gripper_controller"


def gripper_fdc(side):
    return f"{side}_gripper_freedrive_controller"


@dataclass
class ArmCheck:
    side: str
    usable: bool = False
    reasons: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    freedrive_state: str = ""     # controller state of <side>_freedrive_controller, "" = not loaded
    trajectory_state: str = ""
    gripper_reason: str = ""      # why the gripper cannot run freedrive, "" = it can
    gripper_state: str = ""       # controller state of <side>_gripper_freedrive_controller
    payload: float = 0.0          # kg in the hand, compensated by start()


class FreedriveSession:
    def __init__(self, node: Node, timeout: float = 5.0):
        self.node = node
        self.timeout = timeout
        self.log = node.get_logger()
        self._js = {}
        self._effort = {}
        self._recording = None        # list of (positions, efforts) while weigh() samples
        self._urdf = ""
        self._payload = {}            # side -> squeeze (N.m) at the start, while a payload is set
        self._loose = {}              # side -> timer ticks without a grip
        self.dropped = []             # sides whose payload was removed because the gripper let go
        self._js_lock = threading.Lock()
        self._state = {s: "" for s in SIDES}
        self._gstate = {s: "" for s in SIDES}
        self._hb_pubs = {s: node.create_publisher(Empty, f"/{fdc(s)}/heartbeat", 10) for s in SIDES}
        self._stop_pub = node.create_publisher(String, "/trajectory_execution_event", 1)
        node.create_subscription(JointState, "/joint_states", self._on_js, QoSProfile(depth=10))
        node.create_subscription(String, "/robot_description", lambda m: setattr(self, "_urdf", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for s in SIDES:
            node.create_subscription(String, f"/{fdc(s)}/state",
                                     lambda m, s=s: self._state.__setitem__(s, m.data), 10)
            node.create_subscription(String, f"/{gripper_fdc(s)}/state",
                                     lambda m, s=s: self._gstate.__setitem__(s, m.data), 10)
        self._list_ctrl = node.create_client(ListControllers, f"{CM}/list_controllers")
        self._list_hw = node.create_client(ListHardwareInterfaces, f"{CM}/list_hardware_interfaces")
        self._switch = node.create_client(SwitchController, f"{CM}/switch_controller")
        self._set_params = {s: node.create_client(SetParameters, f"/{fdc(s)}/set_parameters") for s in SIDES}
        self._enable = {s: node.create_client(SetBool, f"/{fdc(s)}/enable") for s in SIDES}
        self.active = []              # sides currently in freedrive (started by this session)
        self.grippers = []            # sides whose gripper is in freedrive (started by this session)
        self._hb_timer = node.create_timer(0.1, self._heartbeat)

    # ------------------------------------------------------------------ helpers
    def _on_js(self, msg):
        with self._js_lock:
            self._js.update(zip(msg.name, msg.position))
            self._effort.update(zip(msg.name, msg.effort))
            if self._recording is not None:
                self._recording.append((dict(self._js), dict(self._effort)))

    def _call(self, client, request, timeout=None):
        timeout = self.timeout if timeout is None else timeout
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {client.srv_name} not available")
        fut = client.call_async(request)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            time.sleep(0.01)
        if not fut.done():
            raise RuntimeError(f"service {client.srv_name} timed out")
        return fut.result()

    def _controllers(self):
        res = self._call(self._list_ctrl, ListControllers.Request())
        return {c.name: c for c in res.controller}

    def _param(self, node_name, name):
        cli = self.node.create_client(GetParameters, f"/{node_name}/get_parameters")
        try:
            res = self._call(cli, GetParameters.Request(names=[name]), timeout=2.0)
            return res.values[0].string_array_value if res.values else []
        finally:
            self.node.destroy_client(cli)

    def state(self, side):
        return self._state[side]

    def gripper_state(self, side):
        return self._gstate[side]

    def joint_positions(self):
        with self._js_lock:
            return dict(self._js)

    # ------------------------------------------------------------------ checks
    def check(self, sides, wait_js=2.0):
        ctrls = self._controllers()
        hw = self._call(self._list_hw, ListHardwareInterfaces.Request())
        cmd = {c.name: c for c in hw.command_interfaces}
        end = time.monotonic() + wait_js
        while time.monotonic() < end and not self._js:
            time.sleep(0.05)
        js = self.joint_positions()
        out = {}
        for side in sides:
            c = ArmCheck(side)
            c.freedrive_state = ctrls[fdc(side)].state if fdc(side) in ctrls else ""
            c.trajectory_state = ctrls[jtc(side)].state if jtc(side) in ctrls else ""
            if not c.trajectory_state:
                c.reasons.append(f"{jtc(side)} is not loaded (is the arm brought up?)")
            else:
                c.joints = list(self._param(jtc(side), "joints")) or list(ctrls[jtc(side)].claimed_interfaces)
            if not c.joints:
                c.joints = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
            missing = [j for j in c.joints if f"{j}/kp" not in cmd or f"{j}/kd" not in cmd]
            if missing:
                c.reasons.append("hardware has no kp/kd interfaces (mock arm or old openarm_hardware)")
            elif any(not cmd[f"{j}/kp"].is_available for j in c.joints):
                c.reasons.append("kp/kd interfaces not available (hardware component inactive)")
            absent = [j for j in c.joints if j not in js]
            silent = [j for j in c.joints if js.get(j) == 0.0]
            if absent:
                c.reasons.append("no joint_states for " + ", ".join(absent))
            if silent:
                c.reasons.append("no motor feedback (reads exactly 0.0): " + ", ".join(silent))
            c.usable = not c.reasons
            self._check_gripper(c, ctrls, cmd, js)
            out[side] = c
        return out

    def _check_gripper(self, c, ctrls, cmd, js):
        joint = f"openarm_{c.side}_finger_joint1"
        c.gripper_state = ctrls[gripper_fdc(c.side)].state if gripper_fdc(c.side) in ctrls else ""
        if gripper_ctrl(c.side) not in ctrls:
            c.gripper_reason = f"{gripper_ctrl(c.side)} is not loaded"
        elif f"{joint}/kp" not in cmd or f"{joint}/kd" not in cmd:
            c.gripper_reason = "hardware has no kp/kd for the gripper (restart the bringup after building)"
        elif not js.get(joint):
            c.gripper_reason = "no feedback from the gripper motor"

    # ------------------------------------------------------------------ held object
    def weigh(self, check: ArmCheck, secs=1.0) -> Payload:
        """Estimate the mass in the gripper. The arm must rest in position control, touched by nobody."""
        side = check.side
        finger = f"openarm_{side}_finger_joint1"
        with self._js_lock:
            self._recording = []
        time.sleep(secs)
        with self._js_lock:
            samples, self._recording = self._recording, None
        names = check.joints + [finger]
        samples = [(q, e) for q, e in samples
                   if all(n in q and np.isfinite(e.get(n, np.nan)) for n in names)]
        if len(samples) < 5:
            return Payload(reason="no torque feedback")
        q = np.array([[p[n] for n in names] for p, _ in samples])
        effort = np.array([[e[n] for n in names] for _, e in samples]).mean(axis=0)
        if effort[-1] < GRIP_EFFORT or q[:, -1].mean() < GRIP_OPENING:
            return Payload(reason="the gripper holds nothing")
        if np.ptp(q[:, :-1], axis=0).max() > STILL:
            return Payload(reason="the arm was moving")
        end = time.monotonic() + 2.0
        while not self._urdf and time.monotonic() < end:
            time.sleep(0.05)
        if not self._urdf:
            return Payload(reason="no /robot_description")
        cfg = self._config(fdc(side))
        friction = [cfg["friction_coulomb"][int(n[-1]) - 1] for n in check.joints]
        return estimate(ArmGravity(self._urdf, check.joints), dict(zip(names, q.mean(axis=0))),
                        effort[:-1], friction, cfg["payload_link"], cfg["payload_xyz"], cfg["payload_max"],
                        cfg.get("payload_scale", 1.0))

    def _payload_request(self, mass):
        value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(mass))
        return SetParameters.Request(parameters=[Parameter(name="payload_mass", value=value)])

    def _set_payload(self, side, mass):
        res = self._call(self._set_params[side], self._payload_request(mass)).results[0]
        if not res.successful and mass > 0.0:
            raise RuntimeError(f"{fdc(side)} refused a payload of {mass:.2f} kg ({res.reason}); "
                               "rebuild and restart the bringup, or run with --payload 0")

    def _watch_payload(self):
        """Remove the payload once the gripper has let go."""
        for side, squeeze in list(self._payload.items()):
            if side in self.grippers:
                loose = self._gstate[side].startswith(("MOVE", "PROBE"))
            else:
                loose = self._effort.get(f"openarm_{side}_finger_joint1", 0.0) < 0.5 * squeeze
            self._loose[side] = self._loose.get(side, 0) + 1 if loose else 0
            if self._loose[side] >= 2:
                self._set_params[side].call_async(self._payload_request(0.0))
                del self._payload[side]
                self.dropped.append(side)

    # ------------------------------------------------------------------ motion override
    def stop_motions(self, sides):
        """Stop MoveIt's execution and cancel every goal that could move an arm."""
        for _ in range(3):
            self._stop_pub.publish(String(data="stop"))
            time.sleep(0.02)
        names = list(MOTION_ACTIONS) + [f"/{jtc(s)}/follow_joint_trajectory" for s in sides]
        services = dict(self.node.get_service_names_and_types())
        cancelled = []
        for action in names:
            srv = f"{action}/_action/cancel_goal"
            if srv not in services:
                continue
            cli = self.node.create_client(CancelGoal, srv)
            try:
                res = self._call(cli, CancelGoal.Request(), timeout=1.0)  # zero id + stamp: all goals
                if res.goals_canceling:
                    cancelled.append(f"{action} ({len(res.goals_canceling)})")
            except RuntimeError as e:
                self.log.warn(str(e))
            finally:
                self.node.destroy_client(cli)
        return cancelled

    # ------------------------------------------------------------------ switching
    def ensure_loaded(self, check: ArmCheck):
        """Load <side>_freedrive_controller (inactive) with the trajectory controller's joints."""
        if check.freedrive_state in ("inactive", "active"):
            return
        self._load(fdc(check.side), joints=list(check.joints))
        check.freedrive_state = "inactive"

    @staticmethod
    def _config(name):
        path = os.path.join(get_package_share_directory("walkie_freedrive"), "config", "freedrive.yaml")
        with open(path) as f:
            return yaml.safe_load(f)[name]["ros__parameters"]

    def _load(self, name, **params):
        cfg = {name: {"ros__parameters": {**self._config(name), **params}}}
        fd, path = tempfile.mkstemp(prefix=f"{name}_", suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(cfg, f)
        cmd = ["ros2", "run", "controller_manager", "spawner", name, "-c", CM, "-p", path, "--inactive"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"could not load {name}:\n{r.stdout}\n{r.stderr}")

    def _switch_to(self, activate, deactivate):
        req = SwitchController.Request(
            activate_controllers=activate, deactivate_controllers=deactivate,
            strictness=SwitchController.Request.STRICT, activate_asap=True)
        req.timeout.sec = int(self.timeout)
        res = self._call(self._switch, req, timeout=self.timeout + 2.0)
        if not res.ok:
            raise RuntimeError(f"switch_controller refused: activate {activate}, deactivate {deactivate}")

    def _set_enabled(self, side, on):
        res = self._call(self._enable[side], SetBool.Request(data=on))
        if not res.success:
            raise RuntimeError(f"{fdc(side)}/enable {on}: {res.message}")

    def start(self, checks):
        sides = [c.side for c in checks]
        for c in checks:
            self.ensure_loaded(c)
            self._set_payload(c.side, c.payload)   # also clears the one of the last run
        cancelled = self.stop_motions(sides)
        self._switch_to([fdc(s) for s in sides], [jtc(s) for s in sides])
        self.active = list(sides)
        for s in sides:
            self._state[s] = ""      # ignore states from before this activation
        try:
            for s in sides:
                self._set_enabled(s, True)
        except Exception:
            self.stop(sides)
            raise
        return cancelled

    def watch_grip(self, check: ArmCheck):
        """Take the payload away when the gripper lets go (call after start_gripper)."""
        if check.payload > 0.0:
            self._payload[check.side] = self._effort.get(f"openarm_{check.side}_finger_joint1", 0.0)

    # ------------------------------------------------------------------ gripper
    def start_gripper(self, check: ArmCheck):
        """Swap in the gripper freedrive controller. It keeps squeezing what is held."""
        side = check.side
        if check.gripper_state != "active":   # active: still holding an object from the last run
            if check.gripper_state != "inactive":
                self._load(gripper_fdc(side))
            ctrls = self._controllers()
            old = [gripper_ctrl(side)] if ctrls[gripper_ctrl(side)].state == "active" else []
            self._gstate[side] = ""
            self._switch_to([gripper_fdc(side)], old)
            check.gripper_state = "active"
        self.grippers.append(side)

    def stop_grippers(self, sides=None, force=False):
        """Hand the grippers back to MoveIt. One that holds an object keeps holding it, unless force.

        Returns (handed back, still holding).
        """
        sides = list(self.grippers if sides is None else sides)
        ctrls = self._controllers() if sides else {}
        back, holding = [], []
        for side in sides:
            if gripper_fdc(side) not in ctrls or ctrls[gripper_fdc(side)].state != "active":
                continue
            end = time.monotonic() + 2.0
            while not self._gstate[side] and time.monotonic() < end:
                time.sleep(0.05)
            state = self._gstate[side]
            gripping = not state.startswith(("MOVE", "PROBE"))      # unknown counts as gripping
            if gripping and not force:
                holding.append(side)
                continue
            self._switch_to([gripper_ctrl(side)], [gripper_fdc(side)])
            back.append(side)
            if "cmd=" in state:     # squeeze again: the gripper controller starts without any force
                self._command_gripper(side, float(state.split("cmd=")[1]))
        self.grippers = [s for s in self.grippers if s not in sides]
        return back, holding

    def _command_gripper(self, side, position):
        client = ActionClient(self.node, GripperCommand, f"/{gripper_ctrl(side)}/gripper_cmd")
        try:
            if not client.wait_for_server(timeout_sec=self.timeout):
                raise RuntimeError(f"{gripper_ctrl(side)} has no action server; the gripper is not squeezing")
            goal = GripperCommand.Goal()
            goal.command.position = position
            goal.command.max_effort = 50.0
            fut = client.send_goal_async(goal)
            end = time.monotonic() + self.timeout
            while not fut.done() and time.monotonic() < end:
                time.sleep(0.01)
            if not fut.done() or not fut.result().accepted:
                raise RuntimeError(f"{gripper_ctrl(side)} did not take the goal; the gripper is not squeezing")
        finally:
            client.destroy()

    def wait_phase(self, side, phase, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._state[side].startswith(phase):
                return True
            time.sleep(0.05)
        return False

    def stop(self, sides=None):
        """Freedrive off (ramps to a hold), then hand the arms back to their trajectory controllers."""
        sides = list(self.active if sides is None else sides)
        if not sides:
            return
        ctrls = self._controllers()
        live = [s for s in sides if fdc(s) in ctrls and ctrls[fdc(s)].state == "active"]
        for s in live:
            try:
                self._set_enabled(s, False)
                self._state[s] = ""  # wait for a POSITION published after the request
            except RuntimeError as e:
                self.log.error(str(e))
        for s in live:
            if not self.wait_phase(s, "POSITION", 5.0):
                self.log.warn(f"{fdc(s)} did not report POSITION in time; switching anyway")
        if live:
            self._switch_to([jtc(s) for s in live], [fdc(s) for s in live])
        self.active = [s for s in self.active if s not in sides]
        return live

    def _heartbeat(self):
        for s in self.active:
            self._hb_pubs[s].publish(Empty())
        self._watch_payload()
