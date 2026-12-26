"""Switch real OpenArms into freedrive and back (used by scripts/freedrive.py, later the joystick).

Start, per arm: stop MoveIt / commander / MonoPi motions, switch <side>_joint_trajectory_controller
-> <side>_freedrive_controller, call ~/enable, then keep sending ~/heartbeat.
Stop: ~/enable false (the controller ramps back to position gains holding where the arm is), wait
for POSITION, switch back to the trajectory controller, which starts from that pose and holds it
until MoveIt (e.g. through the commander) sends the next trajectory.

An arm is usable only if its hardware exports kp/kd (OpenArm_v10HW, not mock hardware), its
trajectory controller is loaded, and every motor answers (a joint that reads exactly 0.0 never did).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import yaml
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from controller_manager_msgs.srv import ListControllers, ListHardwareInterfaces, SwitchController
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from std_srvs.srv import SetBool

SIDES = ("left", "right")
CM = "/controller_manager"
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


@dataclass
class ArmCheck:
    side: str
    usable: bool = False
    reasons: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    freedrive_state: str = ""     # controller state of <side>_freedrive_controller, "" = not loaded
    trajectory_state: str = ""


class FreedriveSession:
    def __init__(self, node: Node, timeout: float = 5.0):
        self.node = node
        self.timeout = timeout
        self.log = node.get_logger()
        self._js = {}
        self._js_lock = threading.Lock()
        self._state = {s: "" for s in SIDES}
        self._hb_pubs = {s: node.create_publisher(Empty, f"/{fdc(s)}/heartbeat", 10) for s in SIDES}
        self._stop_pub = node.create_publisher(String, "/trajectory_execution_event", 1)
        node.create_subscription(JointState, "/joint_states", self._on_js, QoSProfile(depth=10))
        for s in SIDES:
            node.create_subscription(String, f"/{fdc(s)}/state",
                                     lambda m, s=s: self._state.__setitem__(s, m.data), 10)
        self._list_ctrl = node.create_client(ListControllers, f"{CM}/list_controllers")
        self._list_hw = node.create_client(ListHardwareInterfaces, f"{CM}/list_hardware_interfaces")
        self._switch = node.create_client(SwitchController, f"{CM}/switch_controller")
        self._enable = {s: node.create_client(SetBool, f"/{fdc(s)}/enable") for s in SIDES}
        self.active = []              # sides currently in freedrive (started by this session)
        self._hb_timer = node.create_timer(0.1, self._heartbeat)

    # ------------------------------------------------------------------ helpers
    def _on_js(self, msg):
        with self._js_lock:
            self._js.update(zip(msg.name, msg.position))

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
            out[side] = c
        return out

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
        share = get_package_share_directory("walkie_freedrive")
        with open(os.path.join(share, "config", "freedrive.yaml")) as f:
            cfg = yaml.safe_load(f)
        name = fdc(check.side)
        cfg = {name: cfg[name]}
        cfg[name]["ros__parameters"]["joints"] = list(check.joints)
        fd, path = tempfile.mkstemp(prefix=f"{name}_", suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(cfg, f)
        cmd = ["ros2", "run", "controller_manager", "spawner", name, "-c", CM, "-p", path, "--inactive"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"could not load {name}:\n{r.stdout}\n{r.stderr}")
        check.freedrive_state = "inactive"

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
