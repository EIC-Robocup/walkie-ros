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
from geometry_msgs.msg import TwistStamped
from controller_manager_msgs.srv import ListControllers, ListHardwareInterfaces, SwitchController
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState, Joy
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
    "/left_joint_trajectory_controller/follow_joint_trajectory",
    "/right_joint_trajectory_controller/follow_joint_trajectory",
    "/lift_controller/follow_joint_trajectory",
)
# Nav2 goals that drive the base, cancelled only by the joystick button (BaseStop)
NAV_ACTIONS = ("/navigate_to_pose", "/navigate_through_poses", "/follow_waypoints", "/follow_path",
               "/spin", "/backup", "/drive_on_heading", "/assisted_teleop", "/dock_robot", "/undock_robot",
               "/follow_object")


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


class JoyToggle:
    """A joystick button that flips .on at every press. Held, bouncing or pressed since before: no flip."""

    def __init__(self, button, debounce=0.3):
        self.button, self.debounce = button, debounce
        self.on = False
        self.seen = False             # a Joy message arrived
        self._pressed = True          # must be seen released first
        self._last = -1e9

    def update(self, msg: Joy, now=None):
        now = time.monotonic() if now is None else now
        self.seen = True
        pressed = self.button < len(msg.buttons) and msg.buttons[self.button] == 1
        if pressed and not self._pressed and now - self._last >= self.debounce:
            self.on = not self.on
            self._last = now
        self._pressed = pressed


class ReleasedGrippers:
    """Grippers that kept an object after freedrive: tells which have been empty for a while."""

    def __init__(self, empty_time=1.0):
        self.empty_time = empty_time
        self._since = {}              # side -> when it became empty, None = still holding

    def add(self, sides):
        self._since.update({s: None for s in sides})

    def clear(self):
        self._since.clear()

    def update(self, state, now=None):
        """state: side -> state string. Returns the sides to hand back; they are forgotten."""
        now = time.monotonic() if now is None else now
        out = []
        for side, since in list(self._since.items()):
            if not state(side).startswith("MOVE"):
                self._since[side] = None
            elif since is None:
                self._since[side] = now
            elif now - since >= self.empty_time:
                del self._since[side]
                out.append(side)
        return out


class BaseStop:
    """Brakes the base and keeps it stopped, through twist_mux's input with the highest priority."""

    TOPIC, OUTPUT = "/cmd_vel_stop", "/omni_wheel_drive_controller/cmd_vel"
    INPUTS = ("/cmd_vel", "/cmd_vel_nav", "/cmd_vel_joy", "/cmd_vel_key")
    LINEAR, ANGULAR = 2.0, 4.0        # m/s^2, rad/s^2; a dead stop could tip the robot

    def __init__(self, node, wanted):
        """wanted(): whether the base must stay stopped."""
        self.node, self.wanted = node, wanted
        self.active = False
        self._out = (-1e9, (0.0, 0.0, 0.0))    # time, velocity the wheels got last
        self._busy = -1e9                      # last time somebody asked for motion
        self.pub = node.create_publisher(TwistStamped, self.TOPIC, 10)
        node.create_subscription(TwistStamped, self.OUTPUT, self._on_output, 10)
        for topic in self.INPUTS:
            node.create_subscription(TwistStamped, topic, self._on_input, 10)
        node.create_timer(0.02, self._tick)

    @staticmethod
    def _velocity(msg):
        return msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z

    def _on_output(self, msg):
        self._out = (time.monotonic(), self._velocity(msg))

    def _on_input(self, msg):
        if any(abs(v) > 1e-3 for v in self._velocity(msg)):
            self._busy = time.monotonic()

    def trigger(self):
        if not self.active:
            stamp, v = self._out
            self._from = v if time.monotonic() - stamp < 0.5 else (0.0, 0.0, 0.0)
            self._t0 = time.monotonic()
            self.active = True
        self._tick()

    def _tick(self):
        if not self.active:
            return
        now = time.monotonic()
        # Release only once nobody asks for motion: with a stick held, the base would jump to full speed.
        if not self.wanted() and now - self._busy > 0.5:
            self.active = False
            return
        x, y, w = self._from
        speed, t = float(np.hypot(x, y)), now - self._t0
        k = max(0.0, 1.0 - self.LINEAR * t / speed) if speed > 1e-3 else 0.0
        kw = max(0.0, 1.0 - self.ANGULAR * t / abs(w)) if abs(w) > 1e-3 else 0.0
        msg = TwistStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = k * x, k * y, kw * w
        self.pub.publish(msg)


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
        self._lift_stop = node.create_publisher(Empty, "/lift/stop", 1)
        self.base = None              # BaseStop, with stop_base_too()
        self.hold = False             # soft stop: keep cancelling motions and keep the base stopped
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
        self._cancel = {a: node.create_client(CancelGoal, f"{a}/_action/cancel_goal") for a in MOTION_ACTIONS}
        self._halt_until = self._last_halt = 0.0
        self.cancelled = set()        # actions that had a goal when they were halted
        self.active = []              # sides currently in freedrive (started by this session)
        self.grippers = []            # sides whose gripper is in freedrive (started by this session)
        self._hb_timer = node.create_timer(0.1, self._heartbeat)
        self._halt_timer = node.create_timer(0.1, self._halt_again)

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
        with self._js_lock:           # nothing from before a restart of the bringup
            self._js.clear()
            self._effort.clear()
        wanted = {f"openarm_{s}_joint{i}" for s in sides for i in range(1, 8)}
        end = time.monotonic() + wait_js
        while time.monotonic() < end and not wanted <= self.joint_positions().keys():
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
        if self._effort.get(finger, 0.0) < 0.5 * GRIP_EFFORT:      # clearly empty: no need to wait
            return Payload(reason="the gripper holds nothing")
        self._wait_still(check.joints)     # a halted motion may still be settling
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

    def _wait_still(self, joints, timeout=1.5):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            before = self.joint_positions()
            time.sleep(0.2)
            now = self.joint_positions()
            if all(abs(now.get(j, 0.0) - before.get(j, 0.0)) < 0.2 * STILL for j in joints):
                return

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
    def stop_base_too(self):
        """From now on halt() also stops the base and cancels Nav2; hold keeps it stopped."""
        for a in NAV_ACTIONS:
            self._cancel[a] = self.node.create_client(CancelGoal, f"{a}/_action/cancel_goal")
        self.base = BaseStop(self.node, lambda: self.hold or time.monotonic() < self._halt_until)

    def not_stoppable(self):
        """What halt() cannot reach right now (old or missing nodes)."""
        out = []
        if self.base is not None and self.base.pub.get_subscription_count() == 0:
            out.append("base (twist_mux does not listen to /cmd_vel_stop)")
        if self._lift_stop.get_subscription_count() == 0:
            out.append("lift (the lift node does not listen to /lift/stop)")
        return out

    def halt(self, repeat=1.0):
        """Stop every arm and lift motion now, and keep doing so for `repeat` s. Does not block.

        One request is not enough: a commander whose MonoPi plan is cancelled plans again with the
        default pipeline. execute_trajectory answers a cancel only after the motion, hence the event.
        """
        self._halt_until = time.monotonic() + repeat
        return self._halt_once()

    def _halt_once(self):
        self._last_halt = time.monotonic()
        self._stop_pub.publish(String(data="stop"))
        self._lift_stop.publish(Empty())
        if self.base is not None:
            self.base.trigger()
        futures = []
        for action, client in self._cancel.items():
            if client.service_is_ready():
                fut = client.call_async(CancelGoal.Request())     # zero id + stamp: all goals
                fut.add_done_callback(lambda f, a=action: self._on_cancelled(a, f))
                futures.append(fut)
        return futures

    def _on_cancelled(self, action, fut):
        if fut.exception() is None and fut.result().goals_canceling:
            self.cancelled.add(action)

    def _halt_again(self):
        # while held, goals and lift commands sent after the press are stopped as well
        if (self.hold or time.monotonic() < self._halt_until) and time.monotonic() - self._last_halt > 0.15:
            self._halt_once()

    def stop_motions(self, timeout=1.0):
        """Like halt() (without shortening one that runs), and wait until the servers have answered."""
        self._halt_until = max(self._halt_until, time.monotonic() + 1.0)
        futures = self._halt_once()
        end = time.monotonic() + timeout
        while time.monotonic() < end and not all(f.done() for f in futures):
            time.sleep(0.01)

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
        self.stop_motions()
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
        cancelled, self.cancelled = sorted(self.cancelled), set()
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
        for s in sides:
            self._payload.pop(s, None)
            self._loose.pop(s, None)
        return live

    def _heartbeat(self):
        for s in self.active:
            self._hb_pubs[s].publish(Empty())
        self._watch_payload()
