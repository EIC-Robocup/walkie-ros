"""End-to-end check of scripts/freedrive.py on mock ros2_control (left: kp/kd like OpenArm_v10HW, right: none)."""
import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from walkie_freedrive.payload import ArmGravity
from walkie_freedrive.session import FreedriveSession

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []
STARTED = []
LJ = [f"openarm_left_joint{i}" for i in range(1, 8)]


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)


class T:
    def __init__(self):
        self.node = rclpy.create_node("flowtest")
        self.js, self.effort, self.state = {}, {}, ""
        self.node.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.node.create_subscription(String, "/left_freedrive_controller/state", lambda m: setattr(self, "state", m.data), 10)
        self.gstate = ""
        self.node.create_subscription(String, "/left_gripper_freedrive_controller/state", lambda m: setattr(self, "gstate", m.data), 10)
        self.lc = self.node.create_client(ListControllers, "/controller_manager/list_controllers")
        self.fjt = ActionClient(self.node, FollowJointTrajectory, "/left_joint_trajectory_controller/follow_joint_trajectory")

    def on_js(self, m):
        self.js.update(zip(m.name, m.position))
        self.effort.update(zip(m.name, m.effort))

    def spin(self, secs):
        end = time.time() + secs
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait(self, fut, secs=10):
        end = time.time() + secs
        while not fut.done() and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        return fut.result() if fut.done() else None

    def ctrls(self):
        self.lc.wait_for_service(timeout_sec=10)
        r = self.wait(self.lc.call_async(ListControllers.Request()))
        return {c.name: c.state for c in r.controller} if r else {}

    def q(self):
        return [self.js.get(j) for j in LJ]

    def goal(self, q, secs):
        self.fjt.wait_for_server(timeout_sec=5)
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = LJ
        g.trajectory.points = [JointTrajectoryPoint(positions=q, time_from_start=Duration(sec=secs))]
        h = self.wait(self.fjt.send_goal_async(g))
        return h


def launch(left):
    p = subprocess.Popen(["ros2", "launch", os.path.join(HERE, "mock.launch.py"), f"left:={left}"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    STARTED.append(p)
    return p


def stop_launch(p):
    os.killpg(p.pid, signal.SIGINT)
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)


def freedrive(*args):
    import threading
    p = subprocess.Popen(["ros2", "run", "walkie_freedrive", "freedrive.py", *args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    STARTED.append(p)
    p.lines = []
    threading.Thread(target=lambda: [p.lines.append(l) for l in p.stdout], daemon=True).start()
    return p


def read_until(p, text, secs):
    end = time.time() + secs
    while time.time() < end:
        out = "".join(p.lines)
        if text in out or p.poll() is not None:
            time.sleep(0.2)
            break
        time.sleep(0.05)
    return "".join(p.lines)


def wait_ctrls(t, want, secs=20):
    end = time.time() + secs
    while time.time() < end:
        c = t.ctrls()
        if all(c.get(k) == v for k, v in want.items()):
            return c
        time.sleep(0.3)
    return t.ctrls()


def main():
    rclpy.init()
    t = T()
    lp = launch("ok")
    c = wait_ctrls(t, {"left_joint_trajectory_controller": "active", "right_joint_trajectory_controller": "active"})
    check("mock bringup up", c.get("left_joint_trajectory_controller") == "active", str(c))
    t.spin(1.0)

    # 1 MoveIt-like motion running on the left arm, then freedrive starts
    h = t.goal([1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 10)
    t.spin(1.0)
    p = freedrive("--arms", "both", "-y")
    out = read_until(p, "freedrive ON", 30)
    check("freedrive starts on left", "freedrive ON" in out, out.strip().replace("\n", " | ")[-300:])
    check("right skipped: no kp/kd", "right: SKIP - hardware has no kp/kd" in out)
    t.spin(0.5)
    check("gripper keeps the 1.0 N.m it had", t.gstate.startswith("GRIP 1.00"), t.gstate)
    res = t.wait(h.get_result_async(), 5) if h else None
    check("running trajectory goal cancelled", res is not None and res.status in (5, 6),  # CANCELED/ABORTED
          f"status {res.status if res else None}")
    c = t.ctrls()
    check("left: freedrive active, JTC inactive; right JTC untouched",
          c.get("left_freedrive_controller") == "active" and c.get("left_joint_trajectory_controller") == "inactive"
          and c.get("right_joint_trajectory_controller") == "active", str(c))
    t.spin(2.0)
    check("controller reaches HOLD (mock arm does not move)", t.state.startswith("HOLD"), t.state)
    q_free = t.q()
    t.spin(1.0)
    check("pose kept during freedrive", max(abs(a - b) for a, b in zip(q_free, t.q())) < 1e-6)

    # 2 Ctrl+C: hand back to JTC, hold
    os.killpg(p.pid, signal.SIGINT)   # like Ctrl+C in a terminal: the whole process group
    rc = p.wait(20)
    out = read_until(p, "holding: left", 2)
    check("Ctrl+C exits 0 and reports holding", rc == 0 and "holding: left" in out, out.strip().replace("\n", " | ")[-200:])
    c = t.ctrls()
    check("left JTC active again, freedrive inactive",
          c.get("left_joint_trajectory_controller") == "active" and c.get("left_freedrive_controller") == "inactive", str(c))
    check("gripper keeps holding after Ctrl+C", c.get("left_gripper_freedrive_controller") == "active"
          and "keeps holding" in out, out.strip()[-160:])
    t.spin(1.5)
    drift = max(abs(a - b) for a, b in zip(q_free, t.q()))
    check("JTC holds where freedrive ended", drift < 1e-3, f"drift {drift:.2e}")

    # 3 MoveIt-like command afterwards
    target = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
    h = t.goal(target, 2)
    res = t.wait(h.get_result_async(), 8) if h else None
    t.spin(0.5)
    err = max(abs(a - b) for a, b in zip(target, t.q()))
    check("trajectory after freedrive succeeds", res is not None and res.status == 4 and err < 1e-3,
          f"status {res.status if res else None}, err {err:.2e}")

    # 4 script killed: heartbeat timeout holds, --restore hands back
    p = freedrive("--arms", "left", "-y")
    out = read_until(p, "freedrive ON", 30)
    t.spin(1.0)
    os.killpg(p.pid, signal.SIGKILL)   # crash: no cleanup at all
    p.wait()
    t.spin(2.0)
    check("killed script: heartbeat timeout -> POSITION", t.state.startswith("POSITION"), t.state)
    r = subprocess.run(["ros2", "run", "walkie_freedrive", "freedrive.py", "--restore"], capture_output=True, text=True, timeout=60)
    c = t.ctrls()
    check("--restore hands the arm back", r.returncode == 0 and c.get("left_joint_trajectory_controller") == "active"
          and c.get("left_freedrive_controller") == "inactive" and c.get("left_gripper_controller") == "active"
          and c.get("left_gripper_freedrive_controller") == "inactive", (r.stdout + r.stderr).strip()[-200:])
    t.spin(1.0)
    finger = t.js.get("openarm_left_finger_joint1", 9.0)
    check("--restore squeezes again (1.0 N.m = 8.4 mm at kp 5)", abs(finger - 0.0116) < 5e-4, f"command {finger:.4f} m")

    # 5 explicit unusable arm: error, nothing changed
    r = subprocess.run(["ros2", "run", "walkie_freedrive", "freedrive.py", "--arms", "right", "-y"],
                       capture_output=True, text=True, timeout=60)
    c = t.ctrls()
    check("--arms right (no kp/kd) refused, nothing changed",
          r.returncode == 1 and c.get("right_joint_trajectory_controller") == "active", r.stdout.strip()[-200:])
    stop_launch(lp)
    time.sleep(2)

    # 6 left motor silent (a joint reads exactly 0.0), right mock: nothing usable
    lp = launch("silent")
    wait_ctrls(t, {"left_joint_trajectory_controller": "active", "right_joint_trajectory_controller": "active"})
    t.js.clear()
    t.spin(1.0)
    r = subprocess.run(["ros2", "run", "walkie_freedrive", "freedrive.py", "--arms", "both", "-y"],
                       capture_output=True, text=True, timeout=60)
    c = t.ctrls()
    check("silent left motor: refused, nothing changed",
          r.returncode == 1 and "no motor feedback" in r.stdout and c.get("left_joint_trajectory_controller") == "active",
          r.stdout.strip().replace("\n", " | ")[-250:])
    stop_launch(lp)
    time.sleep(2)

    # 7 torques of a 0.6 kg object in the gripper: weighed, carried, dropped when the gripper lets go
    lp = launch("payload")
    mass = 0.6 * FreedriveSession._config("left_freedrive_controller")["payload_scale"]
    wait_ctrls(t, {"left_joint_trajectory_controller": "active", "left_gripper_controller": "active"})
    t.js.clear()
    t.spin(1.0)
    before = [t.effort.get(j) for j in LJ]
    p = freedrive("--arms", "left", "-y")
    out = read_until(p, "freedrive ON", 30)
    check("object weighed: 0.6 kg * payload_scale", f"left  object: {mass:.2f} kg" in out, out.strip().replace("\n", " | ")[-300:])
    t.spin(2.0)
    urdf = subprocess.check_output([sys.executable, os.path.join(HERE, "make_urdf.py"), "payload"], text=True)
    model = ArmGravity(urdf, LJ)
    want = mass * model.per_kg(t.js, "openarm_left_hand", [0.0, 0.0, 0.04])
    err = max(abs(a - t.effort[j]) for a, j in zip(want, LJ))   # the mock mirrors the effort command
    check("controller carries it (same torque as the Python model)", err < 0.02 and max(abs(want)) > 0.5,
          f"error {err:.4f} N.m, torques {[round(float(x), 2) for x in want]}, before {[round(x, 2) for x in before]}")
    check("still carried while gripped", f"payload={mass:.2f}" in t.state and t.gstate.startswith("GRIP"), t.state + " / " + t.gstate)
    # the mock fingers cannot be pulled open: say so on the state topic, faster than the controller
    pub = t.node.create_publisher(String, "/left_gripper_freedrive_controller/state", 10)
    end = time.time() + 6
    while time.time() < end and "payload=0.00" not in t.state:
        pub.publish(String(data="MOVE"))
        t.spin(0.01)
    t.spin(0.5)
    check("gripper lets go: weight removed", "payload=0.00" in t.state and max(abs(t.effort[j]) for j in LJ) < 0.01, t.state)
    os.killpg(p.pid, signal.SIGINT)
    p.wait(20)
    # 8 --joy: circle turns freedrive on, again turns it off, and the script keeps listening
    joy = t.node.create_publisher(Joy, "/joy", 10)

    def circle():
        for down in (0, 0, 1, 1, 0):
            joy.publish(Joy(buttons=[0, down, 0]))
            t.spin(0.1)

    p = freedrive("--arms", "left", "--joy")
    read_until(p, "waiting for button 1", 20)
    t.spin(1.0)
    check("--joy: nothing happens before the press", t.ctrls().get("left_joint_trajectory_controller") == "active")
    h = t.goal([-1.0] * 7, 10)           # a motion is running at the first press
    t.spin(1.5)
    for n in (1, 2):
        if n == 1:
            moving, t0 = h.get_result_async(), time.time()
            for down in (0, 1):
                joy.publish(Joy(buttons=[0, down, 0]))
                t.spin(0.02)
            res = t.wait(moving, 5)
            took = time.time() - t0
            q_stop = t.q()
            joy.publish(Joy(buttons=[0, 0, 0]))
            check("--joy: the press stops a running motion at once", res is not None and res.status == 5 and took < 0.3,
                  f"{took * 1000:.0f} ms")
            again = t.goal([-1.0] * 7, 10)       # like the commander's second try with another planner
            res = t.wait(again.get_result_async(), 5) if again and again.accepted else None
            check("--joy: a motion started right after is stopped too", again is None or not again.accepted
                  or (res is not None and res.status in (5, 6)), f"status {res.status if res else 'rejected'}")
            check("--joy: the arm stayed there", max(abs(a - b) for a, b in zip(q_stop, t.q())) < 0.05)
        else:
            circle()
            other = ActionClient(t.node, FollowJointTrajectory,
                                 "/right_joint_trajectory_controller/follow_joint_trajectory")
            other.wait_for_server(timeout_sec=5)
        c = wait_ctrls(t, {"left_freedrive_controller": "active"}, 15)
        t.spin(1.5)
        check(f"--joy: press {2 * n - 1} turns it on", c.get("left_freedrive_controller") == "active"
              and t.state.startswith("HOLD"), t.state)
        if n == 2:         # the other arm moves while this one is in freedrive
            g = FollowJointTrajectory.Goal()
            g.trajectory.joint_names = [j.replace("left", "right") for j in LJ]
            g.trajectory.points = [JointTrajectoryPoint(positions=[-1.0] * 7, time_from_start=Duration(sec=10))]
            h = t.wait(other.send_goal_async(g))
            t.spin(0.5)
        circle()
        if n == 2:
            res = t.wait(h.get_result_async(), 3)
            check("--joy: the press that turns it off stops the other arm too", res is not None and res.status == 5)
        c = wait_ctrls(t, {"left_joint_trajectory_controller": "active"}, 15)
        t.spin(0.5)
        check(f"--joy: press {2 * n} hands back, still listening",
              c.get("left_joint_trajectory_controller") == "active" and p.poll() is None)
    circle()
    wait_ctrls(t, {"left_freedrive_controller": "active"}, 15)
    t.spin(1.0)
    os.killpg(p.pid, signal.SIGINT)
    rc = p.wait(20)
    c = t.ctrls()
    check("--joy: Ctrl+C while on hands back", rc == 0 and c.get("left_joint_trajectory_controller") == "active",
          "".join(p.lines)[-200:].replace("\n", " | "))
    stop_launch(lp)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    rclpy.shutdown()
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    try:
        main()
    finally:      # only what this test started: a real freedrive.py may be running
        for proc in STARTED:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
