"""The joystick button stops lift and base too: real twist_mux config and lift node (fake motor), mock arms."""
import os
import signal
import subprocess
import sys
import time

import rclpy
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import TwistStamped
from rclpy.action import ActionClient
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64MultiArray

from test_flow import HERE, LJ, RESULTS, STARTED, Duration, FollowJointTrajectory, JointTrajectoryPoint, T, check, \
    freedrive, launch, read_until, wait_ctrls

REPO = os.path.abspath(os.path.join(HERE, "../../../.."))


def start(cmd, **env):
    p = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    STARTED.append(p)
    return p


def main():
    rclpy.init()
    t = T()
    launch("ok")
    fake = os.path.join(HERE, "fake_tmotor")
    start([sys.executable, os.path.join(REPO, "bringup/scripts/lift_homing_node.py"), "--ros-args",
           "-p", "lift_m_per_rad:=-0.00012406"], PYTHONPATH=fake + ":" + os.environ.get("PYTHONPATH", ""))
    start(["ros2", "run", "twist_mux", "twist_mux", "--ros-args", "--params-file",
           os.path.join(REPO, "bringup/config/twist_mux/twist_mux.yml"),
           "-r", "/cmd_vel_out:=/omni_wheel_drive_controller/cmd_vel"])
    n = t.node
    lift, wheels, nav = [], [], []
    from sensor_msgs.msg import JointState
    n.create_subscription(JointState, "/lift/joint_states", lambda m: lift.append((time.time(), m.position[0], m.velocity[0])), 10)
    n.create_subscription(TwistStamped, "/omni_wheel_drive_controller/cmd_vel",
                          lambda m: wheels.append((time.time(), m.twist.linear.x)), 10)

    def on_cancel(_req, res):
        nav.append(time.time())
        return res
    n.create_service(CancelGoal, "/navigate_to_pose/_action/cancel_goal", on_cancel)
    joy = n.create_publisher(Joy, "/joy", 10)
    stick = n.create_publisher(TwistStamped, "/cmd_vel_joy", 10)
    speed = [0.0]

    def drive():
        if speed[0] is not None:
            msg = TwistStamped()
            msg.twist.linear.x = speed[0]
            stick.publish(msg)
    n.create_timer(0.05, drive)

    def circle():
        joy.publish(Joy(buttons=[0, 0, 0]))
        t.spin(0.05)
        joy.publish(Joy(buttons=[0, 1, 0]))
        at = time.time()
        t.spin(0.4)
        joy.publish(Joy(buttons=[0, 0, 0]))
        return at

    lift_cmd = n.create_publisher(Float64MultiArray, "/lift/cmd", 10)
    action = ActionClient(n, FollowJointTrajectory, "/lift_controller/follow_joint_trajectory")
    wait_ctrls(t, {"left_joint_trajectory_controller": "active"})
    p = freedrive("--arms", "left", "--joy")
    end = time.time() + 25
    while not lift and time.time() < end:
        t.spin(0.1)
    out = read_until(p, "the button stops arms, lift and base", 10)
    check("button reaches arms, lift and base", "the button stops arms, lift and base" in out, out[-200:])

    # 1 freedrive on: the stick drives at 0.6 m/s, MoveIt moves the lift
    speed[0] = 0.6
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = ["lift_joint"]
    g.trajectory.points = [JointTrajectoryPoint(positions=[0.3], time_from_start=Duration(sec=5))]
    action.wait_for_server(timeout_sec=5)
    h = t.wait(action.send_goal_async(g))
    t.spin(1.5)
    check("lift and base move", abs(lift[-1][2]) > 0.02 and abs(wheels[-1][1] - 0.6) < 1e-3, f"{lift[-1]}, {wheels[-1]}")
    at = circle()
    res = t.wait(h.get_result_async(), 3)
    t.spin(1.0)
    still = next((x[0] - at for x in lift if x[0] > at and abs(x[2]) < 1e-3), None)
    zero = next((x[0] - at for x in wheels if x[0] > at and x[1] == 0.0), None)
    steps = [abs(b[1] - a[1]) for a, b in zip(wheels, wheels[1:]) if b[0] > at - 0.1]
    check("lift stops, its goal ends", still is not None and still < 0.5 and lift[-1][1] > 0.6
          and res is not None and res.status in (5, 6), f"{still} s at {lift[-1][1]:.3f} m, status {res and res.status}")
    check("base brakes smoothly", zero is not None and zero < 0.6 and max(steps) < 0.25, f"{zero} s, biggest step {max(steps):.2f} m/s")
    check("Nav2 goals cancelled", bool(nav) and nav[0] - at < 0.3)
    c = wait_ctrls(t, {"left_freedrive_controller": "active"}, 15)
    t.spin(2.0)
    check("base stays stopped in freedrive, with the stick held", c.get("left_freedrive_controller") == "active"
          and wheels[-1][1] == 0.0 and time.time() - wheels[-1][0] < 0.3)

    # 2 off, stick still held: blocked until it is released
    circle()
    wait_ctrls(t, {"left_joint_trajectory_controller": "active"}, 15)
    t.spin(2.0)
    check("still blocked while the stick is held", wheels[-1][1] == 0.0)
    speed[0] = 0.0
    t.spin(1.0)
    speed[0] = 0.3
    t.spin(1.0)
    check("stick released: drives again", abs(wheels[-1][1] - 0.3) < 1e-3, str(wheels[-1]))
    speed[0] = 0.0

    # 3 a lift/cmd move (no action goal), slow acceleration
    lift_cmd.publish(Float64MultiArray(data=[60.0, 3.0, 2.0]))
    t.spin(1.7)
    moving = abs(lift[-1][2])
    at = circle()
    t.spin(0.6)
    still = next((x[0] - at for x in lift if x[0] > at and abs(x[2]) < 1e-3), None)
    check("lift/cmd move stops too", moving > 0.02 and still is not None and still < 0.5, f"from {moving:.3f} m/s in {still} s")
    before = lift[-1][1]
    t.spin(1.0)
    check("lift stays there", abs(lift[-1][1] - before) < 1e-4)

    # 4 still on: a move sent after the press is stopped, and the state is readable
    from std_msgs.msg import String
    from std_srvs.srv import SetBool
    from rclpy.qos import DurabilityPolicy, QoSProfile
    state = []
    n.create_subscription(String, "/freedrive/state", lambda m: state.append(m.data),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    wait_ctrls(t, {"left_freedrive_controller": "active"}, 15)
    t.spin(1.0)
    check("state is FREEDRIVE", state[-1:] == ["FREEDRIVE"], str(state))
    before = lift[-1][1]
    lift_cmd.publish(Float64MultiArray(data=[20.0, 3.0, 2.0]))
    n_nav = len(nav)
    t.spin(1.5)
    check("a lift move sent during freedrive does not run", abs(lift[-1][1] - before) < 0.005,
          f"{before:.3f} -> {lift[-1][1]:.3f} m")
    check("Nav2 goals keep being cancelled", len(nav) - n_nav > 3)

    # 5 the service switches off and on
    setter = n.create_client(SetBool, "/freedrive/set")
    setter.wait_for_service(timeout_sec=5)
    t.wait(setter.call_async(SetBool.Request(data=False)))
    wait_ctrls(t, {"left_joint_trajectory_controller": "active"}, 15)
    t.spin(2.0)
    check("service off: state OFF, drives again", state[-1:] == ["OFF"], str(state))
    t.wait(setter.call_async(SetBool.Request(data=True)))
    c = wait_ctrls(t, {"left_freedrive_controller": "active"}, 15)
    t.spin(2.0)
    check("service on: freedrive", c.get("left_freedrive_controller") == "active" and state[-1:] == ["FREEDRIVE"],
          str(state))
    os.killpg(p.pid, signal.SIGINT)
    p.wait(20)

    # 6 an arm that cannot run freedrive (right: no kp/kd): the robot stays stopped until switched off
    del state[:]
    p = freedrive("--arms", "right", "--joy")
    read_until(p, "waiting for button 1", 20)
    t.spin(1.0)
    t.wait(setter.call_async(SetBool.Request(data=True)))
    speed[0] = 0.3
    t.spin(5.0)
    check("cannot start: stays STOPPED, base blocked", state[-1:] == ["STOPPED"] and wheels[-1][1] == 0.0
          and time.time() - wheels[-1][0] < 0.3, f"{state}, {wheels[-1]}")
    speed[0] = 0.0
    t.wait(setter.call_async(SetBool.Request(data=False)))
    t.spin(2.5)
    speed[0] = 0.3
    t.spin(1.0)
    check("switched off: drives again", state[-1:] == ["OFF"] and abs(wheels[-1][1] - 0.3) < 1e-3,
          f"{state}, {wheels[-1]}")
    speed[0] = 0.0
    os.killpg(p.pid, signal.SIGINT)
    p.wait(20)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    try:
        main()
    finally:
        for proc in STARTED:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
