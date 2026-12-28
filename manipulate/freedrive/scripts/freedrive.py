#!/usr/bin/env python3
"""Freedrive on the real arms: guide them by hand, then they hold where you leave them.

    pixi run ros2 run walkie_freedrive freedrive.py [--arms both|left|right] [-y]
    pixi run ros2 run walkie_freedrive freedrive.py --joy         # circle on the joystick: on / off
    pixi run ros2 run walkie_freedrive freedrive.py --restore     # after a crash: back to MoveIt control

Ctrl+C ends freedrive: the arm stops where it is and its joint_trajectory_controller holds that pose
until MoveIt (e.g. the commander) sends the next motion. Starting freedrive stops MoveIt's current
execution and cancels commander / MonoPi goals. The gripper takes part (--no-gripper leaves it out):
the fingers stay where you put them, and an object stays squeezed with the torque the gripper used
before, until you pull the fingers open harder than that. If it still holds an object at Ctrl+C it
keeps holding, and MoveIt cannot command it until you pull it open and run --restore. An object that is
held at the start is weighed first (nobody may touch the arm then), so that the arm carries it too. With --arms both, an arm that is unusable (mock
hardware, silent motors, not brought up) is skipped; with --arms left or right it is an error.
"""

import argparse
import signal
import sys
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from sensor_msgs.msg import Joy
from walkie_freedrive.session import SIDES, FreedriveSession, JoyToggle, ReleasedGrippers


def begin(session, sides, args, ask, wanted=lambda: True):
    """Check, weigh, start. Returns the arms in freedrive ([] = nothing changed)."""
    checks = session.check(sides)
    for c in checks.values():
        print(f"  {c.side:5s}: " + ("ready" if c.usable else "SKIP - " + "; ".join(c.reasons)))
        if c.usable and not args.no_gripper:
            print(f"  {c.side:5s} gripper: " + (f"SKIP - {c.gripper_reason}" if c.gripper_reason else "ready"))
    usable = [c for c in checks.values() if c.usable]
    if not usable or (args.arms != "both" and not checks[args.arms].usable):
        print("freedrive: no usable arm, nothing changed")
        return []
    for c in usable:
        if args.payload is not None:
            c.payload = args.payload
        else:
            print(f"  {c.side:5s} weighing the object, do not touch the arm ...", flush=True)
            p = session.weigh(c)
            c.payload = p.mass
            print(f"  {c.side:5s} object: " + (f"{p.mass:.2f} kg (+-{p.std:.2f})" if p.mass
                                               else f"not compensated - {p.reason}"))
    if ask:
        input(f"Freedrive on {', '.join(c.side for c in usable)}: support the arm, then press Enter "
              "(Ctrl+C to cancel) ")
    if not wanted():
        print("freedrive: cancelled, nothing changed")
        return []
    cancelled = session.start(usable)
    if cancelled:
        print("cancelled: " + ", ".join(cancelled))
    for c in usable:
        if not args.no_gripper and not c.gripper_reason:
            try:
                session.start_gripper(c)
            except Exception as e:  # noqa: BLE001 - the arm works without it
                print(f"  {c.side} gripper: not in freedrive ({e})", file=sys.stderr)
        if args.payload is None:      # a mass given by hand stays until freedrive ends
            session.watch_grip(c)
    how = "Press the button again" if args.joy else "Ctrl+C"
    print(f"freedrive ON - guide the arm by hand. {how} to stop and hold.", flush=True)
    return usable


class Status:
    """Prints state changes. update() returns False once a controller has left freedrive by itself."""

    def __init__(self, session):
        self.session = session
        self.last, self.warned, self.entered = "", set(), set()

    def update(self):
        session = self.session
        line = "  ".join(f"{s}: {session.state(s) or '...'}" for s in session.active)
        line += "".join(f"  {s} gripper: {session.gripper_state(s).split(' cmd=')[0] or '...'}"
                        for s in session.grippers)
        if line != self.last:
            print(line, flush=True)
            self.last = line
        while session.dropped:
            print(f"  {session.dropped.pop()}: object released, its weight is no longer compensated")
        for s in session.active:
            st = session.state(s)
            if st and not st.startswith("POSITION"):
                self.entered.add(s)
            elif st.startswith("POSITION") and s in self.entered and s not in self.warned:
                self.warned.add(s)
                print(f"  {s}: the controller left freedrive (see the controller_manager log); "
                      "the arm holds. Stop freedrive to hand it back to MoveIt.")
        return not self.warned


def finish(session):
    """Hand arms and grippers back. Returns (no errors, sides whose gripper keeps an object)."""
    ok, holding = True, []
    if session.grippers:
        try:
            back, holding = session.stop_grippers()
            if back:
                print(f"gripper back to MoveIt: {', '.join(back)}")
            for s in holding:
                print(f"{s} gripper keeps holding the object. Pull it open to let go, then run "
                      "`freedrive.py --restore` so that MoveIt can command it again.")
        except Exception as e:  # noqa: BLE001
            print(f"freedrive: could not hand the gripper back ({e}). Run `freedrive.py --restore`.",
                  file=sys.stderr)
            ok = False
    if session.active:
        try:
            live = session.stop()
            print(f"holding: {', '.join(live)} back on the joint_trajectory_controller "
                  "(MoveIt can command it)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"freedrive: could not hand the arms back ({e}). The freedrive controller keeps "
                  "holding them; run `freedrive.py --restore`.", file=sys.stderr)
            ok = False
    return ok, holding


def run_joy(session, node, sides, args):
    """Freedrive follows the button until Ctrl+C (main() then hands everything back)."""
    toggle, released = JoyToggle(args.joy_button), ReleasedGrippers()
    session.stop_base_too()

    def on_joy(msg):
        was_on = toggle.on
        toggle.update(msg)
        if toggle.on != was_on:      # every press: stop the robot first, whatever happens next
            session.hold_base = toggle.on
            session.halt(repeat=30.0 if toggle.on else 1.0)   # 30: shortened once freedrive runs or was refused

    node.create_subscription(Joy, "/joy", on_joy, 10)
    print(f"waiting for button {args.joy_button} on /joy. Ctrl+C to quit.", flush=True)
    status, started, reach, told = None, time.monotonic(), None, False
    while True:
        session.hold_base = toggle.on
        if time.monotonic() - started > 3.0 and session.not_stoppable() != reach:
            reach = session.not_stoppable()
            print("".join(f"  WARNING: the button cannot stop the {r}: restart its launch\n" for r in reach)
                  or "  the button stops arms, lift and base", flush=True)
        if not toggle.seen and not told and time.monotonic() - started > 3.0:
            print("  nothing on /joy yet: start joy_control_smooth.launch.py with the right dev:=", flush=True)
            told = True
        try:
            if toggle.on and status is None:
                print("button pressed: arms, lift and base stopped, starting freedrive ...", flush=True)
                if begin(session, sides, args, ask=False, wanted=lambda: toggle.on):
                    status = Status(session)
                    released.clear()
                else:
                    toggle.on = False
                session.halt(repeat=1.0)
            elif status is not None and not (status.update() and toggle.on):
                print("stopping freedrive ...", flush=True)
                toggle.on, status = False, None
                released.add(finish(session)[1])
            for side in released.update(session.gripper_state) if status is None else []:
                if session.stop_grippers([side])[0]:
                    print(f"{side} gripper is empty: back to MoveIt", flush=True)
        except Exception as e:  # noqa: BLE001 - keep listening
            print(f"freedrive: {e}", file=sys.stderr, flush=True)
            toggle.on, status = False, None
            session.halt(repeat=1.0)
            finish(session)
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", choices=("both",) + SIDES, default="both")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask before starting")
    ap.add_argument("--no-gripper", action="store_true", help="leave the gripper to MoveIt")
    ap.add_argument("--payload", type=float, metavar="KG",
                    help="mass in the gripper, instead of weighing it (0: compensate nothing)")
    ap.add_argument("--joy", action="store_true",
                    help="wait for the joystick: each press of the button turns freedrive on or off")
    ap.add_argument("--joy-button", type=int, default=1, metavar="N",
                    help="button index in /joy (default 1: circle on PlayStation, B on Xbox)")
    ap.add_argument("--restore", action="store_true",
                    help="only switch arms and grippers left in freedrive back to MoveIt's controllers "
                         "(a gripper that holds an object loosens for a moment)")
    args, ros_args = ap.parse_known_args()

    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("freedrive")
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    session = FreedriveSession(node)
    sides = list(SIDES) if args.arms == "both" else [args.arms]

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)

    code = 0
    try:
        if args.restore:
            live = session.stop(sides)
            grippers, _ = session.stop_grippers(sides, force=True)
            live = list(live or []) + [f"{s} gripper" for s in grippers]
            print("restored: " + (", ".join(live) if live else "nothing was in freedrive"))
            return 0
        if args.joy:
            return run_joy(session, node, sides, args)
        usable = begin(session, sides, args, ask=not args.yes)
        if not usable:
            return 1
        status = Status(session)
        while True:
            status.update()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping freedrive ...")
    except Exception as e:  # noqa: BLE001 - report and still try to hand the arms back
        print(f"freedrive: {e}", file=sys.stderr)
        code = 1
    finally:
        ok, _ = finish(session)
        code = code if ok else 1
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
