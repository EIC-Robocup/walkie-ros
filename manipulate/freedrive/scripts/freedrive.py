#!/usr/bin/env python3
"""Freedrive on the real arms: guide them by hand, then they hold where you leave them.

    pixi run ros2 run walkie_freedrive freedrive.py [--arms both|left|right] [-y]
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

from walkie_freedrive.session import SIDES, FreedriveSession


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", choices=("both",) + SIDES, default="both")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask before starting")
    ap.add_argument("--no-gripper", action="store_true", help="leave the gripper to MoveIt")
    ap.add_argument("--payload", type=float, metavar="KG",
                    help="mass in the gripper, instead of weighing it (0: compensate nothing)")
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
        checks = session.check(sides)
        for c in checks.values():
            print(f"  {c.side:5s}: " + ("ready" if c.usable else "SKIP - " + "; ".join(c.reasons)))
            if c.usable and not args.no_gripper:
                print(f"  {c.side:5s} gripper: " + (f"SKIP - {c.gripper_reason}" if c.gripper_reason else "ready"))
        usable = [c for c in checks.values() if c.usable]
        if not usable or (args.arms != "both" and not checks[args.arms].usable):
            print("freedrive: no usable arm, nothing changed")
            return 1
        for c in usable:
            if args.payload is not None:
                c.payload = args.payload
            else:
                print(f"  {c.side:5s} weighing the object, do not touch the arm ...", flush=True)
                p = session.weigh(c)
                c.payload = p.mass
                print(f"  {c.side:5s} object: " + (f"{p.mass:.2f} kg (+-{p.std:.2f})" if p.mass
                                                   else f"not compensated - {p.reason}"))
        if not args.yes:
            input(f"Freedrive on {', '.join(c.side for c in usable)}: support the arm, then press Enter "
                  "(Ctrl+C to cancel) ")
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
        print("freedrive ON - guide the arm by hand. Ctrl+C to stop and hold.")
        last, warned, entered = "", set(), set()
        while True:
            line = "  ".join(f"{s}: {session.state(s) or '...'}" for s in session.active)
            line += "".join(f"  {s} gripper: {session.gripper_state(s).split(' cmd=')[0] or '...'}"
                            for s in session.grippers)
            if line != last:
                print(line, flush=True)
                last = line
            while session.dropped:
                print(f"  {session.dropped.pop()}: object released, its weight is no longer compensated")
            for s in session.active:
                st = session.state(s)
                if st and not st.startswith("POSITION"):
                    entered.add(s)
                elif st.startswith("POSITION") and s in entered and s not in warned:
                    warned.add(s)
                    print(f"  {s}: the controller left freedrive (see the controller_manager log); "
                          "the arm holds. Ctrl+C to hand it back to MoveIt.")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping freedrive ...")
    except Exception as e:  # noqa: BLE001 - report and still try to hand the arms back
        print(f"freedrive: {e}", file=sys.stderr)
        code = 1
    finally:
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
                code = 1
        if session.active:
            try:
                live = session.stop()
                print(f"holding: {', '.join(live)} back on the joint_trajectory_controller "
                      "(MoveIt can command it)")
            except Exception as e:  # noqa: BLE001
                print(f"freedrive: could not hand the arms back ({e}). The freedrive controller keeps "
                      "holding them; run `freedrive.py --restore`.", file=sys.stderr)
                code = 1
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
