#!/usr/bin/env python3
"""Freedrive on the real arms: guide them by hand, then they hold where you leave them.

    pixi run ros2 run walkie_freedrive freedrive.py [--arms both|left|right] [-y]
    pixi run ros2 run walkie_freedrive freedrive.py --restore     # after a crash: back to MoveIt control

Ctrl+C ends freedrive: the arm stops where it is and its joint_trajectory_controller holds that pose
until MoveIt (e.g. the commander) sends the next motion. Starting freedrive stops MoveIt's current
execution and cancels commander / MonoPi goals. With --arms both, an arm that is unusable (mock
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
    ap.add_argument("--restore", action="store_true",
                    help="only switch arms left in freedrive back to their trajectory controllers")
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
            print("restored: " + (", ".join(live) if live else "nothing was in freedrive"))
            return 0
        checks = session.check(sides)
        for c in checks.values():
            print(f"  {c.side:5s}: " + ("ready" if c.usable else "SKIP - " + "; ".join(c.reasons)))
        usable = [c for c in checks.values() if c.usable]
        if not usable or (args.arms != "both" and not checks[args.arms].usable):
            print("freedrive: no usable arm, nothing changed")
            return 1
        if not args.yes:
            input(f"Freedrive on {', '.join(c.side for c in usable)}: support the arm, then press Enter "
                  "(Ctrl+C to cancel) ")
        cancelled = session.start(usable)
        if cancelled:
            print("cancelled: " + ", ".join(cancelled))
        print("freedrive ON - guide the arm by hand. Ctrl+C to stop and hold.")
        last, warned, entered = "", set(), set()
        while True:
            line = "  ".join(f"{s}: {session.state(s) or '...'}" for s in session.active)
            if line != last:
                print(line, flush=True)
                last = line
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
