#!/usr/bin/env python3
"""Headless checks of freedrive in MuJoCo, with walkie_freedrive's C++ core in the loop.
Run from the repo root after `pixi run build-pkg walkie_freedrive`:
    pixi run python simulation/freedrive_mujoco/test_freedrive_sim.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from freedrive_sim import CORE_ARRAYS, CORE_SCALARS, FreedriveSim  # noqa: E402

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")


def deg(x):
    return np.degrees(x)


def secs(sim, t):
    sim.step(int(round(t / sim.m.opt.timestep)))


def q(sim, side="left"):
    return sim.d.qpos[sim.arms[side].qadr].copy()


def drag(sim, side, force, duration):
    """Scripted human: constant world force on the hand for `duration` s."""
    b = sim.arms[side].hand_body
    sim.extra_xfrc = {b: np.r_[force, 0, 0, 0]}
    secs(sim, duration)
    sim.extra_xfrc = {}


POSE_L = [0.0, -1.2, 0.0, 0.8, 0.0, 0.0, 0.0]
POSE_R = [0.0, 1.2, 0.0, 0.8, 0.0, 0.0, 0.0]


def fresh(**kw):
    sim = FreedriveSim()
    for k, v in kw.items():
        if k in CORE_SCALARS or k in CORE_ARRAYS:
            sim.set_controller_param(k, float(v) if isinstance(v, bool) else v)
        else:
            setattr(sim.p, k, v)
    sim.apply_params()
    sim.teleport("left", POSE_L)
    sim.teleport("right", POSE_R)
    secs(sim, 1.0)
    return sim


def main():
    t0 = time.time()
    # 1 position mode holds with config gains + g(q)
    sim = fresh()
    err = deg(np.max(np.abs(q(sim) - POSE_L)))
    check("position mode holds extended arm", err < 0.5, f"max err {err:.3f}°")

    # 2 position -> freedrive is bumpless
    qa = q(sim)
    sim.set_mode("left", "freedrive")
    jump = 0.0
    for _ in range(60):
        secs(sim, 0.01)
        jump = max(jump, deg(np.max(np.abs(q(sim) - qa))))
    check("position -> freedrive bumpless (0.6 s)", jump < 0.5, f"max |Δq| {jump:.3f}°")

    # 3 freedrive at rest with an exact gravity model: idle hold latches, no drift
    secs(sim, 1.0)
    qa = q(sim)
    secs(sim, 3.0)
    d3 = deg(np.max(np.abs(q(sim) - qa)))
    check("freedrive at rest holds (hand in model)", sim.arms["left"].core.holding and d3 < 0.3, f"drift 3 s {d3:.3f}°")

    # 4 a human push moves it
    qa = q(sim)
    drag(sim, "left", [0, 0, 5.0], 0.5)
    moved = deg(np.max(np.abs(q(sim) - qa)))
    check("5 N push moves the arm in freedrive", moved > 5, f"max |Δq| {moved:.1f}°")

    # 5 after release it settles and re-latches; a second push releases the hold again
    def wait_latch(s, side="left", limit=5.0):
        t = 0.0
        while t < limit and not s.arms[side].core.holding:
            secs(s, 0.05)
            t += 0.05
        return t

    t_l = wait_latch(sim)
    qa = q(sim)
    secs(sim, 1.0)
    d5 = deg(np.max(np.abs(q(sim) - qa)))
    check("release -> settles and holds", sim.arms["left"].core.holding and d5 < 0.3,
          f"latched {t_l:.2f} s after release, drift 1 s {d5:.3f}°")
    drag(sim, "left", [0, 5.0, 0], 0.5)
    check("second push releases the hold", not sim.arms["left"].core.holding)
    t_l = wait_latch(sim)
    check("and it re-latches", sim.arms["left"].core.holding, f"{t_l:.2f} s after release")

    # 6 freedrive -> position: ramp out, hand back to the trajectory controller, bumpless
    qa = q(sim)
    sim.set_mode("left", "position")
    jump, phases = 0.0, set()
    for _ in range(100):
        secs(sim, 0.01)
        phases.add(sim.arms["left"].phase)
        jump = max(jump, deg(np.max(np.abs(q(sim) - qa))))
    check("freedrive -> position: ramp out then hand-back, bumpless (1 s)",
          "RAMP_OUT" in phases and sim.arms["left"].controller == "position" and jump < 0.5,
          f"max |Δq| {jump:.3f}°, phases {sorted(phases)}")
    secs(sim, 2.0)
    d6 = deg(np.max(np.abs(q(sim) - qa)))
    check("trajectory controller holds where freedrive ended", d6 < 0.5, f"drift 2 s {d6:.3f}°")

    # 7 the current real driver's model (no hand): the arm sags in freedrive without hold
    sag = {}
    for hand in (True, False):
        s2 = fresh(hardware_includes_hand=hand, hold_enabled=False)
        qa = q(s2)
        s2.set_mode("left", "freedrive")
        secs(s2, 2.0)
        sag[hand] = deg(np.max(np.abs(q(s2) - qa)))
    check("hardware gravity without the hand sags, with the hand it does not", sag[False] > 10 * max(sag[True], 0.5),
          f"sag 2 s: hand {sag[True]:.2f}°, no hand {sag[False]:.1f}°")

    # 8 joint-limit wall: start J4 inside the wall zone, freedrive pushes it back out
    s3 = fresh(hold_enabled=False)
    lo, hi = s3.arms["left"].range[3]
    start = list(POSE_L)
    start[3] = hi - 0.02
    s3.teleport("left", start)
    s3.set_mode("left", "freedrive")
    secs(s3, 1.0)
    w = s3.arms["left"].core.wall[3]
    secs(s3, 1.0)
    end = q(s3)[3]
    check("soft wall pushes J4 away from its limit", end < hi - 0.04,
          f"J4 {deg(hi - 0.02):.1f}° -> {deg(end):.1f}° (limit {deg(hi):.1f}°, wall zone from "
          f"{deg(hi - s3.controller_param("wall_margin")):.1f}°, wall τ at 1 s {w:.2f} N·m)")

    # 9 right arm (mirrored gravity) behaves the same
    s4 = fresh()
    s4.set_mode("right", "freedrive")
    secs(s4, 1.5)
    qa = q(s4, "right")
    secs(s4, 2.0)
    d9 = deg(np.max(np.abs(q(s4, "right") - qa)))
    drag(s4, "right", [0, -5.0, 0], 0.5)
    moved = deg(np.max(np.abs(q(s4, "right") - qa)))
    check("right arm: holds at rest, follows a push", d9 < 0.3 and moved > 5, f"drift {d9:.3f}°, moved {moved:.1f}°")

    # 10 real-time margin
    s5 = FreedriveSim()
    t = time.time()
    secs(s5, 5.0)
    rtf = 5.0 / (time.time() - t)
    check("faster than real time", rtf > 2, f"{rtf:.1f}x")

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed in {time.time() - t0:.1f} s")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
