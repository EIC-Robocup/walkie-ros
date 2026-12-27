"""
IK to convergence with fallbacks, for picking a goal configuration (the MonoPi demo's markers).

WalkieIK takes one step per call and its null-space pull towards the rest posture can hold it a few mm to cm
short of a reachable target when joints are near their limits (the joint-limit weights and the soft projector let
some of the pull leak into the hand task). solve() therefore tries, each from where the previous one stopped:

    1  "null-space DLS"    WalkieIK as it is: joint-limit weights, per-joint damping, rest-posture pull
    2  "DLS"               the same without the null-space pull
    3  "DLS, one damping"  joint-limit weights only: every joint has the arm's damping, so lift and base move as
                           readily as the arms

It stops at the first state that reaches the targets. When the base drives, that is where the arm is just long
enough. settle() goes on from there: the arms' rest posture then brings the base closer. reach_on() tells how far
the hands can still go without the base.
"""
from dataclasses import dataclass

import numpy as np

from . import rotations
from .full_body_ik import Target, WalkieIK
from .walkie_model import ARM_JOINTS

NAMES = ("null-space DLS", "DLS", "DLS, one damping")


@dataclass
class Result:
    state: dict             # joint state; if not reached, the closest one found
    reached: bool
    solver: str | None      # which of NAMES reached the targets
    errors: dict            # {side: (position [m], orientation [rad] or None)} of state


class CascadeIK:
    MAX_STEPS = 400         # per solver
    STALL_STEPS = 50        # a solver gives up when this many steps ...
    STALL_GAIN = 0.02       # ... reduced its error by less than this fraction
    SETTLE_STEPS = 100
    REACH_STEP = 0.01               # m between the poses that reach_on() follows, each with at most
    REACH_MAX_STEPS = 60            # this many IK steps, to within
    REACH_TOL = (0.002, 0.01)       # m, rad

    def __init__(self, walkie, pos_tol=0.005, rot_tol=0.03, limit_margin=0.0):
        """limit_margin: rad (m for the lift) the solution keeps from the joint limits."""
        self.pos_tol, self.rot_tol = pos_tol, rot_tol
        self.solvers = [WalkieIK(walkie) for _ in NAMES]
        self.settler = WalkieIK(walkie)
        self.settler.DESIRED_GAIN = 0.0         # nothing holds the base back
        limits = {n: (lo + limit_margin, hi - limit_margin) for n, (lo, hi) in walkie.joint_limits.items()}
        for ik in (*self.solvers, self.settler):
            ik.joint_limits = limits
        for ik in self.solvers[1:]:
            ik.DESIRED_GAIN = ik.ARM_REST_GAIN = 0.0
        self.solvers[2].BASE_DAMPING = self.solvers[2].ARM_DAMPING
        self.joint_limits = limits

    def forward(self, state):
        return self.solvers[0].forward(state)

    def _cost(self, errors):
        w = WalkieIK.ORIENTATION_WEIGHT
        return float(np.sqrt(sum(p ** 2 + (w * (r or 0.0)) ** 2 for p, r in errors.values())))

    def _reached(self, errors):
        return all(p < self.pos_tol and (r is None or r < self.rot_tol) for p, r in errors.values())

    def solve(self, state, targets, base_groups=(), desired_base=None) -> Result:
        s = dict(state)
        errs = self.solvers[0].errors(s, targets)
        best = (self._cost(errs), s, errs)
        for name, ik in zip(NAMES, self.solvers):
            mark = np.inf
            for i in range(self.MAX_STEPS):
                s = ik.step(s, targets, base_groups=base_groups, desired_base=desired_base)
                errs = ik.errors(s, targets)
                if self._reached(errs):
                    return Result(s, True, name, errs)
                cost = self._cost(errs)
                if cost < best[0]:
                    best = (cost, s, errs)
                if i % self.STALL_STEPS == self.STALL_STEPS - 1:
                    if cost > (1.0 - self.STALL_GAIN) * mark:
                        break
                    mark = cost
        return Result(best[1], False, None, best[2])

    def settle(self, state, targets, base_groups=()) -> dict:
        """From a state that reaches the targets: one that still does, with the arms closer to their rest pose."""
        s = best = dict(state)
        for _ in range(self.SETTLE_STEPS):
            s = self.settler.step(s, targets, base_groups=base_groups)
            if self._reached(self.settler.errors(s, targets)):
                best = s
        return best

    def reach_on(self, state, targets, distance, base_groups=()) -> float:
        """How far (m, at most distance) the target hands can go on together from state in a straight line, each
        in the direction it points (its z axis). Collisions are not checked."""
        ik, s = self.solvers[1], dict(state)
        steps = int(np.ceil(distance / self.REACH_STEP))
        for k in range(1, steps + 1):
            ahead = {side: Target(t.pos + distance * k / steps * rotations.euler_ZYX_to_rotmat(*t.rpy)[:, 2], t.rpy)
                     for side, t in targets.items()}
            for _ in range(self.REACH_MAX_STEPS):
                s = ik.step(s, ahead, base_groups=base_groups)
                if all(p < self.REACH_TOL[0] and r < self.REACH_TOL[1] for p, r in ik.errors(s, ahead).values()):
                    break
            else:
                return distance * (k - 1) / steps
        return distance

    def at_limit(self, state, side, tol=0.02):
        """Joints of that arm (and the lift) within tol of a limit: [(name, limit value)]."""
        out = []
        for n in ["lift"] + ARM_JOINTS[side]:
            lo, hi = self.joint_limits[n]
            for lim in (lo, hi):
                if abs(state[n] - lim) < (0.005 if n == "lift" else tol):
                    out.append((n, lim))
        return out
