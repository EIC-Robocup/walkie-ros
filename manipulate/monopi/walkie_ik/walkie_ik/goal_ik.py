"""
Goal configurations for MoveIt groups: hand poses in, joint values (MoveIt names) out.

This is CascadeIK (null-space DLS, then two plainer DLS solvers) with MoveIt's vocabulary around it, so that
callers such as monopi_ik_server and the commander can ask for a group instead of IK base groups:

    goal = GoalIK(WalkieModel(".../walkie_description/mujoco/scene.xml"))
    res = goal.solve("left_arm_lift", state, [("openarm_left_hand", R, p)])

For a goal from which the hands can go on in a straight line (a grasp's approach), see settle() and reach_on().

Poses are in the IK's world frame: base_footprint for groups without the base (state x = y = yaw = 0), the
map for the whole_body groups (state x, y, yaw = the base's pose in the map). No ROS in here.
"""
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from . import rotations
from .cascade import CascadeIK
from .walkie_model import ARM_JOINTS, TCP_BODIES, WALKIE_JOINTS, WalkieModel

# group -> (hands that may have a target, IK base groups that move)
GROUPS = {
    "left_arm": (("left",), ()),
    "right_arm": (("right",), ()),
    "left_arm_lift": (("left",), ("lift",)),
    "right_arm_lift": (("right",), ("lift",)),
    "both_arms": (("left", "right"), ()),
    "both_arms_lift": (("left", "right"), ("lift",)),
    "whole_body": (("left", "right"), ("xy", "yaw", "lift")),
    "whole_body_left_arm": (("left",), ("xy", "yaw", "lift")),
    "whole_body_right_arm": (("right",), ("xy", "yaw", "lift")),
    "whole_body_both_arms": (("left", "right"), ("xy", "yaw", "lift")),
}
POS_TOL, ROT_TOL = 0.005, 0.03      # m, rad: a target counts as reached within these
LIMIT_MARGIN = 0.002                # rad (m for the lift): goals stay this far inside the joint limits


@dataclass
class GoalResult:
    success: bool
    message: str
    solver: str | None
    joint_names: list               # MoveIt variable names of the group
    positions: list
    position_errors: list           # per target, m
    rotation_errors: list           # per target, rad
    state: dict                     # the IK state (IK joint names)
    targets: dict = field(default_factory=dict)     # {side: Target of the hand's TCP}
    reach: float = 0.0              # m that the hands can go on from here (set by the caller of reach_on)


def side_of(link: str) -> str | None:
    if "_left_" in link:
        return "left"
    if "_right_" in link:
        return "right"
    return None


class GoalIK:
    def __init__(self, walkie: WalkieModel, base_joint: str = "virtual_joint"):
        self.walkie = walkie
        self.base_joint = base_joint
        self.ik = CascadeIK(walkie, POS_TOL, ROT_TOL, LIMIT_MARGIN)
        self._link_to_tcp = {}

    def link_to_tcp(self, link: str) -> np.ndarray:
        """4x4 pose of the side's hand TCP in `link`, which must be the TCP itself or rigidly attached to it
        (the hand). Raises ValueError for any other link."""
        if link in self._link_to_tcp:
            return self._link_to_tcp[link]
        side = side_of(link)
        m = self.walkie.model
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
        if side is None or body < 0:
            raise ValueError(f"unknown link '{link}' (use openarm_<side>_hand or openarm_<side>_hand_tcp)")
        tcp = self.walkie.tcp_body[side]
        b = tcp
        while b != body:                 # the TCP must hang below the link with no joint in between
            if m.body_jntnum[b] or b == 0:
                raise ValueError(f"link '{link}' is not rigidly attached to {TCP_BODIES[side]}")
            b = m.body_parentid[b]
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)

        def pose(i):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = d.xmat[i].reshape(3, 3), d.xpos[i]
            return T
        T = np.linalg.inv(pose(body)) @ pose(tcp)
        self._link_to_tcp[link] = T
        return T

    def variables(self, group: str) -> list:
        """The group's MoveIt variables, in the order solve() returns them."""
        sides, base_groups = GROUPS[group]
        names = []
        if "xy" in base_groups:
            names += [f"{self.base_joint}/x", f"{self.base_joint}/y", f"{self.base_joint}/theta"]
        if "lift" in base_groups:
            names.append(WALKIE_JOINTS["lift"])
        for side in sides:
            names += [WALKIE_JOINTS[n] for n in ARM_JOINTS[side]]
        return names

    def solve(self, group: str, state: dict, targets: list) -> GoalResult:
        """state: IK joint state (x, y, yaw, lift, q_l1..q_r7); targets: [(link, R [3x3], p [3])] in the world
        frame (see the module docstring). The arm of a hand without a target keeps its joints."""
        if group not in GROUPS:
            return self._fail(group, state, f"group '{group}' not supported (one of {', '.join(GROUPS)})")
        sides, base_groups = GROUPS[group]
        if not targets:
            return self._fail(group, state, "no targets")
        tgt = {}
        for link, R, p in targets:
            side = side_of(link)
            if side not in sides:
                return self._fail(group, state, f"group {group} cannot move link {link}")
            if side in tgt:
                return self._fail(group, state, f"two targets for the {side} hand")
            try:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = np.asarray(R, float), np.asarray(p, float)
                T = T @ self.link_to_tcp(link)
            except ValueError as e:
                return self._fail(group, state, str(e))
            tgt[side] = _target(T)
        res = self.ik.solve(state, tgt, base_groups=base_groups,
                            desired_base={"x": state["x"], "y": state["y"], "yaw": state["yaw"]})
        pos, rot = _errors(res.errors, tgt)
        if res.reached:
            msg = f"reached by {res.solver}"
        else:
            worst = max(range(len(targets)), key=lambda k: pos[k])
            msg = (f"not reached: {targets[worst][0]} {100 * pos[worst]:.1f} cm, {np.degrees(rot[worst]):.0f} deg off"
                   + self._limits_text(res.state, sides, base_groups))
        return GoalResult(res.reached, msg, res.solver, *self._values(group, res.state), pos, rot, res.state, tgt)

    def settle(self, group: str, goal: GoalResult) -> GoalResult:
        """A reached goal of a whole_body group with the base closer, so that the arms are less stretched."""
        s = self.ik.settle(goal.state, goal.targets, GROUPS[group][1])
        pos, rot = _errors(self.ik.settler.errors(s, goal.targets), goal.targets)
        return replace(goal, positions=self._values(group, s)[1], position_errors=pos, rotation_errors=rot, state=s)

    def reach_on(self, group: str, goal: GoalResult, distance: float) -> float:
        """How far (m, at most distance) the group can move the target hands on from a reached goal, each in the
        direction it points and with the base standing. Collisions are not checked."""
        lift = tuple(g for g in GROUPS[group][1] if g == "lift")
        return self.ik.reach_on(goal.state, goal.targets, distance, lift)

    def _values(self, group, s):
        names = self.variables(group)
        ik_name = {v: k for k, v in WALKIE_JOINTS.items()}
        base = {f"{self.base_joint}/x": "x", f"{self.base_joint}/y": "y", f"{self.base_joint}/theta": "yaw"}
        return names, [float(s[base.get(n) or ik_name[n]]) for n in names]

    def _limits_text(self, s, sides, base_groups):
        hits = []
        for side in sides:
            hits += [f"{WALKIE_JOINTS[n]} at {v:+.2f}" for n, v in self.ik.at_limit(s, side)
                     if n != "lift" or "lift" in base_groups]
        hits = list(dict.fromkeys(hits))
        return f" ({', '.join(hits)} at a limit)" if hits else ""

    def _fail(self, group, state, msg):
        names, values = self._values(group, state) if group in GROUPS else ([], [])
        return GoalResult(False, msg, None, names, values, [], [], dict(state))


def _errors(errors, targets):
    """({side: (m, rad)}, {side: target}) -> the position and rotation errors in the order of the targets."""
    return [errors[side][0] for side in targets], [errors[side][1] or 0.0 for side in targets]


def _target(T):
    from .full_body_ik import Target
    return Target(T[:3, 3].copy(), np.array(rotations.rotmat_to_euler_ZYX(T[:3, :3])))
