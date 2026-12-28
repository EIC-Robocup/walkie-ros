"""
Walkie full-body IK: BimanualIK of walker_robot/bimanual_ik.py, on the walkie model
(walkie_model.py) instead of the DH tables.

Conventions (as in bimanual_ik.py):
    - joint_state / joint_command: dict {joint name: value}, names as in JOINT_NAMES,
      radians for revolute joints, metres for prismatic (x, y, lift).
    - Targets are in the map frame. Orientation is roll/pitch/yaw, ZYX, radians.
    - The end-effector frame is the openarm_*_hand_tcp body of the walkie MJCF.
"""
from dataclasses import dataclass

import numpy as np

from . import rotations
from .inverse_kinematics import InverseKinematics
from .walkie_model import ARM_JOINTS, BASE_JOINTS, JOINT_NAMES, WalkieModel

# base joints the IK may move, toggled per group: planar position, heading, torso height
BASE_GROUPS = {"xy": ["x", "y"], "yaw": ["yaw"], "lift": ["lift"]}

# The right arm mirrors the left across the robot's x-z plane when joints 1, 2, 3, 5, 6 and 7 are
# negated and joint 4 (elbow) is kept (checked with the MJCF's forward kinematics).
MIRROR_SIGNS = (-1, -1, -1, 1, -1, -1, -1)


def mirrored_arms(left) -> dict:
    """{IK joint name: value} for both arms from the left arm's joints 1 to 7; the right arm is its mirror."""
    pose = {f"q_l{i + 1}": float(q) for i, q in enumerate(left)}
    pose.update({f"q_r{i + 1}": sign * float(q) for i, (sign, q) in enumerate(zip(MIRROR_SIGNS, left))})
    return pose


# Rest posture of the arms (null-space desired pose of the IK).
ARM_REST_POSE = mirrored_arms((0.0, -0.4, 0.2, 1.7, 0.06, 0.0, 0.0))

# Arm pose while Nav2 drives the base towards a goal beyond the whole-body radius (ros_bridge.py).
# The right arm is the mirror except joint 1 (-0.60 instead of -0.69): base_link's collision model
# has an extra box on the right side only (the column at y -0.115), which the exact mirror's
# forearm enters by 2 mm, so MoveIt rejects it; -0.63 is the first value that clears it.
ARM_TRAVEL_POSE = {**mirrored_arms((0.69, -0.25, 0.11, 1.92, 0.0, 0.0, -1.57)), "q_r1": -0.60}


@dataclass
class Target:
    """End-effector target in the map frame."""
    pos: np.ndarray                    # [x, y, z] in metres
    rpy: np.ndarray | None = None      # [roll, pitch, yaw] in radians (ZYX). None = position only


class WalkieIK:
    """
    Usage, once per control cycle:
        joint_command = ik.step(joint_state, {"left": Target(...), "right": Target(...)})
    Each call takes ONE damped-least-squares step from the current state towards the targets,
    so call it repeatedly and feed each command back in. An arm left out of `targets` is held still.
    """

    ARM_DAMPING = 0.2           # DLS damping for arm joints (higher = slower but safer near singularities)
    BASE_DAMPING = 0.6          # higher damping => the arms do the work, the base only helps when needed
    ORIENTATION_WEIGHT = 0.5    # metres of position error that 1 rad of orientation error is worth
    MAX_JOINT_STEP = 0.05       # rad (or m) per call; caps speed when a target jumps far away
    DESIRED_GAIN = 0.05         # null-space pull of the base towards its desired pose, per call
    ARM_REST_GAIN = 0.05        # null-space pull of the arms towards ARM_REST_POSE, per call (0 = off)

    def __init__(self, walkie: WalkieModel):
        self.walkie = walkie
        self.joint_limits = walkie.joint_limits
        self.arms = {side: (walkie.chain(side), ARM_JOINTS[side]) for side in ARM_JOINTS}
        self.solver = InverseKinematics()

    def step(self, joint_state: dict, targets: dict, base_groups=(), desired_base=None) -> dict:
        """
        joint_state:  {joint name: value} for every name in JOINT_NAMES.
        targets:      {"left": Target, "right": Target}; either may be missing (that arm is held
                      still and left out of the IK entirely).
        base_groups:  which base joints may move, any subset of BASE_GROUPS ("xy", "yaw", "lift").
        desired_base: {"x", "y", "yaw": value} the base drifts back to (null space) when the arms
                      allow it, e.g. where the robot is now. None = no pull.
        The arms drift towards ARM_REST_POSE the same way, as far as the targets leave them free
        (e.g. the elbow swivel; with position-only targets, also the wrists).
        Returns the next joint command, {joint name: value} for every name in JOINT_NAMES.
        """
        chains = []
        solve_names = [n for group, names in BASE_GROUPS.items() if group in base_groups for n in names]
        for side, target in targets.items():
            fk, arm_names = self.arms[side]
            target_rot = None if target.rpy is None else rotations.euler_ZYX_to_rotmat(*target.rpy)
            chains.append((fk, BASE_JOINTS + arm_names, target.pos, target_rot))
            solve_names += arm_names
        if not chains:
            return dict(joint_state)

        damping = [self.BASE_DAMPING if n in BASE_JOINTS else self.ARM_DAMPING for n in solve_names]
        desired = {**(desired_base or {}), **ARM_REST_POSE}
        gains = [self.DESIRED_GAIN if n in BASE_JOINTS else self.ARM_REST_GAIN for n in solve_names]
        dq = self.solver.solve_ik_stacked(
            current_joint_state=joint_state,
            chains=chains,
            all_symbols=solve_names,
            joint_limits={n: self.joint_limits[n] for n in solve_names},
            damped_factor=damping,
            desired_pos=desired if any(gains) else None,     # no pull: plain DLS, no null-space term
            desired_gain=gains,
            orientation_weight=self.ORIENTATION_WEIGHT,
        )

        # cap the step so a far-away target gives a smooth motion instead of a jump
        biggest = np.max(np.abs(dq))
        if biggest > self.MAX_JOINT_STEP:
            dq *= self.MAX_JOINT_STEP / biggest

        command = dict(joint_state)
        for n, d in zip(solve_names, dq):
            command[n] = joint_state[n] + d
        return command

    def forward(self, joint_state: dict) -> dict:
        """End-effector poses: {"left": (pos [3], R [3x3]), "right": (...)} in the map frame."""
        return {side: (fk.pos_np(joint_state), fk.orientation_matrix_np(joint_state))
                for side, (fk, _) in self.arms.items()}

    def errors(self, joint_state: dict, targets: dict) -> dict:
        """{side: (position error [m], orientation error [rad] or None)}."""
        out = {}
        for side, (pos, R) in self.forward(joint_state).items():
            if side not in targets:
                continue
            t = targets[side]
            rot_err = None
            if t.rpy is not None:
                R_t = rotations.euler_ZYX_to_rotmat(*t.rpy)
                rot_err = float(np.linalg.norm(rotations.rotation_error(R_t, R)))
            out[side] = (float(np.linalg.norm(t.pos - pos)), rot_err)
        return out


__all__ = ["ARM_REST_POSE", "ARM_TRAVEL_POSE", "BASE_GROUPS", "JOINT_NAMES", "Target", "WalkieIK"]
