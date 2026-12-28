"""Estimate the mass of a held object from the torques of a resting arm (no ROS).

A resting joint needs tau = g(q) + m * a(q), where g is the URDF's gravity torque (the model of
OpenArm_v10HW) and a the torque per kg at the object's centre of mass. Seven joints give seven
readings of the one unknown m: a weighted least squares fit, where a joint counts less the more
friction and model error it has.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

G = 9.81
MODEL_ERROR = 0.10       # of the model's gravity torque, added to the friction of the joint
MIN_MASS = 0.05          # kg, less than this is not compensated
MAX_STD = 0.20           # kg, a worse estimate is not used (hanging arm: gravity has no lever)
MAX_CHI2 = 4.0           # per joint; above this the readings do not look like a mass in the hand


def _vec(text, default="0 0 0"):
    return np.array([float(x) for x in (text or default).split()])


def _axis_rotation(axis, angle):
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _origin(element):
    t = np.eye(4)
    o = None if element is None else element.find("origin")
    if o is not None:
        r, p, y = _vec(o.get("rpy"))
        t[:3, :3] = (_axis_rotation(np.array([0, 0, 1.0]), y) @ _axis_rotation(np.array([0, 1.0, 0]), p)
                     @ _axis_rotation(np.array([1.0, 0, 0]), r))
        t[:3, 3] = _vec(o.get("xyz"))
    return t


class ArmGravity:
    """Gravity torques of the given joints, with the URDF's root link upright."""

    def __init__(self, urdf: str, joints):
        root = ET.fromstring(urdf)
        self.joints = list(joints)
        self.parent = {}          # child link -> joint element
        for j in root.findall("joint"):
            if j.find("child") is not None:
                self.parent[j.find("child").get("link")] = j
        self.links = {link.get("name") for link in root.findall("link")}
        by_name = {j.get("name"): j for j in root.findall("joint")}
        first = by_name[self.joints[0]].find("child").get("link")
        self.inertials = []       # (link, mass, com), of the links the joints carry
        for link in root.findall("link"):
            inertial = link.find("inertial")
            if inertial is not None and self._below(link.get("name"), first):
                self.inertials.append((link.get("name"), float(inertial.find("mass").get("value")),
                                       _origin(inertial)[:3, 3]))

    def _below(self, link, ancestor):
        while link != ancestor:
            if link not in self.parent:
                return False
            link = self.parent[link].find("parent").get("link")
        return True

    def _frame(self, link, q):
        """Pose of link and the (name, point, axis) of the joints above it."""
        if link not in self.parent:
            return np.eye(4), []
        j = self.parent[link]
        t, chain = self._frame(j.find("parent").get("link"), q)
        t = t @ _origin(j)
        kind, value = j.get("type"), q.get(j.get("name"), 0.0)
        if kind in ("revolute", "continuous", "prismatic"):
            axis = _vec(j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0")
            motion = np.eye(4)
            if kind == "prismatic":
                motion[:3, 3] = axis * value
            else:
                chain = chain + [(j.get("name"), t[:3, 3].copy(), t[:3, :3] @ axis)]
                motion[:3, :3] = _axis_rotation(axis, value)
            t = t @ motion
        return t, chain

    def per_kg(self, q, link, point):
        """Torque each joint needs to carry 1 kg at point (link frame)."""
        t, chain = self._frame(link, q)
        p = (t @ np.r_[point, 1.0])[:3]
        out = np.zeros(len(self.joints))
        for name, origin, axis in chain:
            if name in self.joints:
                out[self.joints.index(name)] = G * np.cross(axis, p - origin)[2]
        return out

    def torque(self, q):
        """Torque each joint needs to carry the arm itself."""
        # as in OpenArm_v10HW, the fingers count at their zero position
        q = {k: v for k, v in q.items() if k in self.joints}
        return sum((m * self.per_kg(q, link, com) for link, m, com in self.inertials),
                   np.zeros(len(self.joints)))


@dataclass
class Payload:
    mass: float = 0.0        # kg to compensate (0 = none)
    std: float = 0.0         # kg, uncertainty of the estimate
    reason: str = ""         # why nothing is compensated


def estimate(model: ArmGravity, q, effort, friction, link, point, max_mass, scale=1.0) -> Payload:
    """effort, friction: N.m per joint of model.joints; q: joint name -> position.
    scale: correction of the measured mass (calibration against a known object)."""
    if link not in model.links:
        return Payload(reason=f"no link {link} in the URDF")
    g = model.torque(q)
    a = model.per_kg(q, link, np.asarray(point, float))
    sigma = np.asarray(friction, float) + MODEL_ERROR * np.abs(g)
    residual = np.asarray(effort, float) - g
    w = 1.0 / np.maximum(sigma, 1e-3) ** 2
    information = float(np.sum(w * a * a))
    if information <= MAX_STD ** -2:
        return Payload(std=float("inf") if information <= 0 else information ** -0.5,
                       reason="the arm hangs too straight to weigh the object; reach it out more")
    mass, std = float(np.sum(w * a * residual)) / information, information ** -0.5
    chi2 = float(np.sum(w * (residual - mass * a) ** 2)) / max(len(a) - 1, 1)
    if chi2 > MAX_CHI2:
        return Payload(std=std, reason="the torques do not look like a weight in the hand "
                       "(is something touching the arm?)")
    if mass < MIN_MASS:      # before scaling: this is about noise
        return Payload(std=std, reason=f"too light to matter ({mass:+.2f} kg)")
    mass, std = mass * scale, std * scale
    if mass > max_mass:
        return Payload(std=std, reason=f"measured {mass:.2f} kg, more than payload_max ({max_mass:.1f} kg)")
    return Payload(mass=mass, std=std)
