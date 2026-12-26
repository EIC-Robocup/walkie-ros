"""Walkie arms in MuJoCo with the real robot's control path, for developing freedrive.

Layers, as on the robot:
  * Drive (Damiao firmware), every physics step with the true joint state:
        tau = kp*(q_des - q) + kd*(dq_des - dq) + tau_ff, clamped to the motor's peak torque.
  * Hardware (OpenArm_v10HW), at the host rate: tau_ff = effort command + g(q) from the hardware's
    gravity model (KDL chain link0 -> link7, with or without the hand lumped in, like
    kdl_lump_subtree), kp/kd clamped to 0..500 / 0..5, Damiao 16/12-bit encoding.
  * Controller, at the host rate (update_rate in real_controllers.yaml), on quantized feedback:
      - "position": like joint_trajectory_controller, config kp/kd, rate-limited target.
      - "freedrive": walkie_freedrive's C++ FreedriveCore through ctypes (the robot's code), with
        the switching of scripts/freedrive.py: on, then off -> ramp out -> back to "position" at
        the current pose.
"""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
SCENE = REPO / "description/mujoco/scene.xml"
GAINS_YAML = REPO / "description/config/openarm/arm/v10/control_gains.yaml"
REAL_CONTROLLERS_YAML = REPO / "description/config/ros2_controller/real_controllers.yaml"
FREEDRIVE_YAML = REPO / "manipulate/freedrive/config/freedrive.yaml"

SIDES = ("left", "right")
NJ = 7
JOINT_MOTORS = ["DM8009", "DM8009", "DM4340", "DM4340", "DM4310", "DM4310", "DM4310"]
MOTOR_GROUPS = ("DM8009", "DM4340", "DM4310")
MOTOR_LIMITS = {"DM8009": (12.5, 45.0, 54.0), "DM4340": (12.5, 8.0, 28.0), "DM4310": (12.5, 30.0, 10.0)}
HAND_BODIES = ("hand", "left_finger", "right_finger")
PHASES = ("POSITION", "RAMP_IN", "FREE", "HOLD", "RAMP_OUT")
CORE_SCALARS = ("hold_enabled", "ramp_time", "friction_alpha", "friction_eps", "hold_kp_frac",
                "hold_v_idle", "hold_t_idle", "hold_release_delta", "hold_v_release", "hold_ramp",
                "wall_margin", "wall_k_frac")
CORE_ARRAYS = ("kd_free", "friction_coulomb", "friction_viscous")


# --------------------------------------------------------------------------- C++ core (ctypes)
def _find_core_lib():
    candidates = []
    try:
        from ament_index_python.packages import get_package_prefix
        candidates.append(Path(get_package_prefix("walkie_freedrive")) / "lib")
    except Exception:
        pass
    candidates.append(REPO / "install/walkie_freedrive/lib")
    for d in candidates:
        p = d / "libwalkie_freedrive_core.so"
        if p.exists():
            return p
    raise FileNotFoundError("libwalkie_freedrive_core.so not found: run `pixi run build-pkg walkie_freedrive`")


_LIB = None


def core_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_find_core_lib()))
        D, I, P, S = ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p
        dp, ip = ctypes.POINTER(D), ctypes.POINTER(I)
        lib.wfd_create.argtypes, lib.wfd_create.restype = [I, ip, dp, dp, dp, dp], P
        lib.wfd_destroy.argtypes = [P]
        lib.wfd_set_param.argtypes, lib.wfd_set_param.restype = [P, S, D], I
        lib.wfd_set_param_array.argtypes, lib.wfd_set_param_array.restype = [P, S, dp, I], I
        lib.wfd_get_param.argtypes, lib.wfd_get_param.restype = [P, S], D
        lib.wfd_get_param_array.argtypes, lib.wfd_get_param_array.restype = [P, S, dp], I
        lib.wfd_start.argtypes = [P, dp]
        lib.wfd_set_enabled.argtypes = [P, I]
        lib.wfd_update.argtypes = [P, D, dp, dp, dp, dp]
        for f in ("wfd_phase", "wfd_holding", "wfd_enabled"):
            getattr(lib, f).argtypes, getattr(lib, f).restype = [P], I
        lib.wfd_blend.argtypes, lib.wfd_blend.restype = [P], D
        _LIB = lib
    return _LIB


def _dp(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class Core:
    """walkie_freedrive::FreedriveCore for one arm."""

    def __init__(self, kp, kd, lower, upper, joint_numbers=range(1, NJ + 1)):
        self.lib = core_lib()
        nums = np.array(list(joint_numbers), dtype=np.int32)
        self.n = len(nums)
        self._keep = [nums, *(np.ascontiguousarray(x, float) for x in (kp, kd, lower, upper))]
        self.h = self.lib.wfd_create(self.n, nums.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                     *(_dp(x) for x in self._keep[1:]))
        if not self.h:
            raise RuntimeError("wfd_create failed")
        self._out = np.zeros(5 * self.n)
        self._tel = np.zeros(2 * self.n)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.wfd_destroy(self.h)

    def set_param(self, name, value):
        if isinstance(value, (list, tuple, np.ndarray)):
            ok = self.lib.wfd_set_param_array(self.h, name.encode(), _dp(value), len(value))
        else:
            ok = self.lib.wfd_set_param(self.h, name.encode(), float(value))
        if not ok:
            raise ValueError(f"freedrive parameter {name}={value!r} rejected")

    def get_param(self, name):
        if name in CORE_ARRAYS:
            out = np.zeros(NJ)
            self.lib.wfd_get_param_array(self.h, name.encode(), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            return out.tolist()
        v = self.lib.wfd_get_param(self.h, name.encode())
        return bool(v) if name == "hold_enabled" else v

    def start(self, q):
        self.lib.wfd_start(self.h, _dp(q))

    def set_enabled(self, on):
        self.lib.wfd_set_enabled(self.h, 1 if on else 0)

    def update(self, dt, q, dq):
        self.lib.wfd_update(self.h, dt, _dp(q), _dp(dq), self._out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            self._tel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        n = self.n
        o = self._out
        return o[:n].copy(), o[n:2 * n].copy(), o[2 * n:3 * n].copy(), o[3 * n:4 * n].copy(), o[4 * n:].copy()

    @property
    def phase(self):
        return PHASES[self.lib.wfd_phase(self.h)]

    @property
    def enabled(self):
        return bool(self.lib.wfd_enabled(self.h))

    @property
    def holding(self):
        return bool(self.lib.wfd_holding(self.h))

    @property
    def blend(self):
        return self.lib.wfd_blend(self.h)

    @property
    def friction(self):
        return self._tel[:self.n].copy()

    @property
    def wall(self):
        return self._tel[self.n:].copy()


def load_controller_params(side="left"):
    cfg = yaml.safe_load(FREEDRIVE_YAML.read_text())[f"{side}_freedrive_controller"]["ros__parameters"]
    return {k: cfg[k] for k in CORE_SCALARS + CORE_ARRAYS if k in cfg}


# --------------------------------------------------------------------------- Damiao encoding
def to_uint(x, lo, hi, bits):
    """CanPacketEncoder::double_to_uint (clamp, then truncate)."""
    return np.floor((np.clip(x, lo, hi) - lo) / (hi - lo) * ((1 << bits) - 1))


def quant(x, lo, hi, bits):
    return to_uint(x, lo, hi, bits) * (hi - lo) / ((1 << bits) - 1) + lo


def load_gains():
    g = yaml.safe_load(GAINS_YAML.read_text())
    kp = np.array([g[f"joint{i}"]["kp"] for i in range(1, NJ + 1)], float)
    kd = np.array([g[f"joint{i}"]["kd"] for i in range(1, NJ + 1)], float)
    return kp, kd


def load_host_rate(default=50.0):
    try:
        return float(yaml.safe_load(REAL_CONTROLLERS_YAML.read_text())["controller_manager"]["ros__parameters"]["update_rate"])
    except Exception:
        return default


# --------------------------------------------------------------------------- sim parameters
@dataclass
class SimParams:
    host_rate: float = field(default_factory=load_host_rate)
    quantize: bool = True              # Damiao 16/12-bit encoding of feedback and commands
    gravity_comp: bool = True          # hardware g(q) feedforward (on in the real xacro)
    hardware_includes_hand: bool = True  # OpenArm_v10HW kdl_lump_subtree (default true)
    model_mass_error_pct: float = 0.0  # scale the hardware gravity model's link masses
    target_speed: float = 1.0          # rad/s, position-mode target rate limit
    plant_frictionloss: dict = field(default_factory=lambda: {"DM8009": 0.40, "DM4340": 0.60, "DM4310": 0.12})
    plant_damping: dict = field(default_factory=lambda: {"DM8009": 0.05, "DM4340": 0.08, "DM4310": 0.02})
    drag_stiffness: float = 100.0      # MuJoCo mouse perturbation stiffness (vis.map.stiffness)


# --------------------------------------------------------------------------- models
def build_models(pin_base=True, timestep=0.001):
    """Plant (MIT torque actuators on the arm joints) and the hardware's gravity-model copy."""
    orig = mujoco.MjModel.from_xml_path(str(SCENE))
    home_q = {orig.joint(i).name: float(orig.key_qpos[0][orig.jnt_qposadr[i]])
              for i in range(orig.njnt) if orig.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE}
    home_ctrl = {orig.actuator(i).name: float(orig.key_ctrl[0][i]) for i in range(orig.nu)}
    free = next(i for i in range(orig.njnt) if orig.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    base_qpos = orig.key_qpos[0][orig.jnt_qposadr[free]: orig.jnt_qposadr[free] + 7].copy()

    spec = mujoco.MjSpec.from_file(str(SCENE))
    for s in list(spec.sensors):       # 486 lidar rangefinders: ~20x slower, not needed here
        spec.delete(s)
    for p in list(spec.plugins):
        spec.delete(p)
    for k in list(spec.keys):          # qpos size changes when the base is pinned
        spec.delete(k)
    if pin_base:
        body = orig.body(orig.jnt_bodyid[free]).name
        spec.delete(spec.joint(orig.joint(free).name))
        spec.body(body).pos = base_qpos[:3]
        spec.body(body).quat = base_qpos[3:]
    spec.option.timestep = timestep
    for a in spec.actuators:
        if a.name.startswith("openarm_") and "_joint" in a.name and "finger" not in a.name:
            fr = np.array(a.forcerange, float)
            a.set_to_motor()
            a.ctrlrange = fr
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = fr
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    return spec.compile(), spec.compile(), dict(home_q=home_q, home_ctrl=home_ctrl, base_qpos=base_qpos,
                                                pin_base=pin_base)


# --------------------------------------------------------------------------- one arm
class Arm:
    def __init__(self, sim: "FreedriveSim", side: str):
        m = sim.m
        self.side = side
        self.jnames = [f"openarm_{side}_joint{i}" for i in range(1, NJ + 1)]
        jid = [m.joint(n).id for n in self.jnames]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.aid = np.array([m.actuator(n).id for n in self.jnames])
        self.grip_aid = m.actuator(f"openarm_{side}_finger_joint1").id
        self.range = m.jnt_range[jid].copy()
        self.peak = m.actuator_forcerange[self.aid, 1].copy()
        lim = np.array([MOTOR_LIMITS[t] for t in JOINT_MOTORS])
        self.pmax, self.vmax, self.tmax = lim[:, 0], lim[:, 1], lim[:, 2]
        self.home = np.array([sim.info["home_q"][n] for n in self.jnames])
        self.hand_body = m.body(f"openarm_{side}_hand").id
        self.core = Core(sim.kp_cfg, sim.kd_cfg, self.range[:, 0], self.range[:, 1])
        self.reset()

    def reset(self, q=None):
        q = self.home.copy() if q is None else np.array(q, float)
        self.controller = "position"   # active controller: position (JTC) or freedrive
        self.requested = "position"    # what the user asked for (freedrive stays active while ramping out)
        self.exit_target = None        # slider target to apply after leaving freedrive
        self.target = q.copy()
        self.qref = q.copy()
        self.dqref = np.zeros(NJ)
        self.cmd_kp = np.zeros(NJ)
        self.cmd_kd = np.zeros(NJ)
        self.cmd_q = q.copy()
        self.cmd_dq = np.zeros(NJ)
        self.cmd_tff = np.zeros(NJ)    # hardware total feedforward (controller effort + g)
        self.effort = np.zeros(NJ)     # controller's effort command
        self.g = np.zeros(NJ)
        self.tau = np.zeros(NJ)
        self.tau_fb = np.zeros(NJ)
        self.q_fb = q.copy()
        self.dq_fb = np.zeros(NJ)
        self.saturated = np.zeros(NJ, bool)

    @property
    def mode(self):
        """What the GUI shows: position, or freedrive (incl. ramping out before the hand-back)."""
        return self.controller

    @property
    def phase(self):
        return self.core.phase if self.controller == "freedrive" else "POSITION"


# --------------------------------------------------------------------------- simulator
class FreedriveSim:
    def __init__(self, pin_base=True, timestep=0.001, params: SimParams | None = None):
        self.m, self.gm, self.info = build_models(pin_base, timestep)
        self.d = mujoco.MjData(self.m)
        self.gd = mujoco.MjData(self.gm)
        self.p = params or SimParams()
        self.kp_cfg, self.kd_cfg = load_gains()
        self.lock = threading.RLock()
        self.arms = {s: Arm(self, s) for s in SIDES}
        self.load_controller_params()
        self._gm_mass0 = self.gm.body_mass.copy()
        self._gm_inertia0 = self.gm.body_inertia.copy()
        self._gbuf = np.zeros(self.gm.nv)
        self.pert = None               # mujoco.MjvPerturb copied from the viewer (mouse drag)
        self.extra_xfrc = {}           # body id -> 6-vector (tests: scripted "human")
        self.reset()

    # ----------------------------------------------------------------- parameters
    def load_controller_params(self, path=None):
        params = load_controller_params() if path is None else \
            {k: v for k, v in yaml.safe_load(Path(path).read_text())["left_freedrive_controller"]["ros__parameters"].items()
             if k in CORE_SCALARS + CORE_ARRAYS}
        for name, value in params.items():
            self.set_controller_param(name, value)

    def set_controller_param(self, name, value):
        with self.lock:
            for a in self.arms.values():
                a.core.set_param(name, value)

    def controller_param(self, name):
        return self.arms["left"].core.get_param(name)

    def controller_yaml(self):
        """The current freedrive tuning as a ros__parameters block for config/freedrive.yaml."""
        vals = {k: self.controller_param(k) for k in CORE_SCALARS + CORE_ARRAYS}
        out = []
        for k, v in vals.items():
            if isinstance(v, list):
                v = "[" + ", ".join(f"{x:g}" for x in v) + "]"
            elif isinstance(v, bool):
                v = "true" if v else "false"
            else:
                v = f"{v:g}"
            out.append(f"    {k}: {v}")
        return "\n".join(out)

    def apply_params(self):
        """Push plant and gravity-model parameters into the models (after editing self.p)."""
        with self.lock:
            p = self.p
            for a in self.arms.values():
                for j in range(NJ):
                    self.m.dof_frictionloss[a.dadr[j]] = p.plant_frictionloss[JOINT_MOTORS[j]]
                    self.m.dof_damping[a.dadr[j]] = p.plant_damping[JOINT_MOTORS[j]]
            self.m.vis.map.stiffness = p.drag_stiffness
            self.gm.body_mass[:] = self._gm_mass0
            self.gm.body_inertia[:] = self._gm_inertia0
            scale = 1.0 + p.model_mass_error_pct / 100.0
            for s in SIDES:
                for i in range(NJ + 1):
                    b = self.gm.body(f"openarm_{s}_link{i}").id
                    self.gm.body_mass[b] *= scale
                    self.gm.body_inertia[b] *= scale
                for hb in HAND_BODIES:
                    b = self.gm.body(f"openarm_{s}_{hb}").id
                    if not p.hardware_includes_hand:
                        self.gm.body_mass[b] = 0.0
                        self.gm.body_inertia[b] = 0.0

    # ----------------------------------------------------------------- setup
    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.m, self.d)
            for name, val in self.info["home_q"].items():
                self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]] = val
            for i in range(self.m.nu):
                self.d.ctrl[i] = self.info["home_ctrl"].get(self.m.actuator(i).name, 0.0)
            for a in self.arms.values():
                a.reset()
            self.lift_target = self.info["home_ctrl"].get("lift_joint", 0.5)
            self.grip_target = {s: 0.0 for s in SIDES}
            self.next_host_t = 0.0
            self.apply_params()
            mujoco.mj_forward(self.m, self.d)
            self._feedback()
            self._host_tick()

    # ----------------------------------------------------------------- GUI / test API
    def set_mode(self, side, mode):
        """position | freedrive, switched like scripts/freedrive.py."""
        with self.lock:
            a = self.arms[side]
            a.requested = mode
            if mode == "freedrive":
                a.exit_target = None
                if a.controller != "freedrive":    # switch JTC -> freedrive controller (activation)
                    a.core.start(a.q_fb)
                    a.controller = "freedrive"
                a.core.set_enabled(True)           # ~/enable true
            elif a.controller == "freedrive":
                a.core.set_enabled(False)          # ~/enable false; hand-back when POSITION

    def set_target(self, side, j, value, switch_to_position=True):
        with self.lock:
            a = self.arms[side]
            value = float(np.clip(value, *a.range[j]))
            if a.controller == "freedrive":
                if not switch_to_position:
                    return
                if a.exit_target is None:
                    a.exit_target = a.q_fb.copy()
                a.exit_target[j] = value
                self.set_mode(side, "position")
            else:
                a.target[j] = value

    def set_targets(self, side, values, switch_to_position=True):
        for j, v in enumerate(values):
            self.set_target(side, j, v, switch_to_position)

    def teleport(self, side, q=None):
        """Joint override: put the arm at q (default: the targets), position controller holding it."""
        with self.lock:
            a = self.arms[side]
            q = a.target.copy() if q is None else np.clip(np.array(q, float), a.range[:, 0], a.range[:, 1])
            self.d.qpos[a.qadr] = q
            self.d.qvel[a.dadr] = 0.0
            a.controller = a.requested = "position"
            a.exit_target = None
            a.target, a.qref, a.dqref = q.copy(), q.copy(), np.zeros(NJ)
            mujoco.mj_forward(self.m, self.d)
            self._feedback()
            self._host_tick(advance=False)

    def set_gripper(self, side, value):
        with self.lock:
            self.grip_target[side] = float(np.clip(value, 0.0, 0.044))

    def set_lift(self, value):
        with self.lock:
            self.lift_target = float(value)

    # ----------------------------------------------------------------- loop
    def step(self, n=1):
        with self.lock:
            for _ in range(n):
                if self.d.time + 1e-12 >= self.next_host_t:
                    self._feedback()
                    self._host_tick()
                    dt = 1.0 / max(self.p.host_rate, 1.0)
                    self.next_host_t += dt
                    if self.next_host_t < self.d.time:       # host rate changed / reset
                        self.next_host_t = self.d.time + dt
                self._apply_external_forces()
                self._drive()
                mujoco.mj_step(self.m, self.d)

    def _apply_external_forces(self):
        self.d.xfrc_applied[:] = 0.0
        if self.pert is not None and self.pert.active and self.pert.select > 0:
            mujoco.mjv_applyPerturbForce(self.m, self.d, self.pert)
        for b, f in self.extra_xfrc.items():
            self.d.xfrc_applied[b] += f

    def _drive(self):
        d = self.d
        for a in self.arms.values():
            q, dq = d.qpos[a.qadr], d.qvel[a.dadr]
            tau = a.cmd_kp * (a.cmd_q - q) + a.cmd_kd * (a.cmd_dq - dq) + a.cmd_tff
            a.saturated = np.abs(tau) > a.peak
            a.tau = np.clip(tau, -a.peak, a.peak)
            d.ctrl[a.aid] = a.tau
            d.ctrl[a.grip_aid] = self.grip_target[a.side]
        d.ctrl[self.m.actuator("lift_joint").id] = self.lift_target

    def _feedback(self):
        """CAN feedback: 16-bit q, 12-bit dq and tau (tau = the drive's own output)."""
        for a in self.arms.values():
            q, dq, tau = self.d.qpos[a.qadr].copy(), self.d.qvel[a.dadr].copy(), a.tau.copy()
            if self.p.quantize:
                q, dq, tau = (quant(q, -a.pmax, a.pmax, 16), quant(dq, -a.vmax, a.vmax, 12),
                              quant(tau, -a.tmax, a.tmax, 12))
            a.q_fb, a.dq_fb, a.tau_fb = q, dq, tau

    def gravity(self):
        """Hardware g(q) for both arms from the feedback positions, level base (like KDL)."""
        gd = self.gd
        gd.qpos[:] = self.d.qpos
        if not self.info["pin_base"]:
            gd.qpos[0:7] = self.info["base_qpos"]
        for a in self.arms.values():
            gd.qpos[a.qadr] = a.q_fb
        gd.qvel[:] = 0.0
        mujoco.mj_kinematics(self.gm, gd)
        mujoco.mj_comPos(self.gm, gd)
        mujoco.mj_rne(self.gm, gd, 0, self._gbuf)
        return {s: self._gbuf[a.dadr].copy() for s, a in self.arms.items()}

    def _host_tick(self, advance=True):
        p = self.p
        dt = 1.0 / max(p.host_rate, 1.0) if advance else 0.0
        grav = self.gravity()
        for a in self.arms.values():
            if a.controller == "freedrive":
                kp, kd, q_des, dq_des, effort = a.core.update(dt, a.q_fb, a.dq_fb)
                if a.core.phase == "POSITION" and not a.core.enabled:
                    # ramped out: switch freedrive -> joint_trajectory_controller at this pose
                    a.controller = "position"
                    a.target = a.q_fb.copy() if a.exit_target is None else a.exit_target
                    a.exit_target = None
                    a.qref, a.dqref = a.q_fb.copy(), np.zeros(NJ)
            if a.controller == "position":
                step = np.clip(a.target - a.qref, -p.target_speed * dt, p.target_speed * dt)
                a.qref = a.qref + step
                a.dqref = step / dt if dt > 0 else np.zeros(NJ)
                kp, kd, q_des, dq_des, effort = self.kp_cfg, self.kd_cfg, a.qref, a.dqref, np.zeros(NJ)
            # OpenArm_v10HW
            a.effort = effort
            a.g = grav[a.side] if p.gravity_comp else np.zeros(NJ)
            tff = effort + a.g
            kp, kd = np.clip(kp, 0, 500), np.clip(kd, 0, 5)
            if p.quantize:
                kp, kd = quant(kp, 0, 500, 12), quant(kd, 0, 5, 12)
                q_des = quant(q_des, -a.pmax, a.pmax, 16)
                dq_des = quant(dq_des, -a.vmax, a.vmax, 12)
                tff = quant(tff, -a.tmax, a.tmax, 12)
            else:
                tff = np.clip(tff, -a.tmax, a.tmax)
            a.cmd_kp, a.cmd_kd, a.cmd_q, a.cmd_dq, a.cmd_tff = kp, kd, np.array(q_des), np.array(dq_des), tff

    # ----------------------------------------------------------------- telemetry
    def snapshot(self):
        with self.lock:
            out = {"time": self.d.time, "arms": {}}
            for s, a in self.arms.items():
                fd = a.controller == "freedrive"
                out["arms"][s] = dict(
                    mode=a.controller, requested=a.requested, phase=a.phase, s=a.core.blend if fd else 0.0,
                    holding=a.core.holding if fd else False,
                    q=self.d.qpos[a.qadr].copy(), dq=self.d.qvel[a.dadr].copy(), target=a.target.copy(),
                    tau=a.tau.copy(), tau_fb=a.tau_fb.copy(), tff=a.cmd_tff.copy(), effort=a.effort.copy(),
                    g=a.g.copy(), kp=a.cmd_kp.copy(), kd=a.cmd_kd.copy(), saturated=a.saturated.copy())
            f = self.d.xfrc_applied[:, :3]
            nz = np.flatnonzero(np.linalg.norm(f, axis=1) > 1e-9)
            out["drag"] = [(self.m.body(int(b)).name, float(np.linalg.norm(f[b]))) for b in nz]
            return out

