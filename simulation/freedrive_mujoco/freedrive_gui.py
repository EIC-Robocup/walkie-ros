#!/usr/bin/env python3
"""Walkie OpenArm freedrive in MuJoCo: viewer + Tk control/debug panel.

The freedrive arm runs walkie_freedrive's C++ controller core (build it first:
`pixi run build-pkg walkie_freedrive`). Run from the repo root:
    pixi run python simulation/freedrive_mujoco/freedrive_gui.py [--free-base] [--selftest]

Drag the arm in the MuJoCo window: double-click a link to select it, then Ctrl + right-drag
pulls it (force), Ctrl + left-drag twists it (torque).
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from freedrive_sim import FREEDRIVE_YAML, JOINT_MOTORS, MOTOR_GROUPS, NJ, SIDES, FreedriveSim  # noqa: E402

FRAME_DT = 1.0 / 60.0


# =========================================================================== sim thread
class SimRunner(threading.Thread):
    """Steps the plant in real time and syncs the passive viewer (incl. mouse perturbation)."""

    def __init__(self, sim: FreedriveSim, viewer):
        super().__init__(daemon=True)
        self.sim, self.viewer = sim, viewer
        self.paused = False
        self.stop_flag = threading.Event()
        self.rtf = 0.0
        self._pert = mujoco.MjvPerturb()
        sim.pert = self._pert

    def run(self):
        sim, v = self.sim, self.viewer
        n = max(1, int(round(FRAME_DT / sim.m.opt.timestep)))
        t_wall0, t_sim0 = time.perf_counter(), sim.d.time
        while not self.stop_flag.is_set() and v.is_running():
            frame_start = time.perf_counter()
            # copy the viewer's live mouse perturbation (select, refselpos, localmass, ...)
            with v.lock():
                vp = v.perturb
                p = self._pert
                p.select, p.active, p.active2 = vp.select, vp.active, vp.active2
                p.localmass, p.scale = vp.localmass, vp.scale
                p.refpos[:], p.refquat[:], p.refselpos[:], p.localpos[:] = vp.refpos, vp.refquat, vp.refselpos, vp.localpos
                p.flexselect, p.skinselect = vp.flexselect, vp.skinselect
            if not self.paused:
                sim.step(n)
            else:
                with sim.lock:
                    sim._apply_external_forces()   # still show the drag arrow while paused
            v.sync()
            now = time.perf_counter()
            if now - t_wall0 > 1.0:
                self.rtf = (sim.d.time - t_sim0) / (now - t_wall0)
                t_wall0, t_sim0 = now, sim.d.time
            sleep = FRAME_DT - (time.perf_counter() - frame_start)
            if sleep > 0:
                time.sleep(sleep)


# =========================================================================== GUI
class App:
    COLS = ("q °", "dq °/s", "τ drive", "g(q)", "τ ctrl", "τ_fb−τ_ff", "kp", "kd")

    def __init__(self, root: tk.Tk, sim: FreedriveSim, runner: SimRunner):
        self.root, self.sim, self.runner = root, sim, runner
        self._quiet = False           # True while we set widget vars programmatically
        root.title("Walkie freedrive (MuJoCo) - MIT control debug")
        self.mode_var = {s: tk.StringVar(value="position") for s in SIDES}
        self.target_var = {s: [tk.DoubleVar() for _ in range(NJ)] for s in SIDES}
        self.cells = {s: [[tk.StringVar(value="") for _ in self.COLS] for _ in range(NJ)] for s in SIDES}
        self.status_var = {s: tk.StringVar() for s in SIDES}
        self.grip_var = {s: tk.DoubleVar(value=0.0) for s in SIDES}
        self.top_var = tk.StringVar()
        self.param_vars = []          # (var, setter)
        self._build()
        self.sync_targets("left")
        self.sync_targets("right")
        root.after(100, self._tick)

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = self.root
        top = ttk.Frame(root, padding=4)
        top.pack(fill="x")
        self.pause_btn = ttk.Button(top, text="Pause", command=self.toggle_pause)
        self.pause_btn.pack(side="left")
        ttk.Button(top, text="Reset to home", command=self.reset).pack(side="left", padx=4)
        ttk.Label(top, textvariable=self.top_var, font=("TkFixedFont", 9)).pack(side="left", padx=8)
        ttk.Label(root, padding=(6, 0), foreground="#555",
                  text="Viewer: double-click a link to select it, Ctrl+Right-drag = pull (force), "
                       "Ctrl+Left-drag = twist. Moving a slider while in Freedrive ends freedrive "
                       "(ramp out, then the arm goes to the slider target).").pack(fill="x")

        arms = ttk.Frame(root, padding=4)
        arms.pack(fill="x")
        for col, side in enumerate(SIDES):
            self._build_arm(arms, side).grid(row=0, column=col, sticky="nsew", padx=3)

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=4, pady=4)
        nb.add(self._build_freedrive_tab(nb), text="Freedrive controller (freedrive.yaml)")
        nb.add(self._build_driver_tab(nb), text="Hardware / gravity model")
        nb.add(self._build_plant_tab(nb), text="Plant (simulated hardware)")

    def _build_arm(self, parent, side):
        f = ttk.LabelFrame(parent, text=f"{side} arm", padding=4)
        mf = ttk.Frame(f)
        mf.grid(row=0, column=0, columnspan=4 + len(self.COLS), sticky="w")
        for mode, label in (("position", "Position (trajectory controller)"), ("freedrive", "Freedrive")):
            ttk.Radiobutton(mf, text=label, value=mode, variable=self.mode_var[side],
                            command=lambda s=side: self.on_mode(s)).pack(side="left")
        ttk.Label(mf, textvariable=self.status_var[side], foreground="#06c").pack(side="left", padx=8)

        hdr = ["", "target °", ""] + list(self.COLS)
        for c, h in enumerate(hdr):
            ttk.Label(f, text=h, font=("TkDefaultFont", 8, "bold")).grid(row=1, column=c, padx=2)
        arm = self.sim.arms[side]
        for j in range(NJ):
            lo, hi = np.degrees(arm.range[j])
            ttk.Label(f, text=f"J{j + 1} {JOINT_MOTORS[j][2:]}").grid(row=2 + j, column=0, sticky="w")
            var = self.target_var[side][j]
            tk.Scale(f, variable=var, from_=lo, to=hi, resolution=0.5, orient="horizontal",
                     length=170, showvalue=False).grid(row=2 + j, column=1)
            ttk.Spinbox(f, textvariable=var, from_=lo, to=hi, increment=1.0, width=7,
                        format="%.1f").grid(row=2 + j, column=2)
            var.trace_add("write", lambda *_a, s=side, jj=j: self.on_target(s, jj))
            for c in range(len(self.COLS)):
                ttk.Label(f, textvariable=self.cells[side][j][c], width=8, anchor="e",
                          font=("TkFixedFont", 9)).grid(row=2 + j, column=3 + c)
        r = 2 + NJ
        ttk.Label(f, text="gripper m").grid(row=r, column=0, sticky="w")
        tk.Scale(f, variable=self.grip_var[side], from_=0.0, to=0.044, resolution=0.001, orient="horizontal",
                 length=170, showvalue=True, command=lambda v, s=side: self.sim.set_gripper(s, float(v))
                 ).grid(row=r, column=1, columnspan=2, sticky="w")
        bf = ttk.Frame(f)
        bf.grid(row=r + 1, column=0, columnspan=4 + len(self.COLS), sticky="w", pady=(4, 0))
        ttk.Button(bf, text="Targets ← current", command=lambda s=side: self.sync_targets(s)).pack(side="left")
        ttk.Button(bf, text="Teleport to targets (override)", command=lambda s=side: self.teleport(s)).pack(side="left", padx=4)
        ttk.Button(bf, text="Targets → home", command=lambda s=side: self.home_targets(s)).pack(side="left")
        return f

    def _param(self, parent, row, label, get, set_, kind="float", lo=0.0, hi=1.0, inc=0.01, col=0):
        if kind == "bool":
            var = tk.BooleanVar(value=get())
            ttk.Checkbutton(parent, text=label, variable=var).grid(row=row, column=col, columnspan=2, sticky="w")
        else:
            var = tk.DoubleVar(value=get())
            ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 4))
            ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=inc, width=8).grid(row=row, column=col + 1, sticky="w")

        def on_write(*_):
            try:
                v = var.get()
            except (tk.TclError, ValueError):
                return  # half-typed number
            with self.sim.lock:
                set_(v)
                self.sim.apply_params()
        var.trace_add("write", on_write)
        self.param_vars.append((var, get))
        return var

    def _build_freedrive_tab(self, nb):
        sim = self.sim
        f = ttk.Frame(nb, padding=6)
        rows = [
            ("ramp time s (gain crossfade)", "ramp_time", 0, 5, 0.1),
            ("friction comp α", "friction_alpha", 0, 1.5, 0.05),
            ("friction tanh ε rad/s", "friction_eps", 0.001, 1, 0.01),
            ("hold kp = frac × config kp", "hold_kp_frac", 0, 1, 0.01),
            ("hold: v_idle rad/s", "hold_v_idle", 0, 1, 0.01),
            ("hold: t_idle s", "hold_t_idle", 0, 5, 0.05),
            ("hold: release Δq rad", "hold_release_delta", 0, 1, 0.01),
            ("hold: release speed rad/s", "hold_v_release", 0, 5, 0.05),
            ("hold: fade-in s", "hold_ramp", 0.01, 2, 0.05),
            ("wall margin rad", "wall_margin", 0, 0.5, 0.01),
            ("wall k = frac × config kp", "wall_k_frac", 0, 2, 0.05),
        ]
        self._param(f, 0, "idle hold enabled", lambda: sim.controller_param("hold_enabled"),
                    lambda v: sim.set_controller_param("hold_enabled", 1.0 if v else 0.0), "bool")
        for i, (label, name, lo, hi, inc) in enumerate(rows):
            r, c = 1 + i % 6, (i // 6) * 2
            self._param(f, r, label, lambda n=name: sim.controller_param(n),
                        lambda v, n=name: sim.set_controller_param(n, float(v)), lo=lo, hi=hi, inc=inc, col=c)
        for k, (name, label) in enumerate((("kd_free", "freedrive kd N·m·s/rad"),
                                           ("friction_coulomb", "friction estimate Coulomb N·m"),
                                           ("friction_viscous", "friction estimate viscous N·m·s/rad"))):
            ttk.Label(f, text=label + " (J1..J7):").grid(row=8 + 2 * k, column=0, columnspan=4, sticky="w", pady=(6, 0))
            kf = ttk.Frame(f)
            kf.grid(row=9 + 2 * k, column=0, columnspan=6, sticky="w")
            for j in range(NJ):
                def setter(v, n=name, jj=j):
                    arr = sim.controller_param(n)
                    arr[jj] = float(v)
                    sim.set_controller_param(n, arr)
                self._param(kf, 0, f"J{j + 1}", lambda n=name, jj=j: sim.controller_param(n)[jj], setter,
                            lo=0, hi=5, inc=0.01, col=2 * j)
        bf = ttk.Frame(f)
        bf.grid(row=14, column=0, columnspan=6, sticky="w", pady=(8, 0))
        ttk.Button(bf, text="Print as YAML", command=self.print_yaml).pack(side="left")
        ttk.Button(bf, text="Reload freedrive.yaml", command=self.reload_yaml).pack(side="left", padx=4)
        return f

    def _build_driver_tab(self, nb):
        p = self.sim.p
        f = ttk.Frame(nb, padding=6)
        self._param(f, 0, "gravity compensation g(q) (real xacro: on)", lambda: p.gravity_comp,
                    lambda v: setattr(p, "gravity_comp", bool(v)), "bool")
        self._param(f, 1, "gravity model includes hand + fingers (OpenArm_v10HW kdl_lump_subtree, default on)",
                    lambda: p.hardware_includes_hand, lambda v: setattr(p, "hardware_includes_hand", bool(v)), "bool")
        self._param(f, 2, "Damiao 16/12-bit quantization of feedback and commands", lambda: p.quantize,
                    lambda v: setattr(p, "quantize", bool(v)), "bool")
        self._param(f, 3, "gravity model mass error %", lambda: p.model_mass_error_pct,
                    lambda v: setattr(p, "model_mass_error_pct", float(v)), lo=-50, hi=50, inc=1)
        self._param(f, 4, "host rate Hz (real_controllers.yaml)", lambda: p.host_rate,
                    lambda v: setattr(p, "host_rate", max(1.0, float(v))), lo=1, hi=1000, inc=10)
        self._param(f, 5, "position target max speed rad/s", lambda: p.target_speed,
                    lambda v: setattr(p, "target_speed", float(v)), lo=0.05, hi=10, inc=0.1)
        lift_lo, lift_hi = self.sim.m.jnt_range[self.sim.m.joint("lift_joint").id]
        self.lift_var = tk.DoubleVar(value=self.sim.lift_target)
        ttk.Label(f, text="lift height m").grid(row=6, column=0, sticky="w")
        tk.Scale(f, variable=self.lift_var, from_=lift_lo, to=lift_hi, resolution=0.01, orient="horizontal",
                 length=200, command=lambda v: self.sim.set_lift(float(v))).grid(row=6, column=1, sticky="w")
        kp, kd = self.sim.kp_cfg, self.sim.kd_cfg
        ttk.Label(f, foreground="#555", text="config gains (control_gains.yaml)  kp: " + " ".join(f"{x:g}" for x in kp)
                  + "   kd: " + " ".join(f"{x:g}" for x in kd)).grid(row=7, column=0, columnspan=3, sticky="w", pady=(6, 0))
        return f

    def _build_plant_tab(self, nb):
        p = self.sim.p
        f = ttk.Frame(nb, padding=6)
        ttk.Label(f, foreground="#555", text="Simulated hardware, guessed values (not identified). The controller's own "
                  "estimate is on the Freedrive controller tab.").grid(row=0, column=0, columnspan=6, sticky="w")
        for i, grp in enumerate(MOTOR_GROUPS):
            ttk.Label(f, text=grp, font=("TkDefaultFont", 9, "bold")).grid(row=1, column=2 * i, sticky="w", pady=(4, 0))
            self._param(f, 2, "Coulomb N·m", lambda g=grp: p.plant_frictionloss[g],
                        lambda v, g=grp: p.plant_frictionloss.__setitem__(g, float(v)), lo=0, hi=5, inc=0.05, col=2 * i)
            self._param(f, 3, "viscous N·m·s/rad", lambda g=grp: p.plant_damping[g],
                        lambda v, g=grp: p.plant_damping.__setitem__(g, float(v)), lo=0, hi=5, inc=0.01, col=2 * i)
        self._param(f, 4, "mouse drag stiffness", lambda: p.drag_stiffness,
                    lambda v: setattr(p, "drag_stiffness", float(v)), lo=1, hi=2000, inc=10)
        return f

    # ------------------------------------------------------------------ actions
    def on_mode(self, side):
        self.sim.set_mode(side, self.mode_var[side].get())

    def print_yaml(self):
        print("# freedrive tuning (paste into manipulate/freedrive/config/freedrive.yaml, both controllers)")
        print(self.sim.controller_yaml(), flush=True)

    def reload_yaml(self):
        self.sim.load_controller_params()
        self._quiet = True
        try:
            for var, get in self.param_vars:
                var.set(get())
        finally:
            self._quiet = False

    def on_target(self, side, j):
        if self._quiet:
            return
        try:
            deg = self.target_var[side][j].get()
        except (tk.TclError, ValueError):
            return
        was_free = self.sim.arms[side].requested == "freedrive"
        self.sim.set_target(side, j, np.radians(deg))
        if was_free:
            self._set_quiet(self.mode_var[side], "position")

    def _set_quiet(self, var, value):
        self._quiet = True
        try:
            var.set(value)
        finally:
            self._quiet = False

    def sync_targets(self, side):
        with self.sim.lock:
            a = self.sim.arms[side]
            q = self.sim.d.qpos[a.qadr].copy()
            if a.controller == "position":
                self.sim.set_targets(side, q)
        for j in range(NJ):
            self._set_quiet(self.target_var[side][j], round(float(np.degrees(q[j])), 1))

    def home_targets(self, side):
        a = self.sim.arms[side]
        self.sim.set_targets(side, a.home)
        self.mode_var[side].set("position")
        for j in range(NJ):
            self._set_quiet(self.target_var[side][j], round(float(np.degrees(a.home[j])), 1))

    def teleport(self, side):
        q = []
        for j in range(NJ):
            try:
                q.append(np.radians(self.target_var[side][j].get()))
            except (tk.TclError, ValueError):
                q.append(self.sim.arms[side].target[j])
        self.sim.set_targets(side, q, switch_to_position=False)
        self.sim.teleport(side)

    def toggle_pause(self):
        self.runner.paused = not self.runner.paused
        self.pause_btn.config(text="Resume" if self.runner.paused else "Pause")

    def reset(self):
        self.sim.reset()
        for s in SIDES:
            self.mode_var[s].set("position")
            self.grip_var[s].set(0.0)
            self.sync_targets(s)
        self.lift_var.set(self.sim.lift_target)

    # ------------------------------------------------------------------ periodic refresh
    def _tick(self):
        snap = self.sim.snapshot()
        drag = ", ".join(f"{n.replace('openarm_', '')} {f:.1f} N" for n, f in snap["drag"]) or "none"
        self.top_var.set(f"t={snap['time']:7.2f}s  RTF={self.runner.rtf:4.2f}  host={self.sim.p.host_rate:g}Hz  "
                         f"drag: {drag}")
        for s in SIDES:
            a = snap["arms"][s]
            names = {"POSITION": "trajectory controller, tracking target", "RAMP_IN": "ramping in",
                     "FREE": "FREE", "HOLD": "HOLD (latched)", "RAMP_OUT": "ramping out"}
            st = names[a["phase"]]
            if a["phase"] in ("RAMP_IN", "RAMP_OUT"):
                st += f" {a['s'] * 100:.0f}%"
            if a["saturated"].any():
                st += "  SATURATED J" + ",".join(str(j + 1) for j in np.flatnonzero(a["saturated"]))
            self.status_var[s].set(st)
            if self.mode_var[s].get() != a["requested"]:
                self._set_quiet(self.mode_var[s], a["requested"])
            for j in range(NJ):
                vals = (np.degrees(a["q"][j]), np.degrees(a["dq"][j]), a["tau"][j], a["g"][j], a["effort"][j],
                        a["tau_fb"][j] - a["tff"][j], a["kp"][j], a["kd"][j])
                fmts = ("{:7.1f}", "{:7.1f}", "{:6.2f}", "{:6.2f}", "{:6.2f}", "{:6.2f}", "{:6.1f}", "{:5.2f}")
                for c, (fm, v) in enumerate(zip(fmts, vals)):
                    self.cells[s][j][c].set(fm.format(v))
                if a["requested"] == "freedrive":   # sliders follow the arm in freedrive
                    self._set_quiet(self.target_var[s][j], round(float(np.degrees(a["q"][j])), 1))
        if not self.runner.is_alive():
            self.root.quit()
            return
        self.root.after(100, self._tick)


# =========================================================================== self test
def selftest(app: App, viewer, report):
    """Scripted user flow through the GUI callbacks and the viewer's own perturbation struct."""
    sim = app.sim
    results = []

    def check(name, ok, info=""):
        results.append((name, bool(ok), info))

    def wait(sec):
        end = time.time() + sec
        while time.time() < end:
            app.root.update()
            time.sleep(0.01)

    left = sim.arms["left"]
    hand = left.hand_body
    wait(1.0)
    check("viewer + sim thread running", app.runner.is_alive() and viewer.is_running())
    # 1 slider move in position mode -> arm tracks
    app.target_var["left"][1].set(-60.0)
    wait(3.0)
    q = np.degrees(sim.snapshot()["arms"]["left"]["q"][1])
    check("position slider J2 -> -60°", abs(q + 60) < 1.0, f"q={q:.2f}°")
    # 2 freedrive via radio, then drag with the viewer's perturbation (like Ctrl+Right-drag)
    app.mode_var["left"].set("freedrive"); app.on_mode("left")
    wait(1.5)
    snap = sim.snapshot()["arms"]["left"]
    check("freedrive entered, idle hold latched", snap["mode"] == "freedrive" and snap["holding"], f"s={snap['s']:.2f}")
    q0 = sim.snapshot()["arms"]["left"]["q"].copy()
    with viewer.lock():
        mujoco.mj_forward(sim.m, sim.d)
        vp = viewer.perturb
        vp.select = hand
        vp.localpos[:] = 0
        vp.localmass = float(sim.m.body_subtreemass[hand])
        vp.refselpos[:] = sim.d.xpos[hand] + np.array([0.0, 0.25, 0.15])
        vp.refpos[:] = vp.refselpos
        vp.active = int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
    wait(0.5)
    dragged = sim.snapshot()["drag"]
    check("viewer drag reaches physics (xfrc_applied)", len(dragged) > 0, str(dragged))
    wait(1.0)
    q1 = sim.snapshot()["arms"]["left"]["q"].copy()
    moved = np.degrees(np.max(np.abs(q1 - q0)))
    check("arm follows drag in freedrive", moved > 5.0, f"max |Δq|={moved:.1f}°")
    with viewer.lock():
        viewer.perturb.active = 0
        viewer.perturb.select = 0
    wait(2.0)
    snap = sim.snapshot()["arms"]["left"]
    qa = snap["q"].copy()
    wait(1.0)
    drift = np.degrees(np.max(np.abs(sim.snapshot()["arms"]["left"]["q"] - qa)))
    check("after release: settles and holds", snap["holding"] and drift < 0.5, f"holding={snap['holding']} drift 1s={drift:.2f}°")
    # 3 Position radio: ramps out, hands back to the trajectory controller at the current pose
    qa = sim.snapshot()["arms"]["left"]["q"].copy()
    app.mode_var["left"].set("position"); app.on_mode("left")
    wait(0.2)
    ph = sim.snapshot()["arms"]["left"]["phase"]
    wait(1.0)
    snap = sim.snapshot()["arms"]["left"]
    jump = np.degrees(np.max(np.abs(snap["q"] - qa)))
    check("Position radio: ramp out, hand-back, no jump", ph == "RAMP_OUT" and snap["mode"] == "position" and jump < 0.5,
          f"phase after 0.2 s {ph}, |Δq| {jump:.2f}°")
    # 4 slider while in freedrive -> ends freedrive, then tracks the slider
    app.mode_var["left"].set("freedrive"); app.on_mode("left")
    wait(1.5)
    app.target_var["left"][3].set(60.0)
    wait(0.1)
    check("slider in freedrive selects Position", app.mode_var["left"].get() == "position")
    wait(3.0)
    snap = sim.snapshot()["arms"]["left"]
    check("slider in freedrive switches to position", snap["mode"] == "position" and app.mode_var["left"].get() == "position")
    check("J4 tracks 60°", abs(np.degrees(snap["q"][3]) - 60) < 1.0, f"q={np.degrees(snap['q'][3]):.2f}°")
    # 5 teleport override on the right arm
    for j, v in enumerate([10, 40, 0, 30, 0, 0, 0]):
        app.target_var["right"][j].set(v)
    app.teleport("right")
    wait(0.05)
    qr = np.degrees(sim.snapshot()["arms"]["right"]["q"])
    check("teleport override (right)", np.max(np.abs(qr - [10, 40, 0, 30, 0, 0, 0])) < 1.0, np.array2string(qr, precision=1))
    # 6 right arm freedrive from the teleported pose holds
    app.mode_var["right"].set("freedrive"); app.on_mode("right")
    wait(1.5)
    qr0 = sim.snapshot()["arms"]["right"]["q"].copy()
    wait(1.5)
    snap = sim.snapshot()["arms"]["right"]
    drift = np.degrees(np.max(np.abs(snap["q"] - qr0)))
    check("right arm freedrive holds", snap["holding"] and drift < 0.5, f"drift 1.5s={drift:.2f}°")
    # 7 reset button
    app.reset()
    wait(0.5)
    snap = sim.snapshot()["arms"]["left"]
    check("reset -> home, position mode", snap["mode"] == "position" and np.max(np.abs(snap["q"] - left.home)) < 0.02)
    report(results)


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--free-base", action="store_true", help="keep the base's free joint (default: base pinned)")
    ap.add_argument("--timestep", type=float, default=0.001, help="physics/drive step, s (default 1 kHz)")
    ap.add_argument("--no-hand-gravity", action="store_true",
                    help="hardware gravity model without the hand (OpenArm_v10HW kdl_lump_subtree:=false)")
    ap.add_argument("--selftest", action="store_true", help="run a scripted GUI flow, print PASS/FAIL, exit")
    args = ap.parse_args()

    if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ.pop("WAYLAND_DISPLAY")   # same as the bringup launch: GLFW on X11

    sim = FreedriveSim(pin_base=not args.free_base, timestep=args.timestep)
    if args.no_hand_gravity and not args.selftest:
        sim.p.hardware_includes_hand = False
        sim.apply_params()
    viewer = mujoco.viewer.launch_passive(sim.m, sim.d, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.lookat[:] = [0.25, 0.0, 1.0]
        viewer.cam.distance = 2.4
        viewer.cam.azimuth = 160
        viewer.cam.elevation = -15
    runner = SimRunner(sim, viewer)
    root = tk.Tk()
    app = App(root, sim, runner)
    runner.start()

    exit_code = 0
    if args.selftest:
        def report(results):
            nonlocal exit_code
            for name, ok, info in results:
                print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")
            exit_code = 0 if all(ok for _, ok, _ in results) else 1
            root.quit()
        root.after(200, lambda: selftest(app, viewer, report))
    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.mainloop()
    runner.stop_flag.set()
    runner.join(timeout=2.0)
    try:
        root.destroy()
    except tk.TclError:
        pass
    viewer.close()
    time.sleep(0.2)
    sys.stdout.flush()
    os._exit(exit_code)   # skip GLFW teardown in the viewer thread (it can segfault at exit)


if __name__ == "__main__":
    main()
