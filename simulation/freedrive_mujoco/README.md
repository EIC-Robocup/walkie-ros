# Freedrive in MuJoCo

Drag Walkie's OpenArms with the mouse under the same freedrive control code as
the real robot. No ROS nodes run: the script calls the C++ control law of
`walkie_freedrive` (`libwalkie_freedrive_core.so`) through ctypes, so build that
package first.

```bash
pixi run build-pkg walkie_freedrive
pixi run python simulation/freedrive_mujoco/freedrive_gui.py
```

| Flag | Meaning |
| --- | --- |
| `--no-hand-gravity` | Hardware gravity model without the hand (the old `kdl_lump_subtree:=false`); the arm sags |
| `--free-base` | Keep the base's free joint (default: pinned) |
| `--timestep` | Physics and drive step, s (default 0.001 = 1 kHz) |
| `--selftest` | Scripted GUI flow with PASS/FAIL (opens windows on your display) |

**Mouse:** double-click a link to select it, then Ctrl + right-drag pulls it,
Ctrl + left-drag twists it.

**Panel:** per arm Position / Freedrive, joint sliders (a slider move switches
that arm to Position), teleport, live state (phase, kp/kd, tau). Tabs edit the
controller parameters (`manipulate/freedrive/config/freedrive.yaml`; **Print as
YAML** prints them), the hardware gravity model, and the plant.

Headless checks:

```bash
pixi run python simulation/freedrive_mujoco/test_freedrive_sim.py
```

## What it models

- Motor: Damiao MIT law at 1 kHz, `kp`/`kd` from
  `description/config/openarm/arm/v10/control_gains.yaml`, torque clamped to
  each motor's limit, gains and commands quantized like the CAN frame.
- Hardware interface: adds gravity `g(q)` (MuJoCo inverse dynamics, with or
  without the hand) to the effort command, like `OpenArm_v10HW`.
- Host: controller update at the `update_rate` of `real_controllers.yaml`
  (50 Hz), reading quantized position, velocity and torque.
- "Position" mode stands in for `joint_trajectory_controller`; switching
  follows `freedrive.py` (ramp out, then hand back at the measured pose).
- Plant friction (`frictionloss`, `damping`) per motor type. These are guesses,
  the same as `friction_coulomb` in the controller config: replace both with
  values measured on the arm.

## Limits

- The motor's torque reading is taken as exactly what it applies (ideal current
  loop). Your push never shows up in it, the same as on the real drive.
- Lidar and camera sensors are removed for speed; the base is pinned.
- No CAN latency or dropped frames.
