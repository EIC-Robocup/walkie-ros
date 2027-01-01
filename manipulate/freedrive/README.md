# walkie_freedrive

Freedrive for Walkie's OpenArms: guide an arm by hand on the real robot, then
hand it back to MoveIt. Full guide: `docs/guides/freedrive.md`.

```bash
pixi run build-pkg openarm_hardware walkie_freedrive
# robot up (real_omnibot.launch.py), arm moved to a start pose with MoveIt
pixi run ros2 run walkie_freedrive freedrive.py                # both arms
pixi run ros2 run walkie_freedrive freedrive.py --arms left    # or right
pixi run ros2 run walkie_freedrive freedrive.py --restore      # after a crashed run
```

`real_omnibot.launch.py` also runs freedrive as a robot state and soft stop
(`launch/freedrive_state.launch.py`: joystick circle, `/freedrive/set`, `/freedrive/state`).

Ctrl+C ends freedrive: the arm holds its pose on
`<side>_joint_trajectory_controller` until MoveIt sends the next motion.

## Testing-day reminders

> [!WARNING]
> **Friction is not tuned.** `friction_coulomb` and `friction_viscous` in
> `config/freedrive.yaml` are guesses (0.4 / 0.6 / 0.12 N·m for DM8009 /
> DM4340 / DM4310), and only `friction_alpha: 0.3` of them is applied.
> - Hold the arm the first time freedrive turns on.
> - If a joint drifts or creeps on its own, Ctrl+C and lower `friction_alpha`
>   (live: `ros2 param set /<side>_freedrive_controller friction_alpha 0.2`).
> - Measure the real friction per joint (slow sweeps in both directions) and
>   replace the guesses here and in the sim's plant values.

> [!WARNING]
> **Gravity below link 7 (hand, fingers).** KDL's chain ends at `link7`, so
> the hand (0.265 kg) and fingers (2 × 0.036 kg) were missing from gravity
> compensation (about 2.5 N·m at J2 with the arm stretched out). This branch
> adds them (`kdl_lump_subtree`, default `true`).
> - Check the startup log for `added 0.337051 kg below openarm_<side>_link7`
>   on each arm. If it isn't there, J2 will sag in freedrive.
> - The hand's mass and centre are fitted to one joint: right J7 needed
>   0.68 N·m with link 7 horizontal (friction ±0.11 N·m), the old 0.35 kg at
>   z = 0.03 m gave 0.86 and the hand rose. J1 to J6 are not identified.
> - Still not in the model: the wrist camera and its bracket
>   (`wristcam_bracket` has no inertial), cables. Expect a small sag at J2/J4
>   until they get a mass in the URDF.
> - If the arm sags with the hold off, compare `/joint_states` effort at a few
>   still poses with the model's g(q) before blaming friction.

> [!WARNING]
> **The gripper is not tuned on the robot.** Its friction is unknown and adds to
> `move_torque` and to the force that opens a grip. Not in the MuJoCo simulation.

> [!WARNING]
> **Weighing a held object read low on the robot.** `payload_scale` (right 1.5, left 1.67 untested)
> corrects that; the cause is not identified. Check it with a light and a heavy known
> mass: an error that stays the same in kg is friction, not scale.

## Files

| Path | Contents |
| --- | --- |
| `src/freedrive_core.cpp` | Control law, no ROS (also used by `simulation/freedrive_mujoco`) |
| `src/freedrive_core_c.cpp` | C API of the core for ctypes |
| `src/gripper_core.cpp` | Control law of the gripper, no ROS |
| `src/gripper_freedrive_controller.cpp` | ros2_control controller `walkie_freedrive/GripperFreedriveController` (`~/state`) |
| `src/freedrive_controller.cpp` | ros2_control controller `walkie_freedrive/FreedriveController` (`~/enable`, `~/heartbeat`, `~/state`) |
| `walkie_freedrive/session.py` | `FreedriveSession`: checks arms, stops motion, switches controllers (for the script and the joystick later) |
| `walkie_freedrive/payload.py` | Weighs a held object from the joint torques, no ROS |
| `scripts/freedrive.py` | Command-line script; with `--joy`, the freedrive state node |
| `launch/freedrive_state.launch.py` | Starts the state node (included by `real_omnibot.launch.py`) |
| `config/freedrive.yaml` | `<side>_freedrive_controller`, `<side>_gripper_freedrive_controller` |
| `test/test_freedrive_core.cpp`, `test/test_gripper_core.cpp` | gtests of the control laws (the gripper against a small simulated plant) |
| `test/test_payload.py` | pytest of the weighing |
| `test/flow/` | Script flow on mock ros2_control (see below) |

Needs `openarm_hardware` with the `kp`/`kd` command interfaces (same branch).

```bash
pixi run test --packages-select walkie_freedrive
pixi run env RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  python manipulate/freedrive/test/flow/test_flow.py     # test_stop.py: the joystick stop for lift and base
```
