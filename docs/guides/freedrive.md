# Freedrive

Guide Walkie's OpenArms by hand. In freedrive the arm carries its own weight
(gravity compensation), is lightly damped, and holds still when you let go.
When you stop freedrive, the arm keeps the pose you left it in until MoveIt
(for example through the commander) sends the next motion.

Freedrive runs as a ros2_control controller (`walkie_freedrive/FreedriveController`,
package `manipulate/freedrive`). Tune it first in the
[MuJoCo simulation](#try-it-in-mujoco), which runs the same control code.

## Run it on the real robot

1. Start the robot as usual: Zenoh router, lift, `real_omnibot.launch.py`, and
   MoveIt if you want it (see [Real Robot](real-robot.md)).
2. Move the arm to a start pose with MoveIt or the commander.
3. Hold the arm, then start freedrive:

    ```bash
    pixi run ros2 run walkie_freedrive freedrive.py                 # both arms
    pixi run ros2 run walkie_freedrive freedrive.py --arms right    # or left
    ```

    The script lists each arm as `ready` or `SKIP`, then asks you to press
    Enter (`-y` skips the question).

4. Guide the arm. The status line shows `FREE` while it moves and `HOLD` once
   it has stopped (a soft spring latches until you push it again).
5. Press **Ctrl+C**. The arm ramps back to its position gains where it is, and
   its `<side>_joint_trajectory_controller` holds that pose. MoveIt can command
   the arm again.

!!! warning "Starting freedrive stops other arm motion"
    It stops MoveIt's current execution (both arms and the lift) and cancels
    the goals of the commander, MonoPi's whole-body executor and hybrid
    planning. Then it swaps the selected arm's trajectory controller for its
    freedrive controller. While freedrive is on, MoveIt cannot move that arm.

!!! warning "Support the arm when freedrive starts"
    The friction values in `config/freedrive.yaml` are guesses, not
    identified on the robot. If the arm drifts on its own, stop with Ctrl+C
    and lower `friction_alpha`.

If the script is killed (terminal closed, `kill -9`), the controller notices
that the heartbeat stopped after `heartbeat_timeout` (1 s) and holds the arm.
Hand it back to the trajectory controller with:

```bash
pixi run ros2 run walkie_freedrive freedrive.py --restore
```

## Freedrive as a robot state and soft stop { #start-and-stop-it-with-the-joystick }

`real_omnibot.launch.py` starts a node that holds freedrive as an on/off state of
the robot (`use_freedrive:=false` leaves it out). Switching it on stops the robot,
then frees the arms.

| Action | How |
| --- | --- |
| Toggle | **Circle** (B on Xbox), with the joystick launch running |
| Button | **Freedrive** panel in the RViz that `real_omnibot.launch.py` opens |
| Switch on / off | `pixi run ros2 service call /freedrive/set std_srvs/srv/SetBool "{data: true}"` (or `false`) |
| Read the state | `/freedrive/state` (`std_msgs/String`, latched) |

| State | Meaning |
| --- | --- |
| `OFF` | Normal operation |
| `STARTING` | Robot stopped, weighing and switching controllers. Do not touch the arms |
| `FREEDRIVE` | Arms can be guided by hand, base blocked |
| `STOPPED` | Robot stopped and base blocked, but the arms are **not** free (no usable arm, or a fault). Switch off to release |

When the arms enter freedrive, the robot's default speaker plays
`manipulate/freedrive/sounds/helios_weii.mp3` (launch argument `sound:=` picks another file,
empty for none). It does not play when the state ends up `STOPPED`.

What switching on does, and holds until you switch off:

- Cancels every motion and running plan (MoveIt, MonoPi, the commander, Nav2) and stops the lift.
  Goals and lift commands sent later are stopped too; a lift command can move it briefly first.
- Brakes the base at 2 m/s² and **keeps it stopped**, also for the sticks. It is free again 1 s
  after switching off, once the sticks are released.
- Both arms stop, even if freedrive cannot start.

Switching off leaves the arms holding their pose. Nothing that was cancelled resumes.

- Keep your hands off the arm for about 2 s after switching on: a held object is weighed first.
- Switching off with an object in the gripper keeps the grip. Pull the fingers open, and
  the gripper goes back to MoveIt by itself after 1 s.
- Pressing twice quickly stops the arms and leaves them holding, without freedrive.
- The X button (cross) is unchanged: it only cancels Nav2 navigation.
- If the joystick disconnects while freedrive is on, it stays on. Switch it off with the service.

To pick other arms or another button, or to run it without the bringup:

```bash
pixi run ros2 launch walkie_freedrive freedrive_state.launch.py arms:=right joy_button:=1
```

Only one copy can run. The commands in [Run it on the real robot](#run-it-on-the-real-robot)
still work while the state is `OFF`; do not switch the state on while one of them runs.

!!! danger "Not a replacement for the emergency stop"
    The soft stop works only while the computer, Zenoh, this node and `ros2_control_node`
    all run (the joystick too, for the button). It does not cut motor power, and it cannot
    stop the lift while it homes. If the node dies, the base is unblocked after 0.5 s.
    Keep someone at the power switch.

## The gripper

The gripper joins in by default (`--no-gripper` leaves it to MoveIt). It works like
a clutch and is stiffer to move than the arm:

- **Empty:** push the fingers where you want them; they stay there.
- **Already holding an object:** it keeps squeezing with the torque it used when
  freedrive started. Stiffness and damping scale with that torque.
- **Closing the fingers onto an object:** let go, and it searches up to 3 mm
  further, then squeezes with `grip_torque`.
- **Letting go:** pull the fingers open harder than `break_ratio` times the
  squeeze, by more than 3 mm.

If the gripper still holds an object at Ctrl+C, or if the script dies, **it keeps
holding** and MoveIt cannot command it. Pull it open, then run
`freedrive.py --restore`. `--restore` with an object in the hand loosens the grip
for a moment.

!!! warning "What still drops the object"
    Stopping `real_omnibot.launch.py` or losing motor power.

Tune it while it runs (torques at the gripper motor; 1 N·m is about 24 N shared by
the two fingers, before the gripper's own friction):

```bash
pixi run ros2 param set /right_gripper_freedrive_controller grip_scale 1.5
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `move_torque` | 0.5 N·m | Push needed to move the empty fingers |
| `grip_scale` | 1.0 | Squeeze as a multiple of the torque before freedrive |
| `grip_torque` | 0.8 N·m | Squeeze for an object you close the fingers onto |
| `grip_torque_max` | 3.0 N·m | Upper limit of the squeeze |
| `break_ratio` | 1.8 | Opens above this multiple of the squeeze |
| `release_travel` | 0.0715 rad | Opening that lets go (3 mm per finger) |

## The weight of a held object

If the gripper holds something when freedrive starts, the script weighs it first,
from the torque the resting arm uses beyond its own weight, and the arm then
carries it:

```text
  right weighing the object, do not touch the arm ...
  right object: 0.52 kg (+-0.11)
```

- **Do not touch the arm until the result is printed** (about 1 s). Support it at
  the `press Enter` question.
- **Reach the arm out first.** A hanging arm feels no weight, and the script says so.
- When the gripper lets go, the weight is removed within about half a second.
- An object picked up during freedrive is not weighed. Restart freedrive to weigh it.

If the arm sags or rises, give the mass yourself or correct it live:

```bash
pixi run ros2 run walkie_freedrive freedrive.py --arms right --payload 0.6   # kg, 0 = off
pixi run ros2 param set /right_freedrive_controller payload_mass 0.6
```

A mass given with `--payload` stays until freedrive ends, even when the gripper lets go.

??? info "How the object is weighed"
    `walkie_freedrive/payload.py` averages the joint torques for 1 s and subtracts the
    URDF's gravity torque. One mass at `payload_xyz` in `payload_link` (between the
    fingers, 40 mm from the hand) is fitted to the seven remainders. A joint counts
    less the more friction (`friction_coulomb`) and model error (10 % of its gravity
    torque) it has, so joint 7 counts most. Static friction is the main error: about
    ±0.1 kg with the forearm horizontal. Nothing is compensated below 0.05 kg, above
    `payload_max` (2 kg), when the uncertainty is above 0.2 kg, or when the torques do
    not fit a weight in the hand (something touches the arm).

    The result is multiplied by `payload_scale` (right 1.5, tuned on
    the robot; left 1.67, not tested: the weighing read low on
    the robot). To calibrate it, weigh a known object: new scale = old scale × real mass /
    printed mass. `--payload` and `payload_mass` are not scaled.

    The controller turns `payload_mass` into joint torques at every update, so they
    follow the pose.

## When an arm is skipped

With `--arms both`, an arm that cannot run freedrive is skipped and the other
one runs. With `--arms left` or `--arms right`, the script exits without
changing anything.

| Message | Cause | Fix |
| --- | --- | --- |
| `hardware has no kp/kd interfaces` | The arm uses mock hardware (`*_use_fake_arm_hardware:=true`), or `openarm_hardware` is older than this feature | Use the real arm hardware, rebuild `openarm_hardware` |
| `no motor feedback (reads exactly 0.0)` | A motor never answered, for example a snapped CAN wire | Check the arm's power and CAN cable, restart `real_omnibot.launch.py` |
| `<side>_joint_trajectory_controller is not loaded` | The arm was not brought up (`use_arm:=false`) | Start `real_omnibot.launch.py` with the arms |

A missing CAN interface (adapter unplugged, `can1` does not exist) stops
`ros2_control_node` for the whole robot. To run with only one arm, mock the
other one:

```bash
pixi run ros2 launch robot_bringup real_omnibot.launch.py left_use_fake_arm_hardware:=true
```

## Try it in MuJoCo

```bash
pixi run build-pkg walkie_freedrive                                  # the control code the sim calls
pixi run python simulation/freedrive_mujoco/freedrive_gui.py
```

In the MuJoCo window, double-click a link to select it, then Ctrl + right-drag
to pull it (Ctrl + left-drag twists). The panel switches each arm between
**Position** (trajectory controller) and **Freedrive**, sets or teleports joint
angles, and edits every parameter live. **Print as YAML** prints the tuning for
`config/freedrive.yaml`.

```bash
pixi run python simulation/freedrive_mujoco/test_freedrive_sim.py    # headless checks
pixi run python simulation/freedrive_mujoco/freedrive_gui.py --selftest
```

See `simulation/freedrive_mujoco/README.md` for what the simulation models.

## Tune it

The parameters are in `manipulate/freedrive/config/freedrive.yaml`, one block
per arm. Per-joint lists are by joint number 1 to 7. On the robot, change them
while the controller runs:

```bash
pixi run ros2 param set /right_freedrive_controller friction_alpha 0.2
```

??? info "Parameters"
    | Parameter | Default | Meaning |
    | --- | --- | --- |
    | `ramp_time` | 0.5 s | Crossfade between the position gains and the freedrive gains |
    | `kd_free` | 0.8, 0.8, 0.5, 0.5, 0.15, 0.15, 0.15 | Damping in freedrive, N·m·s/rad |
    | `friction_alpha` | 0.3 | Fraction of the friction below that is compensated |
    | `friction_coulomb` | 0.4, 0.4, 0.6, 0.6, 0.12, 0.12, 0.12 | Estimated Coulomb friction, N·m |
    | `friction_viscous` | 0.05, 0.05, 0.08, 0.08, 0.02, 0.02, 0.02 | Estimated viscous friction, N·m·s/rad |
    | `friction_eps` | 0.05 rad/s | `tanh(dq/eps)` replaces `sign(dq)`, so there is no compensation at rest |
    | `hold_enabled` | true | Latch a soft spring when the arm stops |
    | `hold_kp_frac` | 0.10 | Hold stiffness as a fraction of the position `kp` |
    | `hold_v_idle`, `hold_t_idle` | 0.05 rad/s, 0.3 s | Latch when every joint is slower than this for this long |
    | `hold_release_delta`, `hold_v_release` | 0.08 rad, 0.25 rad/s | Release when pushed this far, or moved this fast |
    | `hold_ramp` | 0.2 s | Hold spring fade-in (fade-out is 4 times faster) |
    | `wall_margin`, `wall_k_frac` | 0.1 rad, 0.25 | Soft spring this far inside each joint limit, stiffness as a fraction of `kp` |
    | `heartbeat_timeout` | 1.0 s | Freedrive off and hold if `~/heartbeat` stops (0 disables) |
    | `reject_silent_motors` | true | Refuse while a joint reads exactly 0.0 |

??? info "How it works"
    Each arm motor runs Damiao MIT control,
    `tau = kp (q_des - q) + kd (dq_des - dq) + tau_ff`. `OpenArm_v10HW` adds its
    KDL gravity torque `g(q)` to every effort command.

    `OpenArm_v10HW` exports two extra command interfaces per arm joint and gripper, `kp`
    and `kd`, initialized to `control_gains.yaml`. When a controller releases
    them, the hardware resets them to those gains and resets effort and
    velocity commands to 0. The next controller therefore never inherits the
    freedrive gains.

    `<side>_freedrive_controller` claims `position`, `velocity`, `effort`,
    `kp` and `kd` of the arm joints. On activation it holds the current pose
    with the position gains it reads from `kp`/`kd`. `~/enable`
    (`std_srvs/SetBool`) crossfades to freedrive and back. In freedrive:

    - `kp` drops to 0, or to the hold spring while the arm rests.
    - `kd` becomes `kd_free`.
    - The effort command is `friction_alpha (Tc tanh(dq/eps) + b dq)` plus the joint-limit walls.

    `~/state` (`std_msgs/String`) publishes `POSITION`, `RAMP_IN`, `FREE`,
    `HOLD` or `RAMP_OUT`. On deactivation the controller leaves the position
    command at the measured pose. `joint_trajectory_controller` starts from
    that value (`set_last_command_interface_value_as_state_on_activation`).

    The gripper has its own controller, `<side>_gripper_freedrive_controller`
    (`GripperCore`). It needs no heartbeat, so a fault of the arm or the script
    does not drop the object. The script does not cancel gripper goals:
    `GripperActionController` answers a cancel, and also its own activation, by
    holding the current finger position, which is zero squeeze.

    The script only switches controllers, so the joystick can later use the
    same calls (`walkie_freedrive.session.FreedriveSession`, or `~/enable` plus
    `~/heartbeat`).

??? info "Gravity model includes the hand"
    The KDL chain runs from `link0` to `link7`. KDL leaves out the segments
    below the chain end: the hand (0.265 kg) and fingers (2 × 0.036 kg). That
    underestimated joint 2 by about 2 N·m with the arm stretched out. In
    freedrive the arm sagged about 60° in 2 s in the simulation.
    `OpenArm_v10HW` now adds the inertia of everything below `kdl_end_link`
    to the last chain segment (hardware parameter `kdl_lump_subtree`,
    default `true`). Its gravity torques match MuJoCo's to 4 decimals.

??? info "Check the script without the robot"
    `manipulate/freedrive/test/flow/test_flow.py` starts mock ros2_control
    (left arm with `kp`/`kd`, right arm without). It then runs `freedrive.py`
    through start, Ctrl+C, a held object, a trajectory afterwards, a killed script plus
    `--restore`, and the refused cases:

    ```bash
    pixi run env RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
      python manipulate/freedrive/test/flow/test_flow.py
    ```
