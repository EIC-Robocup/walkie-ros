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

    `OpenArm_v10HW` exports two extra command interfaces per arm joint, `kp`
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
    through start, Ctrl+C, a trajectory afterwards, a killed script plus
    `--restore`, and the refused cases:

    ```bash
    pixi run env RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
      python manipulate/freedrive/test/flow/test_flow.py
    ```
