# MonoPi

Walkie's planning stack for the lift and arms (and, with a map frame, the base): a goal IK picks where the
robot should end up, a GPU trajectory optimizer plans how it gets there, and MoveIt checks every path and
falls back to OMPL RRT-Connect when the optimizer has none. The commander uses it with one launch argument.

| Package | What it is |
|---|---|
| [walkie_hybrid_planner](walkie_hybrid_planner/README.md) | MoveIt planning pipeline `MonoPi`: plugin `walkie_hybrid_planner/HybridPlanner` (C++, inside `move_group`), GPU optimizer `hybrid_optimizer_server` (Python + PyTorch, own venv), OMPL fallback; `moveit_hybrid.launch.py` |
| [walkie_ik](walkie_ik/README.md) | Goal IK: null-space damped least squares for base, lift and arms (Python module `walkie_ik`), and its service `/monopi_ik/solve` (`monopi_ik_server`) |

The MuJoCo demo with hand and base markers is in [simulation/monopi_demo](../../simulation/monopi_demo/README.md).
The old standalone full-body IK tool (`run_full_body_ik.py`, its Tkinter GUI and MuJoCo preview) and the
planner benchmarks are no longer part of the repository; local copies are in `experiments/full_body_ik/`.

## With the commander

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd
# ... the robot or the simulation, as usual ...
pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=<real_robot|mujoco>   # instead of moveit_only.launch.py
pixi run ros2 launch openarm_bimanual_commander_cpp commander.launch.py use_monopi:=true
```

`moveit_hybrid.launch.py` is `moveit_only.launch.py` (same arguments) with the pipeline `MonoPi` added and
the optimizer started. `use_monopi:=true` starts `monopi_ik_server` and makes the commander plan this way:

| Commander action | With `use_monopi` |
|---|---|
| `go_to_home`, `set_joint_position` | Joint goal, pipeline `MonoPi` (its plugin falls back to RRT-Connect by itself) |
| `go_to_pose`, `go_to_pose_quat`, `go_to_pose_relative` (not Cartesian) on `left_arm`, `right_arm`, `left_arm_lift`, `right_arm_lift` | `/monopi_ik/solve` turns the pose of the group's end-effector link into a collision-free goal configuration, then a joint goal with `MonoPi` |
| `go_to_bimanual_pose` on `both_arms`, `both_arms_lift` | The same, with a pose for each hand |
| The same actions on `whole_body_left_arm`, `whole_body_right_arm`, `whole_body_both_arms` (only with `map_frame`) | First the same without the base (`left_arm_lift`, ...). Only if that finds no way, or no goal from which the hands can go straight on for `reach_margin` (0.15 m), the goal IK also picks where the base stands, and the base drives there with the arms |
| `go_to_pose*` on `both_arms`, `both_arms_lift`; Cartesian paths | Unchanged (pose target, default pipeline; `computeCartesianPath`) |
| Anything the goal IK or `MonoPi` cannot do | Unchanged: the pose target with the default pipeline (OMPL, the kinematics plugin's IK). Two-hand and whole-body pose goals have no such fallback and fail |

To move the base too, start both launch files with `map_frame:=odom`. Goals may still name poses in `map`. The default
of `moveit_hybrid.launch.py` in MuJoCo is `map`, where a localization correction leaves the octomap beside the real
obstacles; on the real robot it is no map frame at all. The base does not pass Nav2's collision monitor;
the commander stops the motion when `move_group`'s planning scene blocks the rest of the path, and the base controller
when the lidars see something in the base's path. See
[Whole-body goals](../openarm_bimanual_commander_cpp/README.md#whole-body-goals).

So with `use_monopi` the commander never does less than before; it tries MonoPi first. The parameter is read
on every command: `ros2 param set /bimanual_commander use_monopi false` switches back without a restart.
Other parameters: `monopi_pipeline` (`MonoPi`), `monopi_ik_service` (`/monopi_ik/solve`),
`monopi_ik_timeout` (3 s). Its log says per goal which path it took (`MonoPi IK: reached by ...`,
`MonoPi plan found`, `... planning the pose target with the default pipeline`).

## On the real robot

Drag Walkie's hands and base in RViz, and MonoPi plans and runs the motion. One person drives; **a second person stays
at the power switch**.

> **Before you start, know what does not stop by itself:**
> - **The base** does not go through Nav2's collision monitor. It stops only for what the lidars see in its path, about
>   0.3 m above the floor: not for a tabletop, and not for someone who walks into it from the side. It also stops for
>   the robot's own arm or cable when that hangs so low in the way: tie a broken arm up higher.
> - **The lift** keeps going to its target when a motion is stopped, and always moves at its own 3 cm/s.

### 1. Set up (once)

Run everything on the robot computer, which needs an NVIDIA GPU, from the root of a built workspace
([Getting Started](../../docs/getting-started.md)).

1. Set up the [CAN and USB devices](../../docs/guides/real-robot.md#device-setup), the
   [ZED camera](../../docs/guides/real-robot.md#zed-setup) and the
   [lift's Python environment](../../docs/guides/real-robot.md#python-environment).
2. Build MonoPi and create its PyTorch environment (about 6.6 GB):

   ```bash
   pixi run build-pkg walkie_hybrid_planner walkie_ik openarm_bimanual_moveit_config walkie_monopi_demo
   cd manipulate/monopi/walkie_hybrid_planner
   pixi run uv venv --python python3.12 --system-site-packages && pixi run uv sync
   cd -
   ```

### 2. Start the robot

Clear the space around Walkie: **the lift moves as soon as terminal 2 starts, and the arms move in terminal 3.** Use one
terminal per command, and run `export ROS_DOMAIN_ID=23` in each one first.

| Terminal | Command | Continue when |
|---|---|---|
| 1 | `pixi run ros2 run rmw_zenoh_cpp rmw_zenohd` | It keeps running |
| 2 | `pixi run ros2 launch robot_bringup lift_homing.launch.py` | The log says `Homing Successful` |
| 3 | `pixi run ros2 launch robot_bringup real_omnibot.launch.py` | The arms are in their home pose |
| 4 | `pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py` | The log says `hybrid_optimizer_server ... ready` (a few minutes the first time) |

- Do not start `moveit_only.launch.py` or `moveit_hybrid.launch.py` as well: terminal 4 replaces them. Nav2 is not needed.
- Over SSH, also run `export DISPLAY=:0` in terminals 3 and 4, so that RViz opens on the robot's screen.
- **Left arm broken?** Tie it up clear of the base and the lift, then add `arms:=right` in terminal 4. MonoPi then ignores
  the left arm completely, so nothing keeps the robot from hitting it.

### 3. Move it

1. In the RViz window of terminal 4, drag the arrows on a hand a few centimetres.
2. Look at the ghost robot: **green** is ready, **orange** would collide, **red** is out of reach (the text says why).
3. Right-click the blue sphere on the hand and choose **Plan only**. RViz loops the path; nothing moves yet.
4. If the path looks safe, right-click again and choose **Execute plan**.

**Plan & Execute** does both at once. Use these menus, not the buttons of the MotionPlanning panel. The other entries
choose what may move:

| Menu entry | Moves |
|---|---|
| Mode: arm + lift (default) | Arm and lift |
| Mode: whole body | Arm, lift and wheels |
| Mode: arm only (with `arms:=right` or `left`) | Arm |

In every mode, dragging the disc on the floor also moves the base.

### 4. Go faster

Arms and base run at 10 % by default. Restart terminal 4 with a higher `speed` once the motions look right:

```bash
pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py speed:=0.3     # up to 1.0
```

### If something goes wrong

| What you see | What to do |
|---|---|
| Red text `NO MOTOR FEEDBACK` | The listed motors do not answer. Check the arm's power and CAN cables, then restart terminals 3 and 4 |
| A motion stops, and terminal 4 names `<octomap>` and an `openarm_` link | Is there an obstacle? If not, the camera saw the arm itself: run `pixi run ros2 service call /clear_octomap std_srvs/srv/Empty`. If it happens again, restart terminal 4 with `self_margin:=0.12` |
| No markers in RViz | Look for `hand_teleop.py ... process has died` in terminal 4, and restart it |
| `Execute plan` is refused | The robot moved, or something is in the way. Choose **Plan only** again |

All launch arguments: [the demo's README](../../simulation/monopi_demo/README.md#on-the-real-robot).

**Tested so far:** an earlier version ran on the robot with the right arm only. The current `speed`, **Plan only** and
`self_margin` have been tested with a fake robot.

### Use it from the commander instead

For programs that call the commander's actions. Not tested on the robot yet.

1. In terminal 4, start `pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=real_robot`
   instead (with the same `right_joint2_fixed` value as in terminal 3).
2. In a fifth terminal: `pixi run ros2 launch openarm_bimanual_commander_cpp commander.launch.py use_monopi:=true`.

**The commander is faster than the markers**: half of the joint speed limits, instead of the markers' `speed` of a tenth.
Lower its `max_velocity_scaling_factor` and `max_acceleration_scaling_factor` first
([Change commander parameters](../../docs/guides/manipulation.md#change-commander-parameters)), and start with small
moves of one arm. Until the optimizer is ready, OMPL plans everything. Without `map_frame`, MoveIt plans in the robot frame: the base stays, and MonoPi moves the lift and arms.

## Known limits

- **Stale octomap voxels.** A moving arm can leave voxels in the octomap where it was (the camera's self
  filter lags). A start state "in collision" with `<octomap>` then makes every planner fail; clear it with
  `ros2 service call /clear_octomap std_srvs/srv/Empty`.
- **Goals the IK cannot find collision-free.** The goal IK knows no collisions; `monopi_ik_server` checks each
  result with MoveIt and retries from the arms' rest pose and from home. If all of them collide (seen for the
  left hand close to the shoulder, link 1 against the wrist camera bracket), the commander uses its old pose
  target, whose IK may pick a very different arm posture.
- **`right_joint2_fixed:=true`:** the goal IK's model still has that joint, so right-arm pose goals skip the goal
  IK (the joints do not match the group's) and use the old pose target. Left-arm goals are not affected.
- **`go_to_pose*` on `both_arms*`** is not routed through the goal IK: it carries one pose. Use `go_to_bimanual_pose`.
