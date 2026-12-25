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
| The same on `both_arms`, `both_arms_lift`; Cartesian paths | Unchanged (pose target, default pipeline; `computeCartesianPath`) |
| Anything the goal IK or `MonoPi` cannot do | Unchanged: the pose target with the default pipeline (OMPL, the kinematics plugin's IK) |

So with `use_monopi` the commander never does less than before; it tries MonoPi first. The parameter is read
on every command: `ros2 param set /bimanual_commander use_monopi false` switches back without a restart.
Other parameters: `monopi_pipeline` (`MonoPi`), `monopi_ik_service` (`/monopi_ik/solve`),
`monopi_ik_timeout` (3 s). Its log says per goal which path it took (`MonoPi IK: reached by ...`,
`MonoPi plan found`, `... planning the pose target with the default pipeline`).

## On the real robot

Simulation only so far: none of this has run on the robot yet.

1. **Once:** create the optimizer's PyTorch venv ([walkie_hybrid_planner: Set up](walkie_hybrid_planner/README.md#set-up-once));
   the robot computer needs an NVIDIA GPU. Build: `pixi run build-pkg walkie_hybrid_planner walkie_ik openarm_bimanual_commander_cpp`.
2. **Bring up the robot** as usual ([Real Robot](../../docs/guides/real-robot.md#bringup-order)), but in step 5
   start `moveit_hybrid.launch.py hardware_type:=real_robot` instead of `moveit_only.launch.py` (with the same
   `right_joint2_fixed` value), and in step 6 add `use_monopi:=true` to the commander.
3. **Wait for the optimizer** to log `ready` (first start: a few minutes of GPU compiling, cached afterwards).
   Until then every request falls back to RRT-Connect, which is safe.
4. **First motions:** small pose changes near the current hand pose, one arm, with someone at the power switch.
   The commander executes at full speed (its velocity scaling is fixed at 1.0), as it does with OMPL.

On the real robot MoveIt plans in the robot frame (no map frame): the base is fixed, and MonoPi plans the lift
and arms. Whole-body plans need `map_frame:=map` and Nav2 localization.

**Hand and base markers as in the demo:** start
`pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py` instead of `moveit_hybrid.launch.py`. It plans in the
`odom` frame, so whole-body motions work without Nav2, at 10 % speed by default. See
[the demo's README](../../simulation/monopi_demo/README.md#on-the-real-robot).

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
- **Two-hand pose goals** (`both_arms*`) are not routed through the goal IK: the commander's pose actions carry one pose.
