# walkie_ik: goal IK of MonoPi

Picks goal configurations for [MonoPi](../README.md): hand poses in, joint values of a MoveIt group out. MonoPi's
planner plans only joint goals, so this decides *where* the robot ends up and the planner decides *how* it gets
there.

```bash
pixi run ros2 launch walkie_ik ik_server.launch.py      # the commander starts it with use_monopi:=true
pixi run ros2 service call /monopi_ik/solve walkie_hybrid_planner/srv/SolveIK \
  "{group_name: left_arm_lift, link_names: [openarm_left_hand],
    poses: [{header: {frame_id: base_footprint}, pose: {position: {x: 0.35, y: 0.2, z: 1.0}, orientation: {x: 0.0, y: 0.7071, z: 0.0, w: 0.7071}}}]}"
```

The answer has `joint_names` and `positions` (the group's MoveIt variables), `success` (every target within
5 mm and 0.03 rad, and the goal collision-free in MoveIt's planning scene), the solver that reached it and the
remaining errors. With `success: false` the values are the closest configuration found and `message` says why
(not reached, which joint is at its limit, or which links collide).

The IK stops as soon as the hands reach their poses. When the base drives, the arm is then almost stretched out,
and a straight move that follows (a grasp's approach) can run out of arm. Set `reach_margin` in the request to the
distance (m) that the hands should still be able to go on in the direction they point, with the base standing. The
base then comes closer. The margin is a wish: if no goal has it, the answer is the goal with the most reach, and
`reach` says how far the hands can go on from it. Collisions on the way are not checked.

## The solver

Damped least squares with joint-limit weighting and per-joint damping (base and lift damped harder, so the arms
do the work first), and a null-space pull of the arms towards a rest posture and of the base towards where it
is. When that stalls short of a target (the null-space pull can hold it a few mm to cm away near joint limits),
two plainer solvers continue from where it stopped: the same without the pull, then with one damping for every
joint. The tool point is the MJCF's `openarm_<side>_hand_tcp`, 8 cm in front of `openarm_<side>_hand`; a target
for either link works. Kinematics come from walkie_description's MuJoCo model (`mujoco/scene.xml`), the
same xacro MoveIt reads.

The IK knows no collisions. `monopi_ik_server` checks every reached goal with `move_group`'s
`/check_state_validity`; if it collides, it solves again starting from the arms' rest pose, then from home.

| Group | Hands | What may move |
|---|---|---|
| `left_arm`, `right_arm` | that hand | that arm |
| `left_arm_lift`, `right_arm_lift` | that hand | lift and that arm |
| `both_arms`, `both_arms_lift` | either or both | the arms (and the lift) |
| `whole_body_left_arm`, `whole_body_right_arm` | that hand | base (`virtual_joint/x`, `/y`, `/theta`, from TF `map` -> `base_footprint`), lift and that arm |
| `whole_body_both_arms`, `whole_body` | either or both | base, lift, arms |

A hand without a target keeps its joints. Targets in any TF frame; groups without the base solve in
`base_footprint`.

## Use it from Python

```python
from walkie_ik import WalkieModel
from walkie_ik.goal_ik import GoalIK

goal = GoalIK(WalkieModel(".../walkie_description/share/walkie_description/mujoco/scene.xml"))
res = goal.solve("left_arm_lift", state, [("openarm_left_hand", R, p)])   # state: IK joint names, see walkie_model.py
```

`CascadeIK` (`cascade.py`) and `WalkieIK` (`full_body_ik.py`, one DLS step per call) are the lower layers;
the MonoPi demo's markers use them directly.

## Files

| File | Contents |
|---|---|
| `walkie_ik/walkie_model.py` | MJCF -> IK joints (`x, y, yaw, lift, q_l1..q_r7`), limits, forward kinematics and Jacobians from MuJoCo |
| `walkie_ik/inverse_kinematics.py` | Stacked damped least squares with joint-limit weights and the null-space term |
| `walkie_ik/full_body_ik.py` | `WalkieIK` (tuning, rest and travel poses), `Target` |
| `walkie_ik/cascade.py` | `CascadeIK`: the three solvers to convergence |
| `walkie_ik/goal_ik.py` | `GoalIK`: MoveIt groups and links around `CascadeIK` |
| `walkie_ik/ik_server.py`, `scripts/monopi_ik_server` | The ROS service (TF, `/joint_states`, collision check, seeds) |
| `walkie_ik/rotations.py` | Rotation helpers |
| `launch/ik_server.launch.py` | The service node |
| `test/test_goal_ik.py`, `test/test_ik_server.py` | Offline tests: `pixi run python -m pytest manipulate/monopi/walkie_ik/test` |

The service type `SolveIK` is defined in `walkie_hybrid_planner` (`srv/SolveIK.srv`): a package that generates
ROS interfaces gets a Python module of its own name, which would hide this one.
