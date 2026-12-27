# walkie_hybrid_planner: MoveIt pipeline `MonoPi`

A MoveIt planning pipeline for Walkie's whole-body motions (base + lift + both arms, or any smaller group).
A GPU trajectory optimizer proposes smooth paths first; MoveIt checks them against its full planning scene;
OMPL RRT-Connect (the `ompl` pipeline, the commander's default planner) plans whatever the optimizer does not
solve. Callers switch to it by setting `pipeline_id` to `MonoPi`; nothing else changes. It is one of the two
packages of [MonoPi](../README.md); the other, [walkie_ik](../walkie_ik/README.md), picks goal configurations.

```
move_group request (pipeline_id: MonoPi)
  └─ walkie_hybrid_planner/HybridPlanner  (C++ MoveIt plugin, inside move_group)
       ├─ joint goal? optimizer running? not a repeat?
       │     └─ hybrid_optimizer_server (Python + PyTorch, GPU): 1 seed, then 4 seeds  → up to 4 candidate paths
       │           └─ plugin: round corners, check densely with MoveIt (collisions, path constraints,
       │              joint bounds, workspace box, base spin)  → first valid one is the plan
       └─ otherwise: OMPL with the "ompl" pipeline's settings (RRT-Connect by default)
  └─ ompl pipeline's response adapters: time parameterization (TOTG), ValidateSolution
```

In the simulated bottle-pick benchmark (Chula PAT14-6 kitchen, 3 cm clearance, a Python port of the
commander), the optimizer with RRT-Connect as fallback gave shorter and smoother motions than RRT-Connect alone
near the table (median 9.6 s instead of 12.2 s, half the direction reversals, same 18/18 picks) and planned
far-start picks in 0.33 s instead of 2.5 s (median). Those numbers come from simulation with a sphere
collision model, not from the real robot.

## Set up (once)

From the repository root:

```bash
pixi run build-pkg walkie_hybrid_planner
cd manipulate/monopi/walkie_hybrid_planner
pixi run uv venv --python python3.12 --system-site-packages && pixi run uv sync   # PyTorch 2.9.1 (CUDA 12.8), about 6.6 GB
cd -
```

The venv (`manipulate/monopi/walkie_hybrid_planner/.venv`, git-ignored) holds only PyTorch; ROS and numpy come
from pixi through `--system-site-packages`. Nothing is installed into the pixi environment. It needs an NVIDIA
GPU with a recent driver; `optimizer_device:=cpu` works but plans take seconds, so most requests then time out
into the OMPL fallback.

The first start of the optimizer compiles its GPU kernels (about 3 minutes on an RTX 3060 laptop GPU). They
are cached in `~/.cache/walkie_hybrid_planner/torchinductor`, so later starts take well under a minute. Until
the server logs `ready`, every request goes to the OMPL fallback.

## Try it by hand (MuJoCo)

[simulation/monopi_demo](../../../simulation/monopi_demo/README.md): drag Walkie's hands and base in RViz in front of a table
with a box, and let `MonoPi` plan the motion.

## Run the Chula PAT14-6 demo (MuJoCo)

Five terminals, from the repository root:

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd
pixi run ros2 launch robot_bringup mujoco_omnibot.launch.py world:=chula_pat14_6 spawn_pose:="2.4 -6.6 180"
pixi run ros2 run walkie_hybrid_planner ground_truth_localization.py
pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=mujoco
pixi run ros2 run walkie_hybrid_planner chula_demo.py        # after the optimizer logs "ready"
```

`ground_truth_localization.py` (simulation only) publishes TF `map` -> `odom` from MuJoCo's ground-truth robot
pose (`/ground_truth/free_joint_states`, plugin `ground_truth` in `bringup/config/mujoco/mujoco_plugins.yaml`),
so MoveIt and `whole_body_executor` see the robot where MuJoCo has it. The demo tests the planner, not
localization: with Nav2's AMCL (`nav_mujoco_omnibot.launch.py`) the robot ended about 12 cm closer to the
table than MoveIt believed, and the hand hit the table although the plan cleared it. Do not run it together with
Nav2 (both would publish `map` -> `odom`).

The MuJoCo window shows the robot in the kitchen, and RViz shows MoveIt's planned path. The demo runs three
whole-body plans (SRDF group `whole_body`), each planned with `MonoPi` and executed by
`whole_body_executor`:

1. **reach**: drive about 2 m along the kitchen table and reach over it to the water bottle (right hand at
   the pre-grasp pose).
2. **retract**: arms back to the travel pose, base stays.
3. **return**: drive back to the start.

`move_group`'s terminal shows which planner made each plan:

```
[walkie_hybrid_planner]: whole_body: optimizer path in 0.307 s (1 seed, candidate 0, 3 Chaikin rounds)
[walkie_hybrid_planner]: whole_body: optimizer: no collision-free path (4 seeds) -> fallback ompl_interface/OMPLPlanner
```

Options: `--pipeline ompl` runs the same steps with plain OMPL for comparison, `--steps reach,retract`
runs only some steps, `--loop` repeats them, `--scaling 0.5` sets the velocity and acceleration scaling.

The planning scene comes from `--scene`:

- `world` (default, simulation only): the furniture, bottles and other objects of the MuJoCo world become MoveIt
  collision objects (read from the `world.xml` that the sim launch wrote, at their start positions), and the
  octomap is ignored. This tests the planner with perfect perception.
- `sensors`: what the real robot has. The Nav2 map's occupied cells near the route become collision object
  `nav2_map`, the arms are checked against the head camera's octomap, and the base links ignore the octomap.
  The Chula map has no kitchen furniture and the camera sees only ahead, so with this scene the base can drive
  into a stool beside the route.

In the MuJoCo sim the arms and lift sag and lag under gravity, about 2.5 cm at the hand: at the reach pose the
lift sits 1.4 cm low and the right arm joints 1 to 2.3 degrees off. The demo's reach pose is therefore 3 cm higher
than its IK solution; even so the fingers can brush the tabletop by a few millimetres on the way in, although
every plan clears the table by at least 1.9 cm. MuJoCo also collides with the convex hull of each collision mesh, which is larger than
the mesh MoveIt checks (the wrist camera bracket most of all), so the sim can show contacts that MoveIt does
not see.

`moveit_hybrid.launch.py` is `openarm_bimanual_moveit_config`'s `moveit_only.launch.py`, unchanged, with the
pipeline `MonoPi` added to `move_group` and the optimizer started next to it. With a map frame it also gives each
`whole_body*` group the named poses of the arm group inside it (`home`, `standby`, ...), without the base. It takes all of
`moveit_only`'s arguments, plus `start_optimizer` (default `true`), `optimizer_device` (`cuda`),
`default_pipeline` (`ompl`; the pipeline of requests without `pipeline_id`, which RViz preselects; set
`MonoPi` to make it the default), `rviz_config` (empty: `moveit_only`'s `moveit.rviz`) and
`move_group_params` (empty; a YAML file merged into `move_group`'s parameters, dicts merged and lists extended,
for example a scene's extra controllers) and `ignore_arm` (`none`; `left` or `right` leaves a broken arm out of the
groups, controllers and collision checks of MoveIt and the optimizer, so nothing keeps the robot from hitting it).

With a map frame and the octomap on, it also starts `scripts/ground_filter.py` and points the octomap at its output.
Whole-body plans check the base against the octomap, and the wheels would otherwise collide with the floor they stand
on. The filter drops camera points below `ground_filter_z` (`0.10` m above the map's floor) and points within
`self_margin` of the robot model (empty: `0.10` m on the real robot, else `0.04` m). MoveIt therefore does not see
obstacles lower than `ground_filter_z`. The input (`point_cloud_topic`) must be an organized cloud, such as the ZED's
`cloud_registered`; a voxel-filtered cloud does not work.

Use `map_frame:=odom` for whole-body plans among obstacles. Voxels stay where they were written in the map frame, so in
`map` each localization correction leaves the octomap beside the real obstacles. In `odom` the last few metres of a
drive agree to a few centimetres. Two limits remain:

- **Older voxels are off by more.** The camera erases a voxel only when it looks through it and measures something
  behind it, so voxels outside its view stay: beside and behind the robot, and below the view close in front of it.
  Before going back to a place after a long drive, call `/clear_octomap` while the robot faces it from about 1 m away.
  MoveIt then knows only what the camera sees again, up to the octomap's `max_range` (1.5 m on the real robot, 2.5 m in
  MuJoCo). Farther away or turned away, the next plan ignores the furniture. Right at a table, the camera does not see
  its edge, and MoveIt would plan the arm through it.
- **`odom` does not notice a base that slips or is held.** It adds up the commanded wheel speeds
  (`open_loop: true` in the controller files), so the plan counts as followed while the base stands still. In `map`
  the localization can show it.

To run the
optimizer separately (for example to restart it): `ros2 launch walkie_hybrid_planner hybrid_optimizer.launch.py`
with `start_optimizer:=false` on the MoveIt launch.

## Use it from your code

Start MoveIt with `moveit_hybrid.launch.py` instead of `moveit_only.launch.py` (same arguments), then choose
the pipeline per request. The default pipeline stays `ompl`, so code that does not ask for `MonoPi`
behaves exactly as before.

| Caller | Change |
|---|---|
| `MoveGroup` action / `MotionPlanRequest` | `req.pipeline_id = "MonoPi"` |
| C++ `MoveGroupInterface` | `group.setPlanningPipelineId("MonoPi");` |
| The commander (`openarm_bimanual_commander_cpp`) | `commander.launch.py use_monopi:=true`, plus `map_frame:=odom` for the whole-body groups (see [MonoPi](../README.md)) |
| RViz MotionPlanning panel | Planning library: `MonoPi` |

What the pipeline does with a request:

- **Joint-space goals** (one goal constraint set with joint constraints only) go to the optimizer. The
  commander with `use_monopi` sends joint goals: its pose goals get a goal configuration from
  [walkie_ik](../walkie_ik/README.md) first.
- **Pose goals and other constraints** go straight to OMPL.
- **`planner_id`** (for example `RRTConnect`) is passed on to the OMPL fallback, which uses the `ompl` pipeline's
  `ompl_planning.yaml`. With an empty `planner_id`, OMPL uses the group's default planner.
- **The workspace box** (`workspace_parameters`) bounds the base for both the optimizer and OMPL. That is how the
  commander's 0.3 m, then 5 m base boxes keep working.
- **A repeat of the same request** within 5 s (`repeat_window`) skips the optimizer and goes to OMPL. When a
  caller rejects a plan (for example the commander's own spin or validity check) and asks again, the retry
  gets a sampling-based plan, not the same optimized path again.
- **Allowed planning time** is shared: the optimizer gets at most `optimizer_timeout` (2 s), OMPL gets the rest
  (at least 1 s).

The bottle-pick benchmark ran a whole-body commander (branch `feat/sim-bottle-pick`: arm-only IK, full-body
IK, sampled base poses, workspace boxes, retries and a spin check) with each goal going to this pipeline first:
the configuration it calls "Hybrid + commander fallback". The commander in this repository
(`openarm_bimanual_commander_cpp`) uses the pipeline with `use_monopi:=true`; see [MonoPi](../README.md).

## On the real robot

1. **GPU.** The robot computer needs an NVIDIA GPU and this package's venv. Without a running optimizer, the
   pipeline is plain OMPL (every request falls back), so it is safe to leave `MonoPi` selected.
2. **Frame.** Whole-body plans (`whole_body` group) need a map frame (`map_frame:=odom`), as with OMPL. In the robot
   frame (the real robot's default) the base is fixed and the pipeline plans the lift and arms only.
3. **Launch.** `pixi run ros2 launch walkie_hybrid_planner moveit_hybrid.launch.py hardware_type:=real_robot`
   (plus the arguments you pass to `moveit_only.launch.py` today), then select the pipeline in the caller. The
   steps with the commander: [MonoPi: on the real robot](../README.md#on-the-real-robot).
4. **Safety.** Every optimizer path passes MoveIt's own collision check against the full planning scene
   (collision objects and octomap, with the allowed collision matrix) at 1.5 cm steps, then the same
   time parameterization and `ValidateSolution` adapter as OMPL plans. The optimizer's own collision model
   (spheres and a distance field) only steers it. The same rules as with OMPL apply: obstacles the scene does
   not contain are not avoided.
5. **First tests.** Run with low scaling (`0.1` to `0.3`), watch the path in RViz before executing, and
   compare with `ompl` on the same goals. The log line per plan says which planner made it.

## How it works

### Optimizer (hybrid_optimizer_server)

A path is T waypoints (28, or 48 when the base drives over 1 m) from the start to the goal. The variables are
the interior waypoints in time-scaled coordinates $z = q / v_{\max}$ (seconds of motion at each joint's planning
speed: base 0.5 m/s and 1 rad/s, lift 0.15 m/s, arms 3 rad/s), so the slow lift and base are not used to dodge
obstacles that the fast arm joints can avoid. The cost of a path is

$$
J = w_s \sum_t \lVert z_{t+1} - 2 z_t + z_{t-1} \rVert^2 + w_\ell \sum_t \lVert z_{t+1} - z_t \rVert^2
  + w_c \sum_{t,i} \max(0,\ a_i - d_i(q_t))^2 + w_{\lim} \sum (\text{limit violation})^2
$$

with $d_i$ the signed distance of robot sphere $i$ to the scene (and between the robot's own links), $a_i$ =
2.5 cm (1 cm between links) capped by the sphere's clearance at the start and goal. The gradient is multiplied by
the inverse of the finite-difference matrix (CHOMP's covariant update: a collision moves a smooth bump of
waypoints, never the endpoints) and applied with Adam, 100 iterations with a cosine-decayed step. The cost is
compiled (`torch.compile`) and each step runs as one CUDA graph: one plan takes 0.1 to 0.2 s.

Stages, each only when the previous one returned no path that passes the optimizer's own check:

| Stage | Starting paths |
|---|---|
| 1 seed | The straight joint-space line. When the base drives, a base route around the obstacles (A* on the scene's floor plan, obstacles inflated by 0.36 m) with the arms carried. |
| 4 seeds | Straight line; two paths where the moving hand comes in from 15 or 30 cm behind the goal along its approach axis and 3 cm higher (IK of the hand path); "tuck the arms, drive, reach". |

The robot model is the URDF `move_group` uses (read from it at startup) with collision spheres fitted to the
meshes (`config/walkie_spheres.json`). The planning scene arrives as boxes (collision objects; cylinders, spheres
and meshes as their bounding boxes) and octomap voxels near the start and goal. It becomes a signed distance field
on a 128 x 128 x 64 grid (2 cm cells or coarser), one field per set of objects a link may not touch, from the
allowed collision matrix.

### Plugin (walkie_hybrid_planner/HybridPlanner)

The plugin sends the request to `/hybrid_optimizer_server/optimize` (`srv/OptimizePath.srv`), takes the
candidates in order, cuts their corners (3 rounds of Chaikin, fewer if a curve fails), and checks each one at
1.5 cm steps with `PlanningScene::isStateValid` (collisions with the request's ACM, path constraints), joint
bounds, the workspace box, and the commander's spin rule (the base may not turn more than its heading change +
pi). The first valid one is returned; otherwise OMPL plans the request.

Parameters, in `config/walkie_hybrid_pipeline.yaml` (namespace `MonoPi.` on `move_group`):

| Parameter | Default | Meaning |
|---|---|---|
| `optimizer_service` | `/hybrid_optimizer_server/optimize` | Optimizer service |
| `optimizer_timeout` | `2.0` | s to wait for the optimizer |
| `fallback_planner` | `ompl_interface/OMPLPlanner` | Fallback planner plugin |
| `fallback_namespace` | `ompl` | Parameter namespace of the fallback (the `ompl` pipeline's) |
| `validation_resolution` | `0.015` | m the fastest point moves per checked state |
| `chaikin_rounds` | `3` | Corner-cutting rounds before the check |
| `spin_check` | `true` | Reject a base that turns more than heading change + pi |
| `repeat_window` | `5.0` | s in which a repeated request skips the optimizer |
| `region_margin` | `1.6` | m around start and goal base for octomap voxels |
| `max_voxels` | `40000` | Octomap voxels sent at most |

Optimizer parameters (`hybrid_optimizer_server`): `device` (`cuda`/`cpu`), `compile`, `margin` (0.01 m, the
optimizer's own clearance check), `region_margin` (1.3 m, distance field), `speeds.base_xy`, `speeds.base_yaw`,
`speeds.lift`, `speeds.arm` (time scaling).

## Limitations

- Only joint-space goals use the optimizer. Pose goals go to OMPL.
- Attached objects (something held in the gripper) are not in the optimizer's model; MoveIt still checks them,
  so a path that hits with the held object falls back to OMPL.
- Head, wheels and fingers are fixed in the optimizer's model (head level, gripper open). MoveIt checks the real
  positions.
- Octomap voxels farther than `region_margin` from the start and goal base, and more than `max_voxels`, are left
  out of the optimizer's scene (MoveIt still checks them).
- In the MuJoCo sim, the head camera's depth reads about 15 % short and leaves phantom voxels; a goal pose that
  touches them is rejected by every planner (the demo clears the octomap before driving back). See
  `docs/guides/manipulation.md` (Known issues).
- The optimizer finds the best path near its starting guesses (a local method). Narrow passages that none of the
  guesses lead through go to OMPL.
- Joints settle up to about 1e-3 rad past a limit after a goal on that limit (the SRDF state `pre-place` puts
  `openarm_left_joint5` at 1.5707). OMPL then rejects every later request from that state as "invalid bounds",
  and Jazzy's `CheckStartStateBounds` adapter only reports it. `MonoPi` clamps such a start state onto
  the limit (`start_bounds_tolerance`, 0.01) and logs "start state clamped onto the joint limits"; the plain
  `ompl` pipeline still fails there.
- Seen in the MuJoCo demo (2026-12-20), also with the unmodified `moveit_only.launch.py`: after the demo's return
  step, the plain `ompl` pipeline rejected every `whole_body` request from that state ("Skipping invalid start
  state (invalid bounds)", "start tree could not be initialized"), although every joint was inside its limits
  and the base inside the workspace box; turning the base did not help. The cause is not found yet (the clamping
  above covers single joints only, not the base's planar joint). The
  `MonoPi` fallback uses the same OMPL, so such a request then plans only if the optimizer solves it.

## Files

| Path | What |
|---|---|
| `src/hybrid_planner.cpp` | MoveIt plugin `walkie_hybrid_planner/HybridPlanner` |
| `srv/OptimizePath.srv` | Plugin <-> optimizer request |
| `srv/SolveIK.srv` | Goal IK request of [walkie_ik](../walkie_ik/README.md)'s `monopi_ik_server` (defined here, so `walkie_ik` can keep its Python module name) |
| `walkie_hybrid_optimizer/server.py` | Optimizer node: model, scene, warm-up, service |
| `walkie_hybrid_optimizer/optimizer.py` | Trajectory optimizer, seeds (route, hand paths, IK), cascade |
| `walkie_hybrid_optimizer/model.py` | Kinematics, collision spheres, distances on the GPU |
| `walkie_hybrid_optimizer/sdf.py` | Scene to signed distance field |
| `config/walkie_hybrid_pipeline.yaml` | Pipeline parameters |
| `config/walkie_spheres.json` | Collision spheres, self-collision pairs to skip, rest posture |
| `launch/moveit_hybrid.launch.py` | `moveit_only.launch.py` + this pipeline + optimizer |
| `launch/hybrid_optimizer.launch.py` | Optimizer alone |
| `examples/chula_demo.py` | Chula PAT14-6 demo |
| `scripts/ground_truth_localization.py` | Simulation only: TF `map` -> `odom` from MuJoCo's ground truth |
| `test/test_optimizer.py` | Offline tests (`PYTHONPATH=manipulate/monopi/walkie_hybrid_planner/.venv/lib/python3.12/site-packages pixi run python -m pytest manipulate/monopi/walkie_hybrid_planner/test`) |
| `test/test_heading_across_pi.cpp` | The plugin with a stand-in optimizer: a base turn across ±π stays short (`colcon test`) |
| `pyproject.toml`, `uv.lock` | The venv's PyTorch |
