# GPU Motion Planning (cuRobo)

[cuRobo](https://github.com/NVlabs/curobo) is NVIDIA's motion planning library.
It plans on the GPU: for both arms and the lift, a plan takes about 35 ms.
cuRobo has its own pixi workspace, `manipulate/curobo/`, with a script that
builds Walkie's cuRobo model from the URDF and the SRDF.

cuRobo is not connected to ROS or MoveIt yet. You can plan with it from
Python, but nothing sends its plans to the robot. The
[MoveIt stack](manipulation.md) does not use cuRobo.

!!! warning "Needs an NVIDIA GPU"
    cuRobo needs an NVIDIA GPU newer than Turing (RTX 30 series or newer) with
    at least 4 GB of memory, and driver 580.65.06 or newer (`nvidia-smi` shows
    the driver version). On a computer without one,
    `pixi install -m manipulate/curobo` fails. The main workspace is not
    affected.

## Install the environment { #install }

From the repository root:

```bash
pixi install -m manipulate/curobo          # about 12 GB, in manipulate/curobo/.pixi/
pixi run -m manipulate/curobo check        # plan with cuRobo's example robot
```

`-m manipulate/curobo` selects the cuRobo workspace. The first `check`
compiles cuRobo's GPU kernels, which takes about two minutes. Later runs reuse
the compiled kernels.

## Build Walkie's model { #build-the-model }

Build the main workspace first (`pixi run build`): xacro needs it to find
`walkie_description`. Then, from the repository root:

```bash
mkdir -p manipulate/curobo/build
pixi run xacro description/robots/gz_walkie.urdf.xacro ros2_control:=mock \
  > manipulate/curobo/build/walkie.urdf
pixi run xacro manipulate/openarm_bimanual_moveit_config/config/openarm_bimanual.srdf \
  > manipulate/curobo/build/walkie.srdf
pixi run -m manipulate/curobo build-model
```

The xacro commands run in the main workspace. `build-model` writes the model
to `manipulate/curobo/build/walkie.yml` in about 90 seconds. Git ignores
`manipulate/curobo/build/`.

Run all four commands again after you change the URDF, the SRDF, or
`manipulate/openarm_bimanual_moveit_config/config/joint_limits.yaml`.

!!! note
    If the robot runs with `right_joint2_fixed:=true`, add that argument to
    both xacro commands.

## Check the model { #plan-test }

```bash
pixi run -m manipulate/curobo plan-test
```

`plan-test` plans between the SRDF's named poses of the `both_arms_lift`
group. It plans for both arms with the lift, then for the left arm with the
lift while the right arm holds still. For each plan it prints the planning
time, the motion's duration, and the lift's top speed and acceleration
against their limits. It exits with status 1 if a plan fails.

??? info "Results on an RTX 3080 Ti Laptop GPU"
    All six plans stay within MoveIt's limits in `joint_limits.yaml` (lift
    0.03 m/s and 0.02 m/s², arms 1.0 rad/s²) and end within 1 mm of the goal
    hand positions.

    | Plan | Planning time | Motion duration |
    | --- | --- | --- |
    | Both arms and lift: home to hands_up | 34 ms | 4.0 s |
    | Both arms and lift: home to tray | 34 ms | 4.0 s |
    | Both arms and lift: home to basket (lift 0.74 m to 0.30 m) | 34 ms | 18.4 s |
    | Both arms and lift: basket to home, joint goal | 32 ms | 17.5 s |
    | Left arm and lift, right arm held: home to pre-place | 33 ms | 3.9 s |
    | Left arm and lift, right arm held: home to basket | 33 ms | 18.1 s |

    Planning times are the average of three runs after warm-up. Creating and
    warming up the first planner takes about 30 s, or about 60 s when cuRobo
    first compiles its kernels in a new environment.

## Plan from Python { #plan-from-python }

Run Python in the cuRobo workspace, from the repository root:
`pixi run -m manipulate/curobo python my_script.py`. This example moves the
left hand 10 cm forward and keeps the right hand where it is, around a table:

```python
import torch
import yaml

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState, Pose

model = yaml.safe_load(open("manipulate/curobo/build/walkie.yml"))
config = MotionPlannerCfg.create(
    robot=model,
    # Obstacles in the base_footprint frame. A pose is x, y, z, qw, qx, qy, qz.
    scene_model={"cuboid": {"table": {"dims": [0.6, 1.0, 0.04],
                                      "pose": [0.9, 0.0, 0.72, 1, 0, 0, 0]}}},
    collision_cache={"cuboid": 8},
    graph_planner_algorithm="rrt",
    interpolation_buffer_size=1460,
)
# TrajOpt plans about 80 steps of at most this many seconds (default 0.2).
config.trajopt_solver_config.maximum_trajectory_dt = 0.4
planner = MotionPlanner(config)
planner.warmup(enable_graph=True)

# Start from the model's default pose (the SRDF home), 0.1 mm inside the joint limits.
limits = planner.kinematics.config.kinematics_config.joint_limits.position
q = planner.default_joint_state.position.view(1, -1)
q = torch.clamp(q, limits[0] + 1e-4, limits[1] - 1e-4)
start = JointState.from_position(q, joint_names=planner.joint_names)

# Goal: the left hand 10 cm forward, the right hand where it is.
hands = planner.compute_kinematics(start).tool_poses.to_dict()
left = hands["openarm_left_hand"]
hands["openarm_left_hand"] = Pose(position=left.position + left.position.new_tensor([0.10, 0.0, 0.0]),
                                  quaternion=left.quaternion)
result = planner.plan_pose(GoalToolPose.from_poses(hands), start)

if result is not None and result.success.any():
    trajectory = result.get_interpolated_plan()  # JointState, a waypoint every 0.025 s
    print(trajectory.joint_names, trajectory.position.shape)
```

`manipulate/curobo/scripts/plan_test.py` shows more: joint-space goals, and a
planner for one arm while the other holds still.

Keep these rules when you plan with the model:

- **Keep start states 0.1 mm inside the joint limits.** cuRobo checks joint
  limits with no tolerance, and most SRDF poses have the lift exactly at its
  top (0.7435 m). After float32 rounding, every plan from such a state fails.
- **Raise `maximum_trajectory_dt` to 0.4.** With cuRobo's default of 0.2 s,
  a plan can last about 16 s, but a full lift move at 0.03 m/s takes about
  18 s. Every plan that needs longer fails. `MotionPlannerCfg.create` does
  not pass this setting on, so set it on `config.trajopt_solver_config`, and
  raise `interpolation_buffer_size` with it (1460 waypoints for 0.4 s).
- **Plan to named poses with `plan_cspace`.** With a hand-pose goal, IK may
  reach the same hand poses at another lift height. Planned from basket to
  the hand poses of home, the lift ended at 0.678 m instead of 0.7435 m.
- **Lock the lift when it must stay still.** In the plans above that only
  move the arms, the lift dips by up to 14 mm and comes back. Add
  `lift_joint` to the model's `lock_joints` to plan the arms alone.
- **Trajectories include the locked joints.** `trajectory.joint_names` lists
  all 18 joints. The head servo and the fingers keep their locked values.

## Limitations { #limitations }

- **No ROS interface.** There is no planner node or MoveIt plugin yet, and
  nothing executes cuRobo's plans.
- **The mast is not checked against the elbows or the upper arms.** In the
  SRDF poses hands_up, tray, pre-place and basket, the right elbow is 4 mm
  from the mast's collision box, closer than spheres can model. The model
  skips the mast against both elbows (`openarm_*_link4`), and the SRDF
  already skips it against the upper arms (`openarm_*_link3`). MoveIt checks
  the elbows.
- **Spheres are larger than the collision meshes.** cuRobo can reject a pose
  that MoveIt accepts when links pass within a few millimetres.
- **Fixed head and grippers.** The model holds the head servo at 0 and both
  grippers open.

## Update the environment { #update-the-environment }

Edit `manipulate/curobo/pixi.toml`, then re-lock on a computer with an NVIDIA
GPU and about 20 GB of free disk:

```bash
pixi lock -m manipulate/curobo
```

Commit `manipulate/curobo/pixi.toml` and `manipulate/curobo/pixi.lock`
together. Changing only `[tasks]` does not need a re-lock.

??? info "Why cuRobo has its own pixi workspace"
    cuRobo is a PyPI package from GitHub (`nvidia-curobo`, tag `v0.9.0`), not a
    conda package. To lock a PyPI package from source, pixi builds it, and to
    build it pixi first installs the whole environment: PyTorch for CUDA 12
    and the CUDA libraries. That install needs an NVIDIA GPU, or pixi refuses
    it.

    In the main `pixi.toml`, every `pixi add`, `pixi update` or re-lock solves
    every environment again. With a cuRobo environment there, each of them
    would install the CUDA environment, and fail on a computer without an
    NVIDIA GPU. In its own workspace, only changes to
    `manipulate/curobo/pixi.toml` need a GPU.

    `manipulate/curobo/pixi.toml` pins the same RoboStack build set as the
    main workspace (`ros2-distro-mutex = "0.19.*"`) and sets the same
    middleware (`RMW_IMPLEMENTATION=rmw_zenoh_cpp`). It declares one platform,
    `linux-64` with `cuda = "12"`, so pixi picks CUDA 12 builds of PyTorch.
    `pixi lock --check -m manipulate/curobo` works on any computer.

??? info "How `build-model` makes the model"
    `manipulate/curobo/scripts/build_model.py` runs three steps:

    1. **Planning URDF** (`build/walkie_planning.urdf`). The script removes the
       `ros2_control` and Gazebo tags and fixes the omni wheels. It copies the
       position and velocity limits from `joint_limits.yaml`, which widens
       joint4 and joint7 by 0.02 rad and limits the lift to 0.03 m/s. It gives
       the head servo a velocity limit, because the URDF's 0 makes cuRobo
       fail. It also makes mesh paths relative to `description/`.
    2. **Sphere fit** (`build/walkie_spheres.yml`). cuRobo's robot builder
       (`curobo.examples.getting_started.build_robot_model`) fits about 400
       spheres to the visual meshes, with a fixed seed.
    3. **Refinement** (`build/walkie.yml`):
        - The script refits four links from their collision geometry. The two
          wrist-camera brackets get 4 spheres each, where the first fit gave
          about 60 tiny spheres covering 2 to 6% of the part. For `lift_link`
          and `base_link` (the base and the mast), coverage rises from 80% to
          93% and from 51% to 77%. Only 8% of the points on the base's sphere
          surfaces lie outside its collision geometry.
        - Self-collision skips the pairs the SRDF disables, the mast against
          both elbows, jointed neighbours, and pairs that touch in the home
          pose. That is 288 pairs. cuRobo's default random pruning is off: it
          had skipped arm-to-arm pairs that its samples never saw collide.
        - The default pose is the SRDF's `home` of `both_arms_lift`.
          Accelerations come from `joint_limits.yaml`: arms 1.0 rad/s², lift
          0.02 m/s².
        - IK and the graph planner weigh lift motion 30 times more than arm
          motion. With equal weights, IK picked solutions at other lift
          heights, which cost seconds of lift travel.
        - The head servo is locked at 0 and both grippers are locked open.
