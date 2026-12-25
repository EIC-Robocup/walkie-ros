# MonoPi demo

Move Walkie around by hand in simulation and watch the `MonoPi` planner avoid obstacles. Walkie stands in front of
a table with a box in MuJoCo. In RViz you drag its hands and base to where you want them, and MonoPi plans the
motion around whatever the head camera sees.

`MonoPi` is a MoveIt planning pipeline: a GPU optimizer proposes a smooth path, MoveIt checks it, and OMPL plans
whatever the optimizer cannot solve. How it works:
[walkie_hybrid_planner](../../manipulate/monopi/walkie_hybrid_planner/README.md).

## Set up (once)

You need the workspace installed ([Getting Started](../../docs/getting-started.md)) and an NVIDIA GPU. From the
repository root:

```bash
pixi run build-pkg walkie_hybrid_planner walkie_monopi_demo robot_bringup openarm_bimanual_moveit_config
cd manipulate/monopi/walkie_hybrid_planner
pixi run uv venv --python python3.12 --system-site-packages && pixi run uv sync   # PyTorch, about 6.6 GB
cd -
```

## Start

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd                        # terminal 1
pixi run ros2 launch walkie_monopi_demo monopi_demo.launch.py     # terminal 2
```

The MuJoCo window opens first, and RViz follows about 15 seconds later. Wait until terminal 2 shows
`hybrid_optimizer_server ... ready`: about 30 seconds more, or about 3 minutes the very first time. Until then OMPL
plans everything.

Do not run it together with Nav2: both would publish `map` -> `odom`.

To use the same markers on the real robot, see [On the real robot](#on-the-real-robot).

## Your first motion

1. In RViz, find the marker on the **right hand**. The hand starts below the tabletop, so drag the **up arrow** first.
2. A ghost robot shows the goal. When you let go it should be **green**.
3. **Right-click the blue sphere** on the hand and choose **Plan & Execute**. The arm moves in MuJoCo and RViz.

Then try: reaching over the table next to the red box, moving both hands at once, or driving the base with the disc
on the floor.

For marker goals use the markers' right-click menu, not the **Plan & Execute** button of the MotionPlanning panel. The
panel does not know about the markers, so with its goal at `<current>` nothing moves. The panel is for named poses.

## Go to a named pose

In the MotionPlanning panel, **Planning** tab: choose the **Planning Group**, pick the pose under **Goal State**, then
press the panel's **Plan & Execute**.

| Group | Poses |
|---|---|
| `whole_body`, `both_arms_lift` | `home`, `hands_up`, `standby`, `pre-place`, `tray`, `basket`, `basket_hold` |

With `whole_body` the arms and lift go to the pose and the base ends where it is now: the poses do not include the base.
The markers move back onto the robot by themselves, unless you have dragged one.

## The markers

| Marker | Drag | Moves |
|---|---|---|
| Right hand, left hand | Arrows | The hand along the world axes: up is always straight up |
| Right hand, left hand | Rings | The hand around the gripper's own axes |
| Base (disc on the floor) | Arrows, ring | The base; arms and lift stay as they are |

Goals add up: drag the right hand, then the left hand, then the base, and one Plan & Execute moves them together.

| Ghost colour | Meaning |
|---|---|
| Green | Reachable and free: ready to run |
| Orange | Reachable, but something collides; the terminal says what. Move a marker a little |
| Red | Out of reach. The ghost shows the closest pose found, so it does not line up with the marker. The yellow text above the marker says how far off the hand is and which joint is at its limit |

Tilting a gripper far from its start turns red soonest: that uses wrist joints 6 (±45°) and 7 (±90°). Turning it about
the direction it points rarely does. Whole body mode reaches much more, unless you dragged the base marker: that holds
the base where you put it until **Reset to current**.

| Right-click menu | What it does |
|---|---|
| Plan & Execute | Plans to the goal and runs it. Refuses orange and red goals |
| Plan only | Plans without moving. RViz loops the path. Dragging a marker, changing the mode or Reset drops the plan |
| Execute plan | Runs the path of the last Plan only. Refuses if the robot has moved since or something is in the way now, and stops if something gets in the way |
| Reset to current | Puts the markers back on the robot |
| Mode: arm + lift | Default. A hand goal moves the arm and the lift; the base stays |
| Mode: whole body | A hand goal may also move the base to get there |

If a motion fails or stops, the markers stay where you put them, so you can choose Plan & Execute again.

## On the real robot

`monopi_robot.launch.py` gives the same RViz markers, menu and modes on the real robot. An earlier version ran
on the real robot with the right arm only; the current `speed`, Plan only and `self_margin` were tested with a fake robot.
Start `Zenoh`, lift homing and `real_omnibot.launch.py` first
([Real Robot](../../docs/guides/real-robot.md#bringup-order)), but not `moveit_only.launch.py` or
`moveit_hybrid.launch.py`: this launch replaces them. Then:

```bash
export ROS_DOMAIN_ID=23
pixi run build-pkg walkie_monopi_demo                              # once
pixi run ros2 launch walkie_monopi_demo monopi_robot.launch.py
```

**Keep someone at the power switch.** In whole body mode, or when you drag the base marker, the wheels turn, and those
commands do not pass Nav2's collision monitor: nothing stops the base for people or obstacles the head camera does not
see. Start with **Mode: arm + lift** and moves of a few centimetres.

| Argument | Default | |
|---|---|---|
| `arms` | `both` | `right` or `left`: use only this arm, see below |
| `speed` | `0.1` | Speed and acceleration of the arms and base, up to `1.0`. It limits every plan of this `move_group`, also those of the RViz panel and the commander. The lift always moves at its own 3 cm/s |
| `map_frame` | `odom` | Planning frame. `odom` needs no Nav2; `map` needs its localization |
| `ground_filter_z` | `0.10` | Obstacles below this height (m) are ignored |
| `self_margin` | `0.10` | Camera points this close (m) to the robot model count as the robot. The real arm's own points reach 7 cm. Raise it if a motion stops with `<octomap> - openarm_...`; obstacles closer than this to the robot are not seen |
| `check_motors` | `true` | Refuse marker motions while an arm motor has never answered. `false` only with fake arm hardware |

Also `use_rviz`, `optimizer_device` and `default_pipeline`, as below.

**With one broken arm:** `arms:=right` ignores the left arm completely (`arms:=left` the right one). It gets no marker,
no motor check and no commands, and neither MoveIt nor the optimizer checks it for collisions. The menu has one more
entry, **Mode: arm only**, which keeps the lift and the base still.

> **Secure the ignored arm first**, clear of the base, the lift's travel and the working arm. It hangs on the lift: in
> **arm + lift** (the default) and **whole body** mode it moves with the robot, and nothing stops it from hitting something.
> `real_omnibot.launch.py` still sends it to its home pose at startup.

- **Red text "NO MOTOR FEEDBACK" over the robot:** the listed motors do not answer, so the arm is not where RViz shows it.
  Check the arm's power and CAN cables, then restart the bringup. The check covers the markers only: do not use the
  MotionPlanning panel either until it is fixed. It does not notice a motor that stops answering later.
- **The lift does not follow the planned timing.** Its driver goes straight to the last point at its own speed, so arm
  and lift can be out of step. Leave room around the arms. When a motion is stopped, the lift still goes on to its target.
- The launch does not tilt the head. Point it at the workspace yourself, or MoveIt does not see the obstacles there.
- `right_joint2_fixed:=true` is not supported: the markers' IK needs that joint.

## Compare with OMPL

```bash
pixi run ros2 launch walkie_monopi_demo monopi_demo.launch.py default_pipeline:=ompl
```

Terminal 2 shows who made each plan:

```
[walkie_hybrid_planner]: right_arm_lift: optimizer path in 0.265 s (1 seed, candidate 0, 3 Chaikin rounds)
[walkie_hybrid_planner]: right_arm_lift: optimizer: no collision-free path (4 seeds) -> fallback ompl_interface/OMPLPlanner
```

## Launch arguments

| Argument | Default | |
|---|---|---|
| `default_pipeline` | `MonoPi` | Planner of the markers: `MonoPi` or `ompl` |
| `headless` | `false` | `true`: no MuJoCo window |
| `use_rviz` | `true` | |
| `optimizer_device` | `cuda` | `cpu` works, but most plans then time out into OMPL |
| `head_tilt` | `0.65` | Head camera angle in rad, positive is down. With less, the camera misses the table's front edge |
| `ground_filter_z` | `0.25` | Obstacles below this height (m) are ignored |
| `start_delay` | `15.0` | Seconds before MoveIt starts; the simulation must be up |

## Change the scene

Edit `worlds/table_box/scene.xml`: move the box, or add your own. A body with `<freejoint/>` can be pushed. Keep the
plane named `floor` and `angle="radian"`, and add no `<include>`. Check it, then restart the launch (new files also
need `pixi run build-pkg walkie_monopi_demo`):

```bash
pixi run world-validate table_box --worlds-dir simulation/monopi_demo/worlds --robot
```

## If something goes wrong

| What you see | What to do |
|---|---|
| Every plan fails at once, or a motion stops with "path to execute became invalid" | MoveIt sees an obstacle in the way. If nothing is there, clear old voxels: `pixi run ros2 service call /clear_octomap std_srvs/srv/Empty` |
| A goal stays orange next to the robot | The IK does not avoid collisions, so a hand can end up in the base. Move that hand outward or up |
| Nothing happens on Plan & Execute | Check that `rmw_zenohd` runs, and that the ghost is green |
| The hand touches the table although the plan was clear | The simulated arms sag about 2 cm. Leave some room |
| The gripper's side hits something | MoveIt's shape of the wrist-camera bracket is 4 cm wide, but the visible bracket is 17 cm wide. Leave room beside the grippers |

MoveIt only knows obstacles the head camera has seen, and ignores anything within 4 cm of an arm.

## Files

| File | |
|---|---|
| `launch/monopi_robot.launch.py` | The same interface on the real robot |
| `launch/monopi_demo.launch.py` | Starts the simulation, localization from ground truth, MoveIt with MonoPi, and RViz |
| `scripts/hand_teleop.py` | The markers. Goals come from the DLS IK of package `walkie_ik` (`manipulate/monopi/walkie_ik`): null-space DLS, then two plainer solvers if it stops short (`cascade.py`) |
| `scripts/base_trajectory_controller.py` | Drives the base along `whole_body` trajectories on `/cmd_vel` |
| `scripts/ground_filter.py` | Removes the floor and the robot from the camera cloud before MoveIt's octomap |
| `config/move_group.yaml` | MoveIt parameters of the demo: base controller, base speed limits, octomap |
| `worlds/table_box/` | The table and box (a [named world](../../docs/guides/simulation-mujoco.md#add-a-named-world)) |
| `test/check_hand_teleop.py` | Drags the markers of a freshly started demo (it assumes the start pose) and checks the result: `pixi run python simulation/monopi_demo/test/check_hand_teleop.py` |

`monopi_demo.launch.py` is simulation only: `ground_truth_localization.py` and the ground-truth pose do not exist on the real robot.
