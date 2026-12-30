# narrow_passages

Test world for Nav2 (MPPI) in tight spaces. Walls only; scene and map are generated
together by `authoring/make_world.py`, so they always match.

| Spawn | Scenario | Goal used by `run_scenario.py` |
| --- | --- | --- |
| `doors` (default) | Open strip with a 0.80 m door at x=4 and a 0.65 m door at x=8, met head-on | (10.5, 1.5, 0°) |
| `side_door` | 1.05 m corridor, then a 90° turn through a 0.80 m door at x=6 into the big room | (6.0, 6.2, 90°) |

The strip between the two lanes (y 3–4) is solid. It was a corridor narrowing to 0.70 m;
`CORRIDOR_LANE = True` in `authoring/make_world.py` brings it back. The big room has a thin
dark wall across its middle (y = 7, x 2.0–9.35) for following a person around it.

## Watch it

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd                                   # terminal 1
pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py \
  world:=narrow_passages spawn:=doors                                        # terminal 2: MuJoCo + Nav2 + RViz
pixi run python simulation/mujoco/worlds/narrow_passages/authoring/run_scenario.py doors \
  --goal 4.7 1.5 90                                                          # terminal 3
```

The last command sends a goal just behind the 0.80 m door with a 90° heading: the robot
turns sideways while it is still in the doorway. Without `--goal` it sends the scenario's
goal above. You can also send goals with RViz's **Nav2 Goal**.

`run_scenario.py` prints, per passage, how far the robot's heading was from straight
through (`max |yaw err|`), its crab angle (direction of travel in the robot frame), and how
much of MPPI's command passed the collision monitor. `--csv FILE` keeps every sample.

## Follow a person

```bash
pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py world:=narrow_passages spawn:=doors
pixi run ros2 run robot_navigation human_follower_node.py --ros-args -p use_sim_time:=true
pixi run python simulation/mujoco/worlds/narrow_passages/authoring/run_follow.py
```

`run_follow.py` walks a stand-in person: it publishes the TF frame `detected_human` and
moves the red sphere `person` in MuJoCo (pose on `/mujoco/mocap/person/pose`, applied by
`walkie_mujoco_plugins/MocapPosePlugin`). The sphere floats at 1.7 m and has no collisions,
so Nav2 does not see it as an obstacle. At the end the script prints, per phase, how far the
robot faced away from the person and how far behind it was, and per door how far it was
turned from straight through.

| `--route` | The person walks |
| --- | --- |
| `tour` (default) | Through the 0.80 m and 0.65 m doors, up the east gap, west along the side corridor, through the side door, then a loop around the room's middle wall (about 5 min) |
| `short` | Through the 0.80 m door, a step sideways, then back diagonally |
| `doors` | Through the 0.80 m and 0.65 m doors only |
| `click` | You walk it: in RViz pick **Publish Point** (toolbar) and click on the map; the person walks to each point in turn, also through walls. `--start X Y` sets where it starts (default 1.4 m ahead of the robot). Ctrl+C ends it |
| `diagonal` | Launch with `spawn:=side_door`. Through the side door, then 3 m off to the side of it, so the robot reaches the door while the person stands diagonally to it |

The follower selects the `FollowPerson` controller; add `-p controller:=FollowPath` to
compare with the normal one. In RViz, a **TF** display shows the person.

## Change the world

Edit the constants in `authoring/make_world.py`, then:

```bash
pixi run python simulation/mujoco/worlds/narrow_passages/authoring/make_world.py
pixi run world-validate narrow_passages --robot
pixi run world-overlay narrow_passages --check-navigation
```

The installed files are links to these (symlink install), so a regenerated scene or map
applies at the next launch.
