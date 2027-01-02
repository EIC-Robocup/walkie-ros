# home_arena

A RoboCup@Home-like arena for person following: 8 m × 6 m, four rooms split by a cross of
walls, one 0.90 m opening in each wall arm (the minimum door width of the RoboCup@Home 2026
rules), furniture in the rooms. Scene and map are
generated together by `authoring/make_world.py`, so they always match.

| Opening | Centre | Crossed (person's loop) |
| --- | --- | --- |
| Bottom (wall x = 4) | (4.0, 1.05) | West to east |
| Right (wall y = 2.5) | (6.6, 2.5) | South to north |
| Top (wall x = 4) | (4.0, 4.85) | East to west |
| Left (wall y = 2.5) | (1.8, 2.5) | North to south |

The robot spawns in the bottom-left room at (1.0, 1.3), facing +x (spawn `start`).

## Watch the robot follow a person around the rooms

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd                                              # 1
pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py world:=home_arena       # 2
pixi run ros2 run robot_navigation human_follower_node.py --ros-args -p use_sim_time:=true   # 3
pixi run python simulation/mujoco/worlds/narrow_passages/authoring/run_follow.py --route home_loop   # 4
```

Start 3 once 2 shows `Managed nodes are active`. The red sphere walks a loop through all
four openings at 0.2 m/s (about 75 s a lap) until Ctrl+C, then the script prints, per lap
and opening, how long the robot's centre was in it and how far it was turned from straight
through. The person script lives with `narrow_passages`; `--route click` also works here.

## Change the world

Edit the constants in `authoring/make_world.py`, then:

```bash
pixi run python simulation/mujoco/worlds/home_arena/authoring/make_world.py
pixi run world-validate home_arena --robot
pixi run world-overlay home_arena --check-navigation
```
