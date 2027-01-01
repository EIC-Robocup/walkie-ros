# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Full documentation lives in `docs/` (MkDocs, published at https://eic-robocup-2026.github.io/walkie-ros/). Read the relevant page before changing a subsystem; the Migration Log (`docs/migrations/`) records why things are the way they are. When behavior or commands change, update the matching docs page in the same change.

## Environment

The workspace is managed by pixi + RoboStack Jazzy (`pixi.toml`, `pixi.lock`). The repository root is the colcon workspace. Never source `/opt/ros/*/setup.bash`: it shadows the pixi environment. Run ROS commands through `pixi run` (or inside `pixi shell`); activation sources `install/setup.bash`.

`pixi.toml` pins `ros2-distro-mutex = "0.19.*"` (RoboStack build set `_25`) so that `pixi add`/`pixi update` cannot move every ROS package to another build set. Changing the pin requires `pixi install` and `pixi run clean && pixi run build` (`build-pkg` is not enough); see `docs/guides/pixi.md`. Do not `pip install` into the pixi env.

## Build

```bash
pixi install                          # create .pixi/envs/default from pixi.lock
pixi run build-setup [workers]        # initial setup build (default: 1 worker; e.g. pixi run build-setup 3)
pixi run build                        # setup + colcon build --symlink-install
pixi run setup-real                   # pull real-robot hardware repos (ZED wrapper) from walkie_real.repos
pixi run build-pkg <pkg> [<pkg>...]   # rebuild selected packages
pixi run clean                        # remove build/ install/ log/
```

Add dependencies with `pixi add ros-jazzy-<name>` and commit `pixi.toml` and `pixi.lock` together. `pixi.lock` is `merge=binary`: resolve lock conflicts by re-locking, not by hand. Real-robot hardware packages (e.g. ZED wrapper) are managed via `walkie_real.repos` (`pixi run setup-real`).

## Running

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd          # one Zenoh router per machine; pixi sets RMW_IMPLEMENTATION=rmw_zenoh_cpp

pixi run ros2 launch robot_simulation gzsim_omnibot.launch.py     # Gazebo
pixi run ros2 launch robot_bringup nav_sim_omnibot.launch.py      # Gazebo + Nav2
pixi run ros2 launch robot_bringup mujoco_omnibot.launch.py       # MuJoCo + controllers + RViz [headless:=true]
pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py   # MuJoCo + Nav2 (blank map, odometry-only, no AMCL)
pixi run ros2 launch robot_bringup nav_mujoco_omnibot.launch.py world:=chula_pat14_6   # named world + map + AMCL [variant:=baked]
pixi run ros2 launch robot_bringup real_omnibot.launch.py         # real robot
pixi run ros2 launch robot_bringup lift_homing.launch.py [mock:=true]

pixi run mjcf          # regenerate description/mujoco/walkie.xml from the xacro
pixi run mjcf-view     # open description/mujoco/scene.xml in the MuJoCo viewer
pixi run world-validate chula_pat14_6 --robot          # check a named world offline (no build)
pixi run world-overlay chula_pat14_6 --check-navigation # draw it over its map
```

Real robot CAN interfaces are set up persistently by `scripts/setup_device/` (udev rules + systemd units): `can2` = CubeMars wheels and the lift motor, `can0`/`can1` = OpenArm (CAN FD). The lift node needs the uv venv in `bringup/` (`pixi run uv venv --python python3.12 --system-site-packages && pixi run uv sync`); `lift_homing.launch.py` adds it to `PYTHONPATH`.

## Tests

```bash
pixi run test --packages-select <pkg>
pixi run colcon test-result --verbose
pixi run python -m pytest description/test/test_description.py description/test/test_mjcf.py   # after a build
pixi run test --packages-select robot_bringup --ctest-args " -LE" linter   # world loader + every installed MuJoCo world
```

pytest is pinned below 9 (pytest 9 rejects the Jazzy launch_testing plugins). `description/test/test_mjcf.py` fails when `walkie.xml` is stale: rerun `pixi run mjcf` after changing the xacro and commit the regenerated file. `test_description.py` checks every ros2_control mode against its controller YAML (`CONTROLLER_PAIRINGS`); known mismatches are strict xfails.

## Docs

```bash
pixi run docs          # serve http://127.0.0.1:8000 (separate `docs` environment, no ROS)
pixi run docs-build    # mkdocs build --strict; broken links and anchors fail
```

New pages must be added to `nav` in `mkdocs.yml`. Admonition bodies are indented 4 spaces. Pages are answer-first: commands, required steps, and breaking warnings stay visible; background, internals, and long tables go in closed `??? info "Descriptive title"` blocks (see "Writing conventions" in `docs/migrations/03-documentation.md`). Keep linked headings outside collapsibles; when renaming one, keep its anchor with `{ #old-anchor }`.

## Architecture

### Packages

| Directory | Package(s) | Role |
|-----------|-----------|------|
| `bringup/` | `robot_bringup` | Top-level launch files and config; Python package `robot_bringup` (MuJoCo `world_loader`, `mujoco_launch`); lift homing node (TMotorCANControl), ZED watchdog |
| `description/` (submodule) | `walkie_description` | URDF/Xacro, meshes (Git LFS), ros2_control controller YAMLs, MuJoCo model and generator |
| `hardware/actuator/` | `cubemars_hardware`, `dynamixel_hardware_interface`, `dynamixel_interfaces`, `dynamixel_sdk`, `openarm_hardware`, `openarm_can` (submodule), `topic_based_ros2_control` (submodule) | ros2_control hardware plugins and drivers |
| `hardware/lidar/` | `urg_node2`, `lakibeam1`, `dual_laser_merger`, `robot_self_filter`, `unitree_lidar_ros2` | Hokuyo (front) + Lakibeam (rear) merged into `/scan`; point cloud self-filter |
| `manipulate/` | `openarm_bimanual_moveit_config`, `openarm_bimanual_commander_cpp`, `my_robot_interfaces` | MoveIt for the bimanual OpenArm + lift; commander action/service node |
| `manipulate/freedrive/` | `walkie_freedrive` | Arm freedrive: ros2_control controller `walkie_freedrive/FreedriveController` + `freedrive.py` script |
| `manipulate/freedrive_rviz/` | `walkie_freedrive_rviz` | RViz panel with the freedrive (soft stop) button, in `bringup/config/rviz/default.rviz` |
| `manipulate/monopi/` | `walkie_hybrid_planner`, `walkie_ik` | MonoPi: MoveIt pipeline `MonoPi` (GPU trajectory optimizer, OMPL fallback; own PyTorch venv) and its goal IK (null-space DLS, service `/monopi_ik/solve`); the commander uses both with `use_monopi:=true` |
| `navigation/` (submodule) | `robot_navigation`, Nav2 (`navigation/navigation2`, upstream main), `spatio_temporal_voxel_layer`, `openvdb_vendor` | Nav2 config, localization, SLAM, maps |
| `perception/` | `walkie_perception` | Detection, 3D pose and grasp services on the ZED camera (own venv, see `perception/README.md`) |
| `simulation/gazebo/` | `robot_simulation` | Gazebo worlds, launch, ros_gz bridge config (Gazebo only) |
| `simulation/mujoco/` | `walkie_mujoco_worlds` | Named MuJoCo worlds (`worlds/<name>/world.toml`, exported MJCF, map); offline tools in `tools/` (not installed) |
| `simulation/monopi_demo/` | `walkie_monopi_demo` | Interactive MonoPi demo in MuJoCo (`monopi_demo.launch.py`), and the same markers on the real robot (`monopi_robot.launch.py`: `odom` frame, slow, refuses to move while arm motors are silent; `arms:=right` ignores a broken left arm): own world `table_box`, RViz hand/base markers (`walkie_ik` DLS IK), base controller for `whole_body`, camera cloud filter |
| `simulation/freedrive_mujoco/` | (scripts, not a package) | MuJoCo + Tk GUI to tune freedrive with the mouse; calls the C++ core of `walkie_freedrive` via ctypes |
| `tools/` | `joy_interface`, `walkie_tf`, `walkie_tf_interfaces` | Joystick teleop, TF lookup service |

### Key design points

**ros2_control**: All actuators go through ros2_control. The mode is the xacro arg `ros2_control` in `description/robots/gz_walkie.urdf.xacro` (`real_robot`, `mock`, `gazebo`, `topic_base`, `mujoco`); each mode pairs with a YAML in `description/config/ros2_controller/` (`real_controllers.yaml`, `sim_controllers.yaml`, `isaac_controllers.yaml`, `mujoco_controllers.yaml`). The joint state broadcaster is named `joint_broad`. Omni base: `omni_wheel_drive_controller`, `robot_radius` 0.185.

**MuJoCo**: `description/scripts/build_mjcf.py` expands the xacro with `ros2_control:=mujoco` and applies an MjSpec overlay. Omni wheels are capsules with explicit `<pair>` contacts against a plane floor named `floor` (anisotropic friction only works capsule-vs-plane). Collisions are off per geom via contype/conaffinity classes; never use the global `contact="disable"` flag (it also disables the wheel pairs). The ros2_control runtime, `mujoco_ros2_control` 0.1.2, is in the pixi lock (`mujoco = "3.15.*"` must match its `mujoco_vendor`); it runs as its own `ros2_control_node` (package `mujoco_ros2_control`), started by `bringup/launch/mujoco_omnibot.launch.py` (Nav2: `nav_mujoco_omnibot.launch.py`). Camera and lidar plugin parameters are in `bringup/config/mujoco/mujoco_plugins.yaml` (it also publishes the robot's ground-truth pose on `/ground_truth/free_joint_states`, read only by sim tools such as `walkie_hybrid_planner`'s `ground_truth_localization.py`); `mujoco_omnibot.launch.py` sets the `dual_laser_merger` parameter `publish_on_empty_cloud: True` so `/scan` publishes in the empty scene (the real robot keeps the default `false`). The head 3D lidar (Unitree 4D L2) is the sensor `unitree_l2` of the MuJoCo extension `mujoco.plugin.lidar` (`ros-jazzy-mujoco-3d-lidar`, in `pixi.toml`), written into `walkie.xml` by the generator, so every load of `walkie.xml` needs the extension (use pixi's `mujoco`, not one from pip). `Mujoco3dLidarPlugin` publishes it on `/unilidar/cloud` (organized, NaN for no hit, includes the robot); the launch runs `robot_self_filter` to `/unilidar/cloud/filtered`. Nav2 in simulation does not read it. The 2D lidars stay on `RangefinderLidarPlugin` because the extension cannot exclude the robot's own geoms. Named worlds: `world:=NAME` (both MuJoCo launches; `variant`, `spawn`, `spawn_pose`, `worlds_dir`) reads `simulation/mujoco/worlds/<name>/world.toml` from the installed `walkie_mujoco_worlds` share. `bringup/robot_bringup/world_loader.py` merges the scene with `walkie.xml` (robot first, wheel pairs from `scene.xml`, collision classes FLOOR/FURN/OBJ set per geom) and writes `world.xml` plus, for Nav2, `nav2.yaml` (AMCL initial pose = spawn) to `$ROS_HOME/mujoco_worlds/<world>/<variant>/`; with a world the Nav2 launch uses AMCL instead of the static `map`->`odom`. `<compiler>`, `<option>`, `<size>`, `<visual>`, `<statistic>` come from `walkie.xml`; dropped world values are logged; a world needs `angle="radian"`, no top-level `<default>` settings, no `<include>` or `<keyframe>`. `world` rejects a non-default `mujoco_model`/`map`. The launch moves only the MuJoCo process to X11 when both `WAYLAND_DISPLAY` and `DISPLAY` are set. See `docs/migrations/02-mujoco/` and `docs/guides/simulation-mujoco.md#add-a-named-world`.

**Nav2**: `navigation/navigation2` is upstream main. Every MPPI params file sets `FollowPath.Omni.plugin: "mppi::OmniMotionModel"` (required since the bump; new params files need it too). nav2_bringup's `navigation_launch.py` and `localization_launch.py` start no lifecycle manager, so the walkie launch files that include them start `lifecycle_manager_nav2` themselves. Robot launches wrap the Nav2 include in `SetRemap(cmd_vel -> cmd_vel_controller)`, so commands pass `velocity_smoother` and `collision_monitor` before `twist_mux` (`cmd_vel_nav`); joystick and keyboard bypass the monitor. Use `use_composition:=False` (composed `bringup_launch.py` can deadlock on Jazzy). The monitor's stop is `VelocityPolygonStop` (eight direction bands plus a rotation polygon, in the sim, real and restaurant params), so Nav2 can drive away after a stop. `FootprintApproach` uses the static physical footprint (the padded `published_footprint` froze Nav2). The progress checker allows 8 s for 0.5 m because `PolygonSlow` caps Nav2 at 0.12 m/s (0.24 m/s in the real params). In both real-robot params files `stvl_layer` is disabled (`enabled: false`) until the head camera joint is repaired, so the real local costmap marks only `/scan`. Under Fast DDS the restaurant params (the default of `mapping_Nav2_real.launch.py`) fail to configure `controller_server` (`voxel_layer` and STVL both publish `local_costmap/voxel_grid`); the real params set `voxel_layer.publish_voxel_map: False` and start under both middlewares. `nav2_loopback.launch.py` activates only after an initial pose on `/initialpose`. See `docs/migrations/05-nav2-repair.md` and `docs/guides/navigation.md`.

**MoveIt in MuJoCo**: `moveit_only.launch.py hardware_type:=mujoco` defaults to `map_frame:=map` (SRDF expanded with a planar virtual joint `map` -> `base_footprint`, read from TF, so Nav2 must run; planning frame and octomap in `map`) and `hybrid_planning:=true`. The octomap reads only the head camera cloud (`config/sensors_3d_mujoco.yaml`, `point_subsample: 16`, 2.5 m): `/zed_head/zed_node/point_cloud/cloud_registered`, made by `depth_image_proc` in `mujoco_omnibot.launch.py`; no-hit pixels are ~110 m points, so use `PointCloudOctomapUpdater`, not the depth image updater. Hybrid planning (`moveit_hybrid_planning` 2.12.4, `config/hybrid_planner.yaml`; never name a config `*_planning.yaml`, `MoveItConfigsBuilder` loads those as pipelines) runs only group `both_arms_lift`, action `/run_hybrid_planning`. `scripts/hybrid_planning_relay.py` fills the global trajectory's empty start state and splits the local solution per controller (positions only); the global planner has its own container with process-wide scene-topic remaps; the local planner runs at 10 Hz with `stop_before_collision: true`. Both containers respawn and reload their components (the 2.12.4 manager kills its process on a double abort after a failed replan). With a map frame the SRDF also has group `whole_body` (planar `virtual_joint` + `both_arms_lift`; base limits `virtual_joint/x|y|theta` in `joint_limits.yaml`): `move_group` plans it (plan only, `workspace_parameters` bound the base), and `scripts/whole_body_executor.py` (action `/whole_body_executor/execute_trajectory`, `ExecuteTrajectory`) runs it: base on TF to `/cmd_vel` (twist_mux `common`, bypasses the collision monitor), arms/lift streamed per controller, one trajectory clock that slows while the base lags. The MuJoCo head depth image is ~15 % short (floor voxels at z ~0.17 m). See `docs/guides/manipulation.md#hybrid-planning` and `#whole-body-planning`.

**MonoPi pipeline**: `manipulate/monopi/walkie_hybrid_planner` is a MoveIt planner plugin (`walkie_hybrid_planner/HybridPlanner`) plus a Python/PyTorch node (`hybrid_optimizer_server`, run from the package's `.venv`, created with `pixi run uv venv --python python3.12 --system-site-packages && pixi run uv sync` in that folder). The plugin sends joint-goal requests to the optimizer, checks its candidate paths densely with MoveIt, and otherwise plans with OMPL using the `ompl` pipeline's parameters (`fallback_namespace: ompl`). `launch/moveit_hybrid.launch.py` runs `moveit_only.launch.py` unchanged and adds the pipeline to `move_group`'s parameters (the default pipeline stays `ompl`); callers opt in with `pipeline_id: MonoPi`. The service is in the same package, so the Python module is `walkie_hybrid_optimizer` (the name `walkie_hybrid_planner` belongs to the generated interfaces; `srv/SolveIK.srv` of the goal IK is defined there too). `moveit_hybrid.launch.py` declares its own arguments before `moveit_only`'s OpaqueFunction, which reads them. `manipulate/monopi/walkie_ik` is the goal IK (ament_cmake + Python module `walkie_ik`, MuJoCo kinematics from `walkie_description/mujoco/scene.xml`): `monopi_ik_server` (`/monopi_ik/solve`) collision-checks each goal with `/check_state_validity` and retries from the rest pose and home. `commander.launch.py use_monopi:=true` starts it and sets the commander parameter `use_monopi` (read per command): joint/named goals use pipeline `MonoPi`; single-arm pose goals go through the goal IK to a `MonoPi` joint goal; anything that fails falls back to the old pose target with the default pipeline. The old standalone full-body IK GUI and the benchmarks are local only, in the git-ignored `experiments/`. See `manipulate/monopi/README.md`.

**Freedrive**: `OpenArm_v10HW` exports `kp` and `kd` command interfaces per arm joint and gripper (reset to `control_gains.yaml`, effort and velocity to 0, when a controller releases them) and its KDL gravity model lumps everything below `kdl_end_link` (hand, fingers) into the last segment (`kdl_lump_subtree`, default true). `pixi run ros2 run walkie_freedrive freedrive.py [--arms left|right|both]` stops MoveIt/commander/MonoPi motion, swaps `<side>_joint_trajectory_controller` for `<side>_freedrive_controller` (kp=0, small kd, friction compensation, idle hold, limit walls; gravity stays in the hardware), and swaps back on Ctrl+C so the JTC holds the pose. The gripper is swapped too (`<side>_gripper_controller` for `<side>_gripper_freedrive_controller`, `gripper_core.cpp`, `--no-gripper` to skip): it keeps the squeeze it had, needs no heartbeat, and stays active after Ctrl+C while it holds an object; an object held at the start is weighed first (`payload.py`, `--payload KG` overrides) and carried through the controller parameter `payload_mass`, which the script zeroes when the gripper lets go; `--joy` makes freedrive a robot state and soft stop (`launch/freedrive_state.launch.py`, included by `real_omnibot.launch.py`, `use_freedrive:=true`): joystick button 1 (circle) from `/joy` or `/freedrive/set` toggles it, `/freedrive/state` reports `OFF|STARTING|FREEDRIVE|STOPPED`; switching on halts arms, lift (`lift/stop`), planning, Nav2 and the base (`/cmd_vel_stop`, twist_mux priority 255) and keeps halting until switched off (`FreedriveSession.hold`), also when freedrive cannot start; never cancel gripper goals before the swap (`GripperActionController` then drops the squeeze). Arms without kp/kd (mock) or with a joint reading exactly 0.0 (silent motor) are skipped. `left_use_fake_arm_hardware`/`right_use_fake_arm_hardware` on `real_omnibot.launch.py` mock one arm. Control law in `freedrive_core.cpp` (no ROS), shared with the MuJoCo sim. See `docs/guides/freedrive.md`.

**Lift homing**: `bringup/scripts/lift_homing_node.py` homes against the upper hard stop (current spike), then shapes commands with a software trapezoidal trajectory. `lift_homing_mock_node.py` provides the topics without CAN but not the `follow_joint_trajectory` action.

**Middleware**: `rmw_zenoh_cpp`. `pixi.toml` sets `RMW_IMPLEMENTATION=rmw_zenoh_cpp` in `[activation.env]`, so every `pixi run` and `pixi shell` uses Zenoh and replaces a value exported in the calling shell; override one command with `pixi run env RMW_IMPLEMENTATION=rmw_fastrtps_cpp <cmd>`. Nodes in separate processes need a running `rmw_zenohd` to discover each other. Team router config: `scripts/bringup/WALKIE_RMW_ZENOH_ROUTER_CONFIG.json5`, started by `scripts/bringup/connect_walkie_zenoh_router.sh`.

**Submodules**: `description/` and `navigation/` (with nested `navigation2` and `map`) use SSH URLs. Clone with `--recurse-submodules`, then `git submodule foreach --recursive git lfs pull`.

**CI**: `.github/workflows/ci.yml` runs on pushes to `main` and on every pull request. It checks out all submodules with their LFS files, installs the pixi environment from `pixi.lock` (`--locked`), builds the whole workspace including Nav2 (ccache, `BUILD_TESTING=OFF` except for the tested packages), starts a Zenoh router with the default config (the `topic_based_ros2_control` launch test needs it), and runs the tests of `walkie_description`, `openarm_bimanual_moveit_config`, `topic_based_ros2_control` and `robot_bringup` (MuJoCo world loader and every installed `walkie_mujoco_worlds` variant) without their lint tests. The gtest `topic_based_system_test` runs on Fast DDS, because it never calls `rclcpp::shutdown()` and aborts at exit under Zenoh. Lint tests of the first-party packages run but do not fail the job. `.github/workflows/docs.yml` publishes the docs site from `main`. CI no longer builds the Docker images in `docker/`. See `docs/guides/testing.md#ci`.

### Lift homing launch arguments

| Argument | Default | Notes |
|----------|---------|-------|
| `mock` | `false` | `true` = no CAN, instant homing |
| `motor_id` | `16` | CAN node ID |
| `homing_erpm` | `-8500` | ERPM toward upper hard stop |
| `lift_m_per_rad` | `-0.00012406` | Signed kinematic ratio, must match the hardware |
| `topic_position_commands` | `lift/cmd` | Input (`Float64MultiArray`: `[pos_cm, vel_cm_s, acc_cm_s2]`) |
| `topic_joint_states` | `lift/joint_states` | Output state topic |
