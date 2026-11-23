cmake_minimum_required(VERSION 3.8)
project(openarm_bimanual_commander_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(example_interfaces REQUIRED)
find_package(my_robot_interfaces REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(moveit_ros_warehouse REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(octomap REQUIRED)

add_executable(benchmark_collision src/benchmark_collision.cpp)
ament_target_dependencies(benchmark_collision
  rclcpp
  moveit_core
  moveit_ros_planning
)

# Collision, IK and planning timings near the whole-body demo's table, in one
# process. Started by run_planning_benchmark.launch.py in openarm_bimanual_moveit_config.
add_executable(benchmark_planning src/benchmark_planning.cpp)
ament_target_dependencies(benchmark_planning
  rclcpp
  moveit_core
  moveit_ros_planning
)
target_include_directories(benchmark_planning PRIVATE ${OCTOMAP_INCLUDE_DIRS})
target_link_libraries(benchmark_planning ${OCTOMAP_LIBRARIES})

add_executable(commander src/commander_template.cpp)
ament_target_dependencies(commander
  rclcpp
  moveit_ros_planning_interface
  example_interfaces
  my_robot_interfaces
  rclcpp_action
  control_msgs
  moveit_msgs
  moveit_core
  action_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

# Serves /base_controller/follow_joint_trajectory for whole-body plans. Reads the
# multi_dof_trajectory part and drives the base through Nav2's collision monitor.
add_executable(whole_body_base_follower src/whole_body_base_follower.cpp)
ament_target_dependencies(whole_body_base_follower
  rclcpp
  rclcpp_action
  control_msgs
  geometry_msgs
  nav2_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)
# Bounds the acceleration and jerk of the base commands. MoveIt depends on it already.
find_package(ruckig REQUIRED)
target_link_libraries(whole_body_base_follower ruckig::ruckig)

# move_group loads this under base_mode:=whole_body, ahead of time parameterization.
add_library(unwrap_planar_heading SHARED src/unwrap_planar_heading.cpp)
ament_target_dependencies(unwrap_planar_heading moveit_core pluginlib)
pluginlib_export_plugin_description_file(moveit_core planning_response_adapters.xml)
install(TARGETS unwrap_planar_heading
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# The OMPL planning pipeline's planning plugin: ompl_interface/OMPLPlanner plus
# BIT*, ABIT*, AIT*, EIT* and AORRTC, which MoveIt 2.12.4 does not register.
find_package(moveit_planners_ompl REQUIRED)
# The conda build of moveit_planners_ompl 2.12.4 installs its headers in
# include/moveit_planners but exports include/moveit_planners_ompl, which does not
# exist, and CMake refuses an imported target with a missing include directory.
get_target_property(_ompl_interface_includes moveit_planners_ompl::moveit_ompl_interface INTERFACE_INCLUDE_DIRECTORIES)
set(_ompl_interface_includes_found "")
foreach(_dir IN LISTS _ompl_interface_includes)
  if(NOT EXISTS "${_dir}" AND _dir MATCHES "/moveit_planners_ompl$")
    string(REGEX REPLACE "/moveit_planners_ompl$" "/moveit_planners" _dir "${_dir}")
  endif()
  list(APPEND _ompl_interface_includes_found "${_dir}")
endforeach()
set_target_properties(moveit_planners_ompl::moveit_ompl_interface PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_ompl_interface_includes_found}")
add_library(informed_trees_planner SHARED src/informed_trees_planner.cpp)
target_link_libraries(informed_trees_planner moveit_planners_ompl::moveit_ompl_interface)
ament_target_dependencies(informed_trees_planner moveit_core pluginlib)
pluginlib_export_plugin_description_file(moveit_core planner_managers.xml)
install(TARGETS informed_trees_planner
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

add_executable(pick_and_place_isaac src/pick_and_place_isaac.cpp)
ament_target_dependencies(pick_and_place_isaac
  rclcpp
  rclcpp_action
  tf2_ros
  tf2_msgs
  my_robot_interfaces
  moveit_ros_planning_interface
  moveit_msgs
)

add_executable(pick_and_place_isaac2 src/pick_and_place_isaac2.cpp)
ament_target_dependencies(pick_and_place_isaac2
  rclcpp
  rclcpp_action
  tf2_ros
  tf2_msgs
  my_robot_interfaces
  moveit_ros_planning_interface
  moveit_msgs
  visualization_msgs
)

# CLI tool to author + save a named OrientationConstraint into the MoveIt
# warehouse (the half RViz's MotionPlanning panel is missing). Uses the
# warehouse_ros plugin loader; the sqlite backend is loaded at runtime.
add_executable(save_named_constraint src/save_named_constraint.cpp)
ament_target_dependencies(save_named_constraint
  rclcpp
  moveit_ros_warehouse
  warehouse_ros
  moveit_msgs
  tf2
  tf2_geometry_msgs
)

install(TARGETS commander whole_body_base_follower pick_and_place_isaac pick_and_place_isaac2 save_named_constraint benchmark_collision benchmark_planning
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  src/commander_interactive.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME commander_interactive
)

install(PROGRAMS
  src/whole_body_demo.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME whole_body_demo
)

install(PROGRAMS
  src/whole_body_marker.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME whole_body_marker
)

install(PROGRAMS
  src/commander_benchmark.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME commander_benchmark
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_whole_body_goal test/test_whole_body_goal.cpp)
  ament_add_gtest(test_collision_matrix_edit test/test_collision_matrix_edit.cpp)
  ament_target_dependencies(test_collision_matrix_edit moveit_core moveit_msgs)
  find_package(Eigen3 REQUIRED)
  ament_add_gtest(test_dls_ik test/test_dls_ik.cpp)
  target_link_libraries(test_dls_ik Eigen3::Eigen)
  ament_add_gtest(test_dls_ik_moveit test/test_dls_ik_moveit.cpp)
  ament_target_dependencies(test_dls_ik_moveit moveit_core geometry_msgs)
  target_link_libraries(test_dls_ik_moveit moveit_core::moveit_test_utils)

  find_package(ros_testing REQUIRED)
  # The real move_group and commander against stub controllers. They need a running
  # Zenoh router, see docs/guides/testing.md.
  install(PROGRAMS
    test/whole_body_stub_world.py
    DESTINATION lib/${PROJECT_NAME}
    RENAME whole_body_stub_world
  )
  add_ros_test(test/whole_body_option.test.py TIMEOUT 600)
  add_ros_test(test/whole_body_gate.test.py TIMEOUT 900)
  add_ros_test(test/whole_body_plan_only.test.py TIMEOUT 300)
  add_ros_test(test/whole_body_clock.test.py TIMEOUT 300)
  add_ros_test(test/whole_body_stopping.test.py TIMEOUT 600)
  add_ros_test(test/whole_body_follower.test.py TIMEOUT 180)
  add_ros_test(test/arm_ik_first.test.py TIMEOUT 300)
  add_ros_test(test/gripper_octomap_allowance.test.py TIMEOUT 300)
  add_ros_test(test/collision_toggles.test.py TIMEOUT 300)
  add_ros_test(test/whole_body_marker.test.py TIMEOUT 300)
  add_ros_test(test/whole_body_marker_client.test.py TIMEOUT 120)
endif()

ament_package()
