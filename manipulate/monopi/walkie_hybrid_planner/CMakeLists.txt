cmake_minimum_required(VERSION 3.16)
project(walkie_hybrid_planner)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometric_shapes REQUIRED)
find_package(octomap REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/OptimizePath.srv"
  "srv/SolveIK.srv"
  DEPENDENCIES geometry_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

# MoveIt planner plugin: walkie_hybrid_planner/HybridPlanner
add_library(walkie_hybrid_planner_plugin SHARED src/hybrid_planner.cpp)
target_compile_features(walkie_hybrid_planner_plugin PUBLIC cxx_std_17)
target_include_directories(walkie_hybrid_planner_plugin PRIVATE ${OCTOMAP_INCLUDE_DIRS})
target_link_libraries(walkie_hybrid_planner_plugin
  ${cpp_typesupport_target}
  moveit_core::moveit_planning_interface
  moveit_core::moveit_planning_scene
  moveit_core::moveit_robot_state
  moveit_core::moveit_robot_trajectory
  moveit_core::moveit_collision_detection
  moveit_core::moveit_kinematic_constraints
  moveit_core::moveit_utils
  pluginlib::pluginlib
  rclcpp::rclcpp
  geometric_shapes::geometric_shapes
  ${OCTOMAP_LIBRARIES}
)
pluginlib_export_plugin_description_file(moveit_core walkie_hybrid_planner_plugin.xml)
install(TARGETS walkie_hybrid_planner_plugin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

# Optimizer (Python module) and its node
ament_python_install_package(walkie_hybrid_optimizer)
install(PROGRAMS
  scripts/hybrid_optimizer_server
  examples/chula_demo.py
  scripts/ground_filter.py
  scripts/ground_truth_localization.py
  scripts/octomap_shift_guard.py
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  # The installed planner plugin, against a stand-in optimizer service.
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_heading_across_pi test/test_heading_across_pi.cpp TIMEOUT 120)
  target_link_libraries(test_heading_across_pi
    ${cpp_typesupport_target}
    moveit_core::moveit_planning_interface
    moveit_core::moveit_planning_scene
    moveit_core::moveit_test_utils
    pluginlib::pluginlib
    rclcpp::rclcpp
  )
  find_package(ament_cmake_pytest REQUIRED)
  # The launch_testing pytest plugins import every test file of the folder. Without PyTorch, test_optimizer.py then
  # skips this test too, so they are switched off here.
  ament_add_pytest_test(test_moveit_hybrid_launch test/test_moveit_hybrid_launch.py TIMEOUT 120
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")
  ament_add_pytest_test(test_octomap_shift_guard test/test_octomap_shift_guard.py TIMEOUT 60
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")
  # needs PyTorch from the package's venv (see README.md); without it the test is not added
  set(_venv_site "${CMAKE_CURRENT_SOURCE_DIR}/.venv/lib/python3.12/site-packages")
  if(EXISTS "${_venv_site}")
    ament_add_pytest_test(test_optimizer test/test_optimizer.py TIMEOUT 300
      APPEND_ENV PYTHONPATH=${_venv_site})
  else()
    message(STATUS "walkie_hybrid_planner: no venv at ${_venv_site}, optimizer tests not added")
  endif()
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
