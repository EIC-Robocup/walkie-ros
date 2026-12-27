# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.22)
project(openarm_bimanual_moveit_config)

find_package(ament_cmake REQUIRED)
find_package(moveit_core REQUIRED)
find_package(pluginlib REQUIRED)

# Planning response adapter listed in config/ompl_planning.yaml.
add_library(unwrap_base_heading SHARED src/unwrap_base_heading.cpp)
target_compile_features(unwrap_base_heading PRIVATE cxx_std_17)
target_compile_options(unwrap_base_heading PRIVATE -Wall -Wextra -Wpedantic)
ament_target_dependencies(unwrap_base_heading moveit_core pluginlib)
install(TARGETS unwrap_base_heading DESTINATION lib)
pluginlib_export_plugin_description_file(moveit_core planning_response_adapters.xml)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_gtest(test_unwrap_base_heading test/test_unwrap_base_heading.cpp)
  ament_target_dependencies(test_unwrap_base_heading moveit_core pluginlib)
  target_link_libraries(test_unwrap_base_heading moveit_core::moveit_test_utils)
  # Checks that every link/joint named in the SRDF exists in the walkie URDF.
  ament_add_pytest_test(test_srdf_urdf_contract test/test_srdf_urdf_contract.py
    TIMEOUT 120)
  # The base part of whole_body* trajectories, against a simulated base.
  ament_add_pytest_test(test_base_trajectory_controller test/test_base_trajectory_controller.py
    TIMEOUT 120)
endif()

ament_package()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/launch")
  install(
    DIRECTORY launch
    DESTINATION share/${PROJECT_NAME}
    PATTERN "setup_assistant.launch" EXCLUDE)
endif()

install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
# Started by moveit_only.launch.py hybrid_planning:=true.
install(PROGRAMS scripts/hybrid_planning_relay.py DESTINATION lib/${PROJECT_NAME})
# Started by moveit_only.launch.py with a map frame (whole_body* groups).
install(PROGRAMS scripts/base_trajectory_controller.py scripts/whole_body_executor.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES .setup_assistant DESTINATION share/${PROJECT_NAME})
