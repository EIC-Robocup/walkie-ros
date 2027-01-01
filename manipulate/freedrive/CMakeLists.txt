cmake_minimum_required(VERSION 3.16)
project(walkie_freedrive LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
set(DEPS controller_interface hardware_interface kdl_parser orocos_kdl_vendor pluginlib rclcpp rclcpp_lifecycle realtime_tools
  std_msgs std_srvs urdf)
foreach(dep ${DEPS})
  find_package(${dep} REQUIRED)
endforeach()

# Control law without ROS, plus its C API for the MuJoCo simulation (ctypes).
add_library(walkie_freedrive_core SHARED src/freedrive_core.cpp src/freedrive_core_c.cpp
  src/gripper_core.cpp)
target_compile_features(walkie_freedrive_core PUBLIC cxx_std_17)
target_include_directories(walkie_freedrive_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)

add_library(walkie_freedrive_controller SHARED src/freedrive_controller.cpp
  src/gripper_freedrive_controller.cpp)
target_link_libraries(walkie_freedrive_controller PUBLIC walkie_freedrive_core
  controller_interface::controller_interface hardware_interface::hardware_interface
  kdl_parser::kdl_parser orocos-kdl
  pluginlib::pluginlib rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle
  realtime_tools::realtime_tools ${std_msgs_TARGETS} ${std_srvs_TARGETS} urdf::urdf)
pluginlib_export_plugin_description_file(controller_interface walkie_freedrive_plugin.xml)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS walkie_freedrive_core walkie_freedrive_controller
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY config launch sounds DESTINATION share/${PROJECT_NAME})

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/freedrive.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_freedrive_core test/test_freedrive_core.cpp)
  target_link_libraries(test_freedrive_core walkie_freedrive_core)
  ament_add_gtest(test_gripper_core test/test_gripper_core.cpp)
  target_link_libraries(test_gripper_core walkie_freedrive_core)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_payload test/test_payload.py)
  ament_add_pytest_test(test_joy test/test_joy.py)
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(${DEPS})
ament_package()
