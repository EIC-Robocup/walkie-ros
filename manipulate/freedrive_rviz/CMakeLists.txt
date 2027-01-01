cmake_minimum_required(VERSION 3.16)
project(walkie_freedrive_rviz LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
set(DEPS pluginlib rclcpp rviz_common std_msgs std_srvs)
foreach(dep ${DEPS})
  find_package(${dep} REQUIRED)
endforeach()
find_package(Qt5 REQUIRED COMPONENTS Widgets)

set(CMAKE_AUTOMOC ON)
add_library(${PROJECT_NAME} SHARED src/freedrive_panel.cpp)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_link_libraries(${PROJECT_NAME} PUBLIC Qt5::Widgets pluginlib::pluginlib rclcpp::rclcpp
  rviz_common::rviz_common ${std_msgs_TARGETS} ${std_srvs_TARGETS})
pluginlib_export_plugin_description_file(rviz_common plugins.xml)

install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)
ament_package()
