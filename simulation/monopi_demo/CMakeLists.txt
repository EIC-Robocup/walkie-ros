cmake_minimum_required(VERSION 3.12)
project(walkie_monopi_demo NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  scripts/base_trajectory_controller.py
  scripts/ground_filter.py
  scripts/hand_teleop.py
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch rviz worlds DESTINATION share/${PROJECT_NAME})

ament_package()
