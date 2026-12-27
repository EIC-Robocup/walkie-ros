cmake_minimum_required(VERSION 3.16)
project(walkie_ik)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Python module walkie_ik (the IK) and its ROS node
ament_python_install_package(walkie_ik)
install(PROGRAMS scripts/monopi_ik_server DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_goal_ik test/test_goal_ik.py TIMEOUT 120)
  ament_add_pytest_test(test_ik_server test/test_ik_server.py TIMEOUT 120)
endif()

ament_package()
