cmake_minimum_required(VERSION 3.8)
project(sotif_final_pkg)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch runtime DESTINATION share/${PROJECT_NAME})
install(PROGRAMS
  scripts/environment_filter_node
  scripts/adaptive_gamma_node
  scripts/yolo_lane_node
  scripts/lane_maintenance_node
  scripts/command_guard_node
  DESTINATION lib/${PROJECT_NAME}
)
ament_package()
