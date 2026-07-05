cmake_minimum_required(VERSION 3.8)
project(local_reconstruction_msgs)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(
  ${PROJECT_NAME}
  "msg/BBox3D.msg"
  "msg/NormalFilterParams.msg"
  "msg/RGBDImageParams.msg"
  "msg/TSDFVolumeParams.msg"
  "srv/StartReconstruction.srv"
  "srv/StopReconstruction.srv"
  DEPENDENCIES
  geometry_msgs
  std_msgs)

ament_export_dependencies(
  geometry_msgs
  rosidl_default_runtime
  std_msgs)

ament_package()
