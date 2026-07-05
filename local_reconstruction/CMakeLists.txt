cmake_minimum_required(VERSION 3.8)
project(local_reconstruction)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Open3D REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(local_reconstruction_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)

add_executable(local_reconstruction src/local_reconstruction_node.cpp)
target_include_directories(local_reconstruction PRIVATE ${OpenCV_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS})
target_link_libraries(local_reconstruction ${OpenCV_LIBRARIES})
if(TARGET Open3D::Open3D)
  target_link_libraries(local_reconstruction Open3D::Open3D)
else()
  target_include_directories(local_reconstruction PRIVATE ${Open3D_INCLUDE_DIRS})
  target_link_libraries(local_reconstruction ${Open3D_LIBRARIES})
endif()
ament_target_dependencies(local_reconstruction
  geometry_msgs
  local_reconstruction_msgs
  rclcpp
  sensor_msgs
  std_msgs
  tf2
  tf2_eigen
  tf2_geometry_msgs
  tf2_ros
  visualization_msgs)

install(TARGETS local_reconstruction DESTINATION lib/${PROJECT_NAME})

ament_package()
