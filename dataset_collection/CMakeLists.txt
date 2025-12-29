cmake_minimum_required(VERSION 3.1.0)

project(MiniMarket)

find_package(PCL REQUIRED COMPONENTS)
find_package(VTK REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
find_package(realsense2 REQUIRED)

include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})

add_definitions(${PCL_DEFINITIONS})

#set (CMAKE_CXX_FLAGS "-O2 -Wall")
#set (CMAKE_CXX_STANDARD 11)
SET(CMAKE_CXX_FLAGS "-std=c++17")

set(DEPENDENCIES realsense2)

add_executable(minimarket_dataset_collection minimarket_dataset_collection.cpp)

target_link_libraries(minimarket_dataset_collection ${DEPENDENCIES} ${PCL_LIBRARIES} ${OpenCV_LIBS} ${realsense2_LIBRARY})
