# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(aruco3_apriltag_small_cpu LANGUAGES CXX)

find_package(OpenCV 4.14.0 EXACT CONFIG REQUIRED COMPONENTS core imgproc)

get_filename_component(repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${CMAKE_CURRENT_SOURCE_DIR}/component_target.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/video_target.cmake")
add_library(aruco3_apriltag_small_cpu STATIC
  $<TARGET_OBJECTS:aruco3_tag36h11_video>
  exposure_bracket.cpp
  grid_alignment.cpp
  curved_edges.cpp
  border_search.cpp
  coarse_mask.cpp
  $<TARGET_OBJECTS:aruco3_component_proposals>
  geometry.cpp
  small_tag_refinement.cpp
  "${repository_root}/cpu/cpu_grid_refine.cpp"
  "${repository_root}/cpu/square_tag_optical_fit.cpp"
  "${repository_root}/src/dictionary/generated/dict_apriltag_36h11.cpp")
add_library(aruco3cuda::apriltag_small_cpu ALIAS aruco3_apriltag_small_cpu)
target_compile_features(aruco3_apriltag_small_cpu PUBLIC cxx_std_17)
target_include_directories(aruco3_apriltag_small_cpu
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${repository_root}/include" "${repository_root}/cpu")
target_link_libraries(aruco3_apriltag_small_cpu PUBLIC opencv_core PRIVATE opencv_imgproc)

option(ARUCO3APRILTAG_PACKED_EDGE_SAMPLES
  "Use SIMD for interior robust edge refinement on supported CPUs" ON)
if(ARUCO3APRILTAG_PACKED_EDGE_SAMPLES)
  target_compile_definitions(aruco3_apriltag_small_cpu
    PRIVATE ARUCO3APRILTAG_PACKED_EDGE_SAMPLES=1)
endif()
option(ARUCO3APRILTAG_NEON_NARROW_EDGE_SAMPLES
  "Use Advanced SIMD for interior AprilTag narrow edge samples on little-endian AArch64" ON)
if(ARUCO3APRILTAG_NEON_NARROW_EDGE_SAMPLES)
  target_compile_definitions(aruco3_apriltag_small_cpu
    PRIVATE ARUCO3APRILTAG_NEON_NARROW_EDGE_SAMPLES=1)
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
endif()
if(BUILD_TESTING)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND AND EXISTS "${repository_root}/tools/test_apriltag_augment.py")
    add_test(NAME aruco3_apriltag_augment
      COMMAND "${Python3_EXECUTABLE}" -B "${repository_root}/tools/test_apriltag_augment.py")
  endif()
  add_executable(aruco3_apriltag_local_midrange_test local_midrange_test.cpp)
  target_include_directories(aruco3_apriltag_local_midrange_test PRIVATE
    "${repository_root}/include" "${repository_root}/cpu")
  target_link_libraries(aruco3_apriltag_local_midrange_test PRIVATE
    aruco3_apriltag_small_cpu opencv_imgproc)
  add_test(NAME aruco3_apriltag_local_midrange COMMAND aruco3_apriltag_local_midrange_test)
  add_executable(aruco3_apriltag_code_index_test code_index_test.cpp)
  target_include_directories(aruco3_apriltag_code_index_test PRIVATE "${repository_root}/include")
  target_link_libraries(aruco3_apriltag_code_index_test PRIVATE aruco3_apriltag_small_cpu)
  add_test(NAME aruco3_apriltag_code_index COMMAND aruco3_apriltag_code_index_test)
  add_executable(aruco3_apriltag_small_cpu_test detector_test.cpp)
  target_include_directories(aruco3_apriltag_small_cpu_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${repository_root}/include" "${repository_root}/cpu")
  target_link_libraries(aruco3_apriltag_small_cpu_test PRIVATE aruco3_apriltag_small_cpu)
  add_test(NAME aruco3_apriltag_small_cpu COMMAND aruco3_apriltag_small_cpu_test)
  add_executable(aruco3_apriltag_isolated_ink_test isolated_ink_test.cpp)
  target_include_directories(aruco3_apriltag_isolated_ink_test PRIVATE "${repository_root}/cpu")
  target_link_libraries(aruco3_apriltag_isolated_ink_test PRIVATE aruco3_apriltag_small_cpu)
  add_test(NAME aruco3_apriltag_isolated_ink COMMAND aruco3_apriltag_isolated_ink_test)
  add_executable(aruco3_apriltag_edge_retry_test edge_retry_test.cpp)
  target_include_directories(aruco3_apriltag_edge_retry_test PRIVATE "${repository_root}/include")
  target_link_libraries(aruco3_apriltag_edge_retry_test PRIVATE aruco3_apriltag_small_cpu opencv_imgproc)
  add_test(NAME aruco3_apriltag_edge_retry COMMAND aruco3_apriltag_edge_retry_test)
  add_executable(aruco3_apriltag_uniform_frame_test uniform_frame_test.cpp)
  target_include_directories(aruco3_apriltag_uniform_frame_test PRIVATE "${repository_root}/include")
  target_link_libraries(aruco3_apriltag_uniform_frame_test PRIVATE aruco3_apriltag_small_cpu)
  add_test(NAME aruco3_apriltag_uniform_frame COMMAND aruco3_apriltag_uniform_frame_test)
  add_executable(aruco3_apriltag_motion_regions_test motion_regions_test.cpp)
  target_link_libraries(aruco3_apriltag_motion_regions_test PRIVATE aruco3_apriltag_small_cpu opencv_imgproc)
  add_test(NAME aruco3_apriltag_motion_regions COMMAND aruco3_apriltag_motion_regions_test)
  add_executable(aruco3_apriltag_returning_views_test returning_views_test.cpp)
  target_include_directories(aruco3_apriltag_returning_views_test PRIVATE "${repository_root}/include")
  target_link_libraries(aruco3_apriltag_returning_views_test PRIVATE aruco3_apriltag_small_cpu)
  add_test(NAME aruco3_apriltag_returning_views COMMAND aruco3_apriltag_returning_views_test)
endif()

option(ARUCO3_APRILTAG_SMALL_BENCHMARK "Build the host sequence benchmark" OFF)
if(ARUCO3_APRILTAG_SMALL_BENCHMARK)
  find_package(OpenCV 4.14.0 EXACT CONFIG REQUIRED COMPONENTS imgcodecs objdetect)
  add_executable(aruco3cuda_apriltag_opencv_sequence ../benchmark/opencv_sequence.cpp)
  target_compile_features(aruco3cuda_apriltag_opencv_sequence PRIVATE cxx_std_17)
  target_link_libraries(aruco3cuda_apriltag_opencv_sequence PRIVATE opencv_imgcodecs opencv_objdetect)
  add_executable(aruco3cuda_apriltag_small_sequence ../benchmark/small_sequence.cpp)
  target_link_libraries(aruco3cuda_apriltag_small_sequence
    PRIVATE aruco3_apriltag_small_cpu opencv_imgcodecs)
endif()
