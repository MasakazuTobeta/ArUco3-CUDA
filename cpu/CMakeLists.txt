# SPDX-License-Identifier: Apache-2.0
# Experimental CPU detector. No CUDA objects or runtime libraries are linked.
include("${CMAKE_CURRENT_SOURCE_DIR}/../apriltag/small_cpu/component_target.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/../apriltag/small_cpu/video_target.cmake")
target_link_libraries(aruco3_tag36h11_video PRIVATE aruco3cuda::coverage)
add_library(aruco3cuda_cpu STATIC
  $<TARGET_OBJECTS:aruco3_tag36h11_video>
  cpu_registered_print.cpp
  cpu_registered_region_search.cpp
  cpu_repeated_print_rim.cpp
  cpu_repeated_print_search.cpp
  cpu_returning_view_windows.cpp
  cpu_returning_view_search.cpp
  cpu_camera_reacquisition.cpp
  cpu_returning_view_guard.cpp
  cpu_cut_print_search.cpp
  cpu_sparse_ink_region.cpp
  cpu_sparse_ink_regional.cpp
  cpu_stationary_field_search.cpp
  $<TARGET_OBJECTS:aruco3_component_proposals>
  cpu_exposure_bracket.cpp
  cpu_camera_rim.cpp
  cpu_distant_print_search.cpp
  cpu_distant_print_bands.cpp
  cpu_distant_print_payload.cpp
  cpu_native_tile_mask.cpp
  ../apriltag/small_cpu/coarse_mask.cpp
  cpu_local_component_mask.cpp
  cpu_coarse_component_search.cpp
  cpu_tag36h11_video.cpp
  cpu_video_alignment.cpp
  cpu_detector.cpp
  cpu_video_detector.cpp
  cpu_boundary_search.cpp
  cpu_contrast_region_search.cpp
  cpu_boundary_cell_regions.cpp
  cpu_textured_boundary_search.cpp
  cpu_fine_boundary_search.cpp
  cpu_dense_field_search.cpp
  cpu_panning_field_search.cpp
  cpu_periodic_field.cpp
  cpu_sparse_board_plane.cpp
  cpu_sparse_board_search.cpp
  cpu_photo_print_search.cpp
  cpu_printed_board_search.cpp
  cpu_compact_board_search.cpp
  ../apriltag/small_cpu/border_search.cpp
  ../apriltag/small_cpu/curved_edges.cpp
  ../apriltag/small_cpu/grid_alignment.cpp
  ../apriltag/small_cpu/geometry.cpp
  ../apriltag/small_cpu/small_tag_refinement.cpp
  ../src/dictionary/generated/dict_apriltag_36h11.cpp
  cpu_grid_refine.cpp
  cpu_box_sample.cpp
  cpu_edge_regions.cpp
  cpu_component_candidates.cpp
  cpu_grouping.cpp
  cpu_contours.cpp
  cpu_sparse_pyramid.cpp
  cpu_threshold.cpp
  ../hybrid/cpu_candidates.cpp
  ../src/core/config.cpp
  ../src/core/status.cpp)
add_library(aruco3cuda::cpu ALIAS aruco3cuda_cpu)
option(ARUCO3CPU_NEON_EDGE_SAMPLES "Use Advanced SIMD for interior CPU quad edge samples on little-endian AArch64" ON)
if(ARUCO3CPU_NEON_EDGE_SAMPLES)
  target_compile_definitions(aruco3cuda_cpu PRIVATE ARUCO3CPU_NEON_EDGE_SAMPLES=1)
endif()
target_compile_features(aruco3cuda_cpu PUBLIC cxx_std_17)
target_include_directories(aruco3cuda_cpu
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include
  PRIVATE ${PROJECT_SOURCE_DIR}/hybrid ${PROJECT_SOURCE_DIR}/apriltag/small_cpu
          ${PROJECT_SOURCE_DIR}/apriltag/small_cpu/include)
target_include_directories(aruco3cuda_cpu SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aruco3cuda_cpu
  PUBLIC ${OpenCV_LIBS}
  PRIVATE aruco3cuda::warnings aruco3cuda::coverage)

option(ARUCO3CPU_X86_EDGE_SAMPLES "Use SSE2 or AVX2 for interior CPU quad edge samples on x86" ON)
if(ARUCO3CPU_X86_EDGE_SAMPLES)
  target_compile_definitions(aruco3cuda_cpu PRIVATE ARUCO3CPU_X86_EDGE_SAMPLES=1)
endif()

add_executable(aruco3cuda_cpu_benchmark benchmark.cpp)
target_link_libraries(aruco3cuda_cpu_benchmark
  PRIVATE aruco3cuda::cpu aruco3cuda::util aruco3cuda::corpusgen
          aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_apriltag_contour_sequence ../apriltag/benchmark/contour_sequence.cpp)
target_link_libraries(aruco3cuda_apriltag_contour_sequence
  PRIVATE aruco3cuda::cpu aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_aruco_video_sequence ../apriltag/benchmark/aruco_video_sequence.cpp)
target_link_libraries(aruco3cuda_aruco_video_sequence
  PRIVATE aruco3cuda::cpu aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_cpu_resources resource_probe.cpp)
target_link_libraries(aruco3cuda_cpu_resources
  PRIVATE aruco3cuda::cpu aruco3cuda::util aruco3cuda::warnings aruco3cuda::coverage)

find_package(Threads REQUIRED)
add_executable(aruco3cuda_cpu_video video_benchmark.cpp)
target_link_libraries(aruco3cuda_cpu_video
  PRIVATE aruco3cuda::cpu aruco3cuda::util Threads::Threads
          aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_cpu_video_tracking_trial video_tracking_trial.cpp)
target_link_libraries(aruco3cuda_cpu_video_tracking_trial
  PRIVATE aruco3cuda::cpu aruco3cuda::util aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_cpu_video_entry_audit ../tools/cpu_quality/video_entry_audit.cpp)
target_link_libraries(aruco3cuda_cpu_video_entry_audit
  PRIVATE aruco3cuda::cpu aruco3cuda::warnings aruco3cuda::coverage)

add_executable(aruco3cuda_cpu_photo_entry_audit ../tools/cpu_quality/photo_entry_audit.cpp)
target_link_libraries(aruco3cuda_cpu_photo_entry_audit
  PRIVATE aruco3cuda::cpu aruco3cuda::warnings aruco3cuda::coverage)

# Architecture tuning is explicit and never changes floating-point semantics.
option(ARUCO3CPU_NATIVE "Tune the experimental CPU library for the build host" OFF)
set(aruco3cpu_native_flag "")
if(ARUCO3CPU_NATIVE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(aruco3cpu_native_flag "-mcpu=native")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86)$")
    set(aruco3cpu_native_flag "-march=native")
  else()
    message(FATAL_ERROR "ARUCO3CPU_NATIVE is not supported on ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  target_compile_options(aruco3cuda_cpu PRIVATE "${aruco3cpu_native_flag}")
  target_compile_options(aruco3_tag36h11_video PRIVATE "${aruco3cpu_native_flag}")
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" aruco3cpu_build_type)
target_compile_definitions(aruco3cuda_cpu_benchmark PRIVATE
  ARUCO3CPU_BUILD_FLAGS="${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${aruco3cpu_build_type}} ${aruco3cpu_native_flag}")
