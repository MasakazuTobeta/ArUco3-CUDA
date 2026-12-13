# SPDX-License-Identifier: Apache-2.0
# A separately compiled scalar oracle retains the original arithmetic and border checks.
add_library(aruco3cpu_scalar_edge_oracle OBJECT ../../apriltag/small_cpu/geometry.cpp)
target_compile_definitions(aruco3cpu_scalar_edge_oracle PRIVATE
  refine_quad=scalar_reference_refine_quad
  refine_current_guide_quad=scalar_reference_refine_current_guide_quad)
target_include_directories(aruco3cpu_scalar_edge_oracle SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aruco3cpu_scalar_edge_oracle PRIVATE aruco3cuda::warnings aruco3cuda::coverage)
add_executable(aruco3cuda_cpu_tests
  $<TARGET_OBJECTS:aruco3cpu_scalar_edge_oracle> test_cpu_edge_samples.cpp
  test_cpu_prepared_scanner.cpp test_cpu_prepared_threshold.cpp
  test_cpu_prepared_detector.cpp test_cpu_prepared_alias.cpp
  test_cpu_returning_view_search.cpp
  test_cpu_photo_print_search.cpp
  test_cpu_detector.cpp test_cpu_exposure_bracket.cpp
  test_cpu_distant_print.cpp test_cpu_grid_refine.cpp test_cpu_threshold.cpp test_cpu_grouping.cpp
  test_cpu_accuracy_stress.cpp test_cpu_sparse_pyramid.cpp test_cpu_contours.cpp
  test_cpu_video_detector.cpp test_cpu_local_component_mask.cpp test_cpu_tag36h11_video.cpp test_cpu_repeated_print_rim.cpp test_cpu_stationary_field.cpp)
target_link_libraries(aruco3cuda_cpu_tests
  PRIVATE aruco3cuda::cpu aruco3cuda::corpusgen aruco3cuda::cpu_quality
    aruco3cuda::warnings aruco3cuda::coverage
    GTest::gtest GTest::gtest_main ${OpenCV_LIBS})
target_include_directories(aruco3cuda_cpu_tests SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_include_directories(aruco3cuda_cpu_tests PRIVATE
  ${PROJECT_SOURCE_DIR}/hybrid
  ${PROJECT_SOURCE_DIR}/apriltag/small_cpu
  ${PROJECT_SOURCE_DIR}/apriltag/small_cpu/include)
include(GoogleTest)
gtest_discover_tests(aruco3cuda_cpu_tests
  DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 600 LABELS cpu)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME cpu.measurement_tools
  COMMAND "${Python3_EXECUTABLE}" -m unittest discover
    -s "${CMAKE_CURRENT_SOURCE_DIR}" -p "test_*experiments.py" -v)
set_tests_properties(cpu.measurement_tools PROPERTIES TIMEOUT 120 LABELS "cpu;python")
