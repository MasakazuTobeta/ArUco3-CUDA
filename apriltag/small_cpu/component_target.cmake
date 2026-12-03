# SPDX-License-Identifier: Apache-2.0
# The two standalone CPU builds share the same packed connected-component geometry.
include_guard(GLOBAL)
add_library(aruco3_component_proposals OBJECT "${CMAKE_CURRENT_LIST_DIR}/component_candidates.cpp")
target_compile_features(aruco3_component_proposals PRIVATE cxx_std_17)
target_include_directories(aruco3_component_proposals PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/../../cpu")
target_link_libraries(aruco3_component_proposals PRIVATE opencv_core opencv_imgproc)
