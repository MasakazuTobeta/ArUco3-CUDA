# SPDX-License-Identifier: Apache-2.0
# Native tag36h11 video search used by both standalone CPU libraries.
include_guard(GLOBAL)
add_library(aruco3_tag36h11_video OBJECT)
foreach(source IN ITEMS detector video_detector stationary_print_search motion_regions
        kalibr_grid_search isolated_ink noisy_ink noisy_print_search guide_average
        dense_board_search entering_strip_search large_board_search automatic_search)
  target_sources(aruco3_tag36h11_video PRIVATE "${CMAKE_CURRENT_LIST_DIR}/${source}.cpp")
endforeach()
target_compile_features(aruco3_tag36h11_video PRIVATE cxx_std_17)
target_include_directories(aruco3_tag36h11_video PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include"
  "${CMAKE_CURRENT_LIST_DIR}/../../include" "${CMAKE_CURRENT_LIST_DIR}/../../cpu")
target_link_libraries(aruco3_tag36h11_video PRIVATE opencv_core opencv_imgproc)
