# SPDX-License-Identifier: Apache-2.0
# Native tag36h11 video search used by both standalone CPU libraries.
include_guard(GLOBAL)
add_library(aruco3_tag36h11_video OBJECT)
foreach(source IN ITEMS code_index detector video_detector stationary_print_search motion_regions
        kalibr_grid_search isolated_ink noisy_ink noisy_print_search guide_average compact_print_search
        dense_board_search entering_strip_search large_board_search automatic_search
        camera_print_search returning_views locked_wide_search optical_print_fit)
  target_sources(aruco3_tag36h11_video PRIVATE "${CMAKE_CURRENT_LIST_DIR}/${source}.cpp")
endforeach()
foreach(source IN ITEMS cpu_exposure_bracket cpu_camera_rim cpu_distant_print_bands
        cpu_distant_print_payload
        cpu_native_tile_mask cpu_video_alignment cpu_returning_view_guide
        cpu_returning_view_guard cpu_returning_view_windows cpu_camera_view_signature)
  target_sources(aruco3_tag36h11_video PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../cpu/${source}.cpp")
endforeach()
target_sources(aruco3_tag36h11_video PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/repeated_field_search.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/oblique_print_search.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../../cpu/cpu_box_sample.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../../cpu/cpu_local_component_mask.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../../cpu/cpu_repeated_print_rim.cpp")
target_compile_features(aruco3_tag36h11_video PRIVATE cxx_std_17)
target_include_directories(aruco3_tag36h11_video PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${CMAKE_CURRENT_LIST_DIR}/include"
  "${CMAKE_CURRENT_LIST_DIR}/../../include" "${CMAKE_CURRENT_LIST_DIR}/../../cpu")
target_link_libraries(aruco3_tag36h11_video PRIVATE opencv_core opencv_imgproc)
