// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include "cpu_detector.hpp"

namespace aruco3cuda::cpu::detail {
/// Decode quadrilaterals inside a changed native crop. Coordinates are local to the crop.
/// @param crop Native Gray8 region.
/// @param result Receives decoded IDs and ordered corners.
/// Example input: A crop containing one verified print. Example output: Its ID and local corners.
/// Ownership: Caller owns the arguments. Synchronization: Synchronous CPU call.
void read_registered_prints(const cv::Mat& crop, CpuResult& result);
/// Reacquire a print at an old location by checking its native outline and decoding its current
/// payload.
bool recover_registered_print(const cv::Mat& image, const std::vector<cv::Point2f>& previous,
                              CpuResult& result);
/// Integrate native outer-edge intensities and accept a refit after current payload verification.
void refine_compact_print_area(const cv::Mat& image, int id, int minimum_contrast,
                               float maximum_side_px, std::array<cv::Point2f, 4>& corners);
/// Refit supported outer edges of an already decoded print on the current native frame.
/// @param image Current native Gray8 image.
/// @param id Previously decoded marker ID.
/// @param corners Four ordered native corners, updated if verification succeeds.
/// Example input: An unsupported edge. Example output: Original corners.
/// Ownership: Caller owns the arguments. Synchronization: Synchronous CPU call.
void refine_registered_print(const cv::Mat& image, int id, std::vector<cv::Point2f>& corners);
}  // namespace aruco3cuda::cpu::detail
