// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/core.hpp>
namespace aruco3cuda::cpu::detail {
/// Test whether a Gray8 image agrees locally with a repeating, two-level checker pattern.
/// @param gray Native Gray8 frame.
/// @param minimum_contrast Required separation of the two levels.
/// @return Whether the sampled field fits the repeating pattern.
/// Example input: Uniform frame and positive contrast threshold. Example output: false.
/// Ownership: Caller owns the arguments. Synchronization: Synchronous CPU call.
bool matches_periodic_background(const cv::Mat& gray, int minimum_contrast);
}  // namespace aruco3cuda::cpu::detail
