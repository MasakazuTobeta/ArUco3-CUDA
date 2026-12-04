// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Fit the oriented cell edges against a pixel-area and blur model on the source.
// A lower residual is preferable among hypotheses for the same physical print.
// The caller must verify the oriented payload at the new corners.
bool fit_optical_print(const cv::Mat& gray, Detection& tag, float sigma, float& residual);

}  // namespace aruco3cuda::apriltag_small_cpu::detail
