// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_distant_print_options.hpp"

namespace aruco3cuda::cpu::detail {
// Refine one decoded current-image print whose narrow and wide edge fits disagree.
void refine_camera_rim(const cv::Mat& image, int id, std::vector<cv::Point2f>& corners,
                       const CpuDistantPrintOptions& options);
}  // namespace aruco3cuda::cpu::detail
