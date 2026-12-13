// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Refines the native-pixel positions of decoded square-tag corners.
#pragma once

#include <array>
#include <opencv2/core.hpp>

namespace aruco3cuda::square_tag {

// Fit one native-pixel optical correction to a decoded square grid. Cells are
// Gray8 (zero for black, nonzero for white), including the black border.
// Corners are clockwise in canonical cell order. Failure preserves them.
// The caller verifies the original oriented payload before publishing a fit.
bool fit_optical_grid(const cv::Mat& gray, const cv::Mat& cells,
                      std::array<cv::Point2f, 4>& corners);

}  // namespace aruco3cuda::square_tag
