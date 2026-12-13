// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/imgproc.hpp>

#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

class OutlineHull {
public:
    void build(const std::vector<cv::Point>& contour, const cv::Rect&,
               std::vector<cv::Point>& hull) {
        cv::convexHull(contour, hull);
    }
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
