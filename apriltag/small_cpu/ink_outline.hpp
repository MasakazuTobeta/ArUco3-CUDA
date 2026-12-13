// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bounded_quad_approximation.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

class InkOutline {
public:
    template <int Maximum>
    bool approximate(const std::vector<cv::Point>& contour, cv::Rect box,
                     std::vector<cv::Point>& polygon) {
        cv::convexHull(contour, this->hull_);
        if (this->hull_.size() < 4)
            return false;
        const double tolerance = .025 * cv::arcLength(this->hull_, true);
        const bool bounded = this->hull_.size() <= kClosedPathMaximumVertices &&
                             std::max(box.width, box.height) <= kClosedPathMaximumExtent;
        return approximate_closed_polygon<Maximum>(this->hull_, tolerance, bounded, polygon);
    }

private:
    std::vector<cv::Point> hull_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
