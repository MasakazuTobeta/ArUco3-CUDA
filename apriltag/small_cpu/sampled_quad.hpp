// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "bounded_quad_approximation.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
struct CandidateQuad {
    cv::Rect bounds_;
    std::array<cv::Point, 4> corners_;
};

inline bool sampled_quad(const std::vector<cv::Point>& contour, int minimum_side, float tolerance,
                         std::vector<cv::Point>& polygon, CandidateQuad& quad) {
    if (contour.size() < 4)
        return false;
    const auto bounds = cv::boundingRect(contour);
    if (std::min(bounds.width, bounds.height) < minimum_side)
        return false;
    const double epsilon = static_cast<double>(tolerance) * cv::arcLength(contour, true);
    if (contour.size() <= kClosedPathMaximumVertices &&
        std::max(bounds.width, bounds.height) <= kClosedPathMaximumExtent) {
        if (!approximate_closed_quad(contour, epsilon, polygon))
            return false;
    } else {
        cv::approxPolyDP(contour, polygon, epsilon, true);
    }
    if (polygon.size() != 4 || !cv::isContourConvex(polygon))
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    quad.bounds_ = bounds;
    std::copy(polygon.begin(), polygon.end(), quad.corners_.begin());
    return true;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
