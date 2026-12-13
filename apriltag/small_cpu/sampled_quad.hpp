// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bounded_quad_approximation.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace aruco3cuda::apriltag_small_cpu::detail {
struct CandidateQuad {
    cv::Rect bounds_;
    std::array<cv::Point, 4> corners_;
};

enum class QuadApproximation { kBounded, kOpenCv };

struct SampledQuadConfig {
    int minimum_side;
    double tolerance;
    double minimum_area = 0;
    QuadApproximation approximation = QuadApproximation::kBounded;
};

inline bool bounded_quad(cv::Rect bounds, std::size_t vertices, QuadApproximation approximation) {
    return approximation == QuadApproximation::kBounded && vertices <= kClosedPathMaximumVertices &&
           std::max(bounds.width, bounds.height) <= kClosedPathMaximumExtent;
}

inline bool simplify_quad(const std::vector<cv::Point>& contour, double epsilon, bool bounded,
                          std::vector<cv::Point>& polygon) {
    if (bounded) {
        if (!approximate_closed_quad(contour, epsilon, polygon))
            return false;
    } else {
        cv::approxPolyDP(contour, polygon, epsilon, true);
    }
    if (polygon.size() != 4 || !cv::isContourConvex(polygon))
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    return true;
}

inline bool sampled_quad(const std::vector<cv::Point>& contour, const SampledQuadConfig& config,
                         std::vector<cv::Point>& polygon, CandidateQuad& quad) {
    if (contour.size() < 4)
        return false;
    const auto bounds = cv::boundingRect(contour);
    if (std::min(bounds.width, bounds.height) < config.minimum_side ||
        (config.minimum_area > 0 && cv::contourArea(contour) < config.minimum_area))
        return false;
    const double epsilon = config.tolerance * cv::arcLength(contour, true);
    if (!simplify_quad(contour, epsilon, bounded_quad(bounds, contour.size(), config.approximation),
                       polygon))
        return false;
    quad.bounds_ = bounds;
    std::copy(polygon.begin(), polygon.end(), quad.corners_.begin());
    return true;
}

inline bool sampled_quad(const std::vector<cv::Point>& contour, int minimum_side, float tolerance,
                         std::vector<cv::Point>& polygon, CandidateQuad& quad) {
    return sampled_quad(contour, {minimum_side, tolerance}, polygon, quad);
}

inline Quad source_corners(const CandidateQuad& candidate, cv::Size image, cv::Point origin,
                           int stride, int sample_center) {
    Quad corners;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto pixel = origin + stride * candidate.corners_[i];
        corners[i] = {static_cast<float>(std::min(pixel.x + sample_center, image.width - 1)),
                      static_cast<float>(std::min(pixel.y + sample_center, image.height - 1))};
    }
    return corners;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
