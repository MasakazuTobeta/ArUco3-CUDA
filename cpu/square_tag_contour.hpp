// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Builds quadrilaterals from contours and expands compressed contour runs.
#pragma once

#include "../apriltag/small_cpu/bounded_quad_approximation.hpp"
#include "aruco3cuda/config.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace aruco3cuda::square_tag {

inline bool fit_hull_quad(const std::vector<cv::Point>& path, double tolerance, double minimum_area,
                          std::vector<cv::Point>& hull, std::vector<cv::Point>& polygon) {
    cv::convexHull(path, hull);
    if (!apriltag_small_cpu::detail::approximate_closed_polygon(
                hull, tolerance * cv::arcLength(hull, true), false, polygon))
        return false;
    const double signed_area = cv::contourArea(polygon, true);
    if (std::abs(signed_area) < minimum_area)
        return false;
    if (signed_area < 0)
        std::reverse(polygon.begin(), polygon.end());
    return true;
}

template <int Capacity = apriltag_small_cpu::detail::kClosedPathMaximumVertices>
inline bool fit_convex_quad(const std::vector<cv::Point>& contour, double epsilon, bool bounded,
                            std::vector<cv::Point>& polygon) {
    return apriltag_small_cpu::detail::approximate_closed_polygon<4, Capacity>(contour, epsilon,
                                                                               bounded, polygon) &&
           cv::isContourConvex(polygon);
}

inline std::pair<std::size_t, std::size_t> marker_perimeter_limits(const DetectorConfig& config,
                                                                   int longest) {
    const auto minimum =
            config.use_aruco3_detection_ && config.min_side_length_canonical_img_px_ != 0
                    ? 4 * config.min_side_length_canonical_img_px_
                    : config.min_marker_perimeter_rate_ * longest;
    return {static_cast<std::size_t>(minimum),
            static_cast<std::size_t>(config.max_marker_perimeter_rate_ * longest)};
}

template <int Capacity = apriltag_small_cpu::detail::kClosedPathMaximumVertices>
inline bool fit_aruco_quad(const std::vector<cv::Point>& contour, std::size_t length,
                           const DetectorConfig& config, int longest, bool bounded,
                           std::vector<cv::Point>& polygon) {
    const auto perimeter = static_cast<double>(length);
    if (!fit_convex_quad<Capacity>(contour, perimeter * config.polygonal_approx_accuracy_rate_,
                                   bounded, polygon))
        return false;
    const double gap = perimeter * config.min_corner_distance_rate_;
    double shortest = static_cast<double>(longest) * longest;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto delta = polygon[(i + 1) % 4] - polygon[i];
        shortest = std::min(shortest, delta.ddot(delta));
    }
    return !(shortest < gap * gap);
}

inline int run_steps(cv::Point delta) {
    return std::max(std::abs(delta.x), std::abs(delta.y));
}

// A CHAIN_APPROX_SIMPLE path stores segment endpoints. Expand the axial and
// diagonal unit steps without repeating the initial point at closure.
inline void expand_contour_runs(const std::vector<cv::Point>& vertices, std::size_t length,
                                std::vector<cv::Point>& contour) {
    contour.clear();
    contour.reserve(length);
    if (vertices.size() == 1) {
        contour.push_back(vertices.front());
        return;
    }
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        auto point = vertices[i];
        const auto delta = vertices[(i + 1) % vertices.size()] - point;
        const cv::Point step{(delta.x > 0) - (delta.x < 0), (delta.y > 0) - (delta.y < 0)};
        for (int j = 0, count = run_steps(delta); j < count; ++j, point += step)
            contour.push_back(point);
    }
}

}  // namespace aruco3cuda::square_tag
