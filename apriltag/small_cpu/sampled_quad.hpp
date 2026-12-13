// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../cpu/square_tag_contour.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

inline bool bounded_quad(cv::Rect bounds, std::size_t vertices, int capacity) {
    return vertices <= static_cast<std::size_t>(capacity) &&
           std::max(bounds.width, bounds.height) <= kClosedPathMaximumExtent;
}

inline bool exact_float_bounds(cv::Rect bounds) {
    // OpenCV converts integer vertices to float before measuring the perimeter.
    constexpr int limit = 1 << std::numeric_limits<float>::digits;
    const int right = bounds.x + (bounds.width - 1);
    const int bottom = bounds.y + (bounds.height - 1);
    return std::min(bounds.x, bounds.y) >= -limit && std::max(right, bottom) <= limit;
}

inline double sampled_perimeter(const std::vector<cv::Point>& contour) {
    double perimeter = 0;
    auto previous = contour.back();
    for (const auto& point : contour) {
        const auto delta = point - previous;
        const float dx = static_cast<float>(delta.x), dy = static_cast<float>(delta.y);
        perimeter += static_cast<double>(std::sqrt(dx * dx + dy * dy));
        previous = point;
    }
    return perimeter;
}

inline bool orient_sampled_polygon(std::vector<cv::Point>& polygon) {
    int winding = 0;
    for (int i = 0; i < 4; ++i) {
        const auto a = polygon[(i + 1) % 4] - polygon[i];
        const auto b = polygon[(i + 2) % 4] - polygon[(i + 1) % 4];
        const int cross = a.x * b.y - a.y * b.x;
        const int turn = (cross > 0) - (cross < 0);
        if (turn == 0 || (winding != 0 && turn != winding))
            return false;
        winding = turn;
    }
    if (winding < 0)
        std::reverse(polygon.begin(), polygon.end());
    return true;
}

template <int Capacity>
bool approximate_sampled_polygon(const std::vector<cv::Point>& contour, double epsilon,
                                 std::vector<cv::Point>& polygon) {
    if (contour.size() == 4)
        return approximate_closed_bounded<4, 4, 4>(contour, epsilon, polygon);
    if constexpr (Capacity > kClosedPathMaximumVertices) {
        if (contour.size() > kClosedPathMaximumVertices)
            return approximate_closed_bounded<4, 4, Capacity>(contour, epsilon, polygon);
    }
    return approximate_closed_quad(contour, epsilon, polygon);
}

template <int Capacity>
bool fit_sampled_polygon(const std::vector<cv::Point>& contour, const SampledQuadConfig& config,
                         cv::Rect bounds, std::vector<cv::Point>& polygon) {
    const bool bounded = config.approximation == QuadApproximation::kBounded;
    if (bounded && bounded_quad(bounds, contour.size(), Capacity) && exact_float_bounds(bounds)) {
        const double epsilon = config.tolerance * sampled_perimeter(contour);
        return approximate_sampled_polygon<Capacity>(contour, epsilon, polygon) &&
               orient_sampled_polygon(polygon);
    }

    const double epsilon = config.tolerance * cv::arcLength(contour, true);
    const bool small = bounded && bounded_quad(bounds, contour.size(), kClosedPathMaximumVertices);
    if (!square_tag::fit_convex_quad(contour, epsilon, small, polygon))
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    return true;
}

template <int Capacity = kClosedPathMaximumVertices>
bool sampled_quad(const std::vector<cv::Point>& contour, const SampledQuadConfig& config,
                  std::vector<cv::Point>& polygon, CandidateQuad& quad) {
    if (contour.size() < 4)
        return false;
    const auto bounds = square_tag::contour_bounds(contour);
    if (std::min(bounds.width, bounds.height) < config.minimum_side ||
        (config.minimum_area > 0 && cv::contourArea(contour) < config.minimum_area) ||
        !fit_sampled_polygon<Capacity>(contour, config, bounds, polygon))
        return false;
    quad.bounds_ = bounds;
    std::copy_n(polygon.begin(), 4, quad.corners_.begin());
    return true;
}

template <int Capacity = kClosedPathMaximumVertices>
bool sampled_quad(const std::vector<cv::Point>& contour, int minimum_side, float tolerance,
                  std::vector<cv::Point>& polygon, CandidateQuad& quad) {
    return sampled_quad<Capacity>(contour, {minimum_side, static_cast<double>(tolerance)}, polygon,
                                  quad);
}

inline Quad source_corners(const CandidateQuad& candidate, cv::Size image, cv::Point origin,
                           cv::Point step, int sample_center) {
    Quad corners;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto& sample = candidate.corners_[i];
        const auto pixel = origin + cv::Point(step.x * sample.x, step.y * sample.y);
        corners[i] = {static_cast<float>(std::min(pixel.x + sample_center, image.width - 1)),
                      static_cast<float>(std::min(pixel.y + sample_center, image.height - 1))};
    }
    return corners;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
