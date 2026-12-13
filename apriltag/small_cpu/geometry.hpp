// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace aruco3cuda::apriltag_small_cpu::detail {

using Point = cv::Point2f;
using Quad = std::array<Point, 4>;

inline float length(Point value) {
    return std::sqrt(value.dot(value));
}
inline Point center(const Quad& corners) {
    return .25F * (corners[0] + corners[1] + corners[2] + corners[3]);
}

inline bool same_print_location(const Quad& a, const Quad& b) {
    return length(center(a) - center(b)) <
           .25F * std::min(length(a[0] - a[2]), length(b[0] - b[2]));
}

// Compare current-frame observations across cyclic corner indices and, when requested,
// either contour winding. Both the center and every corresponding corner must agree.
inline bool close_quad(const Quad& quad, const Quad& seed, float center_radius, float corner_radius,
                       bool allow_reverse) {
    const auto center_delta = center(quad) - center(seed);
    if (center_delta.dot(center_delta) > center_radius * center_radius)
        return false;
    const float radius_squared = corner_radius * corner_radius;
    for (int shift = 0; shift < 4; ++shift) {
        bool forward = true, reverse = allow_reverse;
        for (int i = 0; i < 4 && (forward || reverse); ++i) {
            const auto a = quad[i] - seed[(i + shift) % 4];
            const auto b = quad[i] - seed[(shift + 4 - i) % 4];
            forward = forward && a.dot(a) < radius_squared;
            reverse = reverse && b.dot(b) < radius_squared;
        }
        if (forward || reverse)
            return true;
    }
    return false;
}
inline float cross(Point a, Point b) {
    return a.x * b.y - a.y * b.x;
}

inline float visible_bilinear(const cv::Mat& image, Point point) {
    const int x = static_cast<int>(point.x);
    const int y = static_cast<int>(point.y);
    const float u = point.x - x;
    const float v = point.y - y;
    const auto* top = image.ptr<std::uint8_t>(y) + x;
    const auto* bottom = image.ptr<std::uint8_t>(y + 1) + x;
    return (top[0] + u * (top[1] - top[0])) * (1 - v) +
           (bottom[0] + u * (bottom[1] - bottom[0])) * v;
}

inline float bilinear(const cv::Mat& image, Point point) {
    if (!(point.x >= 0 && point.y >= 0 && point.x < image.cols - 1 && point.y < image.rows - 1)) {
        return -1;
    }
    return visible_bilinear(image, point);
}

// Updates the ordered quad when all four refined lines meet within the search bounds.
bool refine_quad(const cv::Mat& gray, Quad& corners, bool uniform_surround, int coarse_stride = 0);

// Use sixteen tangential samples per edge on a seed from a current-frame reduced image.
bool refine_current_guide_quad(const cv::Mat& gray, Quad& corners, int maximum_radius_px);

}  // namespace aruco3cuda::apriltag_small_cpu::detail
