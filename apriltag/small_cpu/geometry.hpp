// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "../../cpu/square_tag_geometry.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

using square_tag::Point;
using square_tag::project;
using square_tag::Projection;
using square_tag::Quad;

using square_tag::bilinear;
using square_tag::cross;
using square_tag::length;
using square_tag::visible_bilinear;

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
// Updates the ordered quad when all four refined lines meet within the search bounds.
bool refine_quad(const cv::Mat& gray, Quad& corners, bool uniform_surround, int coarse_stride = 0);

// Use sixteen tangential samples per edge on a seed from a current-frame reduced image.
bool refine_current_guide_quad(const cv::Mat& gray, Quad& corners, int maximum_radius_px);

}  // namespace aruco3cuda::apriltag_small_cpu::detail
