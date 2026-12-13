// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Provides raster and projective geometry for square-tag detection.
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace aruco3cuda::square_tag {

using Point = cv::Point2f;
using Quad = std::array<Point, 4>;

// The decoded rotation is in [0, 3], and the quad is in clockwise raster order.
template <class Corners>
inline void orient_decoded_corners(Corners& corners, int rotation) {
    if (rotation != 0)
        std::rotate(corners.begin(), corners.end() - rotation, corners.end());
}

// Points come from an image-sized scanner path. Both extreme pixels belong to the box.
inline cv::Rect contour_bounds(const std::vector<cv::Point>& path) {
    if (path.empty())
        return {};
    cv::Point low = path.front(), high = low;
    for (const auto& p : path) {
        low.x = std::min(low.x, p.x);
        low.y = std::min(low.y, p.y);
        high.x = std::max(high.x, p.x);
        high.y = std::max(high.y, p.y);
    }
    return {low.x, low.y, high.x - low.x + 1, high.y - low.y + 1};
}

inline float length(Point value) {
    return std::sqrt(value.dot(value));
}

inline float cross(Point a, Point b) {
    return a.x * b.y - a.y * b.x;
}

inline bool intersect_lines(Point a, Point direction_a, Point b, Point direction_b,
                            float minimum_determinant, Point& intersection) {
    const float determinant = cross(direction_a, direction_b);
    if (std::abs(determinant) < minimum_determinant)
        return false;
    intersection = a + direction_a * (cross(b - a, direction_b) / determinant);
    return true;
}

struct Line {
    Point point;
    Point direction;
};

template <class AcceptCorner>
inline bool intersect_quad_edges(const std::array<Line, 4>& lines, float minimum_determinant,
                                 std::array<Point, 4>& corners, AcceptCorner accept_corner) {
    for (int i = 0; i < 4; ++i) {
        const auto& a = lines[(i + 3) % 4];
        const auto& b = lines[i];
        if (!intersect_lines(a.point, a.direction, b.point, b.direction, minimum_determinant,
                             corners[i]) ||
            !accept_corner(i, corners[i]))
            return false;
    }
    return true;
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

inline bool inside_bilinear(const cv::Mat& image, Point point) {
    return point.x >= 0 && point.y >= 0 && point.x < image.cols - 1 && point.y < image.rows - 1;
}

inline float bilinear(const cv::Mat& image, Point point) {
    if (!inside_bilinear(image, point)) {
        return -1;
    }
    return visible_bilinear(image, point);
}

struct Projection {
    Point x;
    Point y;
    Point initial;
    float z_x;
    float z_y;

    float sample(const cv::Mat& gray, float u, float v) const {
        const float z = 1 + z_x * u + z_y * v;
        return z < 1e-5F ? -1.0F : bilinear(gray, (initial + u * x + v * y) / z);
    }
};

inline bool project(const std::array<Point, 4>& points, Projection& projection) {
    const Point a = points[1] - points[2];
    const Point b = points[3] - points[2];
    const Point diff = points[0] - points[1] - b;
    const float determinant = cross(a, b);
    if (std::abs(determinant) < 1e-5F) {
        return false;
    }
    projection.z_x = cross(diff, b) / determinant;
    projection.z_y = cross(a, diff) / determinant;
    projection.initial = points[0];
    projection.x = (1 + projection.z_x) * points[1] - points[0];
    projection.y = (1 + projection.z_y) * points[3] - points[0];
    return true;
}

// A biased line intersection can displace one corner farther than the others.
inline bool within_corner_rms(const std::array<Point, 4>& before, const std::array<Point, 4>& after,
                              float radius_px) {
    float squared = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const Point offset = before[i] - after[i];
        squared += offset.dot(offset);
    }
    return squared <= static_cast<float>(before.size()) * radius_px * radius_px;
}

// Resize maps pixel centers. Horizontal and vertical ratios can differ when
// one guide dimension was rounded independently.
inline Point source_pixel(Point guide, Point scale) {
    return {(guide.x + .5F) * scale.x - .5F, (guide.y + .5F) * scale.y - .5F};
}

inline std::array<Point, 4> source_quad(std::array<Point, 4> guide, Point scale) {
    for (auto& corner : guide)
        corner = source_pixel(corner, scale);
    return guide;
}

inline Point source_pixel(Point enlarged, int scale) {
    const Point half_pixel(.5F, .5F);
    return (enlarged + half_pixel) / static_cast<float>(scale) - half_pixel;
}

inline cv::Rect padded_region(const cv::Rect& box, int padding, const cv::Rect& bounds) {
    return (box + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) & bounds;
}

}  // namespace aruco3cuda::square_tag
