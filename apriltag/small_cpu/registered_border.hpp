// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "grid_alignment.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail::registered_border {
struct Line {
    cv::Point2d point;
    cv::Point2d direction;
};

inline bool measure_crossing(const cv::Mat& gray, bool vertical, int x, float predicted,
                             double& crossing) {
    const int y = cvRound(predicted);
    if (y < 5 || y + 5 >= (vertical ? gray.cols : gray.rows))
        return false;
    const auto pixel = [&](int offset) {
        return vertical ? gray.ptr<uchar>(x)[y + offset] : gray.ptr<uchar>(y + offset)[x];
    };
    const double left = .5 * (pixel(-5) + pixel(-4));
    const double right = .5 * (pixel(4) + pixel(5));
    if (std::abs(right - left) < 28)
        return false;
    int integral = 0;
    for (int offset = -3; offset <= 3; ++offset)
        integral += pixel(offset);
    // The seven central pixels integrate the signed step between its two plateaus.
    crossing = y + (3.5 * (right + left) - integral) / (right - left);
    if (std::abs(crossing - static_cast<double>(predicted)) > 2.5)
        return false;
    return true;
}

inline bool measure_edge(const cv::Mat& gray, cv::Point2f a, cv::Point2f b, Line& edge) {
    const bool vertical = std::abs(b.y - a.y) > std::abs(b.x - a.x);
    if (vertical) {
        std::swap(a.x, a.y);
        std::swap(b.x, b.y);
    }
    const float start = a.x, end = b.x;
    const float span = std::abs(end - start);
    if (span < 50)
        return false;
    const float first_ordinate = a.y;
    const float slope = (b.y - first_ordinate) / (end - start);
    const int first = cvCeil(std::min(start, end) + .08F * span);
    const int last = cvFloor(std::max(start, end) - .08F * span);
    if (first < 0 || last >= (vertical ? gray.rows : gray.cols))
        return false;

    const double center = .5 * (first + last);
    double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
    int count = 0;
    for (int x = first; x <= last; ++x) {
        const float predicted = first_ordinate + (x - start) * slope;
        double crossing;
        if (!measure_crossing(gray, vertical, x, predicted, crossing))
            continue;
        const double dx = x - center;
        sum_x += dx;
        sum_y += crossing;
        sum_xx += dx * dx;
        sum_xy += dx * crossing;
        ++count;
    }
    if (count < std::max((last - first) / 2, 8))
        return false;
    const double fitted_slope = (sum_xy - sum_x * sum_y / count) / (sum_xx - sum_x * sum_x / count);
    const double level = (sum_y - fitted_slope * sum_x) / count;
    edge = {{center, level}, {1, fitted_slope}};
    if (vertical) {
        std::swap(edge.point.x, edge.point.y);
        std::swap(edge.direction.x, edge.direction.y);
    }
    return true;
}

inline bool fit_print_edges(const cv::Mat& gray, apriltag_small_cpu::Detection& found) {
    auto next = found.corners_px_;
    std::array<Line, 4> edges;
    for (int i = 0; i < 4; ++i)
        if (!measure_edge(gray, next[i], next[(i + 1) % 4], edges[i]))
            return false;
    for (int i = 0; i < 4; ++i) {
        const Line& before = edges[(i + 3) % 4];
        const Line& after = edges[i];
        const double det = before.direction.cross(after.direction);
        if (std::abs(det) < .01)
            return false;
        const double distance = (after.point - before.point).cross(after.direction) / det;
        next[i] = cv::Point2f(before.point + before.direction * distance);
        if (cv::norm(next[i] - found.corners_px_[i]) > 4)
            return false;
    }
    const auto corrected = verify_payload(gray, next, found.id_, 26, 10, 2);
    if (!corrected)
        return false;
    found.corners_px_ = next;
    found.corrected_bits_ = *corrected;
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail::registered_border
