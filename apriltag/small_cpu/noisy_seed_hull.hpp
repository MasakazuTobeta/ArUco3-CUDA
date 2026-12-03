// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/version.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

// When the source follows one cyclic contour order, reproduce the ordered points
// returned by the pinned OpenCV hull. A non-extreme point in a column lies on the
// segment between the two extremes and cannot contribute a new hull vertex.
inline bool try_noisy_seed_hull(const std::vector<cv::Point>& contour, cv::Rect bounds,
                                std::vector<cv::Point>& hull) {
    if constexpr (CV_VERSION_MAJOR != 4 || CV_VERSION_MINOR != 14 || CV_VERSION_REVISION != 0)
        return false;

    constexpr int kMaximumColumns = 320;
    if (contour.size() < 4 || contour.size() > std::numeric_limits<int>::max() ||
        bounds.width < 2 || bounds.width > kMaximumColumns)
        return false;

    struct Column {
        int low, high;
        bool duplicate_low, duplicate_high;
    };
    std::array<Column, kMaximumColumns> columns;
    std::fill_n(columns.begin(), bounds.width, Column{-1, -1, false, false});
    for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
        const auto point = contour[i];
        auto& column = columns[point.x - bounds.x];
        if (column.low < 0 || point.y < contour[column.low].y) {
            column.low = i;
            column.duplicate_low = false;
        } else if (point.y == contour[column.low].y) {
            column.duplicate_low = true;
        }
        if (column.high < 0 || point.y > contour[column.high].y) {
            column.high = i;
            column.duplicate_high = false;
        } else if (point.y == contour[column.high].y) {
            column.duplicate_high = true;
        }
    }

    struct Vertex {
        int index;
        bool duplicate;
    };
    std::array<Vertex, 2 * kMaximumColumns> vertices;
    int count = 0;
    const auto turn = [](cv::Point a, cv::Point b, cv::Point c) {
        return (std::int64_t{b.x} - a.x) * (std::int64_t{c.y} - a.y) -
               (std::int64_t{b.y} - a.y) * (std::int64_t{c.x} - a.x);
    };
    const auto append = [&](int index, bool duplicate, int minimum) {
        while (count >= minimum && turn(contour[vertices[count - 2].index],
                                        contour[vertices[count - 1].index], contour[index]) <= 0)
            --count;
        vertices[count++] = {index, duplicate};
    };
    for (int x = 0; x < bounds.width; ++x) {
        const auto& column = columns[x];
        if (column.low >= 0)
            append(column.low, column.duplicate_low, 2);
    }
    const int upper_minimum = count + 1;
    for (int x = bounds.width - 1; x >= 0; --x) {
        const auto& column = columns[x];
        if (column.high >= 0 && (x != bounds.width - 1 || column.high != column.low))
            append(column.high, column.duplicate_high, upper_minimum);
    }
    if (count > 1 && vertices[count - 1].index == vertices[0].index)
        --count;
    if (count < 3)
        return false;

    // The pinned hull starts at an end of an ascending or descending source
    // index run when the run is unique. Preserve its tie handling by delegating
    // repeated extrema and other traversal orders to OpenCV.
    int rising = 0, falling = 0, first_low = 0, first_high = 0;
    for (int i = 0; i < count; ++i) {
        if (vertices[i].duplicate)
            return false;
        const int index = vertices[i].index;
        const int next = vertices[i + 1 == count ? 0 : i + 1].index;
        rising += index < next;
        falling += index > next;
        if (index < vertices[first_low].index)
            first_low = i;
        if (index > vertices[first_high].index)
            first_high = i;
    }
    if (rising != 1 && falling != 1)
        return false;

    int start = falling == 1 ? first_low : first_high;
    hull.resize(count);
    for (auto& point : hull) {
        point = contour[vertices[start].index];
        if (++start == count)
            start = 0;
    }
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
