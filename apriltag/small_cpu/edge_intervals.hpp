// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace aruco3cuda::apriltag_small_cpu::detail {

// The first and last nodes of an edge define a space of feasible offsets.
// Clip that polygon against the half-space supplied by a native edge sample.
template <class Point, std::size_t Capacity, class Margin>
int clip_offset_polygon(const std::array<Point, Capacity>& input, int count, Margin margin,
                        std::array<Point, Capacity>& output) {
    int used = 0;
    auto previous = input[count - 1];
    auto before = margin(previous);
    for (int i = 0; i < count; ++i) {
        if (used + 2 > static_cast<int>(Capacity))
            return 0;
        const auto next = input[i];
        const auto after = margin(next);
        if ((after < 0) != (before < 0))
            output[used++] = previous + (before / (before - after)) * (next - previous);
        if (after >= 0)
            output[used++] = next;
        previous = next;
        before = after;
    }
    return used;
}

// The endpoints can each move by half_width. Every interior sample then
// constrains the interpolated endpoint offset to its own visible interval.
template <class Point, class Value, std::size_t Capacity, class Sample>
int fit_offset_intervals(int count, Value half_width, Value tolerance, Sample sample,
                         std::array<Point, Capacity>& feasible) {
    feasible[0] = {-half_width, -half_width};
    feasible[1] = {half_width, -half_width};
    feasible[2] = {half_width, half_width};
    feasible[3] = {-half_width, half_width};
    std::array<Point, Capacity> scratch;
    auto* input = &feasible;
    auto* output = &scratch;
    int vertices = 4;
    for (int i = 1; i + 1 < count; ++i) {
        const auto observation = sample(i);
        const auto phase = observation.first, residual = observation.second;
        if (std::abs(residual) < tolerance)
            continue;
        const auto sign = residual > 0 ? Value{1} : Value{-1};
        const auto margin = [&](Point p) {
            return half_width + sign * (p.x + phase * (p.y - p.x) - residual);
        };
        vertices = clip_offset_polygon(*input, vertices, margin, *output);
        if (vertices < 3)
            return 0;
        std::swap(input, output);
    }
    if (input != &feasible)
        std::copy_n(input->begin(), vertices, feasible.begin());
    return vertices;
}

// Sum signed twice-areas and centroid numerators without premature division.
template <class Value, class Point, std::size_t Capacity>
Value polygon_centroid(const std::array<Point, Capacity>& polygon, int count, Point& position) {
    Value area{};
    position = {};
    for (int i = 0, prev = count - 1; i < count; prev = i++) {
        const auto a = polygon[prev], b = polygon[i];
        const Value weight = a.x * b.y - a.y * b.x;
        area += weight;
        position += weight * (polygon[prev] + polygon[i]);
    }
    return area;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
