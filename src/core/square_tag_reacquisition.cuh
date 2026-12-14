// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <math_constants.h>
#include "../../cpu/square_tag_line_fit.hpp"
#include "square_tag_payload.cuh"
#include "square_tag_projection.cuh"

namespace aruco3cuda::square_tag {
namespace reacquisition {

struct Line {
    float2 point;
    float2 vector;
};

__device__ inline float cross(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

__device__ inline float2 difference(float2 a, float2 b) {
    return {a.x - b.x, a.y - b.y};
}

__device__ inline float2 advance(float2 origin, float2 direction, float distance) {
    return {origin.x + direction.x * distance, origin.y + direction.y * distance};
}

__device__ inline float edge_gradient(DeviceGrayImage image, float2 point, float2 normal,
                                      float offset) {
    const auto inside = advance(point, normal, offset - 1);
    const auto outside = advance(point, normal, offset + 1);
    const float black = gray_bilinear(image, inside.x, inside.y);
    const float white = gray_bilinear(image, outside.x, outside.y);
    return black < 0 || white < 0 ? 0 : fmaxf(0, white - black);
}

__device__ inline EdgeSample edge_sample(DeviceGrayImage image, float2 point, float2 normal,
                                         float position, int radius) {
    // Nearby positive gradients take precedence over stronger edges at the edge of the guide.
    float score = 0;
    int offset = 0;
    for (int step = -radius; step <= radius; ++step) {
        const float gradient = edge_gradient(image, point, normal, step);
        const float weighted = gradient * (1.F - .32F * abs(step) / radius);
        if (weighted > score) {
            score = weighted;
            offset = step;
        }
    }
    const float left = edge_gradient(image, point, normal, offset - 1.F);
    const float center = edge_gradient(image, point, normal, offset);
    const float right = edge_gradient(image, point, normal, offset + 1.F);
    const float curvature = 2 * center - left - right;
    const float subpixel = curvature > 0 ? .5F * (right - left) / curvature : 0;
    return {position, offset + fminf(.5F, fmaxf(-.5F, subpixel)), center};
}

__device__ inline bool fit_edge(DeviceGrayImage image, float2 origin, float2 delta, float radius,
                                float min_contrast, Line& result) {
    const float length = sqrtf(delta.x * delta.x + delta.y * delta.y);
    if (!(length >= 4.F))
        return false;
    const float2 normal{delta.y / length, -delta.x / length};
    const int search = static_cast<int>(ceilf(radius));
    constexpr int kSamples = 5;
    EdgeSample samples[kSamples];
    WeightedEdgeFit weighted;
    int supported = 0;
    for (int i = 0; i < kSamples; ++i) {
        const float t = (i + 1.F) / (kSamples + 1.F);
        auto& sample = samples[i];
        sample = edge_sample(image, advance(origin, delta, t), normal, t, search);
        if (sample.strength_ >= min_contrast) {
            weighted.add(sample, sample.strength_);
            ++supported;
        }
    }
    EdgeFit fit{};
    if (supported < 4 || !weighted.solve(4 * min_contrast, fit))
        return false;
    for (const auto sample : samples) {
        const float residual =
                sample.offset_px_ - fit.offset_px_ - sample.position_ * fit.slope_px_;
        if (sample.strength_ >= min_contrast && fabsf(residual) > fmaxf(1.F, radius / 4))
            return false;
    }
    result = {advance(origin, normal, fit.offset_px_), advance(delta, normal, fit.slope_px_)};
    return true;
}

__device__ inline bool intersect(const Line& previous, const Line& current, float2 prior,
                                 float radius, float2& result) {
    const float det = cross(previous.vector, current.vector);
    if (!(det > 0))
        return false;
    const float t = cross(difference(current.point, previous.point), current.vector) / det;
    result = advance(previous.point, previous.vector, t);
    const auto shift = difference(result, prior);
    return shift.x * shift.x + shift.y * shift.y <= radius * radius;
}

}  // namespace reacquisition

// Each caller owns a quad. Prior corners bound the search, while all four returned
// edges need fresh, coherent dark-to-light support in the current device image.
__device__ inline bool refine_history_quad(const DeviceGrayImage& image, const float2* prior,
                                           float2* refined, float search_fraction,
                                           float min_edge_contrast, float max_shift_px) {
    using namespace reacquisition;
    float2 delta[4];
    float shortest_sq = CUDART_INF_F;
    for (int i = 0; i < 4; ++i) {
        delta[i] = difference(prior[(i + 1) % 4], prior[i]);
        shortest_sq = fminf(shortest_sq, delta[i].x * delta[i].x + delta[i].y * delta[i].y);
    }
    const float radius = fminf(max_shift_px, fmaxf(1.F, search_fraction * sqrtf(shortest_sq)));
    Line edges[4];
    for (int i = 0; i < 4; ++i) {
        if (!fit_edge(image, prior[i], delta[i], radius, min_edge_contrast, edges[i]))
            return false;
    }
    for (int i = 0; i < 4; ++i) {
        // Bounds cap the allowed jump after extrapolating a line to the corner.
        if (!intersect(edges[(i + 3) % 4], edges[i], prior[i], radius, refined[i]))
            return false;
    }
    return true;
}

// The guide is already in dictionary corner order. A rotationally symmetric
// word cannot independently confirm that order.
__device__ inline bool verify_history_word(DeviceGrayImage image, const float2* corners, int side,
                                           int border, int min_ring_matches, float min_contrast,
                                           const MarkerCode* orientations) {
    ProjectedGray projection{image};
    if (!projection.project(corners))
        return false;
    const auto payload = sample_projected_payload<false, true>(projection, side, border,
                                                               min_ring_matches, min_contrast);
    const auto mask = square_payload_mask(side);
    if (!payload.valid || payload.bits != (orientations[0] & mask))
        return false;
    for (int i = 1; i < 4; ++i) {
        if (payload.bits == (orientations[i] & mask))
            return false;
    }
    return true;
}

}  // namespace aruco3cuda::square_tag
