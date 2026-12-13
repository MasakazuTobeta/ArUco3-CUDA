// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "aruco3cuda/dictionary.hpp"
#include "geometry.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
inline int bit_count(MarkerCode word) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(word);
#else
    int count = 0;
    while (word != 0) {
        word &= word - 1;
        ++count;
    }
    return count;
#endif
}

constexpr int kSourceRingSamples = 32;

struct LumaSample {
    float u;
    float v;
    float intensity;
};

struct Plane {
    float x = 0;
    float y = 0;
    float center = 0;

    float at(float u, float v) const { return center + x * u + y * v; }
};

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

inline bool project(const Quad& points, Projection& projection) {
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

inline bool fit_plane(const std::array<LumaSample, kSourceRingSamples>& points, Plane& fit) {
    float u = 0, v = 0, uu = 0, vv = 0, uv = 0, g = 0, gu = 0, gv = 0;
    int count = 0;
    for (LumaSample point : points) {
        if (point.intensity < 0) {
            continue;
        }
        const float x = point.u;
        const float y = point.v;
        const float level = point.intensity;
        u += x;
        v += y;
        uu += x * x;
        vv += y * y;
        uv += x * y;
        g += level;
        gu += x * level;
        gv += y * level;
        ++count;
    }
    if (count < kSourceRingSamples / 2) {
        return false;
    }
    u /= count;
    v /= count;
    g /= count;
    gu -= count * u * g;
    gv -= count * v * g;
    uu -= count * u * u;
    vv -= count * v * v;
    uv -= count * u * v;
    const float determinant = uu * vv - uv * uv;
    if (determinant < 1e-5F) {
        return false;
    }
    fit.x = (gu * vv - gv * uv) / determinant;
    fit.y = (gv * uu - gu * uv) / determinant;
    fit.center = g - u * fit.x - v * fit.y;
    return true;
}

// Eight samples along each edge measure the signed transition across the printed border.
inline LumaSample ring_sample(const cv::Mat& gray, const Projection& projection, int side,
                              float position, float offset) {
    const float x = side == 0 ? offset : side == 2 ? 1 - offset : position;
    const float y = side == 1 ? offset : side == 3 ? 1 - offset : position;
    return {x - .5F, y - .5F, projection.sample(gray, x, y)};
}

template <bool kVisibleExterior>
LumaSample sample_ring(const cv::Mat& gray, const Projection& projection, int color, int side,
                       float position, float inset) {
    auto sample = ring_sample(gray, projection, side, position, color ? -inset : inset);
    if constexpr (kVisibleExterior) {
        if (color == 1 && sample.intensity < 0) {
            // Try the same exterior ray closer to the visible edge.
            for (float offset : {-.5F * inset, -.25F * inset}) {
                sample = ring_sample(gray, projection, side, position, offset);
                if (sample.intensity >= 0)
                    break;
            }
        }
    }
    return sample;
}

template <bool kVisibleExterior = false>
inline bool sample_border_planes(const cv::Mat& gray, const Quad& corners, float inset,
                                 int minimum_ring_matches, float minimum_contrast,
                                 Projection& projection, Plane& dark, Plane& light) {
    if (!project(corners, projection)) {
        return false;
    }
    std::array<std::array<LumaSample, kSourceRingSamples>, 2> ring{};
    constexpr int kSamplesPerSide = kSourceRingSamples / 4;
    int positive = 0;
    for (int j = 0; j < kSamplesPerSide; ++j) {
        const float position = (j + 0.5F) / kSamplesPerSide;
        for (int side = 0; side < 4; ++side) {
            const int sample = 4 * j + side;
            for (int color = 0; color < 2; ++color) {
                ring[color][sample] = sample_ring<kVisibleExterior>(gray, projection, color, side,
                                                                    position, inset);
            }
            const float black = ring[0][sample].intensity;
            const float white = ring[1][sample].intensity;
            positive += black >= 0 && white >= black + minimum_contrast * 0.65F;
            if (positive + kSourceRingSamples - sample - 1 < minimum_ring_matches) {
                return false;
            }
        }
    }
    if (!fit_plane(ring[0], dark) || !fit_plane(ring[1], light) ||
        light.center - dark.center < minimum_contrast) {
        return false;
    }
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
