// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <climits>

#include "aruco3cuda/dictionary.hpp"

#ifdef __CUDACC__
#define ARUCO3_SQUARE_TAG_HD __host__ __device__
#else
#define ARUCO3_SQUARE_TAG_HD
#endif

namespace aruco3cuda::square_tag {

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

    ARUCO3_SQUARE_TAG_HD float at(float u, float v) const { return center + x * u + y * v; }
};

ARUCO3_SQUARE_TAG_HD inline bool fit_plane(const LumaSample (&points)[kSourceRingSamples],
                                           Plane& fit) {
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
template <class Sampler>
ARUCO3_SQUARE_TAG_HD inline LumaSample ring_sample(const Sampler& sample, int side, float position,
                                                   float offset) {
    const float x = side == 0 ? offset : side == 2 ? 1 - offset : position;
    const float y = side == 1 ? offset : side == 3 ? 1 - offset : position;
    return {x - .5F, y - .5F, sample(x, y)};
}

template <bool kVisibleExterior, class Sampler>
ARUCO3_SQUARE_TAG_HD inline LumaSample sample_ring(const Sampler& sampler, int color, int side,
                                                   float position, float inset) {
    auto sample = ring_sample(sampler, side, position, color ? -inset : inset);
    if constexpr (kVisibleExterior) {
        if (color == 1 && sample.intensity < 0) {
            // Try the same exterior ray closer to the visible edge.
            const float offsets[] = {-.5F * inset, -.25F * inset};
            for (float offset : offsets) {
                sample = ring_sample(sampler, side, position, offset);
                if (sample.intensity >= 0)
                    break;
            }
        }
    }
    return sample;
}

using BorderRing = LumaSample[2][kSourceRingSamples];

template <bool kVisibleExterior = false, class Sampler, class AcceptPair>
ARUCO3_SQUARE_TAG_HD inline bool sample_border_ring(const Sampler& sampler, float inset,
                                                    BorderRing& ring, AcceptPair accept_pair) {
    constexpr int kSamplesPerSide = kSourceRingSamples / 4;
    for (int j = 0; j < kSamplesPerSide; ++j) {
        const float position = (j + 0.5F) / kSamplesPerSide;
        for (int side = 0; side < 4; ++side) {
            const int sample = 4 * j + side;
            for (int color = 0; color < 2; ++color)
                ring[color][sample] =
                        sample_ring<kVisibleExterior>(sampler, color, side, position, inset);
            if (!accept_pair(sample, ring[0][sample].intensity, ring[1][sample].intensity))
                return false;
        }
    }
    return true;
}

ARUCO3_SQUARE_TAG_HD inline bool fit_border_planes(const BorderRing& ring, float minimum_contrast,
                                                   Plane& dark, Plane& light) {
    return fit_plane(ring[0], dark) && fit_plane(ring[1], light) &&
           !(light.center - dark.center < minimum_contrast);
}

struct EnoughRingPairs {
    int minimum_ring_matches_;
    float minimum_contrast_;
    int positive_ = 0;

    ARUCO3_SQUARE_TAG_HD bool operator()(int index, float black, float white) {
        this->positive_ += black >= 0 && white >= black + this->minimum_contrast_ * 0.65F;
        return this->positive_ + kSourceRingSamples - index - 1 >= this->minimum_ring_matches_;
    }
};

template <bool kVisibleExterior = false, class Sampler>
ARUCO3_SQUARE_TAG_HD inline bool sample_border_planes(const Sampler& sampler, float inset,
                                                      int minimum_ring_matches,
                                                      float minimum_contrast, Plane& dark,
                                                      Plane& light) {
    BorderRing ring;
    return sample_border_ring<kVisibleExterior>(
                   sampler, inset, ring, EnoughRingPairs{minimum_ring_matches, minimum_contrast}) &&
           fit_border_planes(ring, minimum_contrast, dark, light);
}

// A square payload uses one bit per cell in row-major order.
ARUCO3_SQUARE_TAG_HD inline MarkerCode square_payload_mask(int payload_side) {
    return ~MarkerCode{0} >> (64 - payload_side * payload_side);
}

struct CellRead {
    MarkerCode known;
    MarkerCode bits;
};

template <bool kAllowPartial = false, class Sampler>
ARUCO3_SQUARE_TAG_HD inline CellRead read_square_cells(const Sampler& sample, const Plane& dark,
                                                       const Plane& light, int payload_side,
                                                       int border_cells) {
    const int grid_side = payload_side + 2 * border_cells;
    MarkerCode known = 0, code = 0;
    for (int y = 0; y < payload_side; ++y) {
        for (int x = 0; x < payload_side; ++x) {
            const float u = (x + border_cells + 0.5F) / grid_side;
            const float v = (y + border_cells + 0.5F) / grid_side;
            const float intensity = sample(u, v);
            if (intensity < 0) {
                if constexpr (!kAllowPartial)
                    return {};
                continue;
            }
            const int bit = y * payload_side + x;
            if constexpr (kAllowPartial)
                known |= static_cast<MarkerCode>(1) << bit;
            const float threshold =
                    0.5F * (dark.at(u - 0.5F, v - 0.5F) + light.at(u - 0.5F, v - 0.5F));
            code |= static_cast<MarkerCode>(intensity > threshold) << bit;
        }
    }
    return {kAllowPartial ? known : square_payload_mask(payload_side), code};
}

template <class Sampler>
ARUCO3_SQUARE_TAG_HD inline bool black_cell_center(const Sampler& sample, const Plane& dark,
                                                   const Plane& light, float u, float v) {
    const float intensity = sample(u, v);
    const float threshold = 0.5F * (dark.at(u - 0.5F, v - 0.5F) + light.at(u - 0.5F, v - 0.5F));
    return intensity >= 0.0F && intensity <= threshold;
}

template <class Sampler>
ARUCO3_SQUARE_TAG_HD inline bool black_border_centers(const Sampler& sample, const Plane& dark,
                                                      const Plane& light, int payload_side,
                                                      int border_cells) {
    const int side = payload_side + 2 * border_cells;
    for (int border = 0; border < border_cells; ++border) {
        const float near = (border + 0.5F) / side;
        const float far = 1.0F - near;
        for (int cell = border; cell < side - border; ++cell) {
            const float along = (cell + 0.5F) / side;
            if (!black_cell_center(sample, dark, light, along, near) ||
                !black_cell_center(sample, dark, light, along, far) ||
                !black_cell_center(sample, dark, light, near, along) ||
                !black_cell_center(sample, dark, light, far, along))
                return false;
        }
    }
    return true;
}

struct ProjectedPayload {
    MarkerCode bits = 0;
    bool valid = false;
    // A visible ring can justify geometry refinement even when payload sampling fails.
    bool ring_supported = false;
};

// The sampler returns Gray8 luminance at a projected coordinate, or a negative
// value when the pixel cannot be sampled. The caller defines its image layout
// and projection, and matches the returned row-major word to the dictionary.
template <bool kVisibleExterior = false, bool kStrictBorder = false, class Sampler>
ARUCO3_SQUARE_TAG_HD inline ProjectedPayload sample_projected_payload(const Sampler& sample,
                                                                      int payload_side,
                                                                      int border_cells,
                                                                      int minimum_ring_matches,
                                                                      float minimum_contrast) {
    if (payload_side < 1 || payload_side > 8 || border_cells < 1 ||
        border_cells > (INT_MAX - payload_side) / 2)
        return {};
    Plane dark, light;
    const float inset = 0.5F / (payload_side + 2 * border_cells);
    if (!sample_border_planes<kVisibleExterior>(sample, inset, minimum_ring_matches,
                                                minimum_contrast, dark, light))
        return {};
    if constexpr (kStrictBorder) {
        if (!black_border_centers(sample, dark, light, payload_side, border_cells))
            return {};
    }
    const auto [known, code] = read_square_cells(sample, dark, light, payload_side, border_cells);
    return {code, known == square_payload_mask(payload_side), true};
}

}  // namespace aruco3cuda::square_tag

#undef ARUCO3_SQUARE_TAG_HD
