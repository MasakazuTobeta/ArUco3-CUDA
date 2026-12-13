// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Samples border and payload cells and maps their bits to dictionary words.
#pragma once
#include "aruco3cuda/dictionary.hpp"
#include "square_tag_geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace aruco3cuda::square_tag {

// OpenCV stores each group of up to eight cells most-significant bit first.
inline int opencv_dictionary_bit(int index, int total_bits) {
    const int base = index / 8 * 8;
    return base + std::min(8, total_bits - base) - 1 - index % 8;
}

// Reversing each group converts between OpenCV and row-major words in either direction.
inline std::uint64_t convert_opencv_word(std::uint64_t word, int total_bits) {
    std::uint64_t converted = 0;
    for (int i = 0; i < total_bits; ++i)
        converted |= ((word >> i) & 1U) << opencv_dictionary_bit(i, total_bits);
    return converted;
}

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

using BorderRing = std::array<std::array<LumaSample, kSourceRingSamples>, 2>;

template <bool kVisibleExterior = false, class AcceptPair>
inline bool sample_border_ring(const cv::Mat& gray, const Projection& projection, float inset,
                               BorderRing& ring, AcceptPair accept_pair) {
    constexpr int kSamplesPerSide = kSourceRingSamples / 4;
    for (int j = 0; j < kSamplesPerSide; ++j) {
        const float position = (j + 0.5F) / kSamplesPerSide;
        for (int side = 0; side < 4; ++side) {
            const int sample = 4 * j + side;
            for (int color = 0; color < 2; ++color)
                ring[color][sample] = sample_ring<kVisibleExterior>(gray, projection, color, side,
                                                                    position, inset);
            if (!accept_pair(sample, ring[0][sample].intensity, ring[1][sample].intensity))
                return false;
        }
    }
    return true;
}

inline bool fit_border_planes(const BorderRing& ring, float minimum_contrast, Plane& dark,
                              Plane& light) {
    return fit_plane(ring[0], dark) && fit_plane(ring[1], light) &&
           !(light.center - dark.center < minimum_contrast);
}

template <bool kVisibleExterior = false>
inline bool sample_border_planes(const cv::Mat& gray, const Quad& corners, float inset,
                                 int minimum_ring_matches, float minimum_contrast,
                                 Projection& projection, Plane& dark, Plane& light) {
    if (!project(corners, projection))
        return false;
    BorderRing ring;
    int positive = 0;
    const auto enough_remaining = [&](int sample, float black, float white) {
        positive += black >= 0 && white >= black + minimum_contrast * 0.65F;
        return positive + kSourceRingSamples - sample - 1 >= minimum_ring_matches;
    };
    return sample_border_ring<kVisibleExterior>(gray, projection, inset, ring, enough_remaining) &&
           fit_border_planes(ring, minimum_contrast, dark, light);
}

// A square payload uses one bit per cell in row-major order.
inline MarkerCode square_payload_mask(int payload_side) {
    return ~MarkerCode{0} >> (64 - payload_side * payload_side);
}

template <bool kAllowPartial = false>
inline std::pair<MarkerCode, MarkerCode> read_square_cells(const cv::Mat& gray,
                                                           const Projection& projection,
                                                           const Plane& dark, const Plane& light,
                                                           int payload_side, int border_cells) {
    const int grid_side = payload_side + 2 * border_cells;
    MarkerCode known = 0, code = 0;
    for (int y = 0; y < payload_side; ++y) {
        for (int x = 0; x < payload_side; ++x) {
            const float u = (x + border_cells + 0.5F) / grid_side;
            const float v = (y + border_cells + 0.5F) / grid_side;
            const float intensity = projection.sample(gray, u, v);
            if (intensity < 0) {
                if constexpr (!kAllowPartial)
                    return {};
                continue;
            }
            const int bit = y * payload_side + x;
            if constexpr (kAllowPartial)
                known |= MarkerCode{1} << bit;
            const float threshold =
                    0.5F * (dark.at(u - 0.5F, v - 0.5F) + light.at(u - 0.5F, v - 0.5F));
            code |= static_cast<MarkerCode>(intensity > threshold) << bit;
        }
    }
    return {kAllowPartial ? known : square_payload_mask(payload_side), code};
}

inline bool black_cell_center(const cv::Mat& gray, const Projection& projection, const Plane& dark,
                              const Plane& light, float u, float v) {
    const float intensity = projection.sample(gray, u, v);
    const float threshold = 0.5F * (dark.at(u - 0.5F, v - 0.5F) + light.at(u - 0.5F, v - 0.5F));
    return intensity >= 0.0F && intensity <= threshold;
}

inline bool black_border_centers(const cv::Mat& gray, const Projection& projection,
                                 const Plane& dark, const Plane& light, int payload_side,
                                 int border_cells) {
    const int side = payload_side + 2 * border_cells;
    for (int border = 0; border < border_cells; ++border) {
        const float near = (border + 0.5F) / side;
        const float far = 1.0F - near;
        for (int cell = border; cell < side - border; ++cell) {
            const float along = (cell + 0.5F) / side;
            if (!black_cell_center(gray, projection, dark, light, along, near) ||
                !black_cell_center(gray, projection, dark, light, along, far) ||
                !black_cell_center(gray, projection, dark, light, near, along) ||
                !black_cell_center(gray, projection, dark, light, far, along))
                return false;
        }
    }
    return true;
}

struct SampledPayload {
    std::optional<MarkerCode> bits;
    // A visible ring can justify refining a quad even when a payload cell falls outside the image.
    bool ring_supported = false;
};

template <bool kVisibleExterior = false, bool kStrictBorder = false>
inline SampledPayload sample_square_payload(const cv::Mat& gray, const Quad& corners,
                                            int payload_side, int border_cells,
                                            int minimum_ring_matches, float minimum_contrast) {
    if (payload_side < 1 || payload_side > 8 || border_cells < 1 ||
        border_cells > (std::numeric_limits<int>::max() - payload_side) / 2)
        return {};
    Projection projection;
    Plane dark, light;
    const float inset = 0.5F / (payload_side + 2 * border_cells);
    if (!sample_border_planes<kVisibleExterior>(gray, corners, inset, minimum_ring_matches,
                                                minimum_contrast, projection, dark, light))
        return {};
    if constexpr (kStrictBorder) {
        if (!black_border_centers(gray, projection, dark, light, payload_side, border_cells))
            return {};
    }
    const auto [known, code] =
            read_square_cells(gray, projection, dark, light, payload_side, border_cells);
    return {known == square_payload_mask(payload_side) ? std::optional<MarkerCode>{code}
                                                       : std::nullopt,
            true};
}

template <int kWordBits = 64>
struct SquareCandidateDecode {
    int id = -1;
    int rotation = 0;
    int distance = kWordBits + 1;
    bool supported = false;
};

struct SquareReadOptions {
    int payload_side;
    int border_cells;
    int minimum_ring_matches;
    float minimum_contrast;
    int maximum_corrected_bits;
};

// A matcher consumes a row-major word and reports its nearest supported match.
// Keep the distance beyond the acceptance budget for geometry retry decisions.
template <bool kVisibleExterior = false, bool kStrictBorder = false, typename Matcher>
inline auto decode_square_candidate(const cv::Mat& gray, const Quad& corners,
                                    const SquareReadOptions& limits, Matcher match) {
    using Result = decltype(match(MarkerCode{}));
    const auto sampled = sample_square_payload<kVisibleExterior, kStrictBorder>(
            gray, corners, limits.payload_side, limits.border_cells, limits.minimum_ring_matches,
            limits.minimum_contrast);
    Result decoded = sampled.bits ? match(*sampled.bits) : Result{};
    decoded.supported = sampled.ring_supported;
    if (decoded.distance > limits.maximum_corrected_bits) {
        decoded.id = -1;
        decoded.rotation = 0;
    }
    return decoded;
}

}  // namespace aruco3cuda::square_tag
