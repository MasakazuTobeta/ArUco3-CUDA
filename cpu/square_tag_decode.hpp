// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Samples border and payload cells and maps their bits to dictionary words.
#pragma once
#include "../src/core/square_tag_payload.cuh"
#include "aruco3cuda/dictionary.hpp"
#include "square_tag_geometry.hpp"

#include <algorithm>
#include <cstdint>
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

struct CpuProjectedSampler {
    const cv::Mat& gray;
    const Projection& projection;

    float operator()(float u, float v) const { return projection.sample(gray, u, v); }
};

template <bool kVisibleExterior = false, class AcceptPair>
inline bool sample_border_ring(const cv::Mat& gray, const Projection& projection, float inset,
                               BorderRing& ring, AcceptPair accept_pair) {
    return sample_border_ring<kVisibleExterior>(CpuProjectedSampler{gray, projection}, inset, ring,
                                                accept_pair);
}

template <bool kVisibleExterior = false>
inline bool sample_border_planes(const cv::Mat& gray, const Quad& corners, float inset,
                                 int minimum_ring_matches, float minimum_contrast,
                                 Projection& projection, Plane& dark, Plane& light) {
    return project(corners, projection) &&
           sample_border_planes<kVisibleExterior>(CpuProjectedSampler{gray, projection}, inset,
                                                  minimum_ring_matches, minimum_contrast, dark,
                                                  light);
}

inline bool supports_payload_border(const cv::Mat& gray, const Quad& corners, int side,
                                    int minimum_ring_matches, float minimum_contrast) {
    Projection projection;
    Plane dark, light;
    return sample_border_planes(gray, corners, .5F / side, minimum_ring_matches, minimum_contrast,
                                projection, dark, light);
}

template <bool kAllowPartial = false>
inline std::pair<MarkerCode, MarkerCode> read_square_cells(const cv::Mat& gray,
                                                           const Projection& projection,
                                                           const Plane& dark, const Plane& light,
                                                           int payload_side, int border_cells) {
    const auto [known, code] = read_square_cells<kAllowPartial>(
            CpuProjectedSampler{gray, projection}, dark, light, payload_side, border_cells);
    return {known, code};
}

struct SampledPayload {
    std::optional<MarkerCode> bits;
    bool ring_supported = false;
};

template <bool kVisibleExterior = false, bool kStrictBorder = false>
inline SampledPayload sample_square_payload(const cv::Mat& gray, const Quad& corners,
                                            int payload_side, int border_cells,
                                            int minimum_ring_matches, float minimum_contrast) {
    Projection projection;
    if (!project(corners, projection))
        return {};
    const auto sampled = sample_projected_payload<kVisibleExterior, kStrictBorder>(
            CpuProjectedSampler{gray, projection}, payload_side, border_cells, minimum_ring_matches,
            minimum_contrast);
    return {sampled.valid ? std::optional<MarkerCode>{sampled.bits} : std::nullopt,
            sampled.ring_supported};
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
