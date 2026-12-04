// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "code_index.hpp"
#include "tag_decode.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace aruco3cuda::generated {
extern const DictionaryTable kDictApriltag36h11Table;
}

namespace aruco3cuda::apriltag_small_cpu::detail {
constexpr int kPayloadSide = 6;
constexpr int kBorderSide = kPayloadSide + 2;
constexpr int kRingSamples = 4 * kBorderSide;
constexpr int kRadius = 5;
constexpr int kNoMatchDistance = kPayloadSide * kPayloadSide + 1;

struct Decode {
    int id = -1;
    int rotation = 0;
    int distance = kNoMatchDistance;
    bool supported = false;
};

// Split the 36 bits into three disjoint words. Within two errors at least one
// word is exact. Within five errors at least one word differs by at most one bit.
// The full Hamming distance verifies the match and is unique through radius five.
class CodeIndex {
public:
    static std::pair<int, int> match(MarkerCode code, int radius = kRadius) {
        const auto& dictionary = generated::kDictApriltag36h11Table;
        const int keys[] = {code_index_word(code, 0), code_index_word(code, 1),
                            code_index_word(code, 2)};
        for (int pass = 0; pass < (radius > 2 ? 2 : 1); ++pass) {
            for (int i = 0; i < kCodeIndexGroupCount; ++i) {
                const auto& group = kCodeIndexGroups[i];
                const int key = keys[i];
                const auto first = pass ? group.exact_end_[key] : group.offsets_[key];
                const auto end = pass ? group.offsets_[key + 1] : group.exact_end_[key];
                for (auto at = first; at < end; ++at) {
                    const int index = group.indices_[at];
                    const int distance = bit_count(code ^ dictionary.codes_[index]);
                    if (distance <= radius)
                        return {index, distance};
                }
            }
        }
        return {-1, kNoMatchDistance};
    }
};

struct SampledPayload {
    std::optional<MarkerCode> bits;
    // A visible ring can justify refining a quad even when a payload cell falls outside the image.
    bool ring_supported = false;
};

template <bool kVisibleExterior = false>
inline SampledPayload sample_payload(const cv::Mat& gray, const Quad& corners,
                                     int minimum_ring_matches, float minimum_contrast) {
    Projection projection;
    Plane dark;
    Plane light;
    if (!sample_border_planes<kVisibleExterior>(gray, corners, 0.5F / kBorderSide,
                                                minimum_ring_matches, minimum_contrast, projection,
                                                dark, light))
        return {};
    MarkerCode code = 0;
    for (int y = 0; y < kPayloadSide; ++y) {
        for (int x = 0; x < kPayloadSide; ++x) {
            const float u = (x + 1.5F) / kBorderSide;
            const float v = (y + 1.5F) / kBorderSide;
            const float threshold =
                    0.5F * (dark.at(u - 0.5F, v - 0.5F) + light.at(u - 0.5F, v - 0.5F));
            const float intensity = projection.sample(gray, u, v);
            if (intensity < 0)
                return {std::nullopt, true};
            code |= static_cast<MarkerCode>(intensity > threshold) << (y * kPayloadSide + x);
        }
    }
    return {code, true};
}

template <bool kVisibleExterior = false>
inline Decode decode(const cv::Mat& gray, const Quad& corners, int minimum_ring_matches,
                     float minimum_contrast, int maximum_corrected_bits) {
    const auto payload =
            sample_payload<kVisibleExterior>(gray, corners, minimum_ring_matches, minimum_contrast);
    if (!payload.bits)
        return {-1, 0, kNoMatchDistance, payload.ring_supported};
    const auto [matched, distance] = CodeIndex::match(*payload.bits);
    if (matched >= 0 && distance <= maximum_corrected_bits) {
        return {matched / 4, matched % 4, distance, true};
    }
    return {-1, 0, distance, true};
}

// At distance five or less, a 36h11 word identifies a unique ID and rotation. A refit
// can verify its known word directly and report the same correction count as discovery.
template <bool kVisibleExterior = false>
inline std::optional<int> verify_payload(const cv::Mat& gray, const Quad& corners, int id,
                                         int minimum_ring_matches, float minimum_contrast,
                                         int maximum_corrected_bits, int rotation = 0) {
    const auto& dictionary = generated::kDictApriltag36h11Table;
    if (id < 0 || id >= dictionary.code_count_ || rotation < 0 || rotation >= 4)
        return std::nullopt;
    const auto payload =
            sample_payload<kVisibleExterior>(gray, corners, minimum_ring_matches, minimum_contrast);
    if (!payload.bits)
        return std::nullopt;
    const int errors = bit_count(*payload.bits ^ dictionary.codes_[4 * id + rotation]);
    if (errors > std::min(kRadius, maximum_corrected_bits))
        return std::nullopt;
    return errors;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
