// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../cpu/square_tag_decode.hpp"
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "code_index.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace aruco3cuda::generated {
extern const DictionaryTable kDictApriltag36h11Table;
}

namespace aruco3cuda::apriltag_small_cpu::detail {
using square_tag::bit_count;

constexpr int kPayloadSide = 6;
constexpr int kBorderSide = kPayloadSide + 2;
constexpr int kRingSamples = 4 * kBorderSide;
constexpr int kRadius = 5;
constexpr int kNoMatchDistance = kPayloadSide * kPayloadSide + 1;
constexpr MarkerCode kPayloadMask = (MarkerCode{1} << (kPayloadSide * kPayloadSide)) - 1;

using Decode = square_tag::SquareCandidateDecode<kPayloadSide * kPayloadSide>;

inline Detection ordered_detection(const Quad& quad, const Decode& vote) {
    Quad corners = quad;
    square_tag::orient_decoded_corners(corners, vote.rotation);
    return {vote.id, corners, vote.distance};
}

// Split the 36 bits into three disjoint words. Within two errors at least one
// word is exact. Within five errors at least one word differs by at most one bit.
// The full Hamming distance verifies the match and is unique through radius five.
class CodeIndex {
public:
    static std::pair<int, int> match(MarkerCode code, int radius = kRadius) {
        const auto& dictionary = generated::kDictApriltag36h11Table;
        const int keys[] = {code_index_word(code, 0), code_index_word(code, 1),
                            code_index_word(code, 2)};
        // With fewer errors than groups, one of the first radius + 1 words is exact.
        const int groups = std::min(radius, kCodeIndexGroupCount - 1) + 1;
        for (int pass = 0; pass < (radius > 2 ? 2 : 1); ++pass) {
            for (int i = 0; i < groups; ++i) {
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

template <bool kAllowPartial = false>
inline std::pair<MarkerCode, MarkerCode> read_payload_cells(const cv::Mat& gray,
                                                            const Projection& projection,
                                                            const square_tag::Plane& dark,
                                                            const square_tag::Plane& light) {
    return square_tag::read_square_cells<kAllowPartial>(gray, projection, dark, light, kPayloadSide,
                                                        1);
}

inline bool supports_payload_border(const cv::Mat& gray, const Quad& corners,
                                    int minimum_ring_matches, float minimum_contrast) {
    Projection projection;
    square_tag::Plane dark, light;
    return square_tag::sample_border_planes(gray, corners, .5F / kBorderSide, minimum_ring_matches,
                                            minimum_contrast, projection, dark, light);
}

template <bool kVisibleExterior = false>
inline Decode decode(const cv::Mat& gray, const Quad& corners, int minimum_ring_matches,
                     float minimum_contrast, int maximum_corrected_bits) {
    return square_tag::decode_square_candidate<kVisibleExterior>(
            gray, corners,
            {kPayloadSide, 1, minimum_ring_matches, minimum_contrast, maximum_corrected_bits},
            [](MarkerCode bits) -> Decode {
                const auto [index, distance] = CodeIndex::match(bits);
                return index >= 0 ? Decode{index / 4, index % 4, distance} : Decode{};
            });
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
    const auto expected = dictionary.codes_[4 * id + rotation];
    const auto result = square_tag::decode_square_candidate<kVisibleExterior>(
            gray, corners,
            {kPayloadSide, 1, minimum_ring_matches, minimum_contrast,
             std::min(kRadius, maximum_corrected_bits)},
            [&](MarkerCode bits) -> Decode { return {id, rotation, bit_count(bits ^ expected)}; });
    return result.id < 0 ? std::nullopt : std::optional<int>{result.distance};
}

inline bool commit_verified_refit(const cv::Mat& gray, const Quad& fit, float contrast,
                                  Detection& tag, int minimum_ring_matches = 26) {
    const auto errors = verify_payload(gray, fit, tag.id_, minimum_ring_matches, contrast, 1);
    if (!errors)
        return false;
    tag = {tag.id_, fit, *errors};
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
