// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__AVX2__) && defined(__FMA__) && !defined(__FAST_MATH__)
#include <immintrin.h>
#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {

/// Eight independent scanline fits in ascending scanline order.
struct FaintLineBatch {
    static constexpr int kLanes = 8;
    std::array<float, kLanes> fraction, expected, strength;
    std::array<int, kLanes> selected;
};

/// Score eight scanlines on a pitched Gray8 view. The caller bounds row offsets to int32.
/// A gather reads four bytes per sample. Return false near a border so the caller can
/// finish with scalar reads. Successful lanes keep the earliest equally strong edge.
inline bool score_faint_lines(const cv::Mat& gray, cv::Point2f anchor, cv::Point2f delta,
                              bool horizontal, int first, int stride, int radius, int spread,
                              int sign, FaintLineBatch& result) {
    const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto offsets = _mm256_mullo_epi32(lanes, _mm256_set1_epi32(stride));
    const auto positions = _mm256_add_epi32(_mm256_set1_epi32(first), offsets);
    const auto fraction =
            _mm256_div_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(positions), _mm256_set1_ps(anchor.x)),
                          _mm256_set1_ps(delta.x));
    const auto expected =
            _mm256_fmadd_ps(fraction, _mm256_set1_ps(delta.y), _mm256_set1_ps(anchor.y));
    const auto centers = _mm256_cvttps_epi32(_mm256_floor_ps(expected));
    const auto extent = horizontal ? gray.rows : gray.cols;
    const auto interior =
            _mm256_and_si256(_mm256_cmpgt_epi32(centers, _mm256_set1_epi32(radius + 4)),
                             _mm256_cmpgt_epi32(_mm256_set1_epi32(extent - 6 - radius), centers));
    if (_mm256_movemask_epi8(interior) != -1 || (horizontal && gray.cols - first - 7 * stride < 4))
        return false;

    const auto pitch = static_cast<int>(gray.step[0]);
    const int major = horizontal ? 1 : pitch, minor = horizontal ? pitch : 1;
    const auto indices = _mm256_add_epi32(_mm256_mullo_epi32(positions, _mm256_set1_epi32(major)),
                                          _mm256_mullo_epi32(centers, _mm256_set1_epi32(minor)));
    const auto pixels = [&](int displacement) {
        const auto at = _mm256_add_epi32(indices, _mm256_set1_epi32(displacement * minor));
        const auto words = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gray.data), at, 1);
        return _mm256_and_si256(words, _mm256_set1_epi32(255));
    };
    const auto magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(std::numeric_limits<int>::max()));
    auto best = _mm256_setzero_ps();
    auto chosen = centers;
    for (int shift = -radius; shift <= radius; ++shift) {
        const auto difference =
                _mm256_sub_epi32(pixels(shift - sign * spread), pixels(shift + sign * spread));
        const auto y = _mm256_add_epi32(centers, _mm256_set1_epi32(shift));
        const auto distance =
                _mm256_and_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(y), expected), magnitude);
        const auto penalty = _mm256_div_ps(_mm256_mul_ps(_mm256_set1_ps(.20F), distance),
                                           _mm256_set1_ps(static_cast<float>(radius + 1)));
        const auto weight = _mm256_mul_ps(_mm256_cvtepi32_ps(difference),
                                          _mm256_sub_ps(_mm256_set1_ps(1.F), penalty));
        // The scalar scan keeps the earliest equal maximum.
        const auto better = _mm256_cmp_ps(weight, best, _CMP_GT_OQ);
        chosen = _mm256_blendv_epi8(chosen, y, _mm256_castps_si256(better));
        best = _mm256_max_ps(best, weight);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(result.selected.data()), chosen);
    _mm256_storeu_ps(result.strength.data(), best);
    _mm256_storeu_ps(result.fraction.data(), fraction);
    _mm256_storeu_ps(result.expected.data(), expected);
    return true;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
#endif
