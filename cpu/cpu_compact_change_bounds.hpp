// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <opencv2/core.hpp>
#include <vector>

#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if (defined(__GNUC__) && defined(__x86_64__)) || (defined(__aarch64__) && defined(__ARM_NEON))

namespace aruco3cuda::cpu::detail {

/// Return the raw difference box if it fits, otherwise try the replicated-border
/// 3x3 binary median. An empty box means that no compact change needs a crop.
/// The input views have equal dimensions and their width is a multiple of 32.
#if defined(__x86_64__)
__attribute__((target("avx2")))
#endif
inline cv::Rect
compact_change_bounds(const cv::Mat& previous, const cv::Mat& current, int contrast,
                      int maximum_side, std::vector<unsigned>& mask) {
    const int words = current.cols / 32;
    mask.resize(static_cast<std::size_t>(current.rows) * words);
    cv::Rect bounds;
    const auto include = [&](unsigned bits, int word, int row) {
        const int begin = __builtin_ctz(bits);
        const int end = 32 - __builtin_clz(bits);
        bounds |= cv::Rect(32 * word + begin, row, end - begin, 1);
    };
    const auto fits = [&] { return bounds.width <= maximum_side && bounds.height <= maximum_side; };
#if defined(__x86_64__)
    const auto threshold = _mm256_set1_epi8(static_cast<char>(contrast));
#else
    const auto threshold = vdupq_n_u8(static_cast<uchar>(contrast));
    const auto to_bits = [](uint8x16_t flags) {
        constexpr std::array<std::uint8_t, 8> weights{{1, 2, 4, 8, 16, 32, 64, 128}};
        const auto scale = vld1_u8(weights.data());
        return static_cast<unsigned>(vaddv_u8(vand_u8(vget_low_u8(flags), scale))) |
               (static_cast<unsigned>(vaddv_u8(vand_u8(vget_high_u8(flags), scale))) << 8);
    };
#endif
    for (int y = 0; y < current.rows; ++y) {
        const auto* old = previous.ptr<uchar>(y);
        const auto* now = current.ptr<uchar>(y);
        for (int k = 0; k < words; ++k) {
#if defined(__x86_64__)
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(old + 32 * k));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(now + 32 * k));
            const auto delta = _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b));
            const auto quiet = _mm256_cmpeq_epi8(_mm256_min_epu8(delta, threshold), delta);
            const auto bits = ~static_cast<unsigned>(_mm256_movemask_epi8(quiet));
#else
            const auto* a = old + 32 * k;
            const auto* b = now + 32 * k;
            const auto lo = vcgtq_u8(vabdq_u8(vld1q_u8(a), vld1q_u8(b)), threshold);
            const auto hi = vcgtq_u8(vabdq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16)), threshold);
            const unsigned bits = to_bits(lo) | (to_bits(hi) << 16);
#endif
            mask[y * words + k] = bits;
            if (bits && fits())
                include(bits, k, y);
        }
    }
    if (fits())
        return bounds;

    /// Encode each vertical count from zero to three using two bit planes.
    /// Ownership: holds two unsigned bit planes by value.
    /// Synchronization: plain host values.
    /// Example input: three changed samples in one column.
    /// Example output: a set bit in each plane.
    struct ColumnVotes {
        unsigned ones;
        unsigned twos;
    };
    bounds = {};
    for (int y = 0; y < current.rows; ++y) {
        const auto* above = mask.data() + std::max(0, y - 1) * words;
        const auto* middle = mask.data() + y * words;
        const auto* below = mask.data() + std::min(current.rows - 1, y + 1) * words;
        const auto column = [&](int k) {
            const auto different = above[k] ^ middle[k];
            return ColumnVotes{different ^ below[k],
                               (above[k] & middle[k]) | (different & below[k])};
        };
        auto center = column(0);
        auto prior = center;
        for (int k = 0; k < words; ++k) {
            const auto next = k + 1 < words ? column(k + 1) : center;
            const auto left = [&](unsigned v, unsigned previous_word) {
                return (v << 1) | (k ? previous_word >> 31 : v & 1U);
            };
            const auto right = [&](unsigned v, unsigned next_word) {
                return (v >> 1) | (k + 1 < words ? next_word << 31 : v & 0x80000000U);
            };
            const auto left_ones = left(center.ones, prior.ones);
            const auto right_ones = right(center.ones, next.ones);
            const auto left_twos = left(center.twos, prior.twos);
            const auto right_twos = right(center.twos, next.twos);
            // Five votes require three twos, two twos and a one, or one two and three ones.
            const unsigned two_pairs = (left_twos & center.twos) | (left_twos & right_twos) |
                                       (center.twos & right_twos);
            const unsigned three_pairs = left_twos & center.twos & right_twos;
            const unsigned any_pair = left_twos | center.twos | right_twos;
            const unsigned any_one = left_ones | center.ones | right_ones;
            const unsigned three_ones = left_ones & center.ones & right_ones;
            const unsigned bits = three_pairs | (two_pairs & any_one) | (any_pair & three_ones);
            if (bits) {
                include(bits, k, y);
                if (!fits())
                    return {};
            }
            prior = center;
            center = next;
        }
    }
    return bounds;
}

}  // namespace aruco3cuda::cpu::detail
#endif
