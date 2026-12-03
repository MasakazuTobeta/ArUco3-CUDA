// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/imgproc.hpp>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#elif defined(__AVX2__)
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#endif

namespace aruco3cuda::apriltag_small_cpu::detail {

// Isolated 5x5 Gray8 mean with replicated borders for a native diffuse-print crop.
inline void blur_diffuse_crop(const cv::Mat& crop, cv::Mat& output) {
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__AVX2__)
    cv::AutoBuffer<std::uint16_t, 512> storage(static_cast<std::size_t>(crop.cols) + 16);
    auto* columns = storage.data() + 2;
    output.create(crop.size(), CV_8UC1);
    const auto* first = crop.ptr<std::uint8_t>(0);
    const auto* second = crop.ptr<std::uint8_t>(std::min(crop.rows - 1, 1));
    const auto* third = crop.ptr<std::uint8_t>(std::min(crop.rows - 1, 2));
    for (int x = 0; x < crop.cols; ++x)
        columns[x] = 3 * first[x] + second[x] + third[x];

    for (int y = 0; y < crop.rows; ++y) {
        auto* out = output.ptr<std::uint8_t>(y);
        columns[-2] = columns[-1] = columns[0];
        std::fill_n(columns + crop.cols, 14, columns[crop.cols - 1]);
        int x = 0;
#if defined(__AVX2__)
        for (; crop.cols - x >= 16; x += 16) {
            const auto load = [&](int offset) {
                return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns + x + offset));
            };
            auto sum = _mm256_add_epi16(_mm256_add_epi16(load(-2), load(-1)), load(0));
            sum = _mm256_add_epi16(sum, _mm256_add_epi16(load(1), load(2)));
            // For all 5x5 byte sums the biased quotient is floor((sum + 12) / 25).
            const auto biased = _mm256_add_epi16(sum, _mm256_set1_epi16(12));
            const auto scaled = _mm256_mulhi_epu16(biased, _mm256_set1_epi16(5243));
            const auto normalized = _mm256_srli_epi16(scaled, 1);
            const auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(normalized),
                                                _mm256_extracti128_si256(normalized, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x), bytes);
        }
#else
        for (; crop.cols - x >= 8; x += 8) {
            const auto low = vld1q_u16(columns + x - 2);
            const auto high = vld1q_u16(columns + x + 6);
            auto sum = vaddq_u16(low, vextq_u16(low, high, 1));
            sum = vaddq_u16(sum, vextq_u16(low, high, 2));
            sum = vaddq_u16(sum, vextq_u16(low, high, 3));
            sum = vaddq_u16(sum, vextq_u16(low, high, 4));
            // For biased sums 12..6387, multiplying by 5243/131072
            // overestimates division by 25 by less than 1/25, preserving its floor.
            const auto biased = vreinterpretq_s16_u16(vaddq_u16(sum, vdupq_n_u16(12)));
            const auto scaled = vreinterpretq_u16_s16(vqdmulhq_n_s16(biased, 5243));
            vst1_u8(out + x, vshrn_n_u16(scaled, 2));
        }
#endif
        for (; x < crop.cols; ++x)
            out[x] = static_cast<std::uint8_t>((columns[x - 2] + columns[x - 1] + columns[x] +
                                                columns[x + 1] + columns[x + 2] + 12) /
                                               25);
        if (y + 1 < crop.rows) {
            const auto* leaving = crop.ptr<std::uint8_t>(std::max(0, y - 2));
            const auto* arriving = crop.ptr<std::uint8_t>(std::min(crop.rows - 1, y + 3));
            for (int col = 0; col < crop.cols; ++col)
                columns[col] += arriving[col] - leaving[col];
        }
    }
#else
    cv::blur(crop, output, {5, 5}, {-1, -1}, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
#endif
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
