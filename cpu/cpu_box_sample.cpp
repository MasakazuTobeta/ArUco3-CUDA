// SPDX-License-Identifier: Apache-2.0
#include "cpu_box_sample.hpp"

#include <algorithm>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
void sample_box_grid(const cv::Mat& input, cv::Mat& output, cv::Size size, int step) {
    output.create(size, CV_8UC1);
    const int center = (step - 2) / 2;
    for (int y = 0; y < size.height; ++y) {
        const int ay = std::min(y * step + center, input.rows - 1);
        const int by = std::min(ay + 1, input.rows - 1);
        const auto* ra = input.ptr<uint8_t>(ay);
        const auto* rb = input.ptr<uint8_t>(by);
        auto* dst = output.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= size.width && (x + 16) * step <= input.cols; x += 16) {
            const auto* a = ra + x * step;
            const auto* b = rb + x * step;
            if (step == 2) {
                const auto v = vld2q_u8(a), u = vld2q_u8(b);
                const auto sa = vrhaddq_u8(v.val[0], v.val[1]);
                const auto sb = vrhaddq_u8(u.val[0], u.val[1]);
                vst1q_u8(dst + x, vrhaddq_u8(sa, sb));
            } else if (step == 3) {
                const auto v = vld3q_u8(a), u = vld3q_u8(b);
                const auto sa = vrhaddq_u8(v.val[0], v.val[1]);
                const auto sb = vrhaddq_u8(u.val[0], u.val[1]);
                vst1q_u8(dst + x, vrhaddq_u8(sa, sb));
            } else if (step == 4) {
                const auto v = vld4q_u8(a), u = vld4q_u8(b);
                const auto sa = vrhaddq_u8(v.val[1], v.val[2]);
                const auto sb = vrhaddq_u8(u.val[1], u.val[2]);
                vst1q_u8(dst + x, vrhaddq_u8(sa, sb));
            } else if (step == 6) {
                if ((x + 16) * step + 2 > input.cols)
                    break;
                const auto v0 = vld3q_u8(a + 2), v1 = vld3q_u8(a + 50);
                const auto u0 = vld3q_u8(b + 2), u1 = vld3q_u8(b + 50);
                const auto sa = vuzp1q_u8(vrhaddq_u8(v0.val[0], v0.val[1]),
                                          vrhaddq_u8(v1.val[0], v1.val[1]));
                const auto sb = vuzp1q_u8(vrhaddq_u8(u0.val[0], u0.val[1]),
                                          vrhaddq_u8(u1.val[0], u1.val[1]));
                vst1q_u8(dst + x, vrhaddq_u8(sa, sb));
            } else {
                break;
            }
        }
#elif defined(__SSE2__)
        if (step == 2) {
#if defined(__AVX2__)
            const auto even = _mm256_set1_epi16(255);
            const auto wide_pairs = [&](const std::uint8_t* src) {
                const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                return _mm256_and_si256(_mm256_avg_epu8(values, _mm256_srli_epi16(values, 8)),
                                        even);
            };
            for (; x + 32 <= size.width && (x + 32) * step <= input.cols; x += 32) {
                const auto* top = ra + 2 * x;
                const auto* bottom = rb + 2 * x;
                const auto first = _mm256_avg_epu8(wide_pairs(top), wide_pairs(bottom));
                const auto last = _mm256_avg_epu8(wide_pairs(top + 32), wide_pairs(bottom + 32));
                const auto halves = _mm256_packus_epi16(first, last);
                const auto sorted = _mm256_permute4x64_epi64(halves, _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), sorted);
            }
#endif
            const __m128i even_bytes = _mm_set1_epi16(255);
            const auto pairs = [&](const uint8_t* src) {
                const auto values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
                return _mm_and_si128(_mm_avg_epu8(values, _mm_srli_epi16(values, 8)), even_bytes);
            };
            for (; x + 16 <= size.width && (x + 16) * step <= input.cols; x += 16) {
                const auto* top = ra + 2 * x;
                const auto* bottom = rb + 2 * x;
                const auto first = _mm_avg_epu8(pairs(top), pairs(bottom));
                const auto last = _mm_avg_epu8(pairs(top + 16), pairs(bottom + 16));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x),
                                 _mm_packus_epi16(first, last));
            }
        }
#endif
        for (; x < size.width; ++x) {
            const int a = std::min(x * step + center, input.cols - 1),
                      b = std::min(a + 1, input.cols - 1);
            dst[x] = (((static_cast<int>(ra[a]) + ra[b] + 1) / 2) +
                      ((static_cast<int>(rb[a]) + rb[b] + 1) / 2) + 1) /
                     2;
        }
    }
}
}  // namespace aruco3cuda::cpu::detail
