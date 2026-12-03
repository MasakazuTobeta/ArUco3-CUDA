// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

// The half-area byte is rounded before either spatial filter. With the pinned
// 8-bit, isolated 3x3 Gaussian at sigma .8, the two exact separable scaling
// stages are [61, 134, 61]/256, rounded once after the vertical stage.
class NoisyCropFilter {
public:
    void filter(const cv::Mat& source, float sigma, cv::Mat& output) {
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__SSSE3__)
        if (sigma == .8F && cv::useOptimized() && cv::getNumThreads() == 1) {
            this->filter_default(source, output);
            return;
        }
#endif
        cv::resize(source, output, {source.cols / 2, source.rows / 2}, 0, 0, cv::INTER_AREA);
        const double smoothing_sigma = static_cast<double>(sigma);
        cv::GaussianBlur(output, output, {3, 3}, smoothing_sigma, smoothing_sigma);
    }

private:
    void filter_default(const cv::Mat& source, cv::Mat& output) {
        CV_DbgAssert(source.type() == CV_8UC1 && source.cols >= 2 && source.rows >= 2 &&
                     source.cols % 2 == 0 && source.rows % 2 == 0);
        const int cols = source.cols / 2;
        const int rows = source.rows / 2;
        output.create(rows, cols, CV_8UC1);
        this->half_row_.resize(cols + 2);
        this->horizontal_.resize(3 * cols);
        const auto line = [&](int y) { return this->horizontal_.data() + y % 3 * cols; };
        this->prepare(source, 0, cols, line(0));
        if (rows > 1)
            this->prepare(source, 1, cols, line(1));
        for (int y = 0; y < rows; ++y) {
            if (y > 0 && y + 1 < rows)
                this->prepare(source, y + 1, cols, line(y + 1));
            const auto* previous = line(y == 0 ? std::min(1, rows - 1) : y - 1);
            const auto* next = line(y + 1 < rows ? y + 1 : std::max(0, y - 1));
            auto* dst = output.ptr<std::uint8_t>(y);
            this->write_column(previous, line(y), next, cols, dst);
        }
    }

    static constexpr int kEdge = 61;
    static constexpr int kCenter = 134;
    static_assert(2 * kEdge + kCenter == 256);

    void prepare(const cv::Mat& input, int y, int width, std::uint16_t* filtered) {
        const auto* a = input.ptr<std::uint8_t>(2 * y);
        const auto* b = input.ptr<std::uint8_t>(2 * y + 1);
#if defined(__aarch64__) && defined(__AARCH64EL__)
        // Prepare eight rounded area samples at a time. Adjacent blocks supply the
        // horizontal Gaussian neighbors; reflect the last column at the crop boundary.
        if (width >= 16) {
            const auto half_block = [&](int at) {
                return vrshrn_n_u16(vaddq_u16(vpaddlq_u8(vld1q_u8(a + 2 * at)),
                                              vpaddlq_u8(vld1q_u8(b + 2 * at))),
                                    2);
            };
            const auto store_horizontal = [&](int x, uint8x8_t prev, uint8x8_t c, uint8x8_t next) {
                const auto l = vext_u8(prev, c, 7), r = vext_u8(c, next, 1);
                vst1q_u16(filtered + x,
                          vmlal_u8(vmulq_n_u16(vaddl_u8(l, r), kEdge), c, vdup_n_u8(kCenter)));
            };
            auto current = half_block(0), previous = vdup_lane_u8(current, 1);
            int at = 0;
            for (; at + 16 <= width; at += 8) {
                const auto next = half_block(at + 8);
                store_horizontal(at, previous, current, next);
                previous = current;
                current = next;
            }
            if (at + 8 < width) {
                const int x = 2 * (at + 8);
                const auto next = vdup_n_u8((a[x] + a[x + 1] + b[x] + b[x + 1] + 2) / 4);
                store_horizontal(at, previous, current, next);
                at = width - 8;
                current = half_block(at);
                previous = half_block(at - 8);
            }
            store_horizontal(at, previous, current, vdup_lane_u8(current, 6));
            return;
        }
#endif
        auto* area = this->half_row_.data() + 1;
        int x = 0;
#if defined(__AVX2__)
        for (; x + 16 <= width; x += 16) {
            const auto pairs = _mm256_set1_epi8(1);
            const auto sums = _mm256_add_epi16(
                    _mm256_maddubs_epi16(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 2 * x)), pairs),
                    _mm256_maddubs_epi16(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2 * x)),
                            pairs));
            const auto avg = _mm256_srli_epi16(_mm256_add_epi16(sums, _mm256_set1_epi16(2)), 2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(area + x),
                             _mm_packus_epi16(_mm256_castsi256_si128(avg),
                                              _mm256_extracti128_si256(avg, 1)));
        }
#endif
        for (; x < width; ++x)
            area[x] = static_cast<std::uint8_t>(
                    (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
        area[-1] = area[std::min(1, width - 1)];
        area[width] = area[std::max(0, width - 2)];
        x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        for (; x + 8 <= width; x += 8) {
            const auto left = vld1_u8(area + x - 1);
            const auto center = vld1_u8(area + x);
            const auto right = vld1_u8(area + x + 1);
            const auto total =
                    vmlal_u8(vmulq_n_u16(vaddl_u8(left, right), kEdge), center, vdup_n_u8(kCenter));
            vst1q_u16(filtered + x, total);
        }
#elif defined(__AVX2__)
        const auto widen = [](const std::uint8_t* p) {
            return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        };
        for (; x + 16 <= width; x += 16) {
            const auto neighbors = _mm256_add_epi16(widen(area + x - 1), widen(area + x + 1));
            const auto h = _mm256_add_epi16(
                    _mm256_mullo_epi16(neighbors, _mm256_set1_epi16(kEdge)),
                    _mm256_mullo_epi16(widen(area + x), _mm256_set1_epi16(kCenter)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(filtered + x), h);
        }
#endif
        for (; x < width; ++x)
            filtered[x] = kEdge * (area[x - 1] + area[x + 1]) + kCenter * area[x];
    }

    static void write_column(const std::uint16_t* before, const std::uint16_t* center,
                             const std::uint16_t* after, int width, std::uint8_t* output) {
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        const auto write = [&](int pos) {
            const auto a = vld1q_u16(before + pos);
            const auto b = vld1q_u16(center + pos);
            const auto c = vld1q_u16(after + pos);
            const auto lo =
                    vmlal_n_u16(vmulq_n_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(c)), kEdge),
                                vget_low_u16(b), kCenter);
            const auto hi = vmlal_high_n_u16(vmulq_n_u32(vaddl_high_u16(a, c), kEdge), b, kCenter);
            const auto rounded = vcombine_u16(vrshrn_n_u32(lo, 16), vrshrn_n_u32(hi, 16));
            vst1_u8(output + pos, vmovn_u16(rounded));
        };
        for (; x + 16 <= width; x += 16) {
            write(x);
            write(x + 8);
        }
        if (x + 8 <= width) {
            write(x);
            x += 8;
        }
        if (x < width && width >= 8) {
            write(width - 8);
            x = width;
        }
#elif defined(__AVX2__)
        const auto widen = [](const std::uint16_t* p) {
            return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        };
        for (; x + 8 <= width; x += 8) {
            auto sum = _mm256_mullo_epi32(_mm256_add_epi32(widen(before + x), widen(after + x)),
                                          _mm256_set1_epi32(kEdge));
            sum = _mm256_add_epi32(
                    sum, _mm256_mullo_epi32(widen(center + x), _mm256_set1_epi32(kCenter)));
            const auto rounded =
                    _mm256_srli_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(32768)), 16);
            const auto words = _mm_packus_epi32(_mm256_castsi256_si128(rounded),
                                                _mm256_extracti128_si256(rounded, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(output + x),
                             _mm_packus_epi16(words, words));
        }
#endif
        for (; x < width; ++x) {
            const std::uint32_t sum = kEdge * (before[x] + after[x]) + kCenter * center[x];
            output[x] = static_cast<std::uint8_t>((sum + 32768) >> 16);
        }
    }

    std::vector<std::uint8_t> half_row_;
    std::vector<std::uint16_t> horizontal_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
