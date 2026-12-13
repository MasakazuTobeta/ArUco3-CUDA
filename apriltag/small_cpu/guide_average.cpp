// SPDX-License-Identifier: Apache-2.0
#include "guide_average.hpp"
#include "faint_guide.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cfenv>
#include <cstdint>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kBlock = 4;
using Pixel = std::uint8_t;

[[maybe_unused]] void average_complete_tail(const Pixel* row, std::size_t step, int x, int width,
                                            Pixel* dst) {
    for (; x < width; ++x) {
        int sum = 0;
        for (int dy = 0; dy < kBlock; ++dy) {
            const auto* src = row + dy * step + kBlock * x;
            sum += src[0] + src[1] + src[2] + src[3];
        }
        dst[x] = static_cast<Pixel>((sum + 7 + ((sum >> 4) & 1)) >> 4);
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2"))) __m256i sum_avx2_pairs(const Pixel* row, std::size_t step) {
    const auto ones = _mm256_set1_epi8(1);
    auto sum = _mm256_setzero_si256();
    for (int dy = 0; dy < kBlock; ++dy) {
        const auto* src = reinterpret_cast<const __m256i_u*>(row + dy * step);
        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(_mm256_loadu_si256(src), ones));
    }
    return sum;
}

__attribute__((target("avx2"))) void average_avx2(const cv::Mat& gray, cv::Size complete,
                                                  cv::Mat& guide) {
    const auto one = _mm256_set1_epi16(1);
    const auto seven = _mm256_set1_epi16(7);
    const auto step = gray.step[0];
    for (int y = 0; y < complete.height; ++y) {
        const auto* row = gray.ptr<Pixel>(kBlock * y);
        auto* dst = guide.ptr<Pixel>(y);
        int x = 0;
        for (; x + 16 <= complete.width; x += 16) {
            const auto* src = row + kBlock * x;
            const auto first = _mm256_madd_epi16(sum_avx2_pairs(src, step), one);
            const auto second = _mm256_madd_epi16(sum_avx2_pairs(src + 32, step), one);
            const auto sum = _mm256_packus_epi32(first, second);
            // Bias exact half ties according to the parity of the integer quotient.
            const auto parity = _mm256_and_si256(_mm256_srli_epi16(sum, 4), one);
            const auto rounded =
                    _mm256_srli_epi16(_mm256_add_epi16(sum, _mm256_add_epi16(seven, parity)), 4);
            // Packing interleaves the two blocks across the 128-bit lanes.
            const auto ordered = _mm256_permute4x64_epi64(rounded, 0xd8);
            const auto pixels = _mm_packus_epi16(_mm256_castsi256_si128(ordered),
                                                 _mm256_extracti128_si256(ordered, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i_u*>(dst + x), pixels);
        }
        average_complete_tail(row, step, x, complete.width, dst);
    }
}
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
uint16x8_t sum_row_pairs(const Pixel* row, std::size_t step) {
    auto sum = vpaddlq_u8(vld1q_u8(row));
    for (int dy = 1; dy < kBlock; ++dy)
        sum = vpadalq_u8(sum, vld1q_u8(row + dy * step));
    return sum;
}

uint8x8_t round_eight_means(const Pixel* row, std::size_t step) {
    const auto sum = vpaddq_u16(sum_row_pairs(row, step), sum_row_pairs(row + 16, step));
    const auto parity = vandq_u16(vshrq_n_u16(sum, 4), vdupq_n_u16(1));
    return vshrn_n_u16(vaddq_u16(sum, vaddq_u16(vdupq_n_u16(7), parity)), 4);
}

void average_neon(const cv::Mat& gray, cv::Size complete, cv::Mat& guide) {
    const auto step = gray.step[0];
    for (int y = 0; y < complete.height; ++y) {
        const auto* row = gray.ptr<Pixel>(kBlock * y);
        auto* dst = guide.ptr<Pixel>(y);
        int x = 0;
        for (; x + 16 <= complete.width; x += 16) {
            const auto* src = row + kBlock * x;
            const auto low = round_eight_means(src, step);
            const auto high = round_eight_means(src + 32, step);
            vst1q_u8(dst + x, vcombine_u8(low, high));
        }
        average_complete_tail(row, step, x, complete.width, dst);
    }
}
#endif

[[maybe_unused]] bool allow_vector_average(int feature) {
    return cv::getNumThreads() == 1 && cv::checkHardwareSupport(feature) &&
           std::fegetround() == FE_TONEAREST;
}

void average_complete(const cv::Mat& gray, cv::Size complete, cv::Mat& guide) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (complete.width >= 16 && allow_vector_average(CV_CPU_AVX2) &&
        _MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST) {
        average_avx2(gray, complete, guide);
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    if (complete.width >= 16 && allow_vector_average(CV_CPU_NEON)) {
        average_neon(gray, complete, guide);
        return;
    }
#endif
    auto interior = guide(cv::Rect({}, complete));
    const cv::Rect native(0, 0, complete.width * kBlock, complete.height * kBlock);
    cv::resize(gray(native), interior, complete, 0, 0, cv::INTER_AREA);
}

}  // namespace

void average_gray4x4(const cv::Mat& gray, cv::Mat& guide) {
    CV_Assert(gray.dims == 2 && !gray.empty() && gray.type() == CV_8UC1);
    const cv::Size complete(gray.cols / kBlock, gray.rows / kBlock);
    const cv::Size extent(complete.width + (gray.cols % kBlock != 0),
                          complete.height + (gray.rows % kBlock != 0));
    guide.create(extent, CV_8UC1);
    if (!complete.empty())
        average_complete(gray, complete, guide);
    const auto partial = [&](int col, int row) {
        const int x = col * kBlock;
        const int y = row * kBlock;
        const int width = std::min(kBlock, gray.cols - x);
        const int height = std::min(kBlock, gray.rows - y);
        int sum = 0;
        for (int dy = 0; dy < height; ++dy) {
            const auto* source = gray.ptr<Pixel>(y + dy) + x;
            for (int dx = 0; dx < width; ++dx)
                sum += source[dx];
        }
        return cv::saturate_cast<Pixel>(float(sum) / (width * height));
    };
    if (extent.width != complete.width) {
        for (int row = 0; row < complete.height; ++row)
            guide.ptr<Pixel>(row)[complete.width] = partial(complete.width, row);
    }
    if (extent.height != complete.height) {
        auto* last = guide.ptr<Pixel>(complete.height);
        for (int col = 0; col < extent.width; ++col)
            last[col] = partial(col, complete.height);
    }
}

bool try_sample_gray4x4(const cv::Mat& gray, cv::Mat& area, cv::Mat& guide,
                        QuarterGuideSample sample) {
    if (gray.empty() || gray.cols % 64 != 0 || gray.rows % 4 != 0 ||
        std::fegetround() != FE_TONEAREST)
        return false;
    average_gray4x4(gray, area);
    if (sample == QuarterGuideSample::central_area)
        sample_area4(gray, guide);
    else
        cv::resize(gray, guide, area.size(), 0, 0, cv::INTER_NEAREST_EXACT);
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
