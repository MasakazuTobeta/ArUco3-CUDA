// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#if CV_SIMD128 && defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::apriltag_small_cpu::detail {
// A foreground point with eight background neighbours with a clear ray to the image border
// contributes its own external contour. This can prove the count exceeds the
// configured cap without constructing thousands of one-pixel contours.
inline bool exceeds_external_limit(const cv::Mat& mask, std::size_t limit,
                                   std::vector<std::uint8_t>& blocked) {
    if (mask.cols < 3 || mask.rows < 3)
        return false;
    blocked.assign(mask.cols, 0);
    std::size_t witnesses = 0;
    for (int y = 1; y < std::min(40, mask.rows - 1); ++y) {
        const auto* above = mask.ptr<std::uint8_t>(y - 1);
        const auto* row = mask.ptr<std::uint8_t>(y);
        const auto* below = mask.ptr<std::uint8_t>(y + 1);
        int x = 1;
#if CV_SIMD128
        const auto zero = cv::v_setzero_u8();
        const auto one = cv::v_setall_u8(1);
        for (; x + 16 < mask.cols; x += 16) {
            const auto current = cv::v_load(row + x);
            const auto prev = cv::v_load(above + x);
            const auto obscured = cv::v_or(cv::v_load(blocked.data() + x), prev);
            cv::v_store(blocked.data() + x, obscured);
            if (!cv::v_check_any(current))
                continue;
            const auto upper = cv::v_or(cv::v_load(above + x - 1), cv::v_load(above + x + 1));
            const auto middle = cv::v_or(cv::v_load(row + x - 1), cv::v_load(row + x + 1));
            const auto lower =
                    cv::v_or(cv::v_or(cv::v_load(below + x - 1), cv::v_load(below + x + 1)),
                             cv::v_load(below + x));
            const auto neighbours = cv::v_or(cv::v_or(upper, middle), cv::v_or(lower, obscured));
            const auto isolated = cv::v_and(cv::v_ne(current, zero), cv::v_eq(neighbours, zero));
            witnesses += cv::v_reduce_sum(cv::v_and(isolated, one));
            if (witnesses > limit)
                return true;
        }
#endif
        for (; x < mask.cols - 1; ++x) {
            blocked[x] |= above[x];
            if (row[x] && !blocked[x] &&
                !(above[x - 1] | above[x + 1] | row[x - 1] | row[x + 1] | below[x - 1] | below[x] |
                  below[x + 1]) &&
                ++witnesses > limit)
                return true;
        }
    }
    return false;
}

#if CV_SIMD128
// The integer box sum rounded to the nearest byte passes the threshold iff
// sum >= area*(source+cutoff) - floor(area/2). Default 15x15 sums fit in 16 bits.
constexpr int kLocalWindow = 15;
constexpr int kLocalArea = kLocalWindow * kLocalWindow;

#if defined(__aarch64__) && defined(__AARCH64EL__)
// Compute the sum of fifteen consecutive columns at each of eight positions.
// Scanning backwards keeps the two-, four- and eight-column sums of the next
// group in registers. Two eight-column sums minus their final column give the
// complete window without a prefix carry between SIMD groups.
inline void threshold_arm_columns(const std::uint16_t* columns, const std::uint8_t* input,
                                  int width, int difference, std::uint8_t* output) {
    const auto sum_two = [](auto a, auto b) { return vaddq_u16(a, vextq_u16(a, b, 1)); };
    const auto sum_four = [](auto a, auto b) { return vaddq_u16(a, vextq_u16(a, b, 2)); };
    const auto sum_eight = [](auto a, auto b) { return vaddq_u16(a, vextq_u16(a, b, 4)); };
    const int end = width - width % 8;
    if (end > 0) {
        auto next = vld1q_u16(columns + end);
        auto further = vld1q_u16(columns + end + 8);
        auto next_two = sum_two(next, further);
        const auto further_two = sum_two(further, vdupq_n_u16(0));
        auto next_four = sum_four(next_two, further_two);
        auto next_eight = sum_eight(next_four, sum_four(further_two, vdupq_n_u16(0)));
        const auto offset = vdupq_n_u16(difference * kLocalArea - kLocalArea / 2);
        for (int x = end - 8; x >= 0; x -= 8) {
            const auto current = vld1q_u16(columns + x);
            const auto two = sum_two(current, next);
            const auto four = sum_four(two, next_two);
            const auto eight = sum_eight(four, next_four);
            const auto box = vsubq_u16(vaddq_u16(eight, next_eight), vextq_u16(next, further, 7));
            const auto limit = vmlaq_n_u16(offset, vmovl_u8(vld1_u8(input + x)), kLocalArea);
            vst1_u8(output + x, vmovn_u16(vcgeq_u16(box, limit)));
            further = next;
            next = current;
            next_two = two;
            next_four = four;
            next_eight = eight;
        }
    }
    for (int x = end; x < width; ++x) {
        int total = 0;
        for (int j = 0; j < kLocalWindow; ++j)
            total += columns[x + j];
        output[x] = total >= kLocalArea * (input[x] + difference) - kLocalArea / 2 ? 255 : 0;
    }
}
constexpr int kLocalReadPadding = 2;
#elif defined(__AVX2__)
constexpr int kLocalReadPadding = 2;

// Compute inclusive prefix sums within one block; the column sums and the
// final 15x15 result fit in 16 bits. Intermediate additions wrap modulo 65536.
inline __m256i ink_column_prefix(__m256i columns) {
    columns = _mm256_add_epi16(columns, _mm256_slli_si256(columns, 2));
    columns = _mm256_add_epi16(columns, _mm256_slli_si256(columns, 4));
    columns = _mm256_add_epi16(columns, _mm256_slli_si256(columns, 8));
    const auto ends = _mm256_shuffle_epi8(columns, _mm256_set1_epi16(0x0f0e));
    return _mm256_add_epi16(columns, _mm256_permute2x128_si256(ends, ends, 0x08));
}

inline void threshold_x86_columns(const std::uint16_t* columns, const std::uint8_t* input,
                                  int width, int difference, std::uint8_t* output) {
    if (width < 16) {
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int j = 0; j < kLocalWindow; ++j)
                sum += columns[x + j];
            output[x] = sum >= kLocalArea * (input[x] + difference) - kLocalArea / 2 ? 255 : 0;
        }
        return;
    }
    const auto load = [&](int x) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns + x - 1));
    };
    const auto offset = _mm256_set1_epi16(difference * kLocalArea - kLocalArea / 2);
    const auto area = _mm256_set1_epi16(kLocalArea);
    int x = 0;
    auto previous = ink_column_prefix(load(x));
    for (;;) {
        const auto following = load(x + 16);
        const auto next = ink_column_prefix(following);
        const auto ends = _mm256_shuffle_epi8(previous, _mm256_set1_epi16(0x0f0e));
        const auto total = _mm256_permute2x128_si256(ends, ends, 0x11);
        // The difference between matching inclusive prefixes spans sixteen
        // columns. Remove its final column to obtain the fifteen-column box.
        const auto box = _mm256_sub_epi16(_mm256_add_epi16(total, _mm256_sub_epi16(next, previous)),
                                          following);
        const auto values =
                _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(input + x)));
        const auto limit = _mm256_add_epi16(_mm256_mullo_epi16(values, area), offset);
        const auto active = _mm256_cmpeq_epi16(_mm256_max_epu16(box, limit), box);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + x),
                         _mm_packs_epi16(_mm256_castsi256_si128(active),
                                         _mm256_extracti128_si256(active, 1)));
        if (x + 16 == width)
            return;
        x += 16;
        if (x + 16 > width) {
            // Overlap the last full block to keep its reads and writes in bounds.
            x = width - 16;
            previous = ink_column_prefix(load(x));
        } else {
            previous = next;
        }
    }
}
#else
constexpr int kLocalReadPadding = 0;
#endif

template <bool single_row, class ConsumeRow>
inline void local_ink_rows_15(const cv::Mat& guide, int difference, cv::Mat& columns, cv::Mat& mask,
                              ConsumeRow&& consume) {
    constexpr int kRadius = kLocalWindow / 2;
    const int width = guide.cols, height = guide.rows;
    columns.create(1, width + 2 * kRadius + kLocalReadPadding, CV_16U);
    mask.create(single_row ? cv::Size(width, 1) : guide.size(), CV_8U);
#if defined(__AVX2__)
    constexpr int leading = 1;
#else
    constexpr int leading = 0;
#endif
    auto* sums = columns.ptr<std::uint16_t>() + leading;
    std::fill_n(sums + kRadius, width, 0);
    for (int row = -kRadius; row <= kRadius; ++row) {
        const auto* samples = guide.ptr<std::uint8_t>(std::clamp(row, 0, height - 1));
        int x = 0;
#if defined(__AVX2__)
        for (; x + 16 <= width; x += 16) {
            auto* cell = reinterpret_cast<__m256i*>(sums + kRadius + x);
            const auto pixels = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(samples + x)));
            _mm256_storeu_si256(cell, _mm256_add_epi16(_mm256_loadu_si256(cell), pixels));
        }
#endif
        for (; x + 8 <= width; x += 8) {
            auto old = cv::v_load(sums + kRadius + x);
            cv::v_store(sums + kRadius + x, cv::v_add_wrap(old, cv::v_load_expand(samples + x)));
        }
        for (; x < width; ++x)
            sums[kRadius + x] += samples[x];
    }
    [[maybe_unused]] const auto area = cv::v_setall_u16(kLocalArea);
    [[maybe_unused]] const auto offset = cv::v_setall_u16(difference * kLocalArea - kLocalArea / 2);
    for (int y = 0; y < height; ++y) {
        const auto* input = guide.ptr<std::uint8_t>(y);
        auto* output = mask.ptr<std::uint8_t>(single_row ? 0 : y);
        std::fill_n(sums - leading, kRadius + leading, sums[kRadius]);
        std::fill_n(sums + width + kRadius, kRadius + kLocalReadPadding - leading,
                    sums[width + kRadius - 1]);
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        threshold_arm_columns(sums, input, width, difference, output);
#elif defined(__AVX2__)
        threshold_x86_columns(sums, input, width, difference, output);
#else
        int total = 0;
        for (int j = 0; j < kLocalWindow; ++j)
            total += sums[j];
        output[0] = (total >= kLocalArea * (input[0] + difference) - kLocalArea / 2) ? 255 : 0;
        x = 1;
        for (; x + 16 <= width; x += 16) {
            const auto eight = [&](int first) {
                auto delta = cv::v_sub_wrap(cv::v_load(sums + first + kLocalWindow - 1),
                                            cv::v_load(sums + first - 1));
                // Signed entering-minus-leaving sums wrap modulo 2^16. Adding
                // the preceding box total restores the exact unsigned area sum.
                delta = cv::v_add_wrap(delta, cv::v_rotate_left<1>(delta));
                delta = cv::v_add_wrap(delta, cv::v_rotate_left<2>(delta));
                delta = cv::v_add_wrap(delta, cv::v_rotate_left<4>(delta));
                auto box = cv::v_add_wrap(cv::v_setall_u16(total), delta);
                total = cv::v_extract_n<7>(box);
                auto limit = cv::v_add_wrap(cv::v_mul_wrap(cv::v_load_expand(input + first), area),
                                            offset);
                return cv::v_ge(box, limit);
            };
            auto lo = eight(x);
            auto hi = eight(x + 8);
            cv::v_store(output + x, cv::v_pack(lo, hi));
        }
        for (; x < width; ++x) {
            total += int(sums[x + kLocalWindow - 1]) - sums[x - 1];
            output[x] = (total >= kLocalArea * (input[x] + difference) - kLocalArea / 2) ? 255 : 0;
        }
#endif
        consume(y, output);
        if (y + 1 == height)
            break;
        const auto* next = guide.ptr<std::uint8_t>(std::min(y + kRadius + 1, height - 1));
        const auto* prev = guide.ptr<std::uint8_t>(std::max(y - kRadius, 0));
        x = 0;
#if defined(__AVX2__)
        for (; x + 16 <= width; x += 16) {
            auto* cell = reinterpret_cast<__m256i*>(sums + kRadius + x);
            const auto entering = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(next + x)));
            const auto leaving = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + x)));
            const auto change = _mm256_sub_epi16(entering, leaving);
            _mm256_storeu_si256(cell, _mm256_add_epi16(_mm256_loadu_si256(cell), change));
        }
#endif
        for (; x + 8 <= width; x += 8) {
            auto old = cv::v_load(sums + kRadius + x);
            old = cv::v_add_wrap(old, cv::v_load_expand(next + x));
            cv::v_store(sums + kRadius + x, cv::v_sub_wrap(old, cv::v_load_expand(prev + x)));
        }
        for (; x < width; ++x)
            sums[kRadius + x] += int(next[x]) - prev[x];
    }
}

inline bool uses_local_ink_15(const cv::Mat& guide, int window, int difference) {
    constexpr int maximum_difference = std::numeric_limits<std::uint16_t>::max() / kLocalArea - 255;
    return window == kLocalWindow && difference >= 1 && difference <= maximum_difference &&
           guide.cols <= std::numeric_limits<int>::max() - kLocalWindow - kLocalReadPadding;
}

inline void local_ink_mask_15(const cv::Mat& guide, int difference, cv::Mat& columns,
                              cv::Mat& mask) {
    local_ink_rows_15<false>(guide, difference, columns, mask, [](int, const std::uint8_t*) {});
}

#endif

#if CV_SIMD128
template <int phase>
inline cv::v_uint8x16 load_nearest4(const std::uint8_t* row) {
    static_assert(phase == 0 || phase == 2);
    cv::v_uint8x16 first, second, third, fourth;
    cv::v_load_deinterleave(row, first, second, third, fourth);
    if constexpr (phase == 2)
        return third;
    return first;
}

template <int phase>
inline cv::v_uint8x16 load_nearest3(const std::uint8_t* row) {
    static_assert(phase == 0 || phase == 1);
    cv::v_uint8x16 first, second, third;
    cv::v_load_deinterleave(row, first, second, third);
    if constexpr (phase == 1)
        return second;
    return first;
}

template <int step, int phase>
inline void reduce_nearest(const cv::Mat& gray, cv::Mat& guide) {
    guide.create(gray.rows / step, gray.cols / step, CV_8U);
    for (int y = 0; y < guide.rows; ++y) {
        const auto* row = gray.ptr<std::uint8_t>(step * y + phase);
        auto* samples = guide.ptr<std::uint8_t>(y);
        int x = 0;
        for (; x + 16 <= guide.cols; x += 16) {
            if constexpr (step == 3)
                cv::v_store(samples + x, load_nearest3<phase>(row + step * x));
            else
                cv::v_store(samples + x, load_nearest4<phase>(row + step * x));
        }
        for (; x < guide.cols; ++x)
            samples[x] = row[step * x + phase];
    }
}

template <int phase>
inline void reduce_nearest4(const cv::Mat& gray, cv::Mat& guide) {
    reduce_nearest<4, phase>(gray, guide);
}
#endif

#if CV_SIMD128
template <int step, int midpoint>
inline bool try_reduce_nearest(const cv::Mat& gray, cv::Mat& guide, cv::InterpolationFlags mode) {
    if (gray.cols % step != 0 || gray.rows % step != 0 || cv::getNumThreads() > 1)
        return false;
    if (mode == cv::INTER_NEAREST_EXACT) {
        reduce_nearest<step, midpoint>(gray, guide);
        return true;
    }
    if (mode == cv::INTER_NEAREST) {
        reduce_nearest<step, 0>(gray, guide);
        return true;
    }
    return false;
}
#endif

inline void resize_nearest_guide(const cv::Mat& gray, cv::Mat& guide, int step,
                                 cv::InterpolationFlags mode) {
#if CV_SIMD128
    if (step == 3 && try_reduce_nearest<3, 1>(gray, guide, mode))
        return;
    if (step == 4 && try_reduce_nearest<4, 2>(gray, guide, mode))
        return;
#endif
    cv::resize(gray, guide, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step}, 0, 0,
               mode);
}

// Bounds every nonzero value in the phase-zero quarter-resolution binary guide.
// The horizontal bounds round outward to SIMD blocks. The caller expands this
// support by the dilation radius before extracting contours.
inline cv::Rect threshold_quarter_guide(const cv::Mat& gray, int level, cv::Mat& mask) {
    CV_Assert(gray.cols % 4 == 0 && gray.rows % 4 == 0);
    const int width = gray.cols / 4, height = gray.rows / 4;
    if (level < 0)
        return {};
    mask.create(height, width, CV_8U);
    const auto cutoff = static_cast<std::uint8_t>(std::min(level, 255));
    int left = width, top = height, right = 0, bottom = 0;
    for (int y = 0; y < height; ++y) {
        const auto* source = gray.ptr<std::uint8_t>(4 * y);
        auto* row = mask.ptr<std::uint8_t>(y);
        int first = width, last = 0, x = 0;
#if CV_SIMD128
        const auto threshold = cv::v_setall_u8(cutoff);
        for (; x + 16 <= width; x += 16) {
            const auto dark = cv::v_le(load_nearest4<0>(source + 4 * x), threshold);
            cv::v_store(row + x, dark);
            if (cv::v_check_any(dark)) {
                first = std::min(first, x);
                last = x + 16;
            }
        }
#endif
        for (; x < width; ++x) {
            const bool dark = source[4 * x] <= cutoff;
            row[x] = dark ? 255 : 0;
            if (dark) {
                first = std::min(first, x);
                last = x + 1;
            }
        }
        if (last > first) {
            left = std::min(left, first);
            right = std::max(right, last);
            top = std::min(top, y);
            bottom = y + 1;
        }
    }
    return bottom > top ? cv::Rect(left, top, right - left, bottom - top) : cv::Rect{};
}

// Samples the average light at the geometric centre of a 4x4 thumbnail cell.
// Using the four central pixels attenuates read noise before contour extraction.
#if defined(__AVX2__)
// Weights pick the two center bytes from each group of four. Horizontal add
// retains the AVX2 lane order, so restore source order before narrowing.
inline __m128i sample_sixteen_area4(const std::uint8_t* upper, const std::uint8_t* lower) {
    const auto weights = _mm256_set1_epi32(0x00010100);
    const auto vertical = [&](int offset) {
        const auto top = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(upper + offset));
        const auto bottom = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lower + offset));
        return _mm256_add_epi16(_mm256_maddubs_epi16(top, weights),
                                _mm256_maddubs_epi16(bottom, weights));
    };
    const auto summed = _mm256_hadd_epi16(vertical(0), vertical(32));
    const auto averaged = _mm256_srli_epi16(_mm256_add_epi16(summed, _mm256_set1_epi16(2)), 2);
    const auto ordered = _mm256_permute4x64_epi64(averaged, 0xd8);
    return _mm_packus_epi16(_mm256_castsi256_si128(ordered), _mm256_extracti128_si256(ordered, 1));
}
#endif
inline void sample_area4(const cv::Mat& gray, cv::Mat& guide) {
    guide.create(gray.rows / 4, gray.cols / 4, CV_8U);
    for (int y = 0; y < guide.rows; ++y) {
        const auto* upper = gray.ptr<std::uint8_t>(4 * y + 1);
        const auto* lower = gray.ptr<std::uint8_t>(4 * y + 2);
        auto* out = guide.ptr<std::uint8_t>(y);
        int x = 0;
#if defined(__AVX2__)
        for (; x + 16 <= guide.cols; x += 16)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x),
                             sample_sixteen_area4(upper + 4 * x, lower + 4 * x));
#elif CV_SIMD128
        const auto round = cv::v_setall_u16(2);
        for (; x + 16 <= guide.cols; x += 16) {
            cv::v_uint8x16 u0, u1, u2, u3, v0, v1, v2, v3;
            cv::v_load_deinterleave(upper + 4 * x, u0, u1, u2, u3);
            cv::v_load_deinterleave(lower + 4 * x, v0, v1, v2, v3);
            const auto low =
                    cv::v_add_wrap(cv::v_add_wrap(cv::v_expand_low(u1), cv::v_expand_low(u2)),
                                   cv::v_add_wrap(cv::v_expand_low(v1), cv::v_expand_low(v2)));
            const auto high =
                    cv::v_add_wrap(cv::v_add_wrap(cv::v_expand_high(u1), cv::v_expand_high(u2)),
                                   cv::v_add_wrap(cv::v_expand_high(v1), cv::v_expand_high(v2)));
            cv::v_store(out + x, cv::v_pack(cv::v_shr<2>(cv::v_add_wrap(low, round)),
                                            cv::v_shr<2>(cv::v_add_wrap(high, round))));
        }
#endif
        for (; x < guide.cols; ++x)
            out[x] = (upper[4 * x + 1] + upper[4 * x + 2] + lower[4 * x + 1] + lower[4 * x + 2] +
                      2) /
                     4;
    }
}

// The inverted adaptive mean test is mean - sample >= difference, for
// positive integral difference. The intermediate subtraction saturates at zero.
inline void local_ink_mask(const cv::Mat& guide, int window, int difference, cv::Mat& scratch,
                           cv::Mat& mask) {
#if CV_SIMD128
    if (uses_local_ink_15(guide, window, difference)) {
        local_ink_mask_15(guide, difference, scratch, mask);
        return;
    }
#endif
    cv::boxFilter(guide, scratch, CV_8U, {window, window}, {-1, -1}, true,
                  cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::subtract(scratch, guide, mask);
    cv::compare(mask, difference, mask, cv::CMP_GE);
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
