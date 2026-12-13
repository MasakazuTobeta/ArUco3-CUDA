// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include "square_tag_sampling.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
inline bool count_external_witnesses(const cv::Mat& mask, int y, std::size_t limit,
                                     std::vector<std::uint8_t>& blocked, std::size_t& witnesses) {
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
        const auto lower = cv::v_or(cv::v_or(cv::v_load(below + x - 1), cv::v_load(below + x + 1)),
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
              below[x + 1]))
            if (++witnesses > limit)
                return true;
    }
    return false;
}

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
        if (count_external_witnesses(mask, y, limit, blocked, witnesses))
            return true;
    }
    return false;
}

inline void resize_nearest_guide(const cv::Mat& gray, cv::Mat& guide, int step,
                                 cv::InterpolationFlags mode) {
    cv::resize(gray, guide, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step}, 0, 0,
               mode);
}

using square_tag::sample_area4;

inline bool can_use_local_sums(int window, int difference) {
    constexpr int maximum_window = 15;
    constexpr int maximum_difference =
            std::numeric_limits<std::uint16_t>::max() / (maximum_window * maximum_window) - 255;
    return window > 0 && window <= maximum_window && window % 2 != 0 && difference >= 1 &&
           difference <= maximum_difference && cv::getNumThreads() == 1 && cv::useOptimized();
}

#if CV_SIMD128
inline void classify_local_sums(const cv::Mat& guide, const cv::Mat& sums, int area, int cutoff,
                                cv::Mat& mask) {
    mask.create(guide.size(), CV_8UC1);
    const auto count = cv::v_setall_u16(static_cast<std::uint16_t>(area));
    const auto bias = cv::v_setall_u16(static_cast<std::uint16_t>(cutoff));
    for (int y = 0; y < guide.rows; ++y) {
        const auto* gray = guide.ptr<std::uint8_t>(y);
        const auto* sum = sums.ptr<std::uint16_t>(y);
        auto* output = mask.ptr<std::uint8_t>(y);
        int x = 0;
        const auto compare = [&](int col) {
            const auto threshold =
                    cv::v_add_wrap(cv::v_mul_wrap(cv::v_load_expand(gray + col), count), bias);
            return cv::v_ge(cv::v_load(sum + col), threshold);
        };
        for (; x + 16 <= guide.cols; x += 16)
            cv::v_store(output + x, cv::v_pack(compare(x), compare(x + 8)));
        for (; x < guide.cols; ++x)
            output[x] = sum[x] >= area * gray[x] + cutoff ? 255 : 0;
    }
}

// Keep one vertical box sum per column. Padding supplies replicated pixels for
// the horizontal prefix scan, independently of the parent of a strided ROI.
inline void initialize_local_columns(const cv::Mat& guide, int radius, std::uint16_t* columns) {
    const auto* top = guide.ptr<std::uint8_t>();
    const auto repetitions = cv::v_setall_u16(static_cast<std::uint16_t>(radius + 1));
    int x = 0;
    for (; x + 8 <= guide.cols; x += 8)
        cv::v_store(columns + x, cv::v_mul_wrap(cv::v_load_expand(top + x), repetitions));
    for (; x < guide.cols; ++x)
        columns[x] = (radius + 1) * top[x];
    for (int r = 1; r <= radius; ++r) {
        const auto* row = guide.ptr<std::uint8_t>(std::min(r, guide.rows - 1));
        x = 0;
        for (; x + 8 <= guide.cols; x += 8)
            cv::v_store(columns + x,
                        cv::v_add_wrap(cv::v_load(columns + x), cv::v_load_expand(row + x)));
        for (; x < guide.cols; ++x)
            columns[x] += row[x];
    }
}

inline void advance_local_columns(const cv::Mat& guide, int y, int radius, std::uint16_t* columns) {
    const auto* enter = guide.ptr<std::uint8_t>(std::min(y + radius + 1, guide.rows - 1));
    const auto* leave = guide.ptr<std::uint8_t>(std::max(y - radius, 0));
    int x = 0;
    for (; x + 8 <= guide.cols; x += 8) {
        const auto delta =
                cv::v_sub_wrap(cv::v_load_expand(enter + x), cv::v_load_expand(leave + x));
        cv::v_store(columns + x, cv::v_add_wrap(cv::v_load(columns + x), delta));
    }
    for (; x < guide.cols; ++x)
        columns[x] += enter[x] - leave[x];
}

inline void pack_local_row(const std::uint8_t* gray, int width, int radius, int area, int cutoff,
                           const std::uint16_t* columns, std::uint64_t* packed) {
    const auto count = cv::v_setall_u16(static_cast<std::uint16_t>(area));
    const auto offset = cv::v_setall_u16(static_cast<std::uint16_t>(cutoff));
    const auto zero = cv::v_setzero_u16();
    // Start with the box centered at x = -1. Each lane adds its incoming
    // column and removes its outgoing column. Unsigned wrapping preserves
    // the exact sum because each completed box fits in 16 bits.
    std::uint16_t carry = (radius + 1) * columns[0];
    for (int i = 0; i < radius; ++i)
        carry += columns[i];
    const auto compare = [&](int x) {
        auto delta = cv::v_sub_wrap(cv::v_load(columns + x + radius),
                                    cv::v_load(columns + x - radius - 1));
        delta = cv::v_add_wrap(delta, cv::v_extract<7>(zero, delta));
        delta = cv::v_add_wrap(delta, cv::v_extract<6>(zero, delta));
        delta = cv::v_add_wrap(delta, cv::v_extract<4>(zero, delta));
        const auto sums = cv::v_add_wrap(delta, cv::v_setall_u16(carry));
        carry = cv::v_extract_n<7>(sums);
        const auto threshold =
                cv::v_add_wrap(cv::v_mul_wrap(cv::v_load_expand(gray + x), count), offset);
        return cv::v_ge(sums, threshold);
    };
    for (int start = 0; start < width; start += 64) {
        const int length = std::min(64, width - start);
        std::uint64_t word = 0;
        int lane = 0;
        for (; lane + 16 <= length; lane += 16) {
            const auto lo = compare(start + lane);
            const auto hi = compare(start + lane + 8);
            word |= static_cast<std::uint64_t>(cv::v_signmask(cv::v_pack(lo, hi))) << lane;
        }
        for (; lane < length; ++lane) {
            const int x = start + lane;
            carry += columns[x + radius] - columns[x - radius - 1];
            word |= static_cast<std::uint64_t>(carry >= area * gray[x] + cutoff) << lane;
        }
        *packed++ = word;
    }
}
#endif

// Classify a positive difference against the rounded local mean directly into
// occupancy words. The unused bits of the final word in each row are zero.
inline bool try_packed_local_ink_mask(const cv::Mat& guide, int window, int difference,
                                      cv::Mat& scratch, std::vector<std::uint64_t>& packed) {
#if CV_SIMD128
    if (guide.empty() || !can_use_local_sums(window, difference))
        return false;
    const int radius = window / 2;
    const int words = (guide.cols + 63) / 64;
    const int area = window * window;
    const int cutoff = area * difference - area / 2;
    scratch.create(1, guide.cols + window, CV_16U);
    auto* padded = scratch.ptr<std::uint16_t>();
    auto* columns = padded + radius + 1;
    initialize_local_columns(guide, radius, columns);
    packed.resize(static_cast<std::size_t>(words) * guide.rows);
    for (int y = 0; y < guide.rows; ++y) {
        std::fill_n(padded, radius + 1, columns[0]);
        std::fill_n(columns + guide.cols, radius, columns[guide.cols - 1]);
        pack_local_row(guide.ptr<std::uint8_t>(y), guide.cols, radius, area, cutoff, columns,
                       packed.data() + static_cast<std::size_t>(y) * words);
        if (y + 1 < guide.rows)
            advance_local_columns(guide, y, radius, columns);
    }
    return true;
#else
    (void)guide;
    (void)window;
    (void)difference;
    (void)scratch;
    (void)packed;
    return false;
#endif
}

// A positive difference is compared with the rounded mean of an isolated window.
inline void local_ink_mask(const cv::Mat& guide, int window, int difference, cv::Mat& scratch,
                           cv::Mat& mask) {
    constexpr int border = cv::BORDER_REPLICATE | cv::BORDER_ISOLATED;
#if CV_SIMD128
    if (can_use_local_sums(window, difference)) {
        // With odd area there is no half-integer tie when rounding the mean.
        // The sum and the comparison threshold fit in an unsigned 16-bit lane.
        const int area = window * window;
        cv::boxFilter(guide, scratch, CV_16U, {window, window}, {-1, -1}, false, border);
        classify_local_sums(guide, scratch, area, area * difference - area / 2, mask);
        return;
    }
#endif
    cv::boxFilter(guide, scratch, CV_8U, {window, window}, {-1, -1}, true, border);
    cv::subtract(scratch, guide, mask);
    cv::compare(mask, difference, mask, cv::CMP_GE);
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
