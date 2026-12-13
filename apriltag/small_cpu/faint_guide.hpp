// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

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

inline void guide_mean(const cv::Mat& guide, int window, cv::Mat& mean) {
    cv::boxFilter(guide, mean, CV_8U, {window, window}, {-1, -1}, true,
                  cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
}

inline void classify_guide_ink(const cv::Mat& guide, const cv::Mat& mean, int difference,
                               cv::Mat& mask) {
    cv::subtract(mean, guide, mask);
    cv::compare(mask, difference, mask, cv::CMP_GE);
}

inline void resize_nearest_guide(const cv::Mat& gray, cv::Mat& guide, int step,
                                 cv::InterpolationFlags mode) {
    cv::resize(gray, guide, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step}, 0, 0,
               mode);
}

inline void sample_area4(const cv::Mat& gray, cv::Mat& guide) {
    guide.create(gray.rows / 4, gray.cols / 4, CV_8U);
    for (int y = 0; y < guide.rows; ++y) {
        const auto* upper = gray.ptr<std::uint8_t>(4 * y + 1);
        const auto* lower = gray.ptr<std::uint8_t>(4 * y + 2);
        auto* out = guide.ptr<std::uint8_t>(y);
        for (int x = 0; x < guide.cols; ++x)
            out[x] = (upper[4 * x + 1] + upper[4 * x + 2] + lower[4 * x + 1] + lower[4 * x + 2] +
                      2) /
                     4;
    }
}

// The inverted adaptive mean test is mean - sample >= difference, for
// positive integral difference. The intermediate subtraction saturates at zero.
inline void local_ink_mask(const cv::Mat& guide, int window, int difference, cv::Mat& scratch,
                           cv::Mat& mask) {
    guide_mean(guide, window, scratch);
    classify_guide_ink(guide, scratch, difference, mask);
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
