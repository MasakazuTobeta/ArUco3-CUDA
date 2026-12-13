// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Builds local grayscale extrema and midpoint threshold masks.
#pragma once

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>

namespace aruco3cuda::square_tag {

inline std::uint8_t midrange_pixel(const std::array<const std::uint8_t*, 3>& rows, int width, int x,
                                   int offset) {
    int low = 255, high = 0;
    const int left = std::max(0, x - 1), right = std::min(width - 1, x + 1);
    for (const auto* row : rows)
        for (int i = left; i <= right; ++i) {
            low = std::min(low, static_cast<int>(row[i]));
            high = std::max(high, static_cast<int>(row[i]));
        }
    // Round-half-to-even advances past an odd center at the midpoint tie.
    const int center = rows[1][x];
    return low + high > 2 * (center + offset) + 1 - (center & 1) ? 255 : 0;
}

#if CV_SIMD128
inline constexpr int kMidrangeLanes = 16;

inline cv::v_uint8x16 midrange_block(const std::array<const std::uint8_t*, 3>& rows, int x,
                                     cv::v_uint8x16 bias) {
    auto low = cv::v_setall_u8(255), high = cv::v_setzero_u8();
    for (const auto* row : rows)
        for (int dx = -1; dx <= 1; ++dx) {
            const auto values = cv::v_load(row + x + dx);
            low = cv::v_min(low, values);
            high = cv::v_max(high, values);
        }
    const auto difference = cv::v_xor(low, high);
    // Shift individual bytes even where the ISA only provides word shifts.
    const auto shifted = cv::v_shr<1>(cv::v_reinterpret_as_u16(difference));
    const auto half = cv::v_and(cv::v_reinterpret_as_u8(shifted), cv::v_setall_u8(0x7f));
    const auto floor = cv::v_add_wrap(cv::v_and(low, high), half);
    // Ties-to-even applies after subtraction. Saturating output matches Gray8 addWeighted.
    const auto round = cv::v_and(cv::v_and(difference, cv::v_xor(floor, bias)), cv::v_setall_u8(1));
    const auto cutoff = cv::v_sub(cv::v_add_wrap(floor, round), bias);
    return cv::v_lt(cv::v_load(rows[1] + x), cutoff);
}

// Fused 3×3 extrema, bias and compare for Gray8 under nearest rounding.
inline void local_midrange_three(const cv::Mat& gray, int offset, cv::Mat& mask) {
    mask.create(gray.size(), CV_8UC1);
    const auto bias = cv::v_setall_u8(static_cast<std::uint8_t>(offset));
    for (int y = 0; y < gray.rows; ++y) {
        const std::array<const std::uint8_t*, 3> rows{gray.ptr(std::max(0, y - 1)), gray.ptr(y),
                                                      gray.ptr(std::min(y + 1, gray.rows - 1))};
        auto* output = mask.ptr(y);
        output[0] = midrange_pixel(rows, gray.cols, 0, offset);
        int x = 1;
        for (; x + kMidrangeLanes < gray.cols; x += kMidrangeLanes)
            cv::v_store(output + x, midrange_block(rows, x, bias));
        for (; x < gray.cols; ++x)
            output[x] = midrange_pixel(rows, gray.cols, x, offset);
    }
}
#endif

// Crop bounds are the image boundary for both the extrema and the SIMD mask.
inline void local_gray_extrema(const cv::Mat& gray, const cv::Mat& kernel, cv::Point anchor,
                               cv::Mat& low, cv::Mat& high) {
    constexpr int border = cv::BORDER_REPLICATE | cv::BORDER_ISOLATED;
    cv::erode(gray, low, kernel, anchor, 1, border);
    cv::dilate(gray, high, kernel, anchor, 1, border);
}

class LocalMidrangeMask {
public:
    void apply(const cv::Mat& gray, int side, int offset, cv::Mat& mask) {
#if CV_SIMD128
        if (side == 3 && gray.cols >= 2 * kMidrangeLanes + 2 && std::fegetround() == FE_TONEAREST) {
            local_midrange_three(gray, offset, mask);
            return;
        }
#endif
        if (this->kernel_.cols != side)
            this->kernel_ = cv::getStructuringElement(cv::MORPH_RECT, {side, side});
        local_gray_extrema(gray, this->kernel_, {-1, -1}, this->low_, this->high_);
        cv::addWeighted(this->low_, 0.5, this->high_, 0.5, -offset, this->low_);
        cv::compare(gray, this->low_, mask, cv::CMP_LT);
    }

private:
    cv::Mat kernel_;
    cv::Mat low_;
    cv::Mat high_;
};

}  // namespace aruco3cuda::square_tag
