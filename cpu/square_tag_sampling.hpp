// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Samples stride-aligned grayscale cells for motion and guide images.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/hal/intrin.hpp>

#include <cstdint>

namespace aruco3cuda::square_tag {

inline constexpr int kMotionSampleStride = 4;

// Sample one pixel per complete stride-four cell. The phase belongs to the caller's
// registration or resize convention and must be in [0, 3] on each axis.
inline void sample_motion_plane(const cv::Mat& frame, cv::Point phase, cv::Mat& output) {
    constexpr int stride = kMotionSampleStride;
    output.create(frame.rows / stride, frame.cols / stride, CV_8UC1);
#if CV_SIMD128
    // A shifted deinterleave reads all four lanes, including the last three unused bytes.
    const int vector_columns = (frame.cols - phase.x) / stride;
#endif
    for (int y = 0; y < output.rows; ++y) {
        const auto* source = frame.ptr<std::uint8_t>(stride * y + phase.y);
        auto* target = output.ptr<std::uint8_t>(y);
        int x = 0;
#if CV_SIMD128
        for (; x + 16 <= vector_columns; x += 16) {
            cv::v_uint8x16 lanes[stride];
            cv::v_load_deinterleave(source + stride * x + phase.x, lanes[0], lanes[1], lanes[2],
                                    lanes[3]);
            cv::v_store(target + x, lanes[0]);
        }
#endif
        for (; x < output.cols; ++x)
            target[x] = source[stride * x + phase.x];
    }
}

#if CV_SIMD128
// Load the center sample of each complete stride group.
template <int Stride>
inline cv::v_uint8x16 sample_center_lanes(const std::uint8_t* input) {
    static_assert(Stride >= 1 && Stride <= 4);
    if constexpr (Stride == 1) {
        return cv::v_load(input);
    } else {
        cv::v_uint8x16 first, second;
        if constexpr (Stride == 2) {
            cv::v_load_deinterleave(input, first, second);
            return first;
        } else {
            cv::v_uint8x16 third;
            if constexpr (Stride == 3) {
                cv::v_load_deinterleave(input, first, second, third);
            } else {
                cv::v_uint8x16 fourth;
                cv::v_load_deinterleave(input, first, second, third, fourth);
            }
            return second;
        }
    }
}

inline cv::v_uint8x16 average_center_cells(const std::uint8_t* top, const std::uint8_t* bottom) {
    cv::v_uint8x16 a, b, c, d, discard1, discard2;
    cv::v_load_deinterleave(top, discard1, a, b, discard2);
    cv::v_load_deinterleave(bottom, discard1, c, d, discard2);
    const auto sum = [](auto p, auto q, auto r, auto s) {
        const auto total = cv::v_add_wrap(cv::v_add_wrap(p, q), cv::v_add_wrap(r, s));
        return cv::v_shr<2>(cv::v_add_wrap(total, cv::v_setall_u16(2)));
    };
    const auto low =
            sum(cv::v_expand_low(a), cv::v_expand_low(b), cv::v_expand_low(c), cv::v_expand_low(d));
    const auto high = sum(cv::v_expand_high(a), cv::v_expand_high(b), cv::v_expand_high(c),
                          cv::v_expand_high(d));
    return cv::v_pack(low, high);
}
#endif

// Average the central 2x2 pixels of each complete 4x4 cell. Half ties round up.
inline void sample_area4(const cv::Mat& gray, cv::Mat& guide) {
    guide.create(gray.rows / 4, gray.cols / 4, CV_8U);
    if (guide.empty())
        return;
    for (int y = 0; y < guide.rows; ++y) {
        const auto* upper = gray.ptr<std::uint8_t>(4 * y + 1);
        const auto* lower = gray.ptr<std::uint8_t>(4 * y + 2);
        auto* out = guide.ptr<std::uint8_t>(y);
        int x = 0;
#if CV_SIMD128
        for (; x + 16 <= guide.cols; x += 16)
            cv::v_store(out + x, average_center_cells(upper + 4 * x, lower + 4 * x));
#endif
        for (; x < guide.cols; ++x)
            out[x] = (upper[4 * x + 1] + upper[4 * x + 2] + lower[4 * x + 1] + lower[4 * x + 2] +
                      2) /
                     4;
    }
}

}  // namespace aruco3cuda::square_tag
