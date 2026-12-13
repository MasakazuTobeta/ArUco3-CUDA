// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "square_tag_sampling.hpp"

#include <opencv2/core.hpp>

#include <algorithm>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#include <array>
#endif

namespace aruco3cuda::cpu::detail {
// An integer INTER_NEAREST_EXACT reduction selects the center coordinate of each cell.
// A fractional reduction returns true so the caller evaluates the OpenCV guide normally.
/// Check the exact nearest-neighbor rim samples before allocating the guide.
/// @param image Gray8 source.
/// @param guide Target guide dimensions.
/// @param ink_level Samples below this luma qualify as ink.
/// @return True for possible rim ink or an unsupported reduction.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: a uniform white integer-scale frame. Example output: false for an ink level of
/// 120.
inline bool may_have_dark_guide_rim(const cv::Mat& image, cv::Size guide, int ink_level) {
    if (image.cols % guide.width || image.rows % guide.height)
        return true;
    const int sx = image.cols / guide.width, sy = image.rows / guide.height;
    for (int y = 2; y < guide.height - 2; y += 6) {
        const auto* row = image.ptr<uchar>(sy * y + sy / 2);
        const auto dark = [&](int start, int end) {
            for (int x = start; x < end; x += 6)
                if (row[sx * x + sx / 2] < ink_level)
                    return true;
            return false;
        };
        const int end = guide.width - 2;
        if (y < 12 || y + 12 >= guide.height) {
            if (dark(2, end))
                return true;
        } else {
            // Skip straight to the first sampled column in the right margin.
            const int right = 2 + 6 * (std::max(0, guide.width - 14 + 5) / 6);
            if (dark(2, std::min(12, end)) || dark(right, end))
                return true;
        }
    }
    return false;
}
#if defined(__SSSE3__)
// Gather 16 strided bytes using one byte shuffle per contiguous input block.
template <int stride>
/// Gather a strided row into consecutive bytes.
/// @param source Native row at its selected sampling phase.
/// @param output Destination with room for width bytes.
/// @param width Number of guide pixels.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: stride six. Example output: source bytes 0, 6, 12 and onward.
inline void sample_motion_row(const uchar* source, uchar* output, int width) {
    static constexpr auto shuffles = [] {
        std::array<std::array<signed char, 16>, stride> table{};
        for (int block = 0; block < stride; ++block)
            for (int lane = 0; lane < 16; ++lane) {
                const int offset = lane * stride - 16 * block;
                table[block][lane] =
                        offset >= 0 && offset < 16 ? static_cast<signed char>(offset) : -1;
            }
        return table;
    }();
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m128i result = _mm_setzero_si128();
        for (int block = 0; block < stride; ++block) {
            const auto* chunk = source + stride * x + 16 * block;
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunk));
            const auto mask =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(shuffles[block].data()));
            result = _mm_or_si128(result, _mm_shuffle_epi8(bytes, mask));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + x), result);
    }
    for (; x < width; ++x)
        output[x] = source[stride * x];
}
#endif

// Sample the first pixel in each integer motion tile. Keep the public OpenCV resize
// for fractional sizes and CPU targets without the matching deinterleave operation.
/// @param image Native Gray8 input.
/// @param size Target guide dimensions.
/// @param output Receives the sampled plane on success.
/// @return True when the requested integer sampling mode is supported.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: a fractional scale. Example output: false requests OpenCV resizing.
inline bool sample_integer_motion_plane(const cv::Mat& image, cv::Size size, cv::Mat& output) {
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__SSSE3__)
    if (image.cols % size.width || image.rows % size.height)
        return false;
    const int sx = image.cols / size.width, sy = image.rows / size.height;
    if (sx == square_tag::kMotionSampleStride && sy == sx) {
        square_tag::sample_motion_plane(image, {}, output);
        return true;
    }
    if (sx != 6 && sx != 8)
        return false;
    output.create(size, CV_8UC1);
    for (int y = 0; y < size.height; ++y) {
        const auto* row = image.ptr<uchar>(y * sy);
        auto* dst = output.ptr<uchar>(y);
#if defined(__SSSE3__)
        if (sx == 6)
            sample_motion_row<6>(row, dst, size.width);
        else
            sample_motion_row<8>(row, dst, size.width);
#else
        int x = 0;
        if (sx == 6) {
            for (; x + 16 <= size.width; x += 16) {
                const auto a = vld3q_u8(row + 6 * x);
                const auto b = vld3q_u8(row + 6 * x + 48);
                vst1q_u8(dst + x, vuzp1q_u8(a.val[0], b.val[0]));
            }
        } else {
            for (; x + 16 <= size.width; x += 16) {
                const auto a = vld4q_u8(row + 8 * x);
                const auto b = vld4q_u8(row + 8 * x + 64);
                vst1q_u8(dst + x, vuzp1q_u8(a.val[0], b.val[0]));
            }
        }
        for (; x < size.width; ++x)
            dst[x] = row[x * sx];
#endif
    }
    return true;
#else
    (void)image;
    (void)size;
    (void)output;
    return false;
#endif
}
}  // namespace aruco3cuda::cpu::detail
