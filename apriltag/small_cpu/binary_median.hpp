// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "packed_gray_bits.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdint>

namespace aruco3cuda::apriltag_small_cpu::detail {

// A 3x3 median on a 0/255 mask requires five of nine foreground samples.
// The outermost row and column supply replicated border samples.
// Source and destination have separate storage.
inline void median_binary3(const cv::Mat& input, cv::Mat& output) {
#if CV_SIMD128 && defined(__aarch64__) && defined(__AARCH64EL__)
    if (!cv::useOptimized() || cv::getNumThreads() != 1) {
        cv::medianBlur(input, output, 3);
        return;
    }
    using Byte = std::uint8_t;
    output.create(input.size(), CV_8UC1);
    for (int y = 0; y < input.rows; ++y) {
        const std::array<const Byte*, 3> rows{input.ptr<Byte>(std::max(y - 1, 0)),
                                              input.ptr<Byte>(y),
                                              input.ptr<Byte>(std::min(y + 1, input.rows - 1))};
        const auto count_column = [&](int x) {
            return (rows[0][x] != 0) + (rows[1][x] != 0) + (rows[2][x] != 0);
        };
        auto* dst = output.ptr<Byte>(y);
        int x = 0;
        constexpr int kLanes = 16;
        if (input.cols >= kLanes) {
            const auto zero = cv::v_setzero_u8();
            const auto five = cv::v_setall_u8(5);
            const auto counts = [&](int pos) {
                // A foreground byte is -1 modulo 256. Negating the sum gives 0–3.
                const auto negatives = cv::v_add_wrap(
                        cv::v_add_wrap(cv::v_load(rows[0] + pos), cv::v_load(rows[1] + pos)),
                        cv::v_load(rows[2] + pos));
                return cv::v_sub_wrap(zero, negatives);
            };
            auto left = cv::v_setall_u8(static_cast<Byte>(count_column(0)));
            auto current = counts(0);
            for (; x + kLanes <= input.cols; x += kLanes) {
                const auto right = x + 2 * kLanes <= input.cols
                                           ? counts(x + kLanes)
                                           : cv::v_setall_u8(static_cast<Byte>(count_column(
                                                     std::min(x + kLanes, input.cols - 1))));
                const auto a = cv::v_extract<15>(left, current);
                const auto b = cv::v_extract<1>(current, right);
                cv::v_store(dst + x, cv::v_ge(cv::v_add_wrap(cv::v_add_wrap(a, current), b), five));
                left = current;
                current = right;
            }
        }
        for (; x < input.cols; ++x) {
            const int count = count_column(std::max(0, x - 1)) + count_column(x) +
                              count_column(std::min(x + 1, input.cols - 1));
            dst[x] = count >= 5 ? 255 : 0;
        }
    }
#else
    cv::medianBlur(input, output, 3);
#endif
}

using PackedMedianWord = std::uint64_t;

inline PackedMedianWord majority_bits(PackedMedianWord a, PackedMedianWord b, PackedMedianWord c) {
    return (a & b) | (c & (a ^ b));
}

inline void median_packed_row(const PackedMedianWord* above, const PackedMedianWord* row,
                              const PackedMedianWord* below, int words, PackedMedianWord* output) {
    const auto columns = [&](int i) {
        // The vertical count is encoded in two bits, using parity and majority.
        return std::array{above[i] ^ row[i] ^ below[i], majority_bits(above[i], row[i], below[i])};
    };
    auto center = columns(0);
    std::array<PackedMedianWord, 2> previous{center[0] << 63, center[1] << 63};
    for (int i = 0; i < words; ++i) {
        const auto next =
                i + 1 < words ? columns(i + 1) : std::array{center[0] >> 63, center[1] >> 63};
        const auto left_low = (center[0] << 1) | (previous[0] >> 63);
        const auto right_low = (center[0] >> 1) | (next[0] << 63);
        const auto left_high = (center[1] << 1) | (previous[1] >> 63);
        const auto right_high = (center[1] >> 1) | (next[1] << 63);
        // Five votes require three pairs, two pairs and an odd vote, or one
        // pair and three odd votes.
        output[i] = (left_high & center[1] & right_high) |
                    (majority_bits(left_high, center[1], right_high) &
                     (left_low | center[0] | right_low)) |
                    ((left_high | center[1] | right_high) & (left_low & center[0] & right_low));
        previous = center;
        center = next;
    }
}

// The input and output words use separate storage. Temporary input padding
// can change while replicating the rightmost column for the median.
inline void median_packed3(cv::Size size, std::vector<PackedMedianWord>& scratch,
                           std::vector<PackedMedianWord>& output) {
    output.resize(scratch.size());
    const int words = (size.width + 63) / 64, tail = size.width % 64;
    const auto active = tail ? (PackedMedianWord{1} << tail) - 1 : ~PackedMedianWord{0};
    if (tail) {
        // Replicate the crop's final column in the temporary input padding.
        const auto edge = PackedMedianWord{1} << (tail - 1);
        for (std::size_t i = words - 1; i < scratch.size(); i += words)
            if (scratch[i] & edge)
                scratch[i] |= ~active;
    }
    const auto line = [&](int y) { return scratch.data() + std::size_t(y) * words; };
    for (int y = 0; y < size.height; ++y) {
        auto* row = output.data() + std::size_t(y) * words;
        median_packed_row(line(std::max(0, y - 1)), line(y), line(std::min(y + 1, size.height - 1)),
                          words, row);
        row[words - 1] &= active;
    }
}

// The input mask is 0/255 and nonempty.
inline void median_binary_packed3(const cv::Mat& input, std::vector<PackedMedianWord>& scratch,
                                  std::vector<PackedMedianWord>& output) {
    pack_gray_mask(input, scratch);
    median_packed3(input.size(), scratch, output);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
