// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/core/mat.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {
// One bit per 0/255 mask pixel. Partial words have zero padding.
inline void pack_gray_mask(const cv::Mat& input, std::vector<std::uint64_t>& packed) {
    using Word = std::uint64_t;
    const int words = (input.cols + 63) / 64;
    packed.resize(static_cast<std::size_t>(words) * input.rows);
    for (int y = 0; y < input.rows; ++y) {
        const auto* row = input.ptr<std::uint8_t>(y);
        auto* bits = packed.data() + static_cast<std::size_t>(y) * words;
        for (int j = 0; j < words; ++j) {
            Word word = 0;
            const int start = 64 * j;
            const int width = std::min(64, input.cols - start);
            int x = 0;
#if CV_SIMD128
            for (; x + 16 <= width; x += 16)
                word |= static_cast<Word>(cv::v_signmask(cv::v_load(row + start + x))) << x;
#endif
            for (; x < width; ++x)
                word |= static_cast<Word>(row[start + x] != 0) << x;
            bits[j] = word;
        }
    }
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
