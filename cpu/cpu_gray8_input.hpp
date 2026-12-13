// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Validates Gray8 image layout and verifies the backing storage extent.
#pragma once

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace aruco3cuda::cpu::detail {
inline bool has_gray8_rows(const cv::Mat& image) {
    return !image.empty() && image.type() == CV_8UC1 && image.dims == 2 && image.cols <= 65536 &&
           image.rows <= 65536 &&
           image.total() <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
           image.step[0] >= static_cast<std::size_t>(image.cols);
}

// Called after the shape and row stride have been checked.
inline bool has_complete_gray8_storage(const cv::Mat& image) {
    const auto start = reinterpret_cast<std::uintptr_t>(image.data);
    const auto end = reinterpret_cast<std::uintptr_t>(image.dataend);
    const auto width = static_cast<std::size_t>(image.cols);
    const auto last_row = static_cast<std::size_t>(image.rows - 1);
    return image.step[1] == 1U && end >= start && end - start >= width &&
           (last_row == 0U || image.step[0] <= (end - start - width) / last_row);
}
}  // namespace aruco3cuda::cpu::detail
