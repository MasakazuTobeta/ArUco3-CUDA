// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <opencv2/core.hpp>
#include <optional>

namespace aruco3cuda::cpu::detail {

/// Prove that the inner square meets its minimum standard deviation from disjoint samples.
/// @param patch Borrowed Gray8 canonical marker patch.
/// @param margin Width of the excluded border on every side, in pixels.
/// @param minimum_stddev Contrast threshold in Gray8 levels.
/// @return True only when the sample alone proves sufficient contrast.
/// Ownership: borrows the patch for this call. Synchronization: synchronous, with no shared state.
/// Example input: a uniform 32x32 patch and a positive contrast threshold.
/// Example output: false, requesting the full inner-square statistics.
inline bool sampled_patch_has_contrast(const cv::Mat& patch, int margin, double minimum_stddev) {
    const int side = patch.cols - 2 * margin;
    if (side < 8 || side > 128 || patch.rows != patch.cols)
        return false;
    const int x_step = std::max(1, side / 8);
    const int y_step = std::max(1, side / 3);
    int sum = 0, squared_sum = 0, count = 0;
    for (int y = margin + y_step / 2; y < patch.rows - margin; y += y_step) {
        const auto* row = patch.ptr<std::uint8_t>(y);
        for (int x = margin + x_step / 2; x < patch.cols - margin; x += x_step) {
            const int value = row[x];
            sum += value;
            squared_sum += value * value;
            ++count;
        }
    }
    // The full patch has its smallest possible sum of squared deviations when
    // all unobserved pixels equal the observed mean. Leave equality to OpenCV.
    const double evidence =
            static_cast<double>(count) * squared_sum - static_cast<double>(sum) * sum;
    return evidence > (minimum_stddev * minimum_stddev + 1e-8) * side * side * count;
}

/// Estimate the OpenCV Otsu cutoff for a small contiguous canonical marker patch.
/// @param patch Borrowed, nonempty Gray8 patch.
/// @return A cutoff for a distinguishable optimum, or no value to request OpenCV's calculation.
/// Ownership: borrows the patch for this call. Synchronization: synchronous, with no shared state.
/// Example input: a patch containing only levels 20 and 200.
/// Example output: the cutoff 20.
inline std::optional<int> small_patch_otsu(const cv::Mat& patch) {
    if (patch.empty() || !patch.isContinuous() || patch.total() > 4096U)
        return std::nullopt;
    const auto* pixels = patch.ptr<std::uint8_t>();
    const int count = static_cast<int>(patch.total());
    std::array<std::array<std::uint16_t, 256>, 4> histogram{};
    int offset = 0;
    for (; offset + 4 <= count; offset += 4) {
        for (int lane = 0; lane < 4; ++lane)
            ++histogram[lane][pixels[offset + lane]];
    }
    for (; offset < count; ++offset)
        ++histogram[0][pixels[offset]];

    int total = 0;
    for (int level = 0; level < 256; ++level) {
        const int frequency = histogram[0][level] + histogram[1][level] + histogram[2][level] +
                              histogram[3][level];
        histogram[0][level] = static_cast<std::uint16_t>(frequency);
        total += level * frequency;
    }
    // The common count-squared factor cancels from the between-class variance.
    double best_numerator = -1., second_numerator = -1.;
    int best_denominator = 1, second_denominator = 1;
    int below = 0, below_sum = 0, threshold = 0;
    for (int level = 0; level < 256; ++level) {
        const int frequency = histogram[0][level];
        if (frequency == 0)
            continue;
        below += frequency;
        if (below == count)
            break;
        below_sum += level * frequency;
        const double difference =
                static_cast<double>(count) * below_sum - static_cast<double>(below) * total;
        const double numerator = difference * difference;
        const int denominator = below * (count - below);
        if (numerator * best_denominator > best_numerator * denominator) {
            second_numerator = best_numerator;
            second_denominator = best_denominator;
            best_numerator = numerator;
            best_denominator = denominator;
            threshold = level;
        } else if (numerator * second_denominator > second_numerator * denominator) {
            second_numerator = numerator;
            second_denominator = denominator;
        }
    }
    // OpenCV accumulates normalized class means in a different floating-point order.
    if (second_numerator >= 0. &&
        second_numerator * best_denominator >= (1. - 1e-10) * best_numerator * second_denominator)
        return std::nullopt;
    return threshold;
}

}  // namespace aruco3cuda::cpu::detail
