// SPDX-License-Identifier: Apache-2.0
#include "cpu_periodic_field.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace aruco3cuda::cpu::detail {
namespace {
constexpr int kProbes = 17;
using Phases = std::array<bool, kProbes>;
using Positions = std::array<int, kProbes>;
using Samples = std::array<int, kProbes * kProbes>;

Positions sample_positions(int length, int offset, int multiplier) {
    Positions positions{};
    for (int i = 0; i < kProbes; ++i)
        positions[i] = (i * (length - offset) + multiplier * i * i) % (length - 2);
    return positions;
}

bool both_phases_visible(const Phases& phases) {
    const auto count = std::count(phases.begin(), phases.end(), true);
    return count >= 3 && kProbes - count >= 3;
}

bool regularly_alternates(const std::vector<unsigned char>& phases) {
    int boundaries = 0, shortest = static_cast<int>(phases.size()), longest = 0, length = 1;
    for (std::size_t i = 1; i < phases.size(); ++i) {
        if (phases[i] != phases[i - 1]) {
            // The first and last runs can be truncated at the image boundary.
            if (boundaries > 0) {
                shortest = std::min(shortest, length);
                longest = std::max(longest, length);
            }
            ++boundaries;
            length = 0;
        }
        ++length;
    }
    return boundaries >= 5 && shortest >= 3 && longest <= shortest + 2;
}
}  // namespace

bool matches_periodic_background(const cv::Mat& gray, int minimum_contrast) {
    if (gray.cols < 120 || gray.rows < 100 || minimum_contrast <= 0)
        return false;
    const auto xs = sample_positions(gray.cols, 3, 7);
    const auto ys = sample_positions(gray.rows, 5, 11);
    Samples samples{};
    for (int i = 0; i < kProbes; ++i)
        for (int j = 0; j < kProbes; ++j)
            samples[i * kProbes + j] = gray.ptr<uchar>(ys[i])[xs[j]];
    auto ordered = samples;
    auto quartile = ordered.begin() + ordered.size() / 4;
    std::nth_element(ordered.begin(), quartile, ordered.end());
    const int dark = *quartile;
    quartile = ordered.begin() + 3 * ordered.size() / 4;
    std::nth_element(ordered.begin(), quartile, ordered.end());
    if (*quartile - dark < minimum_contrast)
        return false;
    const int threshold = (dark + *quartile) / 2;
    Phases columns{}, rows{};
    for (int j = 0; j < kProbes; ++j)
        columns[j] = samples[j] > threshold;
    for (int i = 0; i < kProbes; ++i) {
        int votes = 0;
        for (int j = 0; j < kProbes; ++j)
            votes += columns[j] != (samples[i * kProbes + j] > threshold);
        rows[i] = votes > kProbes / 2;
    }
    for (int j = 0; j < kProbes; ++j) {
        int votes = 0;
        for (int i = 0; i < kProbes; ++i)
            votes += rows[i] != (samples[i * kProbes + j] > threshold);
        columns[j] = votes > kProbes / 2;
    }
    if (!both_phases_visible(columns) || !both_phases_visible(rows))
        return false;
    std::array<int, 2> sums{}, counts{};
    int mismatches = 0;
    for (int i = 0; i < kProbes; ++i) {
        for (int j = 0; j < kProbes; ++j) {
            const bool phase = rows[i] != columns[j];
            const int value = samples[i * kProbes + j];
            mismatches += phase != (value > threshold);
            sums[phase] += value;
            ++counts[phase];
        }
    }
    if (mismatches > kProbes * kProbes / 16)
        return false;
    const std::array<int, 2> levels = {sums[0] / counts[0], sums[1] / counts[1]};
    int absolute_error = 0;
    for (int i = 0; i < kProbes; ++i)
        for (int j = 0; j < kProbes; ++j)
            absolute_error += std::abs(samples[i * kProbes + j] - levels[rows[i] != columns[j]]);
    const double mean_error = double(absolute_error) / samples.size();
    std::vector<uchar> x_phase(gray.cols), y_phase(gray.rows);
    for (int x = 0; x < gray.cols; ++x) {
        int votes = 0;
        for (int i = 0; i < kProbes; ++i)
            votes += rows[i] != (gray.ptr<uchar>(ys[i])[x] > threshold);
        x_phase[x] = static_cast<uchar>(votes > kProbes / 2);
    }
    for (int y = 0; y < gray.rows; ++y) {
        int votes = 0;
        const auto* row = gray.ptr<uchar>(y);
        for (int j = 0; j < kProbes; ++j)
            votes += columns[j] != (row[xs[j]] > threshold);
        y_phase[y] = static_cast<uchar>(votes > kProbes / 2);
    }
    if (!regularly_alternates(x_phase) || !regularly_alternates(y_phase))
        return false;

    // On noiseless fields check every native pixel, including the far row and column.
    if (absolute_error == 0) {
        std::array<std::vector<uchar>, 2> patterns;
        for (int phase = 0; phase < 2; ++phase) {
            patterns[phase].reserve(gray.cols);
            for (const auto x : x_phase)
                patterns[phase].push_back(static_cast<uchar>(levels[x != phase]));
        }
        for (int y = 0; y < gray.rows; ++y)
            if (std::memcmp(gray.ptr(y), patterns[y_phase[y]].data(), gray.cols) != 0)
                return false;
        return true;
    }

    // A print can have the same threshold polarity as its surrounding square.
    // Check both the local polarity count and signed luminance residual on overlapping windows.
    cv::Mat errors((gray.rows + 1) / 2, (gray.cols + 1) / 2, CV_8U);
    std::array<std::vector<uchar>, 2> expected, polarity;
    for (int phase = 0; phase < 2; ++phase) {
        expected[phase].resize(errors.cols);
        polarity[phase].resize(errors.cols);
    }
    const auto dark_level = static_cast<uchar>(levels[0]);
    const auto bright_level = static_cast<uchar>(levels[1]);
    for (int x = 0; x < errors.cols; ++x) {
        const bool bright = x_phase[2 * x] != 0;
        expected[0][x] = bright ? bright_level : dark_level;
        expected[1][x] = bright ? dark_level : bright_level;
        polarity[0][x] = static_cast<uchar>(bright);
        polarity[1][x] = static_cast<uchar>(!bright);
    }
    cv::Mat residual(errors.size(), CV_16S);
    for (int y = 0; y < errors.rows; ++y) {
        const auto* row = gray.ptr<uchar>(2 * y);
        auto* bits = errors.ptr<uchar>(y);
        auto* delta = residual.ptr<short>(y);
        const auto* predicted = expected[y_phase[2 * y]].data();
        const auto* phases = polarity[y_phase[2 * y]].data();
        for (int x = 0; x < errors.cols; ++x) {
            const int value = row[2 * x];
            bits[x] = static_cast<uchar>((value > threshold) != phases[x]);
            delta[x] = static_cast<short>(value - predicted[x]);
        }
    }
    const double density = double(cv::countNonZero(errors)) / static_cast<double>(errors.total());
    cv::Mat sums_image;
    cv::boxFilter(errors, sums_image, CV_16U, {5, 5}, {-1, -1}, false, cv::BORDER_REPLICATE);
    double largest;
    cv::minMaxLoc(sums_image, nullptr, &largest);
    if (largest >= (density < .001 ? 3 : (density < .004 ? 5 : 9)))
        return false;
    cv::boxFilter(residual, residual, CV_16S, {5, 5}, {-1, -1}, false, cv::BORDER_REFLECT_101);
    double smallest;
    cv::minMaxLoc(residual, &smallest, &largest);
    return std::max(-smallest, largest) < 25 * std::max(5., 1.65 * mean_error + 3.);
}
}  // namespace aruco3cuda::cpu::detail
