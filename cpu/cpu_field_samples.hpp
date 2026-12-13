// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Samples luminance and contrast on the shared camera-view lattice.
#pragma once
#include "luma_distribution.hpp"

#include <algorithm>
#include <opencv2/core.hpp>
#include <vector>

namespace aruco3cuda::cpu::detail {

inline cv::Size camera_sample_step(cv::Size size) {
    return {std::max(13, size.width / 32), std::max(11, size.height / 24)};
}

template <typename Visitor>
int visit_camera_samples(const cv::Mat& gray, cv::Size step, Visitor visit) {
    int index = 0;
    for (int y = 5; y + 4 < gray.rows; y += step.height) {
        const auto* row = gray.ptr<uchar>(y);
        const auto* below = gray.ptr<uchar>(y + 3);
        for (int x = 5; x + 4 < gray.cols; x += step.width) {
            const int value = row[x];
            const int contrast = std::max(std::abs(value - row[x + 3]), std::abs(value - below[x]));
            visit(index++, x, y, value, contrast);
        }
    }
    return index;
}

/// Measurements from the common 24-by-32 photometric lattice on one current Gray8 view.
/// Ownership: owns the collected luminance and contrast samples.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a constant Gray8 frame.
/// Example output: a single populated luminance bin and zero edge samples.
class CpuFieldSamples {
public:
    /// Replace the lattice samples and their luminance and contrast statistics.
    /// @param gray Current Gray8 frame.
    /// @param interior_threshold Minimum difference counted as an interior edge.
    /// Example input: a constant image and threshold 16. Example output: zero interior edges.
    void collect(const cv::Mat& gray, int interior_threshold) {
        const auto [dx, dy] = camera_sample_step(gray.size());
        const int columns = std::max(0, (gray.cols - 10 + dx) / dx);
        const int rows = std::max(0, (gray.rows - 10 + dy) / dy);
        values_.resize(columns * rows);
        contrast_.resize(columns * rows);
        rough_ = interior_ = interior_edges_ = 0;
        apriltag_small_cpu::detail::LumaDistribution::Bins histogram{};
        const cv::Rect center(gray.cols / 6, gray.rows / 6, gray.cols * 2 / 3, gray.rows * 2 / 3);
        visit_camera_samples(gray, {dx, dy}, [&](int index, int x, int y, int value, int contrast) {
            values_[index] = static_cast<uchar>(value);
            contrast_[index] = static_cast<uchar>(contrast);
            ++histogram[value];
            rough_ += contrast >= 16;
            if (center.contains(cv::Point(x, y))) {
                ++interior_;
                interior_edges_ += contrast >= interior_threshold;
            }
        });
        luma_ = apriltag_small_cpu::detail::LumaDistribution(histogram);
    }
    /// Count all collected lattice positions.
    /// @return Number of luminance samples.
    /// Example input: newly constructed sampler. Example output: zero.
    int size() const { return static_cast<int>(values_.size()); }
    /// Read an intensity from the cumulative luminance histogram.
    /// @param one_based_rank One-based rank in the collected values.
    /// @return Gray8 intensity at that rank.
    /// Example input: rank 1 in a constant 90 frame. Example output: 90.
    int rank(int one_based_rank) const { return luma_.level_at_rank(one_based_rank); }
    /// Count values strictly darker than a level.
    /// @param level Exclusive intensity cutoff.
    /// @return Count of values below the cutoff.
    /// Example input: cutoff 0. Example output: zero.
    int below(int level) const { return luma_.below(level); }
    /// Count samples with a horizontal or vertical difference at least the threshold.
    /// @param minimum_difference Inclusive minimum luminance difference.
    /// @return Number of qualifying edges.
    /// Example input: constant field, threshold 16. Example output: zero.
    int edges_at(int minimum_difference) const {
        if (minimum_difference == 16)
            return rough_;
        return static_cast<int>(std::count_if(contrast_.begin(), contrast_.end(), [=](int delta) {
            return delta >= minimum_difference;
        }));
    }
    /// Count samples in the central two-thirds rectangle.
    /// @return Number of interior sample positions.
    /// Example input: newly constructed sampler. Example output: zero.
    int interior() const { return interior_; }
    /// Read the interior edge count from the last collection.
    /// @return Interior positions meeting the collection threshold.
    /// Example input: constant frame, threshold 16. Example output: zero.
    int interior_edges() const { return interior_edges_; }
    /// Access the row-major luminance samples.
    /// @return Borrowed luminance vector, valid until the next collection or destruction.
    /// Example input: constant field at intensity 90.
    /// Example output: a sequence of bytes equal to 90.
    const std::vector<uchar>& values() const { return values_; }

private:
    apriltag_small_cpu::detail::LumaDistribution luma_{{}};
    std::vector<uchar> values_, contrast_;
    int rough_ = 0, interior_ = 0, interior_edges_ = 0;
};
}  // namespace aruco3cuda::cpu::detail
