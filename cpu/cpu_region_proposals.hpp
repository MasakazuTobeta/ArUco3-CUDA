// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <cstring>
#include <vector>

namespace aruco3cuda::cpu::detail {

/// Stores the candidate geometry extracted from one owned Gray8 segmentation plane.
/// Ownership: owns the stored pixels, quadrilaterals and contours.
/// Synchronization: accessed by the video detector on its calling thread.
/// Example input: a stationary crop. Example output: the previous candidate outlines.
struct CpuRegionProposals {
    cv::Mat pixels_;
    std::vector<std::vector<cv::Point2f>> quads_;
    std::vector<std::vector<cv::Point>> contours_;

    /// Check whether the current segmentation would produce the same candidate geometry.
    /// @param plane Nonempty, contiguous Gray8 segmentation from the same detector.
    /// @return True when both dimensions and all segmentation samples match.
    /// Ownership: borrows the current plane during the call.
    /// Synchronization: synchronous and read-only.
    /// Example input: the same pixels in a new allocation. Example output: true.
    bool matches(const cv::Mat& plane) const {
        return pixels_.size() == plane.size() &&
               std::memcmp(pixels_.data, plane.data, plane.total()) == 0;
    }
};
}  // namespace aruco3cuda::cpu::detail
