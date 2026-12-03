// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "component_candidates.hpp"
#include "cpu_detector.hpp"

namespace aruco3cuda::cpu::detail {
/// Add coarse dark components whose borders the current original image corroborates.
/// The corner and contour outputs use the same coordinate space as the fine search.
/// Ownership: owns reusable component storage; the caller owns both output vectors.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a coarse square with a corroborating native border.
/// Example output: a quad and matching contour in the fine-search coordinates.
class CoarseComponentSearch {
public:
    void append(const cv::Mat& source, const cv::Mat& fine, int fine_stride,
                cv::Point2f source_offset, const CpuCoarseComponentOptions& options,
                int max_side_samples, std::vector<std::vector<cv::Point2f>>& candidates,
                std::vector<std::vector<cv::Point>>& contours);

private:
    apriltag_small_cpu::detail::ComponentCandidates components_;
    cv::Mat samples_, mask_;
    std::vector<std::uint64_t> packed_;
    std::vector<std::vector<cv::Point>> quads_;
};
}  // namespace aruco3cuda::cpu::detail
