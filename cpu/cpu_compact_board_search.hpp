// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_tag36h11_video.hpp"
#include "dense_board_search.hpp"
#include "large_board_search.hpp"

namespace aruco3cuda::cpu::detail {

/// Finds compact groups of small printed codes from the visible pixels of one frame.
/// Ownership: owns the board and neighbor readers.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a localized image region containing a dense group.
/// Example output: IDs and native corners from that region.
class CpuCompactBoardSearch {
public:
    /// Configure the grouped-print search.
    /// @param options Bounds on compact board size and evidence.
    /// Example input: default board options. Example output: a configured board reader.
    explicit CpuCompactBoardSearch(const CpuCompactBoardOptions& options);
    /// Verify a compact group and recover its oblique neighbors.
    /// @param gray Current Gray8 frame.
    /// @param known Detections already available for this image.
    /// @return Verified board detections in source coordinates, or an empty result.
    /// Example input: a frame without a candidate region. Example output: an empty result.
    CpuResult detect(const cv::Mat& gray, const CpuResult& known);

private:
    cv::Rect candidate_region(const cv::Mat& gray, const CpuResult& known) const;
    CpuCompactBoardOptions options_;
    apriltag_small_cpu::detail::DenseBoardSearch dense_;
    apriltag_small_cpu::detail::LargeBoardSearch neighbors_;
};

}  // namespace aruco3cuda::cpu::detail
