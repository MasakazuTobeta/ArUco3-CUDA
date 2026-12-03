// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "cpu_tag36h11_video.hpp"
#include "large_board_search.hpp"

namespace aruco3cuda::cpu::detail {

/// Native search for large neighboring prints and additional small codes elsewhere in the frame.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: Two neighboring printed tags. Example output: Their IDs and ordered corners.
class CpuPrintedBoardSearch {
public:
    /// Initialize the reader.
    /// @param options Search settings copied into this instance.
    /// Example input: Default options. Example output: A reader with empty history.
    explicit CpuPrintedBoardSearch(const CpuPrintedBoardOptions& options);
    /// Returns true for two confirmed neighbors. A lone exact candidate supplements ordinary
    /// search.
    /// @param gray Current Gray8 board image.
    /// @param result Receives the detections on success.
    /// @return Whether a board was confirmed.
    /// Example input: One isolated print. Example output: false.
    bool detect(const cv::Mat& gray, CpuVideoResult& result);
    /// Transfer the last isolated detection to the caller.
    /// @return Result moved out of the board reader.
    /// Example input: An isolated decoded tag. Example output: A result containing that tag.
    CpuResult take_isolated() { return std::move(isolated_); }

private:
    bool supports_board(const cv::Mat& gray) const;
    CpuPrintedBoardOptions options_;
    apriltag_small_cpu::detail::LargeBoardSearch board_;
    CpuResult isolated_;
};

}  // namespace aruco3cuda::cpu::detail
