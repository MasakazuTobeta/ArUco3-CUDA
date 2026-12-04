// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_distant_print_options.hpp"

#include <cstdint>
#include <utility>

namespace aruco3cuda::cpu::detail {
/// Finds native windows with dark runs on neighboring rows.
/// Ownership: each detector owns its row masks and covered-window map.
/// Synchronization: synchronous host calls on one detector instance.
/// Example input: three dark runs across an eligible band. Example output: a window to trace.
class DistantPrintBands {
public:
    /// Append candidate windows from the selected image rows.
    /// @param image Current Gray8 frame.
    /// @param config Dark-run limits and row spacing.
    /// @param bands Inclusive source-row intervals.
    /// @param windows Candidate rectangles in source coordinates.
    /// Example input: an empty band list. Example output: no appended rectangles.
    void find(const cv::Mat& image, const CpuDistantPrintOptions& config,
              const std::vector<std::pair<int, int>>& bands, std::vector<cv::Rect>& windows);

private:
    std::array<std::vector<std::uint64_t>, 3> rows_;
    std::vector<std::uint64_t> starts_, ends_;
    cv::Mat covered_;
};
}  // namespace aruco3cuda::cpu::detail
