// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>
#include "cpu_returning_view_options.hpp"

namespace aruco3cuda::cpu::detail {

/// Track a lower contrast floor per tile as clutter clears between visits.
/// Ownership: The reference owns its guide data and bounds. Synchronization: Update in frame order.
/// Example input: A newly acquired view. Example output: Initial contrast floors for its tiles.
struct ReturningWindowReference {
    cv::Mat contrast_floor;
    std::vector<cv::Rect> prior_bounds;
    bool complete = false;
    std::uint64_t generation = 0;

    void update(const cv::Mat& guide, const std::vector<cv::Rect>& detections,
                std::uint64_t current_generation, bool new_view);
};

/// Localize changes against a complete reference in native windows aligned to guide tiles.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: A changed tile. Example output: A padded native search window.
class ReturningViewWindows {
public:
    bool locate(const cv::Mat& guide, const cv::Mat& previous, ReturningWindowReference& reference,
                const CpuReturningWindowOptions& options, const cv::Size& native,
                std::vector<cv::Rect>& regions);

    /// Check selected tiles inside a guide-space region from the last successful locate().
    bool has_gradual_growth(const cv::Mat& guide, const cv::Mat& previous,
                            const ReturningWindowReference& reference,
                            const CpuReturningWindowOptions& options, const cv::Rect& region) const;

private:
    cv::Mat changed_tiles_;
    std::vector<std::vector<cv::Point>> paths_;
};

}  // namespace aruco3cuda::cpu::detail
