// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Search a compact changed window or refine a verified current detection.
class CompactPrintSearch {
public:
    explicit CompactPrintSearch(const CompactPrintConfig& options) : options_(options) {}

    bool eligible(const cv::Mat& gray) const;

    // Only the current crop contributes the paper outline and the decoded word.
    std::vector<Detection> find(const cv::Mat& gray, cv::Rect region);

    // Accept only the same oriented print at the same position.
    bool refine(const cv::Mat& gray, Detection& tag);

private:
    bool refine_border(const cv::Mat& gray, Detection& tag) const;
    bool reseed(const cv::Mat& gray, Detection& tag);

    CompactPrintConfig options_;
    cv::Mat mask_, levels_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Point> polygon_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
