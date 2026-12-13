// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <optional>

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Adds current-frame quadrilateral candidates measured on a noise-reduced image.
// Only source-supported, oriented tag36h11 words reach the caller.
class NoisyPrintSearch {
public:
    explicit NoisyPrintSearch(const NoisyPrintConfig& config);
    // Reuse area4 when it already contains all 4x4 block means of the current frame.
    // A supplied noise decision describes the current source image.
    void append(const cv::Mat& gray, const VideoConfig& video, std::vector<Detection>& tags,
                const cv::Mat& area4 = {}, std::optional<bool> known_noise = std::nullopt);

private:
    void trace_candidates(const cv::Mat& guide);
    std::vector<Detection> collect_candidates(const cv::Mat& gray, cv::Size guide_size,
                                              int minimum_contrast,
                                              const std::vector<Detection>& tags);

    NoisyPrintConfig config_;
    Detector decoder_;
    cv::Mat guide_, local_maximum_, mask_, kernel_;
    std::vector<cv::Point> polygon_;
    std::vector<std::vector<cv::Point>> contours_, candidates_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
