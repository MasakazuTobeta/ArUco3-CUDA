// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// A fully searched empty reference localizes changes in wide, fixed-camera scenes.
class LockedWideSearch {
public:
    explicit LockedWideSearch(const VideoConfig& config);

    void reset() noexcept;
    void observe_empty(const cv::Mat& gray);
    std::optional<std::vector<Detection>> find(const cv::Mat& gray);

private:
    std::optional<std::vector<cv::Rect>> changes(const cv::Mat& gray);
    bool covered(const cv::Mat& gray, cv::Rect region, const std::vector<Detection>& tags) const;
    std::vector<Detection> read(const cv::Mat& gray, cv::Rect region);
    std::optional<Detection> read_outline(const cv::Mat& pixels, const cv::Mat& background);

    const LockedWideConfig settings_;
    const VideoConfig crop_settings_;
    std::optional<VideoDetector> crop_;
    cv::Mat background_, difference_, threshold_;
    std::vector<std::uint8_t> changed_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Point> hull_, polygon_;
    unsigned age_ = 0;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
