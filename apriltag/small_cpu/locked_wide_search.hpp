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
    std::vector<Detection> read(const cv::Mat& pixels);
    void refit_small_print(const cv::Mat& pixels, Detection& tag, float side_px);

    const LockedWideConfig settings_;
    Detector native_;
    cv::Mat background_;
    cv::Mat enlarged_;
    std::vector<std::uint8_t> changed_;
    unsigned age_ = 0;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
