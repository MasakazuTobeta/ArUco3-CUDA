// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Admits the shared guide only on recurring views. Tracked data supplies
// location evidence. Any published word comes from current pixels.
class ReturningViews {
public:
    explicit ReturningViews(const ReturningViewConfig& config);
    ~ReturningViews();
    void reset() noexcept;
    bool recently_recurring() const noexcept;
    std::optional<std::vector<Detection>> acquire(const cv::Mat& gray);
    void supplement(const cv::Mat& gray, std::vector<Detection>& tags);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
