// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
struct CameraPrintResult {
    std::vector<Detection> tags_;
    bool replace_ordinary_ = false;
    bool verified_rim_ = false;
};

// Select bounded native or exposure acquisition for textured camera frames.
class CameraPrintSearch {
public:
    explicit CameraPrintSearch(const CameraPrintConfig& config);
    ~CameraPrintSearch();
    CameraPrintResult find(const cv::Mat& gray);
    void reset() noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
