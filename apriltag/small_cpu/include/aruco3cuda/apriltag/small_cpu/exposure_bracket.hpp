// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

namespace aruco3cuda::apriltag_small_cpu {

/// Acquisition settings for shadow, midtone and highlight masks on a single Gray8 image.
struct ExposureBracketConfig {
    std::array<int, 3> thresholds_ = {64, 128, 192};
    std::array<int, 3> sample_strides_px_ = {2, 4, 4};
};

/// Detect tag36h11 across three luminance thresholds, retaining the first geometry for
/// each ID and location. Every call uses current pixels alone. Use one instance per caller.
class ExposureBracketDetector {
public:
    /// The thresholds must increase within [0, 255], and each sampling stride must be 2, 3 or 4.
    explicit ExposureBracketDetector(const ExposureBracketConfig& config = {});

    /// Return owned, clockwise corners in the supplied Gray8 image's coordinate system.
    std::vector<Detection> detect(const cv::Mat& gray);

private:
    std::array<Detector, 3> passes_;
};

}  // namespace aruco3cuda::apriltag_small_cpu
