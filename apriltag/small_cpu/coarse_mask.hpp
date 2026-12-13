// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Threshold used by the fixed or exposure-adjusted component route.
int component_threshold(const cv::Mat& gray, const ComponentConfig& config);

class CoarseMask {
public:
    // The result belongs to this workspace and lasts until the next build call.
    // With sample_origin, fixed-threshold masks may omit zero margins.
    // Set bound_adaptive to also allow a bounded adaptive mask.
    const cv::Mat& build(const cv::Mat& gray, const Config& config, const CoarseConfig& coarse,
                         cv::Point* sample_origin = nullptr, bool bound_adaptive = false);

    const cv::Mat& build_components(const cv::Mat& gray, const ComponentConfig& config);

private:
    void threshold_tiles(const CoarseConfig& config, cv::Point* sample_origin);

    cv::Mat local_kernel_;
    cv::Mat local_high_;
    cv::Mat local_low_;
    cv::Mat sampled_;
    cv::Mat binary_;
    cv::Mat eroded_;
    cv::Mat extrema_;
    cv::Mat neighboring_extrema_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
