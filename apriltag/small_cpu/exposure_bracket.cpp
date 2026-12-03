// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/small_cpu/exposure_bracket.hpp"

#include "automatic_search.hpp"

#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu {
namespace {
Config pass_config(const ExposureBracketConfig& bracket, std::size_t index) {
    Config config;
    auto& components = config.components_.emplace();
    components.sample_stride_px_ = bracket.sample_strides_px_[index];
    components.threshold_ = bracket.thresholds_[index];
    components.sampled_contours_ = index == 1;
    return config;
}
}  // namespace

ExposureBracketDetector::ExposureBracketDetector(const ExposureBracketConfig& config)
    : passes_{Detector(pass_config(config, 0)), Detector(pass_config(config, 1)),
              Detector(pass_config(config, 2))} {
    if (config.thresholds_[0] >= config.thresholds_[1] ||
        config.thresholds_[1] >= config.thresholds_[2])
        throw std::invalid_argument("Exposure bracket thresholds must increase");
}

std::vector<Detection> ExposureBracketDetector::detect(const cv::Mat& gray) {
    auto result = passes_[0].detect(gray);
    for (std::size_t i = 1; i < passes_.size(); ++i)
        detail::merge_unique(result, passes_[i].detect(gray), 0.20F);
    return result;
}
}  // namespace aruco3cuda::apriltag_small_cpu
