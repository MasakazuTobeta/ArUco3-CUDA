// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/imgproc.hpp>

namespace aruco3cuda::apriltag_small_cpu::detail {

class NoisyCropFilter {
public:
    static void filter(const cv::Mat& source, float sigma, cv::Mat& output) {
        cv::resize(source, output, {source.cols / 2, source.rows / 2}, 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(output, output, {3, 3}, sigma, sigma);
    }
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
