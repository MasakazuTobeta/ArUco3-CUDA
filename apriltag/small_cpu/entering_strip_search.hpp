// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "coarse_mask.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

/// Trace dark boundaries meeting a seed rectangle on the native stride-two sampling grid.
class EnteringContours {
public:
    /// Seed and returned points use sampled coordinates; samples at or below threshold are dark.
    const std::vector<std::vector<cv::Point>>& find(const cv::Mat& gray, int threshold,
                                                    cv::Rect seed);

private:
    CoarseMask mask_;
    std::vector<std::vector<cv::Point>> contours_;
};

/// Searches leading image edges where camera translation can reveal a stationary tag.
class EnteringStripSearch {
public:
    /// A zero width disables discovery. The mask uses a Gray8 inverse threshold.
    explicit EnteringStripSearch(int width_px = 288, int threshold = 120,
                                 int minimum_contrast = 28);
    /// Returns decoded proposals in frame coordinates. The caller merges overlapping proposals.
    std::vector<Detection> detect(const cv::Mat& gray, cv::Point translation);

private:
    struct ExposureRange {
        int first;
        int end;
        int threshold;
    };
    void exposure_ranges(const cv::Mat& gray, int shift, bool vertical);
    void search_edge(const cv::Mat& gray, int shift, bool vertical, std::vector<Detection>& result);
    int width_px_;
    int minimum_contrast_;
    std::vector<ExposureRange> ranges_;
    int threshold_;
    Detector decoder_;
    EnteringContours contours_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
