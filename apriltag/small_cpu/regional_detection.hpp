// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "geometry.hpp"

#include <algorithm>

namespace aruco3cuda::apriltag_small_cpu::detail {

inline bool same_location(const Detection& a, const Detection& b) {
    return same_print_location(a.corners_px_, b.corners_px_);
}

inline void append_distinct_print(std::vector<Detection>& tags, const Detection& candidate) {
    if (std::none_of(tags.begin(), tags.end(),
                     [&](const Detection& tag) { return same_location(tag, candidate); }))
        tags.push_back(candidate);
}

inline void append_distinct_prints(std::vector<Detection>& tags,
                                   const std::vector<Detection>& candidates) {
    for (const auto& candidate : candidates)
        append_distinct_print(tags, candidate);
}

inline void translate_detections(std::vector<Detection>& tags, cv::Point offset) {
    for (auto& tag : tags)
        for (auto& corner : tag.corners_px_)
            corner += cv::Point2f(offset);
}

template <typename Reader>
std::vector<Detection> detect_region(const cv::Mat& gray, cv::Rect region, Reader read) {
    auto tags = read(gray(region));
    translate_detections(tags, region.tl());
    return tags;
}

inline std::vector<Detection> detect_region(Detector& detector, const cv::Mat& gray,
                                            cv::Rect region) {
    return detect_region(gray, region,
                         [&](const cv::Mat& pixels) { return detector.detect(pixels); });
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
