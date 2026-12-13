// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_contour_scan.hpp"
#include "square_tag_geometry.hpp"

#include <algorithm>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

inline constexpr int kMinimumGuideContourSide = 7;

inline void append_guide_contour(const std::vector<cv::Point>& path,
                                 std::vector<std::vector<cv::Point>>& contours) {
    if (path.size() < 2)
        return;
    const auto bounds = square_tag::contour_bounds(path);
    if (std::min(bounds.width, bounds.height) >= kMinimumGuideContourSide)
        contours.push_back(path);
}

inline void find_packed_guide_contours(cv::Size size, const std::vector<std::uint64_t>& mask,
                                       aruco3cuda::cpu::detail::ContourScanner& scratch,
                                       std::vector<std::vector<cv::Point>>& contours) {
    contours.clear();
    scratch.for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(
            size, mask, [&](const auto& path) { append_guide_contour(path, contours); });
    std::reverse(contours.begin(), contours.end());
}

// The serial scan skips paths that cannot meet the two readers' minimum outline size.
// Keep OpenCV path order and follow its configured parallel route on a wider thread pool.
inline void find_guide_contours(const cv::Mat& mask,
                                aruco3cuda::cpu::detail::ContourScanner& scratch,
                                std::vector<std::vector<cv::Point>>& contours,
                                const aruco3cuda::cpu::detail::PreparedMaskToken* ready = nullptr) {
    if (cv::getNumThreads() > 1) {
        cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        return;
    }
    contours.clear();
    const auto accept = [&](const auto& path) { append_guide_contour(path, contours); };
    if (ready)
        scratch.for_each_prepared<cv::CHAIN_APPROX_SIMPLE, true, true, 128>(mask, *ready, true,
                                                                            accept);
    else
        scratch.for_each<cv::CHAIN_APPROX_SIMPLE, true, true, 128>(mask, true, accept);
    std::reverse(contours.begin(), contours.end());
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
