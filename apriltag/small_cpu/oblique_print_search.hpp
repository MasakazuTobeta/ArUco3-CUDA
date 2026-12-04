// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "component_candidates.hpp"
#include "cpu_repeated_print_rim.hpp"
#include "geometry.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

struct ObliqueNeighborConfig {
    float minimum_elongation_ = 2.F;
    float padding_fraction_ = .35F;
    float maximum_merge_area_ratio_ = 1.2F;
    int maximum_ink_luma_ = 160;
    int minimum_box_area_px2_ = 60;
    int maximum_box_area_px2_ = 6000;
    int ring_matches_ = 23;
    float minimum_contrast_ = 8.F;
    int maximum_corrected_bits_ = 2;
};

// Two adjacent prints viewed obliquely can share a component at scout resolution.
// Search the surrounding native rim pixels and verify each additional copy on the source.
class ObliquePrintSearch {
public:
    void supplement(const cv::Mat& gray, int id, cpu::detail::RepeatedPrintRim& rim,
                    std::vector<Detection>& tags, const ObliqueNeighborConfig& config);

private:
    void add_region(cv::Rect box, float maximum_merge_area_ratio);
    ComponentCandidates finder_;
    SupplementalComponents supplemental_;
    cv::Mat active_;
    std::vector<cv::Rect> regions_;
    std::vector<std::vector<cv::Point>> polygons_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
