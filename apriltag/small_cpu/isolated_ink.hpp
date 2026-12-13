// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_contour_scan.hpp"
#include "ink_outline.hpp"

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

namespace aruco3cuda::apriltag_small_cpu::detail {

constexpr int kMinimumFaintLineSamples = 12;

struct FaintLineInterval {
    int first, last;
};

// Major-axis positions available to fit an individual faint edge.
inline std::optional<FaintLineInterval> faint_line_interval(float from, float to, int extent) {
    const float span = std::abs(to - from);
    if (span < 14)
        return std::nullopt;
    const int margin = std::max(3, cvRound(.07F * span));
    const int first = std::max(0, cvCeil(std::min(from, to)) + margin);
    const int last = std::min(extent - 1, cvFloor(std::max(from, to)) - margin);
    if (last - first + 1 < kMinimumFaintLineSamples)
        return std::nullopt;
    return FaintLineInterval{first, last};
}

// Refines the returned corners only after checking the same native payload and rotation.
void refine_diffuse_tags(const cv::Mat& gray, int minimum_contrast, std::vector<Detection>& tags,
                         float maximum_reseed_cells);

bool verify_stationary_print(const cv::Mat& gray, const std::array<cv::Point2f, 4>& seed,
                             int contrast, const StationaryPrintConfig& config, Detection& tag);

enum class FaintGuide { exterior, adaptive_fallback, sparse };

// Finds closed regions on a smooth surround, then verifies their payload in the source image.
// An ambiguous region requests the ordinary full-image search.
class IsolatedInk {
public:
    // Adaptive proposals may supplement ordinary detections from this same frame.
    std::vector<Detection> find_faint(const cv::Mat& gray, const VideoConfig& settings,
                                      FaintGuide mode = FaintGuide::exterior,
                                      const std::vector<Detection>* explained = nullptr,
                                      bool* used_local_mean = nullptr,
                                      cv::Mat* shared_area = nullptr);
    bool quiet_outside(const cv::Mat& gray, const std::vector<Detection>& tags, int maximum_step);
    bool find(const cv::Mat& gray, int low, const VideoConfig& settings,
              std::vector<Detection>& tags);

private:
    bool read_isolated(const cv::Mat& gray, const std::vector<std::vector<cv::Point>>& contours,
                       std::vector<Detection>& confirmed);
    aruco3cuda::cpu::detail::ContourScanner guide_contours_;
    InkOutline outline_;
    std::vector<std::uint64_t> local_words_;
    cv::Mat guide_, mask_, variation_;
    std::vector<std::uint8_t> obscured_columns_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
