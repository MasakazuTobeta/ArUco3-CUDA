// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

/// Stores a sampled background only after ordinary acquisition finds no tags.
class StationaryPrintSearch {
public:
    explicit StationaryPrintSearch(const StationaryPrintConfig& config);
    void reset() noexcept;
    /// The caller has checked native contrast and faint candidates on this empty Gray8 frame.
    void set_smooth_reference(const cv::Mat& gray, int smooth_grid_minimum_side_px = 0);
    bool has_reference() const { return !base_.empty(); }
    void update(const cv::Mat& gray, bool textured, bool empty, const VideoConfig& config);
    std::optional<std::vector<Detection>> detect(const cv::Mat& gray, const VideoConfig& config);

private:
    bool textured_background(const VideoConfig& config) const;
    cv::Rect difference_masks();
    std::optional<cv::Rect> smooth_masks(const cv::Mat& gray, const VideoConfig& config);
    bool read_contour(const std::vector<cv::Point>& contour, cv::Point origin, const cv::Mat& gray,
                      const VideoConfig& config, Detection& detection) const;
    bool read_region(cv::Rect box, const cv::Mat& gray, const VideoConfig& config,
                     Detection& detection);

    bool quiet_paper_background(const cv::Mat& gray) const;
    bool explained_paper(const cv::Mat& gray, const Detection& tag, cv::Rect box);
    std::optional<cv::Rect> read_paper(const cv::Mat& gray, cv::Rect dark,
                                       const VideoConfig& config,
                                       const std::vector<std::vector<cv::Point>>& changes,
                                       bool include_matte, Detection& detection);
    cv::Mat paper_mask_;

    StationaryPrintConfig settings_;
    int age_ = 0;
    bool smooth_reference_ = false;
    int smooth_grid_minimum_side_px_ = 0;
    cv::Rect sampled_region_;
    cv::Mat phase_reference_;
    cv::Rect textured_changes(const cv::Mat& gray) const;
    cv::Rect sample_change_masks(const cv::Mat& gray, cv::Rect guide_box,
                                 const VideoConfig& config);
    bool retry_frame_edge(const cv::Mat& gray, cv::Rect box, const VideoConfig& config,
                          std::vector<Detection>& tags);
    cv::Mat base_, current_, changed_, darker_, columns_, local_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
