// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "geometry.hpp"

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
    enum class RegionRecovery { failed, recorded, needs_footprint_check };

    struct RecoveryState {
        cv::Rect support;
        std::vector<Detection> tags;
        bool retried_edge = false;
        std::optional<std::vector<std::vector<cv::Point>>> paper_changes;
        std::optional<bool> paper_first;
        std::vector<cv::Rect> verified_paper;
    };

    void save_phase_reference(const cv::Mat& gray);
    bool paper_explains_changes(cv::Rect box, int low, int high) const;
    std::optional<cv::Rect> changed_support(const cv::Mat& gray, const VideoConfig& config);
    void clear_verified_print(cv::Rect box);
    bool recover_contour(const cv::Mat& gray, const VideoConfig& config,
                         const std::vector<cv::Point>& contour, RecoveryState& state);
    bool verify_paper_region(const cv::Mat& gray, const VideoConfig& config, cv::Rect box,
                             bool include_matte, Detection& tag, RecoveryState& state);
    RegionRecovery recover_region(const cv::Mat& gray, const VideoConfig& config, cv::Rect box,
                                  Detection& tag, RecoveryState& state);
    bool recover_edge_changes(const cv::Mat& gray, const VideoConfig& config, RecoveryState& state);
    bool recover_unexplained(const cv::Mat& gray, const VideoConfig& config, RecoveryState& state);
    bool paper_covers_dark_ink(cv::Rect card, cv::Rect dark) const;
    void refine_recovered_tags(const cv::Mat& gray, const VideoConfig& config,
                               RecoveryState& state) const;
    bool reference_matches(const cv::Mat& gray, const VideoConfig& config);
    bool textured_background(const VideoConfig& config) const;
    cv::Rect difference_masks();
    bool read_contour(const std::vector<cv::Point>& contour, cv::Point origin, const cv::Mat& gray,
                      const VideoConfig& config, Detection& detection) const;
    bool read_region(cv::Rect box, const cv::Mat& gray, const VideoConfig& config,
                     Detection& detection);

    bool quiet_paper_background(const cv::Mat& gray) const;
    bool read_paper_matte(const cv::Mat& gray, cv::Rect card, const VideoConfig& config,
                          const Quad& outer, cv::Point2f center, Detection& detection);
    bool explained_paper(const cv::Mat& gray, const Detection& tag, cv::Rect box);
    bool read_paper_seed(const cv::Mat& gray, cv::Rect card, const VideoConfig& config,
                         const Quad& outer, Detection& detection);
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
                          RecoveryState& state);
    cv::Mat base_, current_, changed_, darker_, columns_, local_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
