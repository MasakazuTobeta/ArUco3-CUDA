// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_registered_region_options.hpp"
#include "cpu_video_detector.hpp"

#include <cstdint>

namespace aruco3cuda::cpu::detail {
/// Register textured camera views and search changed regions for current prints.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: A translated textured view. Example output: Verified tags in native coordinates.
class CpuRegisteredRegionSearch {
public:
    /// Initialize the reader.
    /// @param options Search settings copied into this instance.
    /// Example input: Default options. Example output: A reader with empty history.
    explicit CpuRegisteredRegionSearch(const CpuRegisteredRegionOptions& options);
    /// Register the frame and decode the proposed regions.
    /// @param image Current Gray8 frame.
    /// @param out Receives the regional detections on success.
    /// @return Whether regional search handled the frame.
    /// Example input: Insufficient registration samples. Example output: false.
    bool detect(const cv::Mat& image, CpuVideoResult& out);
    /// After a successful regional read, periodically request independent whole-frame discovery.
    bool needs_full_refresh() const noexcept { return age_ == 0; }
    /// Preserve current textured source pixels when another large-frame search found no tags.
    /// @param image Current Gray8 frame from an empty full-frame detection.
    /// Example input: An eligible textured frame. Example output: A reference marked empty.
    void observe_empty(const cv::Mat& image);
    /// Update candidate regions from current detections.
    /// @param detections Verified IDs and native corners.
    /// @param size Native frame dimensions.
    /// Example input: A print on the reference frame. Example output: Bounds for reacquisition.
    void record(const CpuResult& detections, cv::Size size);
    void reset() noexcept;

private:
    bool collect_samples(const cv::Mat& image);
    bool register_samples(const cv::Mat& image, cv::Point& offset) const;
    bool confirm_weak_translation(const cv::Mat& image, cv::Point offset) const;
    void anchor(const cv::Mat& image);
    bool propose(const cv::Mat& image, cv::Point offset);
    void read(const cv::Mat& image, const cv::Rect& zone, CpuResult& out);
    void normalize_crop(const cv::Mat& crop);
    CpuRegisteredRegionOptions options_;
    CpuDetector exposure_, contours_;
    cv::Mat reference_storage_, current_storage_;
    cv::Mat reference_, current_guide_, residual_, grouped_, low_, high_, normalized_, enlarged_;
    std::vector<std::int32_t> cubic_rows_;
    std::vector<cv::Point> sample_points_;
    std::vector<int> samples_, anchor_samples_, anchor_validation_;
    std::vector<std::array<uchar, 8>> anchor_neighborhoods_;
    std::vector<std::vector<cv::Point2f>> previous_prints_;
    cv::Size anchor_size_;
    std::vector<cv::Rect> tracks_, proposals_, zones_;
    std::vector<std::vector<cv::Point>> paths_;
    cv::Point offset_, velocity_;
    bool empty_reference_mode_ = false;
    bool anchor_verified_empty_ = false;
    int age_ = 0;
};
}  // namespace aruco3cuda::cpu::detail
