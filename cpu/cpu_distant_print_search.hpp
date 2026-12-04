// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include "cpu_distant_print_options.hpp"
#include "cpu_video_detector.hpp"

namespace aruco3cuda::cpu::detail {
/// Confirms compact components and searches rows near tags found in this frame.
/// Ownership: owns native candidate boxes across the stages of one frame.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a small known print next to a verified distant print.
/// Example output: a supplemented current-frame result.
class CpuDistantPrintSearch {
public:
    /// Prepare the configured component and shadow searches.
    /// @param options Current-frame search limits.
    /// Example input: default options. Example output: a detector with a 40-level shadow mask.
    explicit CpuDistantPrintSearch(const CpuDistantPrintOptions& options);
    const CpuDistantPrintOptions& options() const noexcept { return this->regions_.options_; }
    /// Clear the proposal list before collecting native boxes from a new image.
    /// Example input: boxes from the preceding frame. Example output: an empty list.
    void begin_frame() {
        this->regions_.boxes_.clear();
        this->camera_.reset();
    }
    /// Retain the measured illumination of a current-frame camera acquisition.
    /// @param texture Sampled luma and edge density.
    /// Example input: a dim camera cut. Example output: an eligible shadow retry.
    void observe_camera(CameraTexture texture) { this->camera_ = texture; }
    DistantPrintRegions* native_regions(const cv::Mat& image) noexcept;
    /// Verify current native boxes and look for distant prints along eligible rows.
    /// @param image Current Gray8 frame.
    /// @param result Current video result to extend with verified detections.
    /// Example input: a frame with no eligible candidate. Example output: the original detections.
    void supplement(const cv::Mat& image, CpuVideoResult& result);

private:
    void inspect_isolated_print(const cv::Mat& image, CpuResult& result);
    DistantPrintRegions regions_;
    std::unique_ptr<CpuDetector> shadow_;
    std::optional<CameraTexture> camera_;
    std::vector<cv::Rect> windows_;
    std::vector<std::pair<int, int>> bands_;
    std::array<std::vector<std::uint64_t>, 3> rows_;
    std::vector<std::uint64_t> starts_, ends_;
    cv::Mat covered_;
    std::vector<cv::Point> path_, hull_, polygon_;
    void find_band_windows(const cv::Mat& image);
    void trace_window(const cv::Mat& image, cv::Rect window, CpuResult& result);
};
}  // namespace aruco3cuda::cpu::detail
