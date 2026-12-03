// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "cpu_tag36h11_video.hpp"

namespace aruco3cuda::cpu::detail {
/// Verify a coherent pixel translation across textured anchors before enabling the
/// first-party tag36h11 backend's leading-edge and current-frame track verification.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: A translated camera view. Example output: Current IDs and corners.
class CpuPanningFieldSearch {
public:
    /// Initialize the reader.
    /// @param options Search settings copied into this instance.
    /// Example input: Default options. Example output: A reader with empty history.
    explicit CpuPanningFieldSearch(const CpuPanningFieldOptions& options);
    /// Check the configured frame-size budget.
    /// @param gray Current frame.
    /// @return Whether its pixel count fits.
    /// Example input: A frame over the budget. Example output: false.
    bool eligible(const cv::Mat& gray) const {
        return gray.total() <= options_.maximum_frame_pixels_;
    }
    /// Estimate camera translation and read the current view on a confirmed pan.
    /// @param gray Current Gray8 frame.
    /// @param value Receives the full-frame result on success.
    /// @return Whether the pan reader handled this frame.
    /// Example input: First frame after reset. Example output: false.
    bool detect(const cv::Mat& gray, CpuVideoResult& value);
    void reset() noexcept;

private:
    struct Anchor {
        cv::Point point;
        std::uint8_t value;
    };
    void sample(const cv::Mat& gray);
    bool translated(const cv::Mat& gray);
    int agreement(const cv::Mat& gray, cv::Point offset, int maximum_misses) const;
    CpuPanningFieldOptions options_;
    std::vector<Anchor> anchors_;
    cv::Size size_;
    cv::Point shift_;
    std::unique_ptr<apriltag_small_cpu::VideoDetector> detector_;
    bool following_ = false;
};
}  // namespace aruco3cuda::cpu::detail
