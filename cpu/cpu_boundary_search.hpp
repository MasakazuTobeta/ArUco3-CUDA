// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "border_search.hpp"
#include "cpu_video_detector.hpp"

namespace aruco3cuda::cpu::detail {

/// Searches clipped tag36h11 markers on a bright field and checks unexplained image regions.
/// Ownership: owns its border reader, interior detector and guide buffers.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a bright field with a clipped print.
/// Example output: the verified tag and its source-image corners.
class CpuBoundarySearch {
public:
    /// Copy the boundary settings for subsequent initialization.
    /// @param options Luminance and refinement limits.
    /// Example input: default boundary settings. Example output: a search ready for initialize().
    explicit CpuBoundarySearch(const CpuBoundaryFieldOptions& options);
    /// Validate the boundary limits and initialize the interior 36h11 reader.
    /// @param config Base detector configuration.
    /// @param options CPU search settings.
    /// @param message Optional diagnostic destination.
    /// @return Initialization status.
    /// Example input: valid default settings. Example output: Status::kOk.
    Status initialize(DetectorConfig config, CpuOptions options, std::string* message);
    /// Search the border and inspect dark regions outside its verified prints.
    /// @param image Current Gray8 frame.
    /// @param guide_side Positive target short side for the search guide, in pixels.
    /// @param result Receives verified IDs, source-image corners and candidate counts.
    /// @return True when the boundary search accounts for the frame.
    /// Example input: a generally dark field.
    /// Example output: false; ordinary detection is required.
    bool detect(const cv::Mat& image, int guide_side, CpuResult& result);

private:
    CpuBoundaryFieldOptions options_;
    apriltag_small_cpu::detail::BorderSearch border_;
    CpuDetector interior_;
    cv::Mat guide_;
    std::vector<apriltag_small_cpu::Detection> tags_;
    std::vector<cv::Rect> explained_;
};
}  // namespace aruco3cuda::cpu::detail
