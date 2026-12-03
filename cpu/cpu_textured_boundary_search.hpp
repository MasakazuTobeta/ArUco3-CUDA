// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "border_search.hpp"
#include "cpu_boundary_cell_regions.hpp"
#include "cpu_field_samples.hpp"

namespace aruco3cuda::cpu::detail {
/// Find clipped markers along the frame boundary on a textured field.
/// Ownership: owns all readers and pending detections. Synchronization: synchronous; serialize
/// calls per instance. This applies to all public member functions. Example input: a printed marker
/// meeting the frame edge. Example output: a verified boundary candidate.
class CpuTexturedBoundarySearch {
public:
    /// Configure the boundary search.
    /// @param options Thresholds for the field, edge ink and supported cells.
    /// Example input: default options. Example output: a configured boundary reader.
    explicit CpuTexturedBoundarySearch(const CpuTexturedBoundaryOptions& options);
    /// Move pending detections to the caller.
    /// @return Current supplementary detections.
    /// Example input: a pending verified boundary print. Example output: the transferred result.
    CpuResult take_supplement() { return std::move(supplement_); }
    /// Search the current frame for verified boundary prints.
    /// @param gray Native Gray8 frame.
    /// @param value Receives the completed result on success.
    /// @return True when the reader handles the frame.
    /// Example input: an unsupported field. Example output: false.
    bool detect(const cv::Mat& gray, CpuVideoResult& value);
    const CpuFieldSamples* field_samples() const noexcept { return sampled_ ? &samples_ : nullptr; }

private:
    using Detection = apriltag_small_cpu::Detection;
    CpuFieldSamples samples_;
    bool sampled_ = false;
    bool field(const cv::Mat& gray);
    void verify_region(const cv::Mat& gray, const cv::Mat& guide, cv::Rect region, int scale);
    void merge(const std::vector<Detection>& found, cv::Point offset, float sx, float sy);
    CpuTexturedBoundaryOptions options_;
    CpuBoundaryCellRegions cells_;
    std::array<std::unique_ptr<apriltag_small_cpu::detail::BorderSearch>, 3> windows_;
    apriltag_small_cpu::Detector components_, automatic_;
    CpuDetector native_;
    CpuResult supplement_;
    cv::Mat guide_, half_, work_;
    bool have_half_ = false;
    std::vector<cv::Rect> regions_;
    std::vector<Detection> tags_, found_;
};
}  // namespace aruco3cuda::cpu::detail
