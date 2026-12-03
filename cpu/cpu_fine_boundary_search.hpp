// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "border_search.hpp"
#include "cpu_tag36h11_video.hpp"

namespace aruco3cuda::cpu::detail {
/// Verify prints at bright frame boundaries and check the rest of a sparse foreground for markers.
/// Ownership: owns the boundary reader, guide and pending current-frame prints.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a bright frame containing a clipped tag.
/// Example output: current native-image corners.
class CpuFineBoundarySearch {
public:
    /// Configure the guide and native boundary verifier.
    /// @param options Limits for the bright-field and native verification steps.
    /// Example input: default options. Example output: a search ready for detect().
    explicit CpuFineBoundarySearch(const CpuFineBoundaryOptions& options);
    /// Try to account for current prints using the bright frame boundary.
    /// @param gray Current Gray8 image.
    /// @param value Receives the direct full-frame result on success.
    /// @return True when the boundary result is sufficient.
    /// Example input: a dark frame. Example output: false.
    bool detect(const cv::Mat& gray, CpuVideoResult& value);
    /// Combine pending boundary prints with ordinary detections from the same frame.
    /// @param gray Same image supplied to detect().
    /// @param value Current ordinary result to supplement.
    /// Example input: no pending boundary tags. Example output: the original result.
    void supplement(const cv::Mat& gray, CpuVideoResult& value);

private:
    bool bright_field(const cv::Mat& gray, bool& uniform) const;
    bool unexplained(const cv::Mat& gray);
    void publish(CpuVideoResult& value) const;
    CpuFineBoundaryOptions options_;
    apriltag_small_cpu::detail::BorderSearch border_;
    std::vector<apriltag_small_cpu::Detection> tags_;
    cv::Mat guide_, coarse_, mask_;
    std::vector<std::vector<cv::Point>> paths_;
    bool pending_ = false;
    bool native_verified_ = false;
};
}  // namespace aruco3cuda::cpu::detail
