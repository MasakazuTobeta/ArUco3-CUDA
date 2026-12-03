// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_contrast_region_options.hpp"
#include "cpu_video_detector.hpp"

namespace aruco3cuda::cpu::detail {

/// Verifies coarse contrast excursions using native Gray8 pixels and the tag36h11 dictionary.
/// Ownership: owns the guide, detector and pending current-frame results.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a midtone field around one high-contrast tag.
/// Example output: a direct detection when the excursions are explained.
class CpuContrastRegionSearch {
public:
    /// Configure the guide and native region reader.
    /// @param options Guide geometry and luminance gates.
    /// Example input: default options. Example output: a search ready for detect().
    explicit CpuContrastRegionSearch(const CpuContrastRegionOptions& options);
    /// Returns a direct result only when every excursion is explained. Retains current verified
    /// candidates for supplement() when ordinary detection is still required.
    /// Check bright and dark excursions in the current guide.
    /// @param gray Current Gray8 image.
    /// @param out Receives a complete current-frame result on success.
    /// @return True if the direct search can supply the result.
    /// Example input: a field outside the configured luma range. Example output: false.
    bool detect(const cv::Mat& gray, CpuVideoResult& out);
    /// Merge verified pending regions with ordinary detections from the same frame.
    /// @param gray Same Gray8 image supplied to detect().
    /// @param out Ordinary current-frame result to supplement.
    /// Example input: an additional verified print.
    /// Example output: its ID and corners added to the result.
    void supplement(const cv::Mat& gray, CpuVideoResult& out);
    void reset() noexcept;

private:
    bool find_field(const cv::Mat& gray, int& dark, int& bright);
    bool read_region(const cv::Mat& gray, const cv::Rect& box, int dark, int bright);
    CpuContrastRegionOptions options_;
    CpuDetector detector_;
    cv::Mat guide_, mask_;
    CpuResult pending_;
    bool eligible_ = false;
};

}  // namespace aruco3cuda::cpu::detail
