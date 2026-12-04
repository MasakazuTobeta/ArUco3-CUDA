// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "coarse_mask.hpp"
#include "component_candidates.hpp"
#include "cpu_contour_scan.hpp"
#include "cpu_exposure_bracket.hpp"
#include "cpu_native_tile_mask.hpp"

namespace aruco3cuda::cpu::detail {

struct DistantPrintRegions;
struct RepeatedPrintProposals;

/// Check exposure thresholds, strides and optional tile limits.
/// @param options Proposed CPU exposure settings.
/// @return True when the settings can be used for acquisition.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: default settings. Example output: true.
bool valid_exposure_bracket(const CpuExposureBracketOptions& options);

/// Read the 36 payload cells at their bilinearly sampled projective centers.
std::optional<std::uint64_t> read_small_tag36h11(const cv::Mat& gray,
                                                 const std::vector<cv::Point2f>& corners,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit);

/// Emits source-image quads without consulting a dictionary or reading payload bits.
/// Ownership: owns masks and extraction workspace; the caller owns the output vectors.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a Gray8 image with a dark square outline.
/// Example output: source-image contour and quadrilateral proposals.
class ExposureBracketCandidates {
public:
    void find(const cv::Mat& image, const CpuExposureBracketOptions& options, int cells_across,
              int border_cells, std::vector<std::vector<cv::Point2f>>& candidates,
              std::vector<std::vector<cv::Point>>& contours, DistantPrintRegions* regions = nullptr,
              RepeatedPrintProposals* repeated = nullptr);

private:
    apriltag_small_cpu::detail::ComponentCandidates components_;
    apriltag_small_cpu::detail::CoarseMask mask_;
    ContourScanner scanner_;
    NativeTileMask native_mask_;
    std::vector<std::uint64_t> packed_;
    std::vector<cv::Point> polygon_;
    std::vector<std::vector<cv::Point>> paths_;
};

}  // namespace aruco3cuda::cpu::detail
