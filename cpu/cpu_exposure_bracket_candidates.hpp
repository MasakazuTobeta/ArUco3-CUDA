// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "coarse_mask.hpp"
#include "component_candidates.hpp"
#include "cpu_contour_scan.hpp"
#include "cpu_exposure_bracket.hpp"
#include "cpu_native_tile_mask.hpp"
#include "geometry.hpp"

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
/// Cell (0, 0) is the least significant bit of the row-major word.
std::optional<std::uint64_t> read_tile_payload36(const cv::Mat& gray,
                                                 const apriltag_small_cpu::detail::Quad& quad,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit);
std::optional<std::uint64_t> read_tile_payload36(const cv::Mat& gray,
                                                 const std::vector<cv::Point2f>& corners,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit);

/// Emits source-image quads without consulting a dictionary or reading payload bits.
/// Ownership: owns masks, extraction workspace and quads returned until the next call.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a Gray8 image with a dark square outline.
/// Example output: source-image contour and quadrilateral proposals.
class ExposureBracketCandidates {
public:
    const std::vector<apriltag_small_cpu::detail::Quad>& find(
            const cv::Mat& image, const CpuExposureBracketOptions& options, int cells_across,
            int border_cells, DistantPrintRegions* regions = nullptr,
            RepeatedPrintProposals* repeated = nullptr,
            std::vector<cv::Rect>* pooled_bounds = nullptr);
    const std::vector<square_tag::Quad>& find_window(const cv::Mat& image, cv::Rect window,
                                                     const CpuExposureBracketOptions& options,
                                                     int cells_across, int border_cells);

private:
    bool pack_fixed_pair(const cv::Mat& image, const CpuExposureBracketOptions& options, int stride,
                         int threshold);
    void extract_native_tiles(const cv::Mat& image, const CpuNativeTileOptions& tiles,
                              const apriltag_small_cpu::ComponentConfig& config,
                              std::vector<cv::Rect>* bounds);

    template <class Proposal>
    void find_fixed(const cv::Mat& image, const CpuExposureBracketOptions& options,
                    const Proposal& propose);

    apriltag_small_cpu::detail::ComponentCandidates components_;
    apriltag_small_cpu::detail::CoarseMask mask_;
    ContourScanner scanner_;
    NativeTileMask native_mask_;
    std::vector<std::uint64_t> packed_, paired_mask_, window_packed_;
    std::vector<apriltag_small_cpu::detail::Quad> quads_;
    std::vector<cv::Point> polygon_;
    std::vector<std::vector<cv::Point>> paths_;
};

}  // namespace aruco3cuda::cpu::detail
