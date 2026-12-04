// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include "cpu_detector.hpp"

namespace aruco3cuda::cpu {
/// Search the occupied row or column of a field of repeated printed words.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: A 64 px maximum side. Example output: Larger seed scales skip the search.
struct CpuRepeatedPrintOptions {
    float maximum_side_px_ = 64;
    float dense_side_px_ = 32;
    float minimum_span_sides_ = 4;
    float padding_sides_ = 2;
    float two_seed_padding_scale_ = 2.5F, many_seed_padding_scale_ = .5F;
    int minimum_follow_count_ = 6;
    int maximum_rim_pixels_ = 2000000;
    float rim_corner_radius_px_ = 4.5F, oblique_corner_radius_px_ = 10;
    float rim_maximum_shift_px_ = 2.5F, oblique_maximum_shift_px_ = 11;
    int oblique_minimum_width_px_ = 17, oblique_maximum_width_px_ = 129;
    float oblique_minimum_aspect_ = 4, oblique_maximum_aspect_ = 16;
    double oblique_hull_tolerance_ = .018;
    int minimum_ring_matches_ = 27;
    float minimum_contrast_ = 10;
    int maximum_corrected_bits_ = 1;
    /// Minimum candidate box area relative to the smallest seed's squared longest side.
    /// Zero includes all component sizes allowed by the native reader.
    float minimum_relative_box_area_ = 4.F / 9.F;
};

namespace detail {
/// Additional proposals recovered from the same native threshold used to decode the seed band.
/// Ownership: references the caller's settings and vectors. Synchronization: synchronous host call.
/// Example input: a two-row mask component. Example output: a native-coordinate outline.
struct RepeatedPrintProposals {
    const CpuRepeatedPrintOptions& options_;
    const std::vector<std::array<cv::Point2f, 4>>& known_;
    std::vector<std::array<cv::Point2f, 4>>& oblique_;
};
/// Read additional copies of a marker along a row or column of matching seeds.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: Aligned seeds with a common ID. Example output: Verified positions along the
/// band.
class CpuRepeatedPrintSearch {
public:
    /// Initialize the reader.
    /// @param options Search settings copied into this instance.
    /// Example input: Default options. Example output: A reader with empty history.
    explicit CpuRepeatedPrintSearch(CpuRepeatedPrintOptions options);
    ~CpuRepeatedPrintSearch();
    /// Decode current seeds across the frame, leaving compact geometry for the native rim fit.
    /// @param gray Current native Gray8 frame.
    /// @param detector Configured whole-frame reader.
    /// @param seeds Receives every decoded seed in the image.
    /// @param message Optional detector diagnostic.
    /// @return Status of the whole-frame search.
    /// Example input: An image with multiple IDs. Example output: All decoded IDs in seeds.
    Status scout(const cv::Mat& gray, CpuDetector& detector, CpuResult& seeds,
                 std::string* message);

    /// Search along the axis occupied by the seed prints.
    /// @param gray Native Gray8 frame.
    /// @param seeds Detections verified on this frame, each with four ordered corners.
    /// @param native Reader used for candidate crops.
    /// @param require_seed_rims Discard the supplemental search if any scout seed lacks a fitted
    /// rim.
    /// @return Matching detections along the band in native coordinates.
    /// Example input: No seeds. Example output: An empty result.
    CpuResult detect(const cv::Mat& gray, CpuResult& seeds, CpuDetector& native,
                     bool require_seed_rims = false);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
