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
    int minimum_ring_matches_ = 27;
    float minimum_contrast_ = 10;
    int maximum_corrected_bits_ = 1;
    /// Minimum candidate box area relative to the smallest seed's squared longest side.
    /// Zero includes all component sizes allowed by the native reader.
    float minimum_relative_box_area_ = 4.F / 9.F;
};

namespace detail {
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
    /// Search along the axis occupied by the seed prints.
    /// @param gray Native Gray8 frame.
    /// @param seeds Detections verified on this frame, each with four ordered corners.
    /// @param native Reader used for candidate crops.
    /// @return Matching detections along the band in native coordinates.
    /// Example input: No seeds. Example output: An empty result.
    CpuResult detect(const cv::Mat& gray, const CpuResult& seeds, CpuDetector& native);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
