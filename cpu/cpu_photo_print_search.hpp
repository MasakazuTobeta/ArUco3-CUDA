// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include "cpu_video_detector.hpp"

namespace aruco3cuda::cpu {
/// Verify dark prints against a bright, slowly varying photographic background.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: A 1,048,576-pixel limit. Example output: Larger frames skip this search.
struct CpuPhotoPrintOptions {
    std::size_t maximum_frame_pixels_ = 1024U * 1024U;
    int minimum_median_ = 140;
    int minimum_high_ = 170;
    int minimum_background_span_ = 32;
    int maximum_high_ = 232;
    int maximum_dark_percent_ = 15;
    int maximum_rough_percent_ = 12;
    // Native three-pixel luma differences distinguish textured backgrounds from smooth ramps.
    int texture_delta_ = 3;
    int minimum_texture_percent_ = 8;
    int local_texture_percent_ = 62;
    int minimum_axis_span_ = 16;
    int local_minimum_low_ = 80;
    int local_minimum_median_ = 120;
    int local_minimum_high_ = 154;
    int local_minimum_span_ = 35;
    int local_dark_level_ = 60;
    int local_maximum_dark_percent_ = 12;
    int core_threshold_ = 95;
    int minimum_core_side_px_ = 12;
    int maximum_core_side_px_ = 160;
    int minimum_half_core_side_px_ = 32;
    std::size_t maximum_sparse_components_ = 12;
    double maximum_sparse_fraction_ = .018;
    std::size_t minimum_neighbor_prints_ = 3;
    std::size_t maximum_known_prints_ = 32;
    int neighbor_radius_sides_ = 4;
    int minimum_local_padding_px_ = 20;
    int local_threshold_window_ = 9;
    int local_threshold_bias_ = 5;
    int ink_threshold_ = 120;
    int guide_stride_px_ = 2;
    float minimum_refit_shift_px_ = 4;
};
namespace detail {
/// Append verified dark prints from eligible photographic backgrounds.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: A bright photograph and initial detections. Example output: Supplemented
/// detections.
class CpuPhotoPrintSearch {
public:
    /// Initialize the reader.
    /// @param options Search settings copied into this instance.
    /// Example input: Default options. Example output: A reader with empty history.
    explicit CpuPhotoPrintSearch(CpuPhotoPrintOptions options);
    ~CpuPhotoPrintSearch();
    /// Verify additional photographic candidates in the current frame.
    /// @param gray Native Gray8 image.
    /// @param result Receives additional verified prints beside the existing detections.
    /// Example input: A frame over the size limit. Example output: The original detections.
    void supplement(const cv::Mat& gray, CpuVideoResult& result);
    void reset() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
