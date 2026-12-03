// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace aruco3cuda::cpu {
/// Bound a native camera-translation estimate and current-frame ROI verification.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: A 4 px guide stride. Example output: Samples spaced four source pixels apart.
struct CpuRegisteredRegionOptions {
    /// Use an empty large-frame observation to verify weak translation and read local prints.
    bool use_large_empty_reference_ = true;
    std::size_t minimum_frame_pixels_ = 6000000;
    /// Smaller frames can use a reference established by an empty ordinary detection.
    /// Set this to zero to disable that mode.
    std::size_t minimum_empty_reference_pixels_ = 600000;
    double empty_reference_maximum_changed_fraction_ = .15;
    /// Minimum net signed gain divided by the square root of the informative votes.
    double empty_reference_confirmation_score_ = 4.5;
    int empty_reference_padding_limit_px_ = 32;
    int empty_reference_normalization_area_ = 24000;
    /// Upper side length for a current-pixel retry around an earlier small print. Zero disables it.
    int maximum_reacquisition_side_px_ = 64;
    int guide_stride_px_ = 4;
    int search_radius_px_ = 4;
    int maximum_shift_px_ = 22;
    int anchor_interval_ = 8;
    int minimum_textured_samples_ = 12;
    int minimum_local_change_ = 8;
    int maximum_mean_registration_error_ = 4;
    /// Minimum net fraction of samples favoring motion over the stationary camera model.
    double minimum_motion_support_ = 0.125;
    int residual_threshold_ = 14;
    double maximum_changed_fraction_ = 1. / 15.;
    int maximum_regions_ = 96;
    int minimum_padding_px_ = 20;
    int maximum_padding_px_ = 100;
    int local_normalization_area_ = 14000;
    int upsample_area_ = 90000;
};
}  // namespace aruco3cuda::cpu
