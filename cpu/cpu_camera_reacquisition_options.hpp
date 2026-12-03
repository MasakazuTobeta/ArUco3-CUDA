// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace aruco3cuda::cpu {

/// Bounds for an additive retry of a previously decoded print on a returning view.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: the default maximum lag. Example output: a six-frame search window.
struct CpuCameraReacquisitionOptions {
    static constexpr unsigned kMaximumLagFrames = 6;
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2400000;
    std::size_t maximum_current_detections_ = 4;
    int minimum_marker_side_px_ = 64;
    int maximum_marker_side_px_ = 132;
    unsigned maximum_lag_frames_ = kMaximumLagFrames;
    int minimum_view_change_levels_ = 8;
    int maximum_view_difference_levels_ = 6;
    int minimum_edge_contrast_ = 19;
    int minimum_supported_edges_ = 2;
    int minimum_seed_ring_matches_ = 20;
    int minimum_payload_ring_matches_ = 26;
    float minimum_seed_contrast_ = 14;
    float minimum_payload_contrast_ = 20;
    float probe_shift_sides_ = .07F;
    float crop_margin_sides_ = .3F;
    int maximum_crop_pixels_ = 64000;
};

}  // namespace aruco3cuda::cpu
