// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>
#include "cpu_video_alignment.hpp"

namespace aruco3cuda::cpu {
/// Native payload variation below which the 36 projected cell centers need checking.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: an extent of 20 px with defaults.
/// Example output: a minimum of three transitions.
struct CpuDistantPayloadOptions {
    int minimum_span_ = 6;
    int maximum_span_ = 32;
    int peak_luma_divisor_ = 4;
    int minimum_cell_span_ = 2;
    int small_side_px_ = 24;
    int small_transitions_ = 3;
    int large_transitions_ = 6;
};

/// Recover an isolated oblique print and refine its border under mixed camera illumination.
/// Ownership: stores its settings by value. Synchronization: plain host values.
/// Example input: a shadow with a 40-level ink threshold.
/// Example output: a bounded search for a tag on the dark backing.
struct CpuObliquePrintOptions {
    int shadow_threshold_ = 40;
    int maximum_shadow_luma_ = 128;
    int minimum_shadow_edges_per_mille_ = 40;
    double maximum_shadow_aspect_ = 3.;
    int maximum_camera_dark_luma_ = 80;
    int maximum_camera_bright_luma_ = 208;
    int minimum_camera_span_ = 48;
    int minimum_camera_edges_per_mille_ = 60;
    int minimum_rim_side_px_ = 24;
    int maximum_rim_side_px_ = 256;
    float minimum_rim_shift_px_ = .35F;
    float boundary_shift_ratio_ = .016F;
};

/// Source-pixel bounds for checking distant prints on textured camera frames.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default frame limits.
/// Example output: eligible areas from 600000 to 2359296 pixels.
struct CpuDistantPrintOptions {
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2359296;
    int maximum_known_side_px_ = 48;
    int minimum_component_side_px_ = 7;
    int maximum_component_side_px_ = 46;
    int compact_side_px_ = 25;
    int component_padding_px_ = 4;
    int compact_edge_votes_ = 12;
    int oblique_edge_votes_ = 5;
    int component_edge_contrast_ = 12;
    int band_radius_per_mille_ = 80;
    int row_stride_px_ = 12;
    int maximum_border_span_px_ = 32;
    int border_edge_contrast_ = 18;
    int band_edge_votes_ = 10;
    int band_padding_px_ = 8;
    int dark_threshold_ = 128;
    int minimum_ring_matches_ = 28;
    int minimum_decode_contrast_ = 30;
    int maximum_code_errors_ = 2;
    int shadow_sample_stride_px_ = 2;
    std::optional<CpuDistantPayloadOptions> payload_ = CpuDistantPayloadOptions{};
    CpuCameraTextureOptions search_texture_{110, 34, 40, 12};
    CpuCameraTextureOptions cut_texture_{40, 34, 40, 12};
    std::optional<CpuObliquePrintOptions> oblique_ = CpuObliquePrintOptions{};
};
namespace detail {
bool valid_distant_print_options(const CpuDistantPrintOptions& options) noexcept;

/// Bounds from the native tile pass on the current full frame.
/// Ownership: owns the options and accepted source rectangles.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a compact rectangle within the size and aspect limits.
/// Example output: one additional candidate box.
struct DistantPrintRegions {
    CpuDistantPrintOptions options_;
    std::vector<cv::Rect> boxes_;
    /// Keep a native rectangle when its dimensions and aspect ratio qualify.
    /// @param bounds Candidate rectangle in source pixels.
    /// Example input: a 12×12 rectangle with default bounds. Example output: one stored rectangle.
    void add(cv::Rect bounds);
    /// Check native contrast across the four sides of a component.
    /// @param image Current Gray8 frame.
    /// @param box Component bounds in source pixels.
    /// @return Whether enough sides have the configured dark-to-light contrast.
    /// Example input: a component on a flat patch. Example output: false.
    bool supports_component(const cv::Mat& image, cv::Rect box) const;
    bool supports_payload(const cv::Mat& image, const std::array<cv::Point2f, 4>& corners,
                          int shortest_extent) const;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
