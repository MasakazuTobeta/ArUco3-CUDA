// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <optional>

namespace aruco3cuda {
struct DetectorConfig;
namespace cpu {
struct CpuOptions;

/// Local-threshold acquisition for small tag prints in camera images.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default native tile size. Example output: 32-pixel tiles.
struct CpuNativeTileOptions {
    int tile_side_px_ = 32;  ///< Multiple of 16, in source pixels.
    int dim_contrast_floor_ = 8;
    int contrast_floor_ = 64;
    int minimum_component_side_ = 6;  ///< In the native-column, two-row mask.
    int maximum_component_side_ = 600;
    double maximum_component_aspect_ = 4.2;
    double minimum_component_fill_ = .15;
    double maximum_component_fill_ = .98;
    double minimum_quad_hull_ratio_ = .75;
    float short_fit_max_diagonal_px_ = 64;
    float subpixel_max_diagonal_px_ = 45;  ///< Zero disables the tag36h11 cell-center retry.
    int subpixel_max_code_errors_ = 1;     ///< Also limited by the dictionary correction rate.
    int subpixel_max_border_errors_ = 4;   ///< Maximum white cells in the 28-cell outer ring.
};

/// Three Gray8 luminance masks for same-frame ArUco candidate acquisition.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default thresholds. Example output: three Gray8 masks at levels 64, 128 and 192.
struct CpuExposureBracketOptions {
    int prefit_stride_px_ = 0;  ///< Nonzero fits source edges before verifying the border.
    int mask_count_ = 3;        ///< Number of exposure levels, starting at the darkest.
    std::array<int, 3> thresholds_ = {64, 128, 192};
    std::array<int, 3> sample_strides_px_ = {2, 4, 4};
    int minimum_ring_matches_ = 22;  ///< Of 32 samples around the printed border.
    float minimum_ring_contrast_ = 15.0F;
    /// Use local illumination and two-row pooling in place of the three global masks.
    std::optional<CpuNativeTileOptions> native_tiles_;
    double maximum_component_aspect_ = 2.1;  ///< Applies to the global luminance masks.
};

/// Configure centered native-image payload sampling and exposure-bracket acquisition.
/// This profile uses the ordinary ArUco dictionary and corner ordering.
/// @param config Detector configuration to update.
/// @param options CPU options to update.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: default configuration and options.
/// Example output: three global luminance masks enabled.
void configure_exposure_bracket(DetectorConfig& config, CpuOptions& options);

/// Configure source-image ArUco decoding with local native-column candidates.
/// @param config Detector configuration to update.
/// @param options CPU options to update.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: default configuration and options.
/// Example output: local native-column proposals enabled.
void configure_native_tiles(DetectorConfig& config, CpuOptions& options);

}  // namespace cpu
}  // namespace aruco3cuda
