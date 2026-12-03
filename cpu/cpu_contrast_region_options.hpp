// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace aruco3cuda::cpu {

/// Geometry and luminance gates for large high-contrast prints on a midtone field.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default sampling settings.
/// Example output: one guide sample per 32 source pixels.
struct CpuContrastRegionOptions {
    /// Ordinary large-image scale to use with the companion when the base detector uses
    /// its standard ratio. Set to 0.05 to retain the standalone ArUco3 search scale.
    float default_marker_length_ratio_ = .06F;
    int sample_step_px_ = 32;
    int background_tail_percent_ = 10;
    int minimum_background_luma_ = 60;
    int maximum_background_luma_ = 202;
    int maximum_background_span_ = 75;
    int excursion_levels_ = 36;
    int minimum_extent_samples_ = 5;
    float maximum_region_fraction_ = .2F;
    float maximum_aspect_ratio_ = 3.F;
    int padding_samples_ = 1;
};

}  // namespace aruco3cuda::cpu
