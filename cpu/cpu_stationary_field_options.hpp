// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace aruco3cuda::cpu {

/// Thresholds and budgets for finding changed prints on a noisy stationary background.
/// Ownership: value settings. Synchronization: read by the CPU detector.
/// Example input: set adaptive_minimum_residual_ to zero. Example output: adaptive sampling
/// disabled.
struct CpuStationaryNoiseOptions {
    bool enabled_ = true;
    int maximum_reference_age_ = 18;
    /// Mean absolute native Laplacian for the adaptive eight-row guide. Zero disables it.
    int adaptive_minimum_residual_ = 32;
    /// Minimum distributed residual for moderate read noise. Zero disables this extension.
    int moderate_minimum_residual_ = 16;
    int moderate_surround_range_ = 13;
    /// Absolute expiry, even when quiet observations renew the short reference lifetime.
    int maximum_adaptive_reference_age_ = 72;
    int adaptive_minimum_print_side_px_ = 20;
    int cold_difference_levels_ = 4;
    /// Check remaining isolated changes at native resolution on quiet quarter-size guides.
    bool confirm_quiet_cold_frame_ = true;
    int maximum_cold_witnesses_ = 2;
    /// Verify small changes near a physical boundary using a locally normalized proposal.
    bool enhance_edge_changes_ = true;
    /// Recenter verified edge prints from current differences and check clipped ink.
    bool track_edge_changes_ = true;
    int edge_darkening_levels_ = 24;
    int edge_minimum_run_px_ = 4;
    int edge_minimum_print_side_px_ = 10;
    int edge_maximum_tracked_side_px_ = 96;
    int maximum_edge_side_cells_ = 22;
    int maximum_edge_area_cells_ = 160;
    float edge_contrast_gain_ = 3.F;
    int difference_levels_ = 5;
    int minimum_component_area_ = 36;
    int edge_proposal_padding_px_ = 12;
    int minimum_unexplained_side_ = 3;
    float maximum_changed_fraction_ = .08F;
    float maximum_crop_fraction_ = .2F;
    float paper_margin_factor_ = 1.5F;
    float residual_gain_ = 6.F;
};

/// Bounds for empty acquisition on softly lit surfaces with narrow directional strokes.
/// Ownership: value settings. Synchronization: read by the CPU detector.
/// Example input: enabled_ = false. Example output: directional-field acquisition disabled.
struct CpuDirectionalFieldOptions {
    bool enabled_ = true;
    int minimum_span_ = 20;
    int maximum_span_ = 126;
    int sample_step_ = 24;
    int illumination_curvature_ = 14;
    int maximum_irregular_samples_ = 14;
    int guide_difference_ = 4;
    int minimum_corner_support_ = 10;
    int native_step_ = 32;
    int native_corner_step_ = 20;
    float view_difference_ = 1.5F;
    float minimum_changed_view_fraction_ = .125F;
};

/// Photometric and temporal gates for the fixed-camera tag36h11 companion.
/// Ownership: contains both field option sets by value. Synchronization: read by the CPU detector.
/// Example input: medium_smooth_background_ = false. Example output: medium-plane search skips this
/// gate.
struct CpuStationaryFieldOptions {
    /// Certify a smooth empty surround before searching for newly dark prints.
    CpuStationaryNoiseOptions noise_{};
    CpuDirectionalFieldOptions directional_{};
    bool smooth_background_ = true;
    bool regional_texture_search_ = true;
    /// Let an established stationary frame or independently confirmed noise field finish fine
    /// search.
    bool early_reference_ = true;
    /// Follow current changes on a textured field after all acquisition routes found it empty.
    bool early_textured_reference_ = true;
    /// Admit strong projective prints only after an empty acquisition on the fine plane.
    int strong_reference_minimum_side_px_ = 60;
    int strong_reference_minimum_contrast_ = 40;
    int strong_reference_minimum_residual_ = 4;
    float strong_reference_changed_fraction_ = .30F;
    float strong_reference_crop_fraction_ = .50F;
    /// Upper pixel budget for small, smooth empty-field acquisition. Zero disables it.
    unsigned compact_reference_maximum_pixels_ = 512U * 1024U;
    /// Integrate native edges on prints up to this side length. Zero disables the fit.
    float compact_refit_maximum_side_px_ = 24;
    /// Try fixed-camera verification before other medium-plane searches on smooth fields.
    bool medium_smooth_background_ = true;
    /// Use the native smooth-surround verifier on the largest search plane.
    bool large_smooth_background_ = true;
    int medium_edge_difference_ = 5;
    int medium_maximum_edges_per_mille_ = 32;
    /// Minimum native side for the smooth optical edge fit, or zero to use the ordinary fit.
    int medium_refine_minimum_side_px_ = 96;
    int minimum_background_luma_ = 65;
    int maximum_background_luma_ = 210;
    int minimum_background_span_ = 6;
    int maximum_background_span_ = 105;
    int strong_edge_difference_ = 16;
    int maximum_strong_edges_per_mille_ = 125;
    int stable_difference_ = 6;
    int noisy_stable_difference_ = 24;
    int maximum_changed_per_mille_ = 100;
    float bright_surround_margin_ratio_ = .25F;
};

}  // namespace aruco3cuda::cpu
