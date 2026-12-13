// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "aruco3cuda/apriltag/small_cpu/read_noise_config.hpp"

#include <array>

namespace aruco3cuda::apriltag_small_cpu {

// The Kalibr AprilGrid layout has two black border cells around a 6 x 6 payload.
// Pitch is the distance between neighbouring centres in printed marker widths.
struct KalibrGridConfig {
    bool enabled_ = true;
    int proposal_dark_level_ = 40;
    int preview_dark_level_ = 76;
    int preview_short_side_ = 256;
    int maximum_component_side_px_ = 300;
    float grid_pitch_ = 1.30F;
    float pitch_tolerance_ = .08F;
    /// Recheck supported sites with a locally fitted native-image grid under distortion.
    bool curved_grid_completion_ = true;
    float minimum_decode_contrast_ = 12.F;
    int maximum_corrected_bits_ = 1;
};

/// Local-contrast proposals for sparse edges on smooth gradients. Geometry is verified in Gray8.
struct SparseFaintConfig {
    /// Short side of the proposal image in pixels. Zero disables sparse proposals.
    int guide_side_px_ = 120;
    /// Use the ordinary guide first above this source-pixel sampling interval.
    int maximum_initial_step_px_ = 6;
    /// Maximum fraction (per thousand) of sampled neighbour differences above the noise floor.
    int maximum_changed_per_mille_ = 50;
    float maximum_box_aspect_ratio_ = 2.2F;
    float minimum_hull_fill_ = .68F;
};

/// Supplemental source-verified search for exposed prints under distributed sensor noise.
struct NoisyPrintConfig {
    bool enabled_ = true;
    int minimum_noisy_patches_per_mille_ = 750;
    int maximum_dark_patches_per_mille_ = 100;
    float minimum_noise_sigma_ = 1.0F;
    int maximum_ink_luma_ = 127;
    int minimum_local_contrast_ = 30;
};

/// Native outer-edge fit for detections of large prints.
struct LargeTagRefinementConfig {
    bool enabled_ = true;
    /// Minimum frame area for the ordinary search. The large-board route uses straight rails.
    std::size_t minimum_frame_pixels_ = 6000000;
    std::size_t maximum_tags_ = 16;
    float minimum_side_px_ = 55.F;
    float minimum_short_to_long_ratio_ = .56F;
    int search_radius_px_ = 9;
    float maximum_corner_motion_px_ = 11.F;
    float maximum_quadratic_px_ = 4.5F;
    float minimum_blur_ratio_ = 1.35F;
    int minimum_ring_matches_ = 23;
    float minimum_decode_contrast_ = 12.F;
    /// Straight board rails use native scan lines at this spacing. Zero uses bilinear profiles.
    int board_scanline_spacing_px_ = 6;
};

/// Native corner refinement of detections within configured image and tag sizes.
struct SmallTagRefinementConfig {
    bool enabled_ = true;
    std::size_t minimum_frame_pixels_ = 6000000;
    float minimum_side_px_ = 10.5F;
    float maximum_side_px_ = 92.F;
    /// Maximum border midpoint error relative to the measured ink-to-paper contrast.
    float maximum_relative_residual_ = .075F;
};

/// Native retry around a single changed region in a stationary view.
struct StationaryPatchRetryConfig {
    /// Set to false to use the ordinary changed-region search alone.
    bool enabled_ = true;
    std::size_t minimum_frame_pixels_ = 6000000;
    int minimum_change_side_px_ = 96;
    /// Smaller empty regions get a wider margin to include a whole print outline.
    int small_change_limit_px_ = 256;
    int maximum_change_side_px_ = 768;
    int minimum_ring_matches_ = 25;
    float minimum_decode_contrast_ = 12.F;
};

/// Optional fixed-camera discovery from changes against a previously empty textured view.
struct StationaryPrintConfig {
    int difference_levels_ = 4;
    int minimum_guide_side_px_ = 5;
    int minimum_textured_tiles_ = 4;
    int maximum_unexplained_samples_ = 30;
    float maximum_changed_fraction_ = 1.F / 12;
    int native_radius_px_ = 6;
    int samples_per_edge_ = 36;
    float maximum_rail_residual_ = .04F;
    /// Margin around a verified print where bright changes can be explained by its paper.
    float bright_surround_margin_ratio_ = 0;
    /// Search changed textured regions with an eight-pixel phase guide and recheck clipped edges.
    bool regional_texture_search_ = false;
    int edge_padding_cells_ = 12;
    float maximum_edge_search_fraction_ = .15F;
};

/// Bounded discovery from fully searched empty scenes with small, isolated changes.
struct LockedWideConfig {
    std::size_t minimum_frame_pixels_ = 5000000;
    std::size_t maximum_frame_pixels_ = 12000000;
    int maximum_changed_tiles_ = 40;
    int region_padding_px_ = 12;
    int maximum_region_side_px_ = 176;
    unsigned maximum_reference_age_ = 32;
    int residual_luma_delta_ = 9;
    int maximum_unexplained_px_ = 24;
    /// Legacy outline-search limit, retained for configuration compatibility.
    float minimum_outline_area_px2_ = 110.F;
    /// Retained for configuration compatibility with the former optical fit.
    float optical_short_side_px_ = 19.F;
    float maximum_opposite_side_ratio_ = 1.18F;
    /// Retained for configuration compatibility with the former optical fit.
    int maximum_optical_hypotheses_ = 2;
};

/// Frame area limits for automatic reference acquisition on noisy stationary backgrounds.
/// Ownership: value settings. Synchronization: read by the detector at construction.
/// Example input: minimum_frame_pixels_ = 800000. Example output: only larger frames can seed
/// a noise reference.
struct NoisyReferenceConfig {
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2600000;
};

/// Select source-frame print acquisition in textured camera footage.
/// Ownership: value settings. Synchronization: read at detector construction.
/// Example input: minimum_edges_per_mille_ = 80. Example output: admit frames with at least
/// eighty significant local intensity changes per thousand samples.
struct CameraPrintConfig {
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2359296;
    int minimum_luma_span_ = 60;
    int minimum_edges_per_mille_ = 60;
    /// Require a mixture of midtones, highlights and shadows for regular acquisition.
    int minimum_midtone_per_mille_ = 120;
    int maximum_midtone_per_mille_ = 800;
    int dim_maximum_luma_ = 40;
    int dim_minimum_luma_span_ = 12;
    int native_entry_side_px_ = 48;
    int native_exit_side_px_ = 128;
    std::size_t maximum_sparse_tags_ = 16;
    /// Frames without a reliable translation needed before skipping ordinary discovery.
    /// Zero always allows the camera result to replace ordinary discovery.
    int minimum_displaced_frames_ = 2;
    /// Established camera acquisition survives up to this many aligned frames.
    int maximum_aligned_frames_ = 4;
    /// Darker row-band retry for small prints. Zero disables the retry.
    int secondary_band_threshold_ = 96;
    int secondary_band_stride_px_ = 6;
    /// Admit the darker pass when a decoded seed has an edge at most this long.
    int secondary_band_seed_side_px_ = 12;
};

/// Bounds for current-frame discovery around small repeated-field proposals.
/// Ownership: value settings. Synchronization: read at detector construction.
/// Example input: maximum_cached_crops_ = 0. Example output: verify without reuse.
struct FieldCropConfig {
    std::size_t minimum_frame_pixels_ = 250000;
    std::size_t maximum_frame_pixels_ = 2359296;
    std::array<int, 2> luma_thresholds_ = {96, 128};
    std::array<float, 2> minimum_proposal_area_px2_ = {100.F, 64.F};
    float maximum_proposal_area_px2_ = 529.F;
    int maximum_seed_side_px_ = 22;
    int maximum_registered_region_side_px_ = 144;
    int minimum_decode_contrast_ = 8;
    int maximum_tiny_side_px_ = 20;
    std::size_t maximum_cached_crops_ = 96;
};

/// Admit repeated-word discovery on textured frames with visible midtone variation.
/// Ownership: value settings. Synchronization: set before constructing the video detector.
/// Example input: minimum_edges_per_mille_ = 150. Example output: textured frames may be searched.
struct RepeatedFieldConfig {
    int minimum_cell_contrast_ = 8;
    int maximum_border_errors_ = 12;
    int maximum_corrected_bits_ = 3;
    float scout_expansion_px_ = .9F;
    int minimum_edges_per_mille_ = 150;
    int minimum_luma_span_ = 32;
    unsigned retry_interval_ = 8;
    /// Clear to retain the band search without additional native crops.
    std::optional<FieldCropConfig> native_crops_ = FieldCropConfig{};
};

/// Frame bounds for verified stationary acquisition on a weakly lit gradient.
/// Ownership: value settings. Synchronization: read by the detector at construction.
/// Example input: maximum_frame_pixels_ = 1000000. Example output: 1080p views use ordinary
/// discovery.
struct GradientReferenceConfig {
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2600000;
};

/// Limits for recovering weak prints from a bounded crop after motion alignment.
/// Ownership: value settings. Synchronization: read by the detector at construction.
/// Example input: maximum_change_side_px_ = 96. Example output: only smaller regions
/// use the additional paper-outline search.
struct CompactPrintConfig {
    std::size_t minimum_frame_pixels_ = 600000;
    std::size_t maximum_frame_pixels_ = 2600000;
    int maximum_change_side_px_ = 128;
    int minimum_decode_contrast_ = 8;
};

/// Bound work and photometric evidence on recurring camera scenes.
/// Ownership: value settings. Synchronization: read at detector construction.
/// Example input: retry_visits_ = 8. Example output: ordinary search on eight visits after
/// repeated declines.
struct ReturningViewConfig {
    int maximum_declines_ = 2;
    int retry_visits_ = 8;
    int maximum_changed_regions_ = 40;
    int guide_change_levels_ = 9;
    int native_change_levels_ = 7;
    float minimum_payload_contrast_ = 25.F;
};

/// Controls for the single-threaded, ordered-frame tag36h11 search.
struct VideoConfig {
    int full_search_interval_ = 24;
    int quiet_difference_ = 2;
    int noisy_difference_ = 22;
    int changed_region_padding_px_ = 23;
    int maximum_changed_regions_ = 5;
    int maximum_upsample_area_px_ = 30000;
    int full_frame_local_window_ = 0;
    int patch_local_window_ = 3;
    int alternate_contour_threshold_ = 148;
    int full_frame_alignment_side_px_ = 90;
    int smooth_low_percentile_floor_ = 120;
    int smooth_high_percentile_ceiling_ = 214;
    int smooth_minimum_luma_span_ = 35;
    int smooth_max_rough_per_mille_ = 64;
    int smooth_hysteresis_levels_ = 8;
    int bright_field_minimum_ = 190;
    int border_pyramid_reference_side_ = 480;
    /// Former boundary tile filter. The detector validates it for compatibility.
    int border_tile_contrast_ = 24;
    int isolated_luma_margin_ = 32;
    int isolated_dark_per_mille_ = 4;
    int maximum_isolated_regions_ = 12;
    int kalibr_field_low_ = 40;
    int kalibr_field_high_ = 165;
    int kalibr_light_level_ = 130;
    int kalibr_minimum_dark_per_mille_ = 400;
    int kalibr_minimum_light_per_mille_ = 18;
    int kalibr_minimum_rough_per_mille_ = 80;
    int isolated_guide_side_px_ = 180;
    int isolated_fine_per_mille_ = 12;
    int isolated_residual_contrast_ = 12;
    int faint_background_difference_ = 3;
    int faint_guide_side_px_ = 180;
    int faint_maximum_scene_span_ = 128;
    int faint_background_window_ = 15;
    int faint_decode_contrast_ = 8;
    BorderConfig boundary_ = [] {
        BorderConfig config;
        config.grid_refinement_passes_ = 1;
        config.packed_contours_ = true;
        config.fit_only_corrected_candidates_ = true;
        return config;
    }();
    BorderConfig midtone_boundary_ = [] {
        BorderConfig config;
        config.luma_threshold_ = 75;
        config.maximum_strip_depth_px_ = 150;
        config.window_margin_px_ = 96;
        config.maximum_window_pixels_per_side_ = 180000;
        config.maximum_candidates_per_side_ = 24;
        config.grid_refinement_passes_ = 1;
        config.packed_contours_ = true;
        return config;
    }();
    int secondary_ink_threshold_ = 44;
    int midtone_boundary_reference_side_ = 400;
    int midtone_boundary_ceiling_ = 170;
    int border_surround_minimum_ = 150;
    int border_surround_maximum_span_ = 56;
    int pan_strip_width_px_ = 288;
    int pan_strip_threshold_ = 120;
    /// Minimum edge contrast for supplemental local thresholds. Zero disables this pass.
    int pan_photometric_minimum_contrast_ = 28;
    int gradient_max_rough_per_mille_ = 24;
    /// Former uniform-raster search limit, retained for configuration compatibility.
    int uniform_field_maximum_span_ = 3;
    std::size_t dense_count_ = 6;
    int large_board_dark_limit_ = 24;
    int large_board_bright_floor_ = 200;
    int large_board_midtones_per_mille_ = 150;
    int large_board_max_rough_per_mille_ = 140;
    int board_background_floor_ = 80;
    int board_dark_level_ = 60;
    int board_light_level_ = 170;
    int board_region_padding_px_ = 96;
    double compact_board_area_ratio_ = 0.6;
    int dense_maximum_side_px_ = 80;
    std::size_t dense_seed_count_ = 3;
    int board_search_hold_frames_ = 7;
    KalibrGridConfig kalibr_{};
    /// Near-frame margin as a fraction of one printed side, with an eight-pixel minimum.
    /// Zero disables this native edge fit on fully visible midtone tags.
    float midtone_edge_refinement_margin_ratio_ = .20F;
    /// Minimum nearest-neighbor distance in tag widths for a sparse native board probe.
    /// Zero preserves the independent automatic and dense searches.
    float dispersed_seed_spacing_sides_ = 6.F;
    /// Minimum sampled density (per thousand) of moderate intensity steps for adaptive proposals.
    int faint_minimum_moderate_per_mille_ = 4;
    /// Fit diffuse source-pixel transitions on structured, moderate-contrast backgrounds.
    bool refine_diffuse_edges_ = true;
    SparseFaintConfig sparse_faint_{};
    /// Density of two-axis native intensity changes for averaging the local-mean guide.
    /// Zero disables this averaging.
    int adaptive_average_minimum_noise_per_mille_ = 40;
    /// Maximum additional source-verified corner displacement in printed cells (0 disables it).
    float maximum_diffuse_reseed_cells_ = .70F;
    ReadNoiseConfig read_noise_{};
    NoisyPrintConfig noisy_print_{};
    /// Recheck rejected component fits in the ordinary frame and patch searches.
    LocalPayloadFitConfig local_payload_fit_{};
    LargeTagRefinementConfig large_tag_refinement_{};
    StationaryPatchRetryConfig stationary_patch_retry_{};
    SmallTagRefinementConfig small_tag_refinement_{};
    /// Acquire a quarter-scale background on textured, tag-free frames for a fixed camera.
    /// Full-frame discovery recurs at full_search_interval_ and on ambiguous changes.
    std::optional<StationaryPrintConfig> stationary_print_;
    /// Use a certified empty noisy background to constrain current-frame decoding.
    /// Reset this setting to disable it. Explicit stationary_print_ takes precedence.
    std::optional<NoisyReferenceConfig> noisy_reference_{NoisyReferenceConfig{}};
    /// Use a validated smooth or textured gradient background to guide current-frame searches.
    /// Reset this setting to disable it. Explicit stationary_print_ takes precedence.
    std::optional<GradientReferenceConfig> gradient_reference_{GradientReferenceConfig{}};
    /// Legacy compact-print limits. The detector validates them for compatibility.
    std::optional<CompactPrintConfig> compact_prints_{CompactPrintConfig{}};
    /// Legacy camera-specific limits. The detector validates them for compatibility.
    std::optional<CameraPrintConfig> camera_prints_ = CameraPrintConfig{};
    /// A disengaged option uses ordinary acquisition on every view.
    std::optional<ReturningViewConfig> returning_views_ = ReturningViewConfig{};
    /// Clear to disable locked wide-scene reference discovery.
    std::optional<LockedWideConfig> locked_wide_ = LockedWideConfig{};
    /// Legacy repeated-field limits. The detector validates them for compatibility.
    std::optional<RepeatedFieldConfig> repeated_field_ = RepeatedFieldConfig{};
    /// Refine detections near image boundaries. The field retains its original name.
    bool refine_repeated_or_boundary_ = true;
    /// Longest side eligible for clipped-grid recovery. Zero keeps only the sharp fit.
    unsigned int clipped_grid_maximum_side_px_ = 128;
};

/// Detects tags in a Gray8 video on one calling thread. Each result is decoded
/// from the current frame. The detector owns its history and borrows no input
/// storage between calls. Use a separate instance for each concurrent stream.
class VideoDetector {
public:
    explicit VideoDetector(const VideoConfig& config = {});
    ~VideoDetector();
    VideoDetector(const VideoDetector&) = delete;
    VideoDetector& operator=(const VideoDetector&) = delete;

    /// Accepts the same nonempty, possibly pitched Gray8 inputs as Detector.
    /// A size change starts a new sequence. Invalid inputs throw std::invalid_argument.
    std::vector<Detection> detect(const cv::Mat& gray);
    /// Discards the previous stream, including the full-frame search phase.
    void reset() noexcept;
    /// The last result accounted for current changes against a searched stationary frame.
    bool used_stationary_reference() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aruco3cuda::apriltag_small_cpu
