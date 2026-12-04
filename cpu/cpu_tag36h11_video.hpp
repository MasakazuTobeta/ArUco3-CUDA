// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include "cpu_camera_reacquisition_options.hpp"
#include "cpu_contrast_region_options.hpp"
#include "cpu_cut_print_search.hpp"
#include "cpu_distant_print_options.hpp"
#include "cpu_photo_print_search.hpp"
#include "cpu_registered_region_options.hpp"
#include "cpu_repeated_print_search.hpp"
#include "cpu_returning_view_guard.hpp"
#include "cpu_returning_view_search.hpp"
#include "cpu_sparse_ink_region.hpp"
#include "cpu_stationary_field_options.hpp"
#include "cpu_video_alignment.hpp"
#include "cpu_video_detector.hpp"

namespace aruco3cuda::cpu {

namespace detail {
class CpuStationaryFieldSearch;
class CpuContrastRegionSearch;
class CpuCompactBoardSearch;
class CpuTexturedBoundarySearch;
class CpuFineBoundarySearch;
class CpuDenseFieldSearch;
class CpuPanningFieldSearch;
class CpuPrintedBoardSearch;
class CpuSparseBoardSearch;
class CpuRegisteredRegionSearch;
class CpuCameraReacquisition;
class CpuDistantPrintSearch;
}  // namespace detail

enum class Tag36h11Search {
    kSourceGrid,
    kSmallRegions,
    kBoundaryGuide,
    kLocalComponents,
    kMultiscaleComponents,
    kMediumComponents
};

/// Full-image and regional settings for a single ordered CPU detector.
struct Tag36h11SearchConfig {
    DetectorConfig detector_;
    CpuVideoOptions video_;
};

/// Return editable settings for the named tag36h11 search profile.
/// @param search Preset selecting a candidate search strategy.
/// @return Detector and video options for that preset.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: kBoundaryGuide. Example output: editable large-frame settings.
Tag36h11SearchConfig tag36h11_search_config(Tag36h11Search search);

/// Native component search for a compact group of small prints in a large frame.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: 96 px padding. Example output: a padded search window around a compact board.
struct CpuCompactBoardOptions {
    int sample_step_px_ = 24;
    int dark_level_ = 60;
    int light_level_ = 170;
    int padding_px_ = 96;
    double minimum_fill_ratio_ = .10;
    double minimum_junction_ratio_ = .20;
    double filled_grid_ratio_ = .50;
    double maximum_filled_aspect_ratio_ = 4;
    double maximum_area_ratio_ = .60;
    std::size_t minimum_tags_ = 8;
};

/// Luminance and edge constraints for inspecting camera images for a mixed-size printed board.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: maximum dark luma of 24. Example output: samples at or below 24 qualify as dark.
struct CpuPrintedBoardOptions {
    int maximum_dark_luma_ = 24;
    int minimum_light_luma_ = 200;
    int minimum_midtones_per_mille_ = 150;
    int maximum_edges_per_mille_ = 140;
    /// Native row or column spacing for straight edge fits. Zero selects bilinear profiles.
    int rail_sample_spacing_px_ = 6;
};

/// Admission and confirmation limits for fine-scale searches on smoothly illuminated boards.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: maximum_small_crops_ = 8. Example output: at most eight small crop retries.
struct CpuSparsePlaneOptions {
    std::size_t minimum_frame_pixels_ = 400000, maximum_frame_pixels_ = 2600000;
    int minimum_center_luma_ = 90, maximum_axis_gradient_ = 65, maximum_residual_ = 23;
    /// Native contrast and required run length along a sampled frame edge.
    int rim_contrast_ = 72, minimum_rim_run_ = 3;
    /// Minimum dominant luma population (of 32) and maximum nonlinear samples (of 12).
    int minimum_dominant_samples_ = 21, maximum_nonlinear_samples_ = 5;
    /// Coarse contour budgets for clutter filtering, strong reads and weak reads.
    std::size_t clutter_components_ = 24, maximum_strong_components_ = 1000,
                maximum_weak_components_ = 70;
    /// Only low-noise fields expose tiny unresolved regions to a native crop search.
    int maximum_crop_noise_ = 5, maximum_crop_residual_ = 6;
    /// Crop side in eight-pixel guide cells.
    int maximum_small_crop_side_ = 16;
    std::size_t maximum_small_crops_ = 8;
};

/// Select a dominant-background crop and check for unexplained foreground samples.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: fine_plane_ cleared. Example output: dominant-background search without plane
/// verification.
struct CpuSparseBoardOptions {
    int guide_stride_px_ = 12;
    int maximum_background_span_ = 48;
    int minimum_background_luma_ = 85;
    double maximum_crop_fraction_ = .18;
    /// Minimum separation of the two levels on a periodic background. Zero disables the check.
    int minimum_periodic_contrast_ = 72;
    /// Minimum interquartile luma span for the sensor-noise check. Zero disables the check.
    int minimum_noise_span_ = 10;
    /// Maximum local mean deviation in units of interquartile span divided by window width.
    double noise_window_scale_ = 2.75;
    /// Try a native decode of a single isolated guide quadrilateral before scanning its crop.
    bool decode_single_crop_ = true;
    /// Enable fine native verification of remaining ink on a fitted illumination plane.
    std::optional<CpuSparsePlaneOptions> fine_plane_ = CpuSparsePlaneOptions{};
};

/// Locate boundary prints whose dark ink and light cells contrast with a midtone surround.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: guide_short_side_px_ = 400. Example output: a 400 px short-side boundary guide.
struct CpuTexturedBoundaryOptions {
    int minimum_median_luma_ = 90, maximum_median_luma_ = 155, maximum_high_luma_ = 175;
    int maximum_rough_per_mille_ = 190;
    int interior_edge_contrast_ = 40, maximum_interior_edge_per_mille_ = 20;
    int edge_luma_drop_ = 45, minimum_rim_span_ = 18, minimum_rim_edge_contrast_ = 34;
    int guide_short_side_px_ = 400;
    int minimum_light_level_ = 100, maximum_dark_level_ = 89, cell_contrast_ = 30;
    std::array<int, 3> cell_radii_px_ = {4, 7, 11};
    int minimum_cell_samples_ = 5, maximum_regions_ = 6, minimum_region_padding_px_ = 32;
    int interior_clearance_ratio_ = 2;
    float maximum_clipped_side_ratio_ = 1.65F;
    std::array<int, 3> ink_levels_ = {69, 44, 87};
    int dark_exposure_floor_ = 35, light_exposure_floor_ = 50;
};

/// Verify partly visible tag36h11 prints against a bright, sparse foreground.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: bright_level_ = 140. Example output: a threshold for admitting bright-background
/// samples.
struct CpuFineBoundaryOptions {
    std::size_t maximum_frame_pixels_ = 1024U * 1024U;
    int bright_level_ = 140;
    int ink_level_ = 117;
    int foreground_level_ = 135;
    float refinement_convergence_px_ = .4F;
    int minimum_bright_percent_ = 90;
    int maximum_background_span_ = 56;
    bool verify_complex_field_ = true;
    float complex_field_payload_margin_cells_ = .5F;
    int foreground_stride_px_ = 6;
    float minimum_component_width_guide_px_ = 2.5F;
    float maximum_component_aspect_ = 4;
};

/// Admit a small translated view when native textured samples corroborate the same displacement.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: maximum_shift_px_ = 12. Example output: a bounded translation search.
struct CpuPanningFieldOptions {
    std::size_t maximum_frame_pixels_ = 512U * 1024U;
    int maximum_shift_px_ = 12;
    int minimum_gradient_ = 4;
    int minimum_anchors_ = 16;
    int minimum_agreement_percent_ = 90;
    int minimum_gain_percent_ = 20;
};

/// Seek a field of compact native-resolution tag36h11 prints after current-image evidence.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: tile_side_px_ = 96. Example output: 96 px native probe tiles.
struct CpuDenseFieldOptions {
    std::size_t minimum_frame_pixels_ = 256U * 1024U;
    std::size_t minimum_probe_frame_pixels_ = 512U * 1024U;
    int minimum_tags_ = 3;
    int minimum_field_tags_ = 8;
    int maximum_background_span_ = 80;
    int minimum_high_luma_ = 48;
    float maximum_seed_side_px_ = 64;
    int hold_frames_ = 3;
    int tile_side_px_ = 96;
    int probe_stride_px_ = 6;
    int probe_radius_px_ = 3;
    int minimum_axis_contrast_ = 22;
    int minimum_cross_contrast_ = 16;
    int maximum_probe_tiles_ = 6;
    int probe_padding_px_ = 16;
};

/// Configure view recognition separately from the current-image tag search.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: dense_probe_patch_contrast_ = 0. Example output: every ranked dense crop is
/// checked.
struct CpuReturningViewOptions {
    CpuReturningViewGuardOptions guard_;
    CpuReturningViewSearchOptions search_;
    /// Minimum mean contrast in a dense-field probe crop. Zero checks every ranked crop.
    int dense_probe_patch_contrast_ = 11;
};

/// Select the finest of the stride-two and stride-three searches whose plane fits the budget.
/// Zero always selects the large-frame search.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: returning_views_.emplace(). Example output: a detector configured to recognize
/// recurring views.
struct CpuTag36h11VideoOptions {
    /// On an unaligned medium frame, acquire candidates on the source image at
    /// three luminance levels. An empty value disables scene-cut acquisition.
    std::optional<CpuExposureBracketOptions> cut_exposure_ = CpuExposureBracketOptions{};
    /// Following a cut with small or absent prints, acquire with locally estimated thresholds.
    std::optional<CpuNativeTileOptions> cut_native_tiles_ = CpuNativeTileOptions{};
    float cut_small_entry_side_px_ = 48;
    float cut_small_exit_side_px_ = 128;
    std::size_t cut_dense_marker_count_ =
            16;  ///< Keep a full exposure pass on densely occupied cuts.
    CpuCameraTextureOptions camera_texture_;
    /// Check medium frames for a verified printed lattice. Empty disables this search.
    std::optional<CpuPrintedBoardOptions> printed_board_ = CpuPrintedBoardOptions{};
    /// Supplement large frames containing a compact verified board. Empty disables the search.
    std::optional<CpuCompactBoardOptions> compact_board_ = CpuCompactBoardOptions{};
    /// Verify compact tag36h11 fields at native resolution. Empty disables this search.
    std::optional<CpuDenseFieldOptions> dense_field_ = CpuDenseFieldOptions{};
    /// Use the first-party tag36h11 video search on verified small-frame pans.
    std::optional<CpuPanningFieldOptions> panning_field_ = CpuPanningFieldOptions{};
    /// Use half-scale proposals at verified bright boundaries. Empty disables this search.
    std::optional<CpuFineBoundaryOptions> fine_boundary_ = CpuFineBoundaryOptions{};
    /// Search compact light/dark cell groups on a textured field with visible rim ink.
    std::optional<CpuTexturedBoundaryOptions> textured_boundary_ = CpuTexturedBoundaryOptions{};
    /// After multiple current-frame reads of the same word, search their occupied band.
    std::optional<CpuRepeatedPrintOptions> repeated_prints_ = CpuRepeatedPrintOptions{};
    /// Verify a prior pose in current pixels after a return to a recent view. Empty disables it.
    std::optional<CpuCameraReacquisitionOptions> camera_reacquisition_ =
            CpuCameraReacquisitionOptions{};
    /// Search small dark components across repeated scene cuts. Empty disables the search.
    std::optional<CpuCutPrintOptions> cut_prints_ = CpuCutPrintOptions{};
    /// Read isolated ink on a bright flat field with the configured native tiles.
    std::optional<CpuSparseInkOptions> sparse_ink_ = CpuSparseInkOptions{};
    CpuVideoAlignmentOptions alignment_;
    /// Use the stationary-field verifier on the finest search plane. Empty disables it.
    std::optional<CpuStationaryFieldOptions> stationary_field_ = CpuStationaryFieldOptions{};
    /// Detect large, sparse dark/light prints against a midtone field. Empty disables it.
    std::optional<CpuContrastRegionOptions> contrast_regions_ = CpuContrastRegionOptions{};
    /// Read current-frame candidate regions after verifying camera translation against an owned
    /// reference.
    std::optional<CpuRegisteredRegionOptions> registered_regions_ = CpuRegisteredRegionOptions{};
    std::size_t max_local_plane_pixels_ = 256U * 1024U;
    Tag36h11SearchConfig local_ = tag36h11_search_config(Tag36h11Search::kMultiscaleComponents);
    Tag36h11SearchConfig medium_ = tag36h11_search_config(Tag36h11Search::kMediumComponents);
    Tag36h11SearchConfig large_ = tag36h11_search_config(Tag36h11Search::kBoundaryGuide);
    /// Check unclaimed medium frames for isolated native prints. Empty disables this search.
    std::optional<CpuSparseBoardOptions> sparse_board_ = CpuSparseBoardOptions{};
    /// Inspect bright photographic fields for additional native-verified prints.
    std::optional<CpuPhotoPrintOptions> photo_prints_ = CpuPhotoPrintOptions{};
    /// Confirm compact or distant current-frame prints on textured cuts. Empty disables the search.
    std::optional<CpuDistantPrintOptions> distant_prints_ = CpuDistantPrintOptions{};
    /// Optionally acquire from current pixels after observing repeated changes between camera
    /// views.
    std::optional<CpuReturningViewOptions> returning_views_;
    /// Report the large-image ArUco3 search scale after applying an enabled companion's default.
    /// A nonstandard ratio explicitly set in large_.detector_ takes precedence.
    float effective_large_marker_length_ratio() const noexcept;
};

/// Ordered host detector for tag36h11. All search profiles remain configured.
/// The caller serializes all calls to an instance. Inputs are borrowed only during detection.
/// Ownership: owns search stages and their stream history. Synchronization: synchronous; serialize
/// calls per instance. This applies to all public member functions. Example input: ordered Gray8
/// images. Example output: current-frame IDs and corners.
class CpuTag36h11VideoDetector {
public:
    CpuTag36h11VideoDetector();
    ~CpuTag36h11VideoDetector();
    /// Configure all profiles. A failed reconfiguration leaves the current stream usable.
    /// @param options Search limits and optional stages.
    /// @param message Optional diagnostic destination.
    /// @return Initialization status.
    /// Example input: default options. Example output: kOk for a configured detector.
    Status initialize(const CpuTag36h11VideoOptions& options = {}, std::string* message = nullptr);
    /// Return current-frame IDs and full-resolution ordered corners synchronously.
    /// A profile transition starts a new search history.
    /// @param image Current Gray8 frame in presentation order.
    /// @param out Receives detections in native image coordinates.
    /// @param message Optional diagnostic destination.
    /// @return Detection status.
    /// Example input: a frame containing a verified tag. Example output: its ID and four ordered
    /// corners.
    Status detect(const cv::Mat& image, CpuVideoResult* out, std::string* message = nullptr);
    /// Discard all stream histories, retaining detector and search configuration.
    void reset() noexcept;

private:
    Status detect_native_current(const cv::Mat& image, CpuResult* out, std::string* message);
    std::optional<Status> try_established_camera_search(const cv::Mat& image, CpuVideoResult& out,
                                                        std::string* message);
    std::unique_ptr<detail::CpuDistantPrintSearch> distant_prints_;
    std::unique_ptr<detail::CpuReturningViewSearch> returning_search_;
    std::unique_ptr<detail::CpuReturningViewGuard> returning_guard_;
    bool returning_active_ = false;
    Status detect_ordinary(const cv::Mat& image, CpuVideoResult* out, std::string* message,
                           const detail::CameraViewSignature* signature = nullptr);
    Status detect_current(const cv::Mat& image, CpuVideoResult* out, std::string* message);
    void reset_current() noexcept;
    std::unique_ptr<detail::CpuCameraReacquisition> camera_reacquisition_;
    std::unique_ptr<detail::CpuStationaryFieldSearch> stationary_;
    std::unique_ptr<detail::CpuContrastRegionSearch> contrast_regions_;
    std::unique_ptr<detail::CpuPrintedBoardSearch> printed_board_;
    std::unique_ptr<detail::CpuSparseBoardSearch> sparse_board_;
    std::unique_ptr<detail::CpuCompactBoardSearch> compact_board_;
    std::unique_ptr<detail::CpuRegisteredRegionSearch> registered_regions_;
    std::unique_ptr<detail::CpuDenseFieldSearch> dense_field_;
    std::unique_ptr<detail::CpuPanningFieldSearch> panning_field_;
    std::unique_ptr<detail::CpuFineBoundarySearch> fine_boundary_;
    std::unique_ptr<detail::CpuTexturedBoundarySearch> textured_boundary_;
    std::unique_ptr<detail::CpuRepeatedPrintSearch> repeated_prints_;
    cv::Size previous_repeated_size_;
    std::size_t minimum_repeated_count_ = 0;
    std::optional<CpuSparseInkOptions> sparse_ink_;
    detail::CpuSparseInkRegionalSearch regional_ink_;
    std::unique_ptr<detail::CpuPhotoPrintSearch> photo_prints_;
    std::optional<detail::CpuCutPrintSearch> cut_prints_;
    void reset_other_searches(bool keep_stationary = false) noexcept;
    bool stationary_active_ = false;
    bool following_reference_ = false;
    void reset_camera_search() noexcept;
    Status acquire_cut(const cv::Mat& image, CpuResult& result,
                       const detail::CameraTexture& texture, std::string* message);
    std::unique_ptr<CpuDetector> exposure_;
    std::unique_ptr<CpuDetector> native_tiles_, shadow_;
    std::size_t previous_small_count_ = 0, dense_marker_count_ = 0;
    float small_entry_side_px_ = 0;
    float small_exit_side_px_ = 0;
    bool prefer_native_tiles_ = false;
    bool follow_small_camera_ = false;
    unsigned consecutive_cuts_ = 0;
    unsigned recent_mixed_scales_ = 0;
    CpuCameraTextureOptions camera_texture_options_;
    detail::CpuVideoAlignment alignment_;
    CpuVideoAlignmentOptions alignment_options_;
    bool previous_cut_ = true;
    std::array<std::unique_ptr<CpuVideoDetector>, 3> detectors_;
    std::size_t max_local_plane_pixels_ = 0;
    std::size_t previous_search_ = 0;
};
}  // namespace aruco3cuda::cpu
