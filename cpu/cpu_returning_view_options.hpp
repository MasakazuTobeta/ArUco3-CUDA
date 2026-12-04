// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_current_guide_word_options.hpp"

#include <optional>

namespace aruco3cuda::cpu {
/// Bound the current-frame regions read on an already established camera view.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: A 24 px margin. Example output: Padded native search windows.
struct CpuReturningWindowOptions {
    int change_levels_ = 8;
    int changed_samples_ = 8;
    int contrast_growth_ = 16;
    int maximum_regions_ = 12;
    int padding_px_ = 24;
    double maximum_frame_fraction_ = .5;
    /// Zero disables enlarged verification of small, gradually appearing prints.
    int maximum_gradual_crop_side_px_ = 160;
};

/// Work limits and contrast thresholds for acquisition on a returning camera view.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: Five unread crops allowed. Example output: An overflow requests ordinary
/// acquisition.
struct CpuReturningViewSearchOptions {
    int minimum_frame_pixels_ = 600000;
    int maximum_frame_pixels_ = 1200000;

    int maximum_quads_ = 48;
    int maximum_unread_crops_ = 5;
    int maximum_bright_crops_ = 8;
    int maximum_word_crop_pixels_ = 45000;
    int maximum_matte_crop_pixels_ = 72000;
    int maximum_matte_contours_ = 2600;
    int maximum_crop_side_px_ = 156;

    int guide_shade_margin_ = 24;
    int matte_shade_margin_ = 12;
    int novel_contrast_ = 18;
    int native_crop_contrast_ = 18;
    int matte_crop_contrast_ = 12;
    int minimum_word_span_ = 48;
    int residual_edge_contrast_ = 20;
    int matte_noise_step_ = 20;
    int minimum_noisy_patches_ = 20;

    int changed_guide_luma_ = 12;
    int maximum_changed_guide_side_ = 28;
    /// Reset to search the full guide on each admitted view.
    std::optional<CpuReturningWindowOptions> windows_ = CpuReturningWindowOptions{};

    /// Zero disables the local retry on first seeing a camera view.
    int maximum_novel_guide_side_ = 40;
    int unresolved_small_side_guide_px_ = 16;
    int maximum_novel_zoom_pixels_ = 524288;

    float maximum_native_edge_shift_px_ = 1.5F;
    bool preflight_noisy_matte_budget_ = true;
    int preliminary_edge_samples_ = 24;
    /// A disengaged option always uses the original source crop.
    std::optional<CpuCurrentGuideWordOptions> current_guide_word_ = CpuCurrentGuideWordOptions{};
};

namespace detail {
bool valid_returning_view_search(const CpuReturningViewSearchOptions& options) noexcept;
}  // namespace detail
}  // namespace aruco3cuda::cpu
