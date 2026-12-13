// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Native outer-border evidence required to retain the incoming geometry after a large grid fit.
struct GridBorderConfig {
    float minimum_side_px_ = 32.0F;
    float minimum_displacement_px_ = 1.25F;
    float minimum_contrast_ = 20.0F;
    int minimum_shared_samples_ = 9;
    float maximum_original_mean_square_ = 0.05F;
    float minimum_error_ratio_ = 1.75F;
    float minimum_mean_square_increase_ = 0.02F;
};

// Refines canonical corners from the decoded grid's oriented edges in the current Gray8 frame.
// Returns true only after verifying the fitted corners against the same oriented payload.
bool align_decoded_grid(const cv::Mat& gray, Detection& detection,
                        const GridBorderConfig& border = {});

// Uses straight or curved native edge crossings and verifies the oriented payload at the
// fitted intersections. The input corners are preserved if the measurements fail.
bool try_align_curved_grid(const cv::Mat& gray, Detection& detection);

// Fit broad, low-contrast rails from native plateau and transition intensities.
// The returned geometry requires a current oriented payload and sufficiently long sides.
bool align_smooth_grid(const cv::Mat& gray, Detection& tag, int contrast, int minimum_side_px);

// Refit native pixel coverage and verify the same oriented payload at the resulting corners.
bool try_align_optical_grid(const cv::Mat& gray, Detection& tag);

// Fits a diffuse optical transition on the native oriented grid. The caller verifies the payload.
bool propose_diffuse_grid(const cv::Mat& gray, int id, int contrast,
                          std::array<cv::Point2f, 4>& corners);

// Measures localized low-contrast transitions. The caller verifies the oriented code.
bool propose_faint_grid(const cv::Mat& gray, int id, int minimum_contrast,
                        std::array<cv::Point2f, 4>& corners);

// Tries only the narrow integrated-edge fit on a sharp, well-localized decoded grid.
bool try_align_sharp_grid(const cv::Mat& gray, Detection& detection);

// Test a single-corner affine prediction on severely distorted clipped quads.
// The caller must decode the fitted hypothesis before accepting it.
bool propose_affine_clipped_grid(const cv::Mat& gray, const Detection& tag,
                                 std::array<cv::Point2f, 4>& hypothesis, float maximum_side_ratio);

// Fits visible transitions of a partially clipped tag. The caller must verify
// the returned hypothesis using an erasure-aware decoder before accepting it.
bool propose_visible_grid(const cv::Mat& gray, const Detection& tag,
                          std::array<cv::Point2f, 4>& hypothesis);

// Check the normalized intensity residual at native quiet-zone transitions.
bool accepts_grid_border_residual(const cv::Mat& gray, const std::array<cv::Point2f, 4>& quad,
                                  float minimum_contrast, float maximum_residual);

// Compare two same-ID fits using signed native contrast across the canonical internal edges.
bool prefers_grid_transition_fit(const cv::Mat& gray, const Detection& candidate,
                                 const Detection& incumbent);

// Fits the four outer borders from their signed transitions; failure preserves the proposal.
bool try_fit_sharp_border(const cv::Mat& gray, std::array<cv::Point2f, 4>& corners);

}  // namespace aruco3cuda::apriltag_small_cpu::detail
