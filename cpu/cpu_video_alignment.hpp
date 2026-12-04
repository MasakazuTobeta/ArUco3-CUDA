// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace aruco3cuda::cpu {
/// Native-pixel camera-translation check on a fixed 8x6 grid of reference patches.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: radius_px_ = 8. Example output: a translation search bounded to eight pixels.
struct CpuVideoAlignmentOptions {
    int radius_px_ = 8;
    int tolerance_ = 12;
    int minimum_agreement_percent_ = 70;
};
/// Luminance support for adding local-threshold acquisition after camera cuts.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: minimum_span_ = 80. Example output: an 80-level minimum span for the texture
/// check.
struct CpuCameraTextureOptions {
    int minimum_span_ = 80;
    int minimum_edges_per_mille_ = 25;
    int dim_maximum_luma_ = 40;
    int dim_minimum_span_ = 12;
};
namespace detail {
/// Sampled luminance range and edge density for scene-cut admission.
/// Ownership: stores scalar measurements. Synchronization: read-only predicates.
/// This applies to all public member functions.
/// Example input: a flat field. Example output: a narrow luma range.
struct CameraTexture {
    int low_ = 0, high_ = 0, edges_per_mille_ = 0;
    int midtone_samples_ = 0, sample_count_ = 0;
    /// Test the measured span and edge density.
    /// @param options Required field contrast and texture.
    /// @return True when the field supports local acquisition.
    /// Example input: a constant field and default thresholds. Example output: false.
    bool supports(const CpuCameraTextureOptions& options) const;
    /// Test whether a dark field still has texture.
    /// @param options Low-light thresholds.
    /// @return True if the dim-field criteria hold.
    /// Example input: a uniformly black frame. Example output: false.
    bool supports_exposure_drop(const CpuCameraTextureOptions& options) const;
};
/// Sample field luminance and local edges.
/// @param image Native Gray8 input.
/// @return Sampled levels and edges per thousand.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: a uniform image. Example output: zero edge density.
CameraTexture sample_camera_texture(const cv::Mat& image);
/// Estimate inter-frame translation from a fixed patch grid.
/// Ownership: owns the previous patch samples. Synchronization: synchronous; serialize calls per
/// instance. This applies to all public member functions. Example input: the first frame in a
/// stream. Example output: no preceding alignment.
class CpuVideoAlignment {
public:
    /// Check alignment against, then replace, the preceding visible Gray8 samples.
    /// A fresh stream, changed dimensions, or insufficient support returns false.
    /// @param image Current Gray8 image.
    /// @param options Search radius and agreement thresholds.
    /// @return True when enough patches support the translation.
    /// Example input: a fresh stream. Example output: false.
    bool observe(const cv::Mat& image, const CpuVideoAlignmentOptions& options);
    void reset() noexcept { size_ = {}; }

private:
    static constexpr int kColumns = 8, kRows = 6, kSamples = kColumns * kRows;
    cv::Size size_;
    std::vector<std::uint8_t> patches_, scores_;
    int previous_offset_ = 0;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
