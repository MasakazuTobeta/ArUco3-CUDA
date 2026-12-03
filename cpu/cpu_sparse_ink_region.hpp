// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <vector>

namespace aruco3cuda::cpu {

/// Locate isolated dark ink on a bright flat field for native-resolution
/// decoding.
/// Ownership: value semantics. Synchronization: no shared state.
/// Example input: background_tolerance_ = 3. Example output: a three-level luma tolerance for flat
/// background.
struct CpuSparseInkOptions {
    int sample_columns_ = 64;
    int sample_rows_ = 48;
    int minimum_background_ = 160;
    int background_tolerance_ = 3;
    int highlight_level_ = 248;
    int minimum_ink_contrast_ = 80;
    int maximum_intermediate_samples_ = 8;
    int maximum_ink_samples_ = 200;
    float maximum_span_fraction_ = .5F;
    float padding_fraction_ = 1.F / 3;
    int padding_steps_ = 4;
    /// Read separated small prints and verify the source outside their quiet
    /// zones.
    bool regional_prints_ = true;
    int regional_stride_px_ = 4;
    int regional_background_tolerance_ = 5;
    std::size_t regional_frame_limit_pixels_ = 512U * 1024U;
    int regional_maximum_side_px_ = 120;
    float regional_minimum_border_refit_px_ = .75F;
};

class CpuDetector;
struct CpuResult;
namespace detail {
bool valid_sparse_ink_options(const CpuSparseInkOptions& options) noexcept;
/// Bound isolated dark samples on a bright field.
/// @param gray Current Gray8 frame.
/// @param options Sampling, contrast and padding thresholds.
/// @return Padded native crop, or an empty rectangle if evidence is insufficient.
/// Ownership: borrows its inputs. Synchronization: synchronous on the caller.
/// Example input: a bright field with no ink. Example output: an empty rectangle.
cv::Rect sparse_ink_region(const cv::Mat& gray, const CpuSparseInkOptions& options);
/// Finds native prints on a dominant flat field. A successful search certifies
/// the exterior of their quiet zones. Uncertain regions can supplement the
/// ordinary detector.
/// Ownership: owns guides, contours and region storage. Synchronization: synchronous; serialize
/// calls per instance. This applies to all public member functions. Example input: separated prints
/// on a uniform field. Example output: verified native detections.
class CpuSparseInkRegionalSearch {
public:
    /// Inspect the regions and check the remaining background.
    /// @param gray Native Gray8 frame.
    /// @param options Background and crop limits.
    /// @param native Reader for native-resolution crops.
    /// @param result Receives verified detections.
    /// @param region_count Incremented for each region with a verified detection.
    /// @return True for complete coverage.
    /// Example input: verified prints with unexplained foreground. Example output: partial results
    /// for ordinary search.
    bool detect(const cv::Mat& gray, const CpuSparseInkOptions& options, CpuDetector& native,
                CpuResult& result, std::size_t& region_count);

private:
    cv::Mat guide_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Rect> regions_;
    std::vector<std::array<cv::Point2f, 4>> envelopes_;

    bool collect_regions(const cv::Mat& gray, const CpuSparseInkOptions& options, int& background);
    bool unexplained_foreground(const cv::Mat& gray, const CpuSparseInkOptions& options,
                                int background, const CpuResult& result);
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
