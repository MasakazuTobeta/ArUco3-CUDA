// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_detector.hpp"

#include <array>

namespace aruco3cuda::cpu {
/// Look for small isolated prints after repeated full-frame appearance changes.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default cut count.
/// Example output: two cuts per eight-frame window for the repeated-cut gate.
struct CpuCutPrintOptions {
    std::size_t maximum_frame_pixels_ = 1024U * 1024U;
    int changed_luma_ = 16;
    int minimum_changed_samples_ = 81;
    int supplemental_changed_samples_ = 61;
    int cuts_per_eight_frames_ = 2;
    int minimum_background_ = 123;
    int maximum_background_ = 224;
    int ink_margin_ = 14;
    int maximum_proposals_ = 6;
    int maximum_side_samples_ = 22;
};

namespace detail {
bool valid_cut_print_options(const CpuCutPrintOptions& options) noexcept;

/// Search native crops for small printed words after repeated camera cuts.
/// Ownership: owns the previous intensity samples, proposed boxes and zoom workspace.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: rapid cuts to a field with a small isolated print.
/// Example output: a print decoded from the current frame.
class CpuCutPrintSearch {
public:
    /// Create a cut detector with an empty history.
    /// @param options Thresholds and bounds for proposals.
    /// Example input: default options. Example output: an empty cut history.
    explicit CpuCutPrintSearch(CpuCutPrintOptions options) : options_(options) {}
    void reset() noexcept;
    bool replaces_full_search() const noexcept { return replace_; }
    /// Observe the view and test isolated print proposals after repeated cuts.
    /// @param gray Current Gray8 frame.
    /// @param native Initialized detector used for the crop reads.
    /// @param result Receives the acquired detections on success.
    /// @return True when at least one proposed print is decoded.
    /// Example input: an ineligible frame. Example output: false.
    bool detect(const cv::Mat& gray, CpuDetector& native, CpuResult& result);

private:
    bool repeated_cuts(const cv::Mat& gray);
    bool background_eligible(const cv::Mat& gray) const;
    bool locate(const cv::Mat& gray);
    CpuCutPrintOptions options_;
    std::array<unsigned char, 256> previous_{};
    cv::Size previous_size_;
    unsigned cuts_ = 0;
    unsigned supplemental_cuts_ = 0;
    int startup_frames_ = 0;
    bool replace_ = false;
    cv::Mat zoom_;
    std::vector<cv::Rect> groups_;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
