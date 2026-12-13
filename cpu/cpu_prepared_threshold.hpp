// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <optional>
#include <vector>
#include "cpu_contours.hpp"
#include "cpu_threshold.hpp"
namespace aruco3cuda::cpu {
struct CpuOptions;
namespace detail {
/// Detector-private wrapper; generic ContourWorkspace::append always normalizes.
/// Ownership applies to all public member functions: one independent scanner per window.
/// Synchronization applies to all public member functions: one calling worker per window.
/// Example input: prepare/write/publish then append. Example output: one token-consuming scan.
class PreparedContourWorkspace {
public:
    PreparedContourWorkspace() = default;
    PreparedContourWorkspace(const PreparedContourWorkspace&) = delete;
    PreparedContourWorkspace& operator=(const PreparedContourWorkspace&) = delete;
    PreparedContourWorkspace(PreparedContourWorkspace&& other) noexcept;
    PreparedContourWorkspace& operator=(PreparedContourWorkspace&& other) noexcept;
    /// Prepare a writable owned center and revoke older capabilities.
    /// @param size Positive mask dimensions.
    /// @return Strided center and one-shot token.
    /// Example input: {640,480}. Example output: writable current center.
    PreparedMaskWrite prepare_mask(cv::Size size);
    /// Publish after every current 0/255 pixel has been written.
    /// @param write Center and capability returned by prepare_mask.
    /// Example input: completed current mask. Example output: one prepared append.
    void publish_mask(const PreparedMaskWrite& write);
    void invalidate() noexcept;
    /// Report allocation overlap without reading pixels.
    /// @param image Borrowed image metadata.
    /// @return Whether the image overlaps this scanner allocation.
    /// Example input: old center ROI. Example output: true.
    bool overlaps_owned(const cv::Mat& image) const;
    /// Retain an overlapping borrowed input while detaching scanner storage.
    /// @param image Borrowed image to preserve.
    /// @return Shared old allocation owner, or empty if disjoint.
    /// Example input: old center ROI. Example output: retained allocation.
    cv::Mat detach_borrowed(const cv::Mat& image);
    void append(const cv::Mat& binary, const DetectorConfig& config,
                std::vector<std::vector<cv::Point2f>>& candidates,
                std::vector<std::vector<cv::Point>>& contours, double fraction = 1.0 / 16.0);

private:
    ContourWorkspace workspace_;
    std::optional<PreparedMaskToken> published_;
};
using PreparedContourWorkspaces = std::vector<PreparedContourWorkspace>;

/// Owns the original threshold helper and coordinates complete producer publication.
/// Ownership: referenced detector members must outlive this object; it owns no borrowed Gray
/// pixels. Synchronization: apply/invalidate on the caller thread, outside joined contour workers.
/// Example input: registered binary vector and three windows. Example output: ready owned centers.
class PreparedThresholdWorkspace {
public:
    PreparedThresholdWorkspace(PreparedContourWorkspaces* windows, const CpuOptions* options,
                               const DetectorConfig* config, std::vector<cv::Mat>* outputs);
    ~PreparedThresholdWorkspace();
    void apply(const cv::Mat& gray, const std::vector<int>& window_sizes, double constant,
               std::vector<cv::Mat>* outputs, int parallel_min_pixels = 32768,
               std::size_t max_prefix_bytes = 2U * 1024U * 1024U);
    void invalidate() noexcept;

private:
    bool eligible(const cv::Mat& gray, std::size_t count) const;
    void bind(cv::Size size);
    void publish();
    void detach_aliases() noexcept;
    void preserve_input(const cv::Mat& gray);
    void invalidate_windows() noexcept;
    bool centers_retained() const;
    ThresholdWorkspace original_;
    PreparedContourWorkspaces* windows_;
    const CpuOptions* options_;
    const DetectorConfig* config_;
    std::vector<cv::Mat>* outputs_;
    std::vector<PreparedMaskWrite> writes_;
    std::vector<cv::Mat> input_owners_;
};

/// Detector-frame lifetime boundary, including prior reuse, statuses and exceptions.
/// Ownership: borrows the adapter, which outlives the guard. Synchronization: caller thread only.
/// Example input: detect entry. Example output: capabilities/aliases invalid on entry and exit.
class PreparedMaskFrameGuard {
public:
    /// Invalidate prepared state on entry and on scope exit.
    /// @param workspace Adapter that outlives the guard.
    /// @return No value; constructs the scope guard.
    /// Ownership: borrows the adapter. Synchronization: caller thread only.
    /// Example input: detector entry. Example output: no stale capability.
    explicit PreparedMaskFrameGuard(PreparedThresholdWorkspace& workspace);
    ~PreparedMaskFrameGuard();
    PreparedMaskFrameGuard(const PreparedMaskFrameGuard&) = delete;
    PreparedMaskFrameGuard& operator=(const PreparedMaskFrameGuard&) = delete;

private:
    PreparedThresholdWorkspace& workspace_;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
