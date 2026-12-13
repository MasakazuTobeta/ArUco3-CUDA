// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO3CUDA_CPU_CONTOURS_HPP
#define ARUCO3CUDA_CPU_CONTOURS_HPP

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>

#include "aruco3cuda/config.hpp"
#include "cpu_contour_scan.hpp"

namespace aruco3cuda::cpu::detail {

/// Reusable single-window contour tracing and quadrilateral filtering.
/// Ownership: owns scratch pixels and vectors; borrows inputs only during append.
/// Synchronization: synchronous; use a distinct workspace for each concurrent window.
/// Example input: a threshold image containing a marker and many tiny noise components.
/// Example output: the same ordered quadrilateral paths without allocating tiny contour outputs.
class ContourWorkspace {
public:
    /// Append all eligible quadrilaterals in OpenCV RETR_LIST order.
    /// @param binary Current frame's nonempty CV_8UC1 threshold image; nonzero is foreground.
    /// @param config Validated detector configuration.
    /// @param candidates Receives four corners per accepted quadrilateral, appended.
    /// @param contours Receives the corresponding full point paths, appended.
    /// @param packed_transition_fraction Minimum sampled occupancy transition fraction for packed
    ///        scanning. Zero keeps byte scanning.
    /// @return No value. Invalid inputs or OpenCV failures throw cv::Exception.
    /// Ownership: caller owns outputs; scratch allocations are reused without previous-frame
    /// pixels. Synchronization: synchronous, with no internal worker dispatch. Example input: three
    /// separated marker borders. Example output: ordered candidates and contour paths matching the
    /// serial OpenCV finder.
    void append(const cv::Mat& binary, const DetectorConfig& config,
                std::vector<std::vector<cv::Point2f>>& candidates,
                std::vector<std::vector<cv::Point>>& contours,
                double packed_transition_fraction = 1.0 / 16.0);

    /// Borrow a producer center; completely write 0/255 pixels before publish_mask.
    /// Ownership: scanner-owned strided storage. Synchronization: caller joins all writers.
    /// Example input: image size. Example output: writable center/token pair.
    /// @param size Positive image dimensions.
    /// @return Writable center and one-shot capability.
    PreparedMaskWrite prepare_mask(cv::Size size) { return this->scanner_.prepare_mask(size); }
    /// Publish the exact current center/token after complete successful production.
    /// Ownership: retains center; no writer may modify it until the scan finishes.
    /// Example input: current center/token. Example output: one ready scan or exception.
    /// @param pixels Completely written current 0/255 center.
    /// @param token Capability returned with that center.
    /// Synchronization: all producer writes must be joined before publication.
    void publish_mask(const cv::Mat& pixels, const PreparedMaskToken& token) {
        this->scanner_.publish_mask(pixels, token);
    }
    /// Reject older capabilities without reading or releasing owned center pixels.
    /// Synchronization: call outside producer/scan workers. Example input: frame exit.
    /// Example output: stale tokens rejected.
    void invalidate_prepared() noexcept { this->scanner_.invalidate_prepared(); }
    /// Check whether the scanner's owned allocation overlaps a borrowed input.
    /// Example input: Gray ROI. Example output: true for any allocation overlap.
    /// @param image Borrowed image metadata.
    /// @return Whether the image overlaps owned storage.
    /// Ownership: borrows metadata only. Synchronization: caller thread only.
    bool overlaps_owned(const cv::Mat& image) const { return this->scanner_.overlaps_owned(image); }
    /// Detach storage overlapping borrowed input; result keeps old bytes alive unchanged.
    /// Example input: old center ROI. Example output: allocation lifetime owner or empty.
    /// @param image Borrowed image to preserve.
    /// @return Previous allocation owner, or empty when there is no overlap.
    /// Ownership: returns shared allocation lifetime. Synchronization: caller thread only.
    cv::Mat detach_borrowed(const cv::Mat& image) { return this->scanner_.detach_borrowed(image); }
    /// Append from an explicit producer-published capability, consumed once on every path.
    /// Ownership: mutates only the owned center; output paths belong to the caller.
    /// Synchronization: all producer writers must have joined before this call.
    /// Example input: complete 0/255 center/token. Example output: ordinary ordered candidates.
    void append_prepared(const cv::Mat& binary, const PreparedMaskToken& token,
                         const DetectorConfig& config,
                         std::vector<std::vector<cv::Point2f>>& candidates,
                         std::vector<std::vector<cv::Point>>& contours,
                         double packed_transition_fraction = 1.0 / 16.0);

private:
    void append_impl(const cv::Mat& binary, const PreparedMaskToken* token,
                     const DetectorConfig& config,
                     std::vector<std::vector<cv::Point2f>>& candidates,
                     std::vector<std::vector<cv::Point>>& contours,
                     double packed_transition_fraction);
    void append_quad(std::vector<cv::Point>& trace, const DetectorConfig& config, int longest,
                     std::size_t minimum, std::size_t maximum,
                     std::vector<std::vector<cv::Point2f>>& candidates,
                     std::vector<std::vector<cv::Point>>& contours);
    BasicContourScanner<true> scanner_;
    std::vector<cv::Point> approximation_;
};

}  // namespace aruco3cuda::cpu::detail
#endif
