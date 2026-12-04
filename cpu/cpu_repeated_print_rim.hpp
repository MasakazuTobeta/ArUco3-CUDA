// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_repeated_print_search.hpp"
namespace aruco3cuda::cpu::detail {
/// Fits weighted lines to the four visible outer edges of a decoded print.
/// Ownership: Owns the mask and trace workspace.
/// Synchronization: One stream per instance (applies to all public member functions).
/// Example input: A foreshortened print. Example output: Four pixel-center corners.
class RepeatedPrintRim {
public:
    /// Create an empty rim workspace with the supplied geometric limits.
    /// @param options Settings copied into the workspace.
    /// Example input: default options. Example output: a workspace ready for its first frame.
    explicit RepeatedPrintRim(const CpuRepeatedPrintOptions& options);
    ~RepeatedPrintRim();
    /// Threshold the part of the current image that contains the seed quads.
    /// @param gray Native Gray8 source, borrowed for the call.
    /// @param bounds Bounding rectangle of this frame's candidate quads.
    /// Example input: a band of prints. Example output: locally thresholded rim
    /// pixels.
    void prepare(const cv::Mat& gray, cv::Rect bounds);
    /// Fit current-frame edge samples while preserving the corner order.
    /// @param gray The same visible image passed to prepare.
    /// @param quad Current-frame corners, updated only on a complete fit.
    /// @param oblique Use the larger uncertainty of a two-row sampled proposal.
    /// @return True if all four fitted intersections are supported by the rim.
    /// Example input: a decoded but skewed quad. Example output: four native
    /// pixel-center corners.
    bool align(const cv::Mat& gray, std::array<cv::Point2f, 4>& quad, bool oblique = false);

    /// Borrow the current threshold mask and its top-left source coordinate.
    /// @param origin Receives the mask origin in native image pixels.
    /// @return A view valid until the next prepare call, empty for an unsupported region.
    /// Example input: A prepared image band. Example output: A mask for further rim searches.
    cv::Mat mask(cv::Point& origin) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aruco3cuda::cpu::detail
