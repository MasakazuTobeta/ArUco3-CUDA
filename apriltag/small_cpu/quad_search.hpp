// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../cpu/cpu_contour_scan.hpp"
#include "sampled_quad.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

/// Extract clockwise quadrilaterals in mask coordinates before dictionary lookup.
/// Ownership applies to all public member functions. Results borrow this scanner's
/// workspace until the next call. Inputs are borrowed only during each call.
/// Synchronization applies to all public member functions. Use one scanner per caller.
/// Example input: a sampled binary mask of a printed tag.
/// Example output: outer and inner quadrilateral candidates in RETR_LIST order.
class QuadSearch {
public:
    /// Trace an isolated mask, retaining the contour order used by both decoders.
    /// @param mask Gray8 binary plane.
    /// @param stride Source pixels per mask sample.
    /// @param minimum_side Minimum width and height of a contour in mask samples.
    /// @param tolerance Polygon approximation tolerance as a fraction of perimeter.
    /// @return Candidate quadrilaterals in mask coordinates.
    /// Example input: a 64 by 64 mask, stride 2, minimum side 4, tolerance 0.055.
    /// Example output: no candidates for a blank mask.
    const std::vector<CandidateQuad>& extract(const cv::Mat& mask, int stride, int minimum_side,
                                              double tolerance) {
        if (stride <= 1 || mask.empty() || mask.isSubmatrix() || cv::getNumThreads() != 1) {
            cv::findContours(mask, this->contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
            return this->fit(this->contours_, minimum_side, tolerance);
        }
        this->quads_.clear();
        this->scanner_.for_each<cv::CHAIN_APPROX_SIMPLE, true, false, 128>(
                mask, false,
                [&](const auto& contour) { this->accept(contour, {minimum_side, tolerance}); });
        // RETR_LIST publishes the reverse of raster discovery order.
        std::reverse(this->quads_.begin(), this->quads_.end());
        return this->quads_;
    }

    /// Fit precomputed contours without changing their order.
    /// @param contours Paths in mask coordinates.
    /// @param minimum_side Minimum width and height in mask samples.
    /// @param tolerance Polygon approximation tolerance as a fraction of perimeter.
    /// @return Quadrilaterals in contour order.
    /// Example input: one square contour of side 12, minimum side 4, tolerance 0.055.
    /// Example output: one quadrilateral.
    const std::vector<CandidateQuad>& fit(const std::vector<std::vector<cv::Point>>& contours,
                                          int minimum_side, double tolerance) {
        this->quads_.clear();
        for (const auto& contour : contours)
            this->accept(contour, {minimum_side, tolerance});
        return this->quads_;
    }

private:
    void accept(const std::vector<cv::Point>& contour, const SampledQuadConfig& config) {
        CandidateQuad quad;
        if (sampled_quad(contour, config, this->polygon_, quad))
            this->quads_.push_back(quad);
    }

    cpu::detail::ContourScanner scanner_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Point> polygon_;
    std::vector<CandidateQuad> quads_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
