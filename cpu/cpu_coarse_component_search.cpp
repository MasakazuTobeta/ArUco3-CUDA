// SPDX-License-Identifier: Apache-2.0
#include "cpu_coarse_component_search.hpp"
#include "cpu_box_sample.hpp"
#include "geometry.hpp"
#include "square_tag_decode.hpp"

#include <opencv2/imgproc.hpp>

namespace aruco3cuda::cpu::detail {
void CoarseComponentSearch::append(const cv::Mat& source, const cv::Mat& fine, int fine_stride,
                                   cv::Point2f source_offset,
                                   const CpuCoarseComponentOptions& options, int max_side_samples,
                                   std::vector<std::vector<cv::Point2f>>& candidates,
                                   std::vector<std::vector<cv::Point>>& contours) {
    namespace photo = apriltag_small_cpu::detail;
    apriltag_small_cpu::ComponentConfig bounds;
    const int stride = options.stride_;
    if (fine.cols < stride * bounds.minimum_quad_side_samples_ ||
        fine.rows < stride * bounds.minimum_quad_side_samples_)
        return;
    const cv::Size size(cvRound(static_cast<double>(fine.cols) / stride),
                        cvRound(static_cast<double>(fine.rows) / stride));
    sample_box_grid(fine, samples_, size, stride);
    bounds.maximum_quad_side_samples_ = max_side_samples;
    if (samples_.cols < 32768 && samples_.rows < 32768 &&
        photo::ComponentCandidates::pack_trace_samples(samples_, options.threshold_, 1, packed_)) {
        components_.extract_packed(size, packed_, bounds, quads_, nullptr);
    } else {
        cv::threshold(samples_, mask_, options.threshold_, 255, cv::THRESH_BINARY_INV);
        components_.extract(mask_, bounds, quads_);
    }
    for (const auto& coarse : quads_) {
        square_tag::Quad native;
        std::vector<cv::Point> contour;
        contour.reserve(4);
        for (std::size_t i = 0; i < 4; ++i) {
            const cv::Point in_fine = stride * coarse[i] + cv::Point(stride / 2, stride / 2);
            contour.push_back(in_fine);
            native[i] = fine_stride * cv::Point2f(in_fine) + source_offset;
        }
        if (cv::contourArea(contour, true) < 0) {
            std::reverse(native.begin(), native.end());
            std::reverse(contour.begin(), contour.end());
        }
        square_tag::Projection projection;
        square_tag::Plane dark, light;
        if (!square_tag::sample_border_planes(
                    source, native, .5F / 8, options.minimum_ring_matches_,
                    options.minimum_ring_contrast_, projection, dark, light))
            continue;
        photo::refine_quad(source, native, false);
        std::vector<cv::Point2f> measured;
        measured.reserve(4);
        for (const auto& point : native)
            measured.push_back((point - source_offset) * (1.F / fine_stride));
        candidates.push_back(std::move(measured));
        contours.push_back(std::move(contour));
    }
}
}  // namespace aruco3cuda::cpu::detail
