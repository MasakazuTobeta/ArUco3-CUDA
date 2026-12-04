// SPDX-License-Identifier: Apache-2.0
#include "cpu_registered_print.hpp"
#include "grid_alignment.hpp"
#include "isolated_ink.hpp"
#include "registered_border.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace tag = apriltag_small_cpu::detail;

void read_registered_prints(const cv::Mat& crop, CpuResult& result) {
    if (std::min(crop.cols, crop.rows) < 8)
        return;
    cv::Mat plane = crop, mask, sample;
    const int step = crop.total() > 15000 ? 2 : 1;
    if (step == 2)
        cv::resize(crop, plane, {}, .5, .5, cv::INTER_AREA);
    const cv::Rect center(plane.cols / 4, plane.rows / 4, (plane.cols + 1) / 2,
                          (plane.rows + 1) / 2);
    const double level =
            cv::threshold(plane(center), sample, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::threshold(plane, mask, level, 255, cv::THRESH_BINARY_INV);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> polygon;
    for (const auto& contour : contours) {
        tag::CandidateQuad candidate;
        if (!tag::sampled_quad(contour, 7, .035F, polygon, candidate))
            continue;
        ++result.candidate_count_;
        tag::Quad quad;
        for (int j = 0; j < 4; ++j)
            quad[j] = cv::Point2f(candidate.corners_[j]) * static_cast<float>(step) +
                      cv::Point2f(.5F * (step - 1), .5F * (step - 1));
        const auto match = tag::decode(crop, quad, 25, 10, 2);
        if (match.id < 0) {
            ++result.rejected_count_;
            continue;
        }
        apriltag_small_cpu::Detection found{match.id, {}, match.distance};
        for (int j = 0; j < 4; ++j)
            found.corners_px_[j] = quad[(j + 4 - match.rotation) % 4];
        if (tag::registered_border::fit_print_edges(crop, found))
            tag::registered_border::fit_print_edges(crop, found);
        else
            tag::align_decoded_grid(crop, found);
        result.ids_.push_back(found.id_);
        result.corners_.emplace_back(found.corners_px_.begin(), found.corners_px_.end());
    }
}
bool recover_registered_print(const cv::Mat& image, const std::vector<cv::Point2f>& previous,
                              CpuResult& result) {
    tag::Quad seed;
    std::copy_n(previous.begin(), 4, seed.begin());
    apriltag_small_cpu::Detection found;
    if (!tag::verify_stationary_print(image, seed, 12, {}, found)) {
        constexpr std::array<int, 3> offsets = {0, -2, 2};
        bool recovered = false;
        for (const int y : offsets) {
            for (const int x : offsets) {
                tag::Quad trial = seed;
                for (auto& corner : trial)
                    corner += cv::Point2f(x, y);
                const auto match = tag::decode(image, trial, 26, 12, 1);
                if (match.id < 0)
                    continue;
                std::rotate(trial.begin(), trial.begin() + (4 - match.rotation) % 4, trial.end());
                found = {match.id, trial, match.distance};
                if (tag::align_decoded_grid(image, found)) {
                    recovered = true;
                    break;
                }
            }
            if (recovered)
                break;
        }
        if (!recovered)
            return false;
    } else {
        tag::align_decoded_grid(image, found);
    }
    result.ids_.push_back(found.id_);
    result.corners_.emplace_back(found.corners_px_.begin(), found.corners_px_.end());
    return true;
}

void refine_registered_print(const cv::Mat& image, int id, std::vector<cv::Point2f>& corners) {
    apriltag_small_cpu::Detection found{id, {}, 2};
    std::copy_n(corners.begin(), 4, found.corners_px_.begin());
    if (tag::registered_border::fit_print_edges(image, found)) {
        tag::registered_border::fit_print_edges(image, found);
    } else if (!tag::try_fit_sharp_border(image, found.corners_px_) ||
               !tag::verify_payload(image, found.corners_px_, id, 26, 10, 2) ||
               !tag::align_decoded_grid(image, found)) {
        return;
    }
    std::copy_n(found.corners_px_.begin(), 4, corners.begin());
}
}  // namespace aruco3cuda::cpu::detail
