// SPDX-License-Identifier: Apache-2.0
#include "compact_print_search.hpp"

#include "registered_border.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

bool CompactPrintSearch::eligible(const cv::Mat& gray) const {
    return gray.total() >= this->options_.minimum_frame_pixels_ &&
           gray.total() <= this->options_.maximum_frame_pixels_;
}

std::vector<Detection> CompactPrintSearch::find(const cv::Mat& gray, cv::Rect region) {
    const int side = std::max(region.width, region.height);
    if (side > this->options_.maximum_change_side_px_ ||
        std::min(region.width, region.height) < 16 || region.x < 4 || region.y < 4 ||
        region.br().x > gray.cols - 4 || region.br().y > gray.rows - 4)
        return {};
    const cv::Mat patch = gray(region);
    cv::threshold(patch, this->mask_, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::findContours(this->mask_, this->contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (this->contours_.size() > 40)
        return {};

    const int contrast = this->options_.minimum_decode_contrast_;
    std::vector<Detection> tags;
    for (const auto& outline : this->contours_) {
        const auto bounds = cv::boundingRect(outline);
        if (std::max(bounds.width, bounds.height) > 72 || bounds.x < 2 || bounds.y < 2 ||
            bounds.br().x > patch.cols - 2 || bounds.br().y > patch.rows - 2)
            continue;
        CandidateQuad paper;
        if (!sampled_quad(outline, 12, .055F, this->polygon_, paper))
            continue;
        const cv::Point2f center = .25F * cv::Point2f(paper.corners_[0] + paper.corners_[1] +
                                                      paper.corners_[2] + paper.corners_[3]);
        // Try a quiet margin of one, half, or one and a half code cells around the ink.
        for (const float scale : {.8F, .889F, .727F}) {
            Quad seed;
            for (std::size_t i = 0; i < seed.size(); ++i)
                seed[i] = center + scale * (cv::Point2f(paper.corners_[i]) - center);
            const auto decoded = decode(patch, seed, 26, contrast, 3);
            if (decoded.id < 0)
                continue;
            std::rotate(seed.begin(), seed.begin() + (4 - decoded.rotation) % 4, seed.end());
            Detection tag{decoded.id, seed, decoded.distance};
            align_decoded_grid(patch, tag);
            const auto corrected = verify_payload(patch, tag.corners_px_, tag.id_, 26, contrast, 0);
            if (!corrected)
                continue;
            tag.corrected_bits_ = *corrected;
            tags.push_back(tag);
            break;
        }
    }
    return tags;
}

bool CompactPrintSearch::refine_border(const cv::Mat& gray, Detection& tag) const {
    auto native = tag;
    if (registered_border::fit_print_edges(gray, native)) {
        registered_border::fit_print_edges(gray, native);
        tag = native;
        return true;
    }
    if (!try_fit_sharp_border(gray, native.corners_px_) || !align_decoded_grid(gray, native))
        return false;
    const auto corrected = verify_payload(gray, native.corners_px_, native.id_, 26, 10, 2);
    if (!corrected)
        return false;
    native.corrected_bits_ = *corrected;
    tag = native;
    return true;
}

bool CompactPrintSearch::reseed(const cv::Mat& gray, Detection& tag) {
    const auto bound = cv::boundingRect(tag.corners_px_);
    const int side = std::max(bound.width, bound.height);
    if (side < 24 || side > 82)
        return false;
    const int margin = std::clamp(side / 4, 7, 18);
    const cv::Rect region(bound.x - margin, bound.y - margin, bound.width + 2 * margin,
                          bound.height + 2 * margin);
    if ((region & cv::Rect({}, gray.size())) != region)
        return false;
    const cv::Mat patch = gray(region);
    const cv::Rect center(patch.cols / 4, patch.rows / 4, (patch.cols + 1) / 2,
                          (patch.rows + 1) / 2);
    // Keep the surrounding photo out of the local ink and paper estimate.
    const double threshold = cv::threshold(patch(center), this->levels_, 0, 255,
                                           cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::threshold(patch, this->mask_, threshold, 255, cv::THRESH_BINARY_INV);
    cv::findContours(this->mask_, this->contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& outline : this->contours_) {
        const auto outline_bounds = cv::boundingRect(outline);
        if (std::min(outline_bounds.width, outline_bounds.height) < side / 2)
            continue;
        CandidateQuad proposal;
        if (!sampled_quad(outline, 7, .035F, this->polygon_, proposal))
            continue;
        Quad seed;
        for (std::size_t i = 0; i < seed.size(); ++i)
            seed[i] = cv::Point2f(proposal.corners_[i] + region.tl());
        const auto read = decode(gray, seed, 25, 10, 2);
        if (read.id != tag.id_)
            continue;
        std::rotate(seed.begin(), seed.begin() + (4 - read.rotation) % 4, seed.end());
        if (!close_quad(seed, tag.corners_px_, 2.F, 4.F, false))
            continue;
        Detection current{read.id, seed, read.distance};
        if (!this->refine_border(gray, current) && !align_decoded_grid(gray, current))
            continue;
        const auto corrected = verify_payload(gray, current.corners_px_, tag.id_, 26,
                                              this->options_.minimum_decode_contrast_, 0);
        if (!corrected || !close_quad(current.corners_px_, tag.corners_px_, 1.5F, 2.F, false))
            continue;
        current.corrected_bits_ = *corrected;
        tag = current;
        return true;
    }
    return false;
}

bool CompactPrintSearch::refine(const cv::Mat& gray, Detection& tag) {
    return this->refine_border(gray, tag) || this->reseed(gray, tag);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
