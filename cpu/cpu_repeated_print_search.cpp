// SPDX-License-Identifier: Apache-2.0
#include "cpu_repeated_print_search.hpp"
#include "cpu_repeated_print_rim.hpp"
#include "dense_board_search.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
namespace sm = apriltag_small_cpu::detail;
namespace {
sm::Quad offset(sm::Quad quad, cv::Point2f origin) {
    for (auto& point : quad)
        point += origin;
    return quad;
}
void append_quad(CpuResult& result, int id, const sm::Quad& quad) {
    result.ids_.push_back(id);
    result.corners_.emplace_back(quad.begin(), quad.end());
}
}  // namespace
class CpuRepeatedPrintSearch::Impl {
public:
    explicit Impl(CpuRepeatedPrintOptions options)
        : options_(options), rim_(options), dense_([] {
              sm::DenseBoardConfig c;
              c.minimum_candidates_ = 1;
              c.independent_rim_fit_ = true;
              return c;
          }()) {
        if (!(options.dense_side_px_ >= 8 && options.maximum_side_px_ >= options.dense_side_px_ &&
              options.maximum_side_px_ <= 4096 && options.minimum_span_sides_ >= 1 &&
              options.minimum_span_sides_ <= 32 && options.padding_sides_ > 0 &&
              options.padding_sides_ <= 16 && options.minimum_ring_matches_ >= 1 &&
              options.minimum_ring_matches_ <= 32 && options.minimum_contrast_ > 0 &&
              options.minimum_contrast_ <= 255 && options.maximum_corrected_bits_ >= 0 &&
              options.maximum_corrected_bits_ <= 5 && options.minimum_relative_box_area_ >= 0.F &&
              options.minimum_relative_box_area_ <= 1.F && options.two_seed_padding_scale_ > 0 &&
              options.two_seed_padding_scale_ <= 16 && options.many_seed_padding_scale_ > 0 &&
              options.many_seed_padding_scale_ <= 16 && options.minimum_follow_count_ >= 2 &&
              options.maximum_rim_pixels_ >= 64 && options.rim_corner_radius_px_ > 0 &&
              options.rim_corner_radius_px_ <= 32 &&
              options.oblique_corner_radius_px_ >= options.rim_corner_radius_px_ &&
              options.oblique_corner_radius_px_ <= 32 && options.rim_maximum_shift_px_ > 0 &&
              options.rim_maximum_shift_px_ <= 32 &&
              options.oblique_maximum_shift_px_ >= options.rim_maximum_shift_px_ &&
              options.oblique_maximum_shift_px_ <= 32 && options.oblique_minimum_width_px_ > 0 &&
              options.oblique_maximum_width_px_ >= options.oblique_minimum_width_px_ &&
              options.oblique_minimum_aspect_ >= 1 &&
              options.oblique_maximum_aspect_ >= options.oblique_minimum_aspect_ &&
              options.oblique_maximum_aspect_ < 32768 && options.oblique_hull_tolerance_ > 0 &&
              options.oblique_hull_tolerance_ < 1))
            throw std::invalid_argument("invalid repeated print search limits");
    }
    float dense_side() const { return options_.dense_side_px_; }
    CpuResult detect(const cv::Mat& gray, CpuResult& seeds, CpuDetector& native,
                     bool require_seed_rims) {
        CpuResult result;
        if (seeds.ids_.size() < 2)
            return result;
        assert(seeds.ids_.size() == seeds.corners_.size());
        const int id = seeds.ids_.front();
        if (!std::all_of(seeds.ids_.begin(), seeds.ids_.end(),
                         [id](int other) { return other == id; }))
            return result;
        centers_.clear();
        sides_.clear();
        for (const auto& corners : seeds.corners_) {
            assert(corners.size() == 4);
            cv::Point2f sum;
            float longest = 0;
            for (int i = 0; i < 4; ++i) {
                sum += corners[i];
                longest = std::max(longest,
                                   static_cast<float>(cv::norm(corners[i] - corners[(i + 1) % 4])));
            }
            centers_.push_back(.25F * sum);
            sides_.push_back(longest);
        }
        auto middle = sides_.begin() + sides_.size() / 2;
        std::nth_element(sides_.begin(), middle, sides_.end());
        const float side = *middle;
        const auto bounds = cv::boundingRect(centers_);
        if (side > options_.maximum_side_px_ ||
            std::max(bounds.width, bounds.height) < options_.minimum_span_sides_ * side)
            return result;
        // Two centers give the weakest estimate of the occupied band's width.
        const int pad = cvCeil((centers_.size() == 2 ? options_.two_seed_padding_scale_
                                                     : options_.many_seed_padding_scale_) *
                               options_.padding_sides_ * side);
        cv::Rect box = bounds.width >= bounds.height
                               ? cv::Rect(0, bounds.y - pad, gray.cols, bounds.height + 2 * pad)
                               : cv::Rect(bounds.x - pad, 0, bounds.width + 2 * pad, gray.rows);
        box &= cv::Rect({}, gray.size());
        const auto crop = gray(box);
        std::vector<sm::Quad> local_seeds;
        local_seeds.reserve(seeds.corners_.size());
        for (const auto& seed : seeds.corners_) {
            sm::Quad local;
            std::transform(seed.begin(), seed.end(), local.begin(),
                           [&](cv::Point2f point) { return point - cv::Point2f(box.tl()); });
            local_seeds.push_back(local);
        }
        cv::Rect occupied;
        for (const auto& seed : seeds.corners_)
            occupied |= cv::boundingRect(seed);
        if (side > options_.dense_side_px_) {
            oblique_.clear();
            RepeatedPrintProposals proposals{options_, local_seeds, oblique_};
            CpuResult local;
            std::string message;
            if (native.detect_with_regions(crop, &local, &message, nullptr, &proposals) !=
                Status::kOk)
                throw std::runtime_error(message);
            for (std::size_t i = 0; i < local.ids_.size(); ++i)
                if (local.ids_[i] == id) {
                    sm::Quad quad;
                    std::copy_n(local.corners_[i].begin(), 4, quad.begin());
                    quad = offset(quad, box.tl());
                    occupied |= cv::boundingRect(quad);
                    append_quad(result, id, quad);
                }
            for (const auto& quad : oblique_)
                occupied |= cv::boundingRect(quad) + box.tl();
            rim_.prepare(gray, occupied);
            refine_decoded(gray, result);
            for (const auto& outline : oblique_) {
                auto quad = offset(outline, box.tl());
                if (!rim_.align(gray, quad, true))
                    continue;
                // A thin silhouette is only a proposal. Sample the complete word and
                // rotation on the current native frame before publishing it.
                const auto decoded =
                        sm::decode(gray, quad, options_.minimum_ring_matches_,
                                   options_.minimum_contrast_, options_.maximum_corrected_bits_);
                if (decoded.id != id)
                    continue;
                std::rotate(quad.begin(), quad.begin() + (4 - decoded.rotation) % 4, quad.end());
                // Now that the order is known, use the decoded-corner uncertainty.
                rim_.align(gray, quad);
                append_quad(result, id, quad);
            }
        } else {
            const float smallest = *std::min_element(sides_.begin(), sides_.end());
            const int minimum_area =
                    cvFloor(options_.minimum_relative_box_area_ * smallest * smallest);
            const auto& reads = dense_.detect(crop, true, minimum_area,
                                              seeds.ids_.size() >= 4 ? &local_seeds : nullptr);
            for (const auto& tag : reads)
                if (tag.id_ == id)
                    occupied |= cv::boundingRect(tag.corners_px_) + box.tl();
            rim_.prepare(gray, occupied);
            for (const auto& tag : reads) {
                if (tag.id_ != id)
                    continue;
                auto original = offset(tag.corners_px_, box.tl());
                auto fitted = original;
                rim_.align(gray, fitted);
                const auto confirm = [&](const sm::Quad& q) {
                    return sm::verify_payload(gray, q, id, options_.minimum_ring_matches_,
                                              options_.minimum_contrast_,
                                              options_.maximum_corrected_bits_)
                            .has_value();
                };
                if (!confirm(fitted) && !confirm(original) &&
                    !dense_.verify_refitted(gray, original, id, options_.minimum_ring_matches_,
                                            options_.minimum_contrast_,
                                            options_.maximum_corrected_bits_))
                    continue;
                append_quad(result, id, fitted);
            }
        }
        if (!refine_decoded(gray, seeds) && require_seed_rims)
            return {};
        return result;
    }

private:
    bool refine_decoded(const cv::Mat& gray, CpuResult& tags) {
        bool complete = true;
        for (auto& corners : tags.corners_) {
            sm::Quad fitted;
            std::copy_n(corners.begin(), 4, fitted.begin());
            if (rim_.align(gray, fitted))
                std::copy(fitted.begin(), fitted.end(), corners.begin());
            else
                complete = false;
        }
        return complete;
    }
    CpuRepeatedPrintOptions options_;
    RepeatedPrintRim rim_;
    std::vector<sm::Quad> oblique_;
    sm::DenseBoardSearch dense_;
    std::vector<cv::Point2f> centers_;
    std::vector<float> sides_;
};
CpuRepeatedPrintSearch::CpuRepeatedPrintSearch(CpuRepeatedPrintOptions options)
    : impl_(std::make_unique<Impl>(options)) {}
CpuRepeatedPrintSearch::~CpuRepeatedPrintSearch() = default;
Status CpuRepeatedPrintSearch::scout(const cv::Mat& gray, CpuDetector& detector, CpuResult& seeds,
                                     std::string* message) {
    return detector.detect_with_regions(gray, &seeds, message, nullptr, nullptr, nullptr,
                                        impl_->dense_side());
}
CpuResult CpuRepeatedPrintSearch::detect(const cv::Mat& image, CpuResult& seeds,
                                         CpuDetector& native, bool require_seed_rims) {
    return impl_->detect(image, seeds, native, require_seed_rims);
}
}  // namespace aruco3cuda::cpu::detail
