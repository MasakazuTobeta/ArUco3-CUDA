// SPDX-License-Identifier: Apache-2.0
#include "cpu_repeated_print_search.hpp"
#include "dense_board_search.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
namespace sm = apriltag_small_cpu::detail;
class CpuRepeatedPrintSearch::Impl {
public:
    explicit Impl(CpuRepeatedPrintOptions options)
        : options_(options), dense_([] {
              sm::DenseBoardConfig c;
              c.minimum_candidates_ = 1;
              return c;
          }()) {
        if (!(options.dense_side_px_ >= 8 && options.maximum_side_px_ >= options.dense_side_px_ &&
              options.maximum_side_px_ <= 4096 && options.minimum_span_sides_ >= 1 &&
              options.minimum_span_sides_ <= 32 && options.padding_sides_ > 0 &&
              options.padding_sides_ <= 16 && options.minimum_ring_matches_ >= 1 &&
              options.minimum_ring_matches_ <= 32 && options.minimum_contrast_ > 0 &&
              options.minimum_contrast_ <= 255 && options.maximum_corrected_bits_ >= 0 &&
              options.maximum_corrected_bits_ <= 5 && options.minimum_relative_box_area_ >= 0.F &&
              options.minimum_relative_box_area_ <= 1.F))
            throw std::invalid_argument("invalid repeated print search limits");
    }
    CpuResult detect(const cv::Mat& gray, const CpuResult& seeds, CpuDetector& native) {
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
        const int pad = cvCeil((centers_.size() == 2 ? 2 : 1) * options_.padding_sides_ * side);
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
        if (side > options_.dense_side_px_) {
            CpuResult local;
            std::string message;
            if (native.detect_with_regions(crop, &local, &message, nullptr, &local_seeds) !=
                Status::kOk)
                throw std::runtime_error(message);
            for (std::size_t i = 0; i < local.ids_.size(); ++i) {
                if (local.ids_[i] != id)
                    continue;
                result.ids_.push_back(id);
                result.corners_.push_back(std::move(local.corners_[i]));
            }
        } else {
            // Use bounding-box area so that oblique copies can qualify even with a narrow side.
            const float smallest_seed_side = *std::min_element(sides_.begin(), sides_.end());
            const int minimum_box_area_px2 = cvFloor(options_.minimum_relative_box_area_ *
                                                     smallest_seed_side * smallest_seed_side);
            const auto* known = seeds.ids_.size() >= 4 ? &local_seeds : nullptr;
            for (const auto& tag : dense_.detect(crop, true, minimum_box_area_px2, known)) {
                if (tag.id_ != id ||
                    !sm::verify_payload(crop, tag.corners_px_, id, options_.minimum_ring_matches_,
                                        options_.minimum_contrast_,
                                        options_.maximum_corrected_bits_))
                    continue;
                result.ids_.push_back(id);
                result.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
            }
        }
        for (auto& quad : result.corners_)
            for (auto& point : quad)
                point += cv::Point2f(box.tl());
        return result;
    }

private:
    CpuRepeatedPrintOptions options_;
    sm::DenseBoardSearch dense_;
    std::vector<cv::Point2f> centers_;
    std::vector<float> sides_;
};
CpuRepeatedPrintSearch::CpuRepeatedPrintSearch(CpuRepeatedPrintOptions options)
    : impl_(std::make_unique<Impl>(options)) {}
CpuRepeatedPrintSearch::~CpuRepeatedPrintSearch() = default;
CpuResult CpuRepeatedPrintSearch::detect(const cv::Mat& image, const CpuResult& seeds,
                                         CpuDetector& native) {
    return impl_->detect(image, seeds, native);
}
}  // namespace aruco3cuda::cpu::detail
