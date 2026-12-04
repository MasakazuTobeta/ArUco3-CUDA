// SPDX-License-Identifier: Apache-2.0
#include "oblique_print_search.hpp"

#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
cv::Point2f center(const Quad& q) {
    return .25F * (q[0] + q[1] + q[2] + q[3]);
}

bool already_decoded(const std::vector<Detection>& tags, const Quad& quad) {
    const auto point = center(quad);
    const auto diagonal = quad[2] - quad[0];
    const auto limit = .22F * .22F * diagonal.dot(diagonal);
    return std::any_of(tags.begin(), tags.end(), [&](const Detection& tag) {
        const auto offset = center(tag.corners_px_) - point;
        return offset.dot(offset) < limit;
    });
}
}  // namespace

void ObliquePrintSearch::add_region(cv::Rect box, float maximum_merge_area_ratio) {
    for (auto it = this->regions_.begin(); it != this->regions_.end();) {
        const auto combined = box | *it;
        if (!(box & *it).empty() &&
            combined.area() < maximum_merge_area_ratio * (box.area() + it->area())) {
            box = combined;
            it = this->regions_.erase(it);
        } else {
            ++it;
        }
    }
    this->regions_.push_back(box);
}

void ObliquePrintSearch::supplement(const cv::Mat& gray, int id, cpu::detail::RepeatedPrintRim& rim,
                                    std::vector<Detection>& tags,
                                    const ObliqueNeighborConfig& config) {
    cv::Point origin;
    const auto mask = rim.mask(origin);
    if (mask.empty())
        return;
    this->regions_.clear();
    for (const auto& tag : tags) {
        const auto& q = tag.corners_px_;
        float side = 0;
        for (int i = 0; i < 4; ++i)
            side = std::max(side, length(q[i] - q[(i + 1) % 4]));
        if (side * side < config.minimum_elongation_ * std::max(1., cv::contourArea(q)))
            continue;
        const int pad = cvCeil(side * config.padding_fraction_);
        const auto box =
                cv::boundingRect(q) - origin - cv::Point(pad, pad) + cv::Size(2 * pad, 2 * pad);
        const auto clipped = box & cv::Rect({}, mask.size());
        if (!clipped.empty())
            this->add_region(clipped, config.maximum_merge_area_ratio_);
    }
    ComponentConfig components;
    components.minimum_quad_side_samples_ = 5;
    components.maximum_quad_side_samples_ = 100;
    components.maximum_aspect_ratio_ = 12;
    components.minimum_fill_ratio_ = .10;
    components.maximum_fill_ratio_ = .98;
    components.minimum_quad_hull_ratio_ = .72;
    components.hull_tolerance_ratio_ = .035;
    this->supplemental_.minimum_fill_ratio_ = .10;
    for (const auto& box : this->regions_) {
        const auto source = origin + box.tl();
        cv::compare(gray(cv::Rect(source, box.size())), config.maximum_ink_luma_, this->active_,
                    cv::CMP_LT);
        cv::bitwise_and(mask(box), this->active_, this->active_);
        this->finder_.extract(this->active_, components, this->polygons_, &this->supplemental_);
        const auto read = [&](const std::vector<cv::Point>& polygon) {
            if (polygon.size() != 4)
                return;
            const int area = cv::boundingRect(polygon).area();
            if (area < config.minimum_box_area_px2_ || area > config.maximum_box_area_px2_)
                return;
            Quad q;
            std::transform(polygon.begin(), polygon.end(), q.begin(),
                           [&](cv::Point p) { return cv::Point2f(p + source); });
            if (cv::contourArea(polygon, true) < 0)
                std::swap(q[1], q[3]);
            if (already_decoded(tags, q))
                return;
            const auto verify = [&] {
                return decode(gray, q, config.ring_matches_, config.minimum_contrast_,
                              config.maximum_corrected_bits_);
            };
            auto word = verify();
            if (word.id != id && rim.align(gray, q, true))
                word = verify();
            if (word.id != id)
                return;
            std::rotate(q.begin(), q.begin() + (4 - word.rotation) % 4, q.end());
            rim.align(gray, q);
            if (!already_decoded(tags, q))
                tags.push_back({word.id, q, word.distance});
        };
        for (const auto& polygon : this->polygons_)
            read(polygon);
        for (const auto& polygon : this->supplemental_.polygons_)
            read(polygon);
    }
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
