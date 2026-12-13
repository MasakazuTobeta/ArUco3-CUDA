// SPDX-License-Identifier: Apache-2.0
#include "cpu_fine_boundary_search.hpp"

#include "cpu_video_sampling.hpp"
#include "luma_distribution.hpp"
#include "square_tag_geometry.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
CpuFineBoundarySearch::CpuFineBoundarySearch(const CpuFineBoundaryOptions& options)
    : options_(options),
      border_(
              [&] {
                  apriltag_small_cpu::BorderConfig config;
                  config.packed_contours_ = true;
                  config.refinement_convergence_px_ = options.refinement_convergence_px_;
                  config.luma_threshold_ = options.ink_level_;
                  return config;
              }(),
              3) {
    if (!(options.refinement_convergence_px_ >= 0 && options.refinement_convergence_px_ <= 4) ||
        options.bright_level_ < 1 || options.bright_level_ > 255 || options.ink_level_ < 0 ||
        options.ink_level_ >= options.bright_level_ ||
        options.foreground_level_ < options.ink_level_ ||
        options.foreground_level_ >= options.bright_level_ ||
        !(options.complex_field_payload_margin_cells_ >= 0 &&
          options.complex_field_payload_margin_cells_ <= 2) ||
        options.maximum_background_span_ < 0 || options.maximum_background_span_ > 255 ||
        options.minimum_bright_percent_ < 50 || options.minimum_bright_percent_ > 100 ||
        options.foreground_stride_px_ < 1 || options.foreground_stride_px_ > 16 ||
        !(options.minimum_component_width_guide_px_ >= 0 &&
          options.minimum_component_width_guide_px_ <= 16) ||
        !(options.maximum_component_aspect_ >= 1 && options.maximum_component_aspect_ <= 64))
        throw std::invalid_argument("invalid fine bright-boundary settings");
}
bool CpuFineBoundarySearch::bright_field(const cv::Mat& gray, bool& uniform) const {
    const int dx = std::max(1, gray.cols / 16), dy = std::max(1, gray.rows / 16);
    apriltag_small_cpu::detail::LumaDistribution::Bins histogram{};
    int bright = 0, count = 0;
    for (int y = dy / 2; y < gray.rows; y += dy) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        for (int x = dx / 2; x < gray.cols; x += dx) {
            ++count;
            ++histogram[row[x]];
            bright += row[x] > options_.bright_level_;
        }
    }
    if (bright * 100 < options_.minimum_bright_percent_ * count)
        return false;
    const apriltag_small_cpu::detail::LumaDistribution luma(histogram);
    uniform = luma.level_at_rank(count - count / 10) - luma.level_at_rank(count / 10) <=
              options_.maximum_background_span_;
    return true;
}
bool CpuFineBoundarySearch::unexplained(const cv::Mat& gray) {
    const int step = options_.foreground_stride_px_;
    cv::resize(gray, coarse_, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step}, 0, 0,
               cv::INTER_NEAREST_EXACT);
    cv::threshold(coarse_, mask_, options_.foreground_level_, 255, cv::THRESH_BINARY_INV);
    // Remove only the already decoded footprint before classifying the residual.
    // An attached thin bar must not hide a second neighboring compact print.
    for (const auto& tag : tags_) {
        std::array<cv::Point, 4> points;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto corner = tag.corners_px_[i];
            points[i] = {cvRound((corner.x + .5F) * coarse_.cols / gray.cols - .5F),
                         cvRound((corner.y + .5F) * coarse_.rows / gray.rows - .5F)};
        }
        cv::fillConvexPoly(mask_, points.data(), 4, cv::Scalar(0));
    }
    cv::findContours(mask_, paths_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& path : paths_) {
        if (path.size() < 3)
            continue;
        const auto box = cv::minAreaRect(path);
        const auto minor = std::min(box.size.width, box.size.height),
                   major = std::max(box.size.width, box.size.height);
        if (minor < options_.minimum_component_width_guide_px_ ||
            major > minor * options_.maximum_component_aspect_)
            continue;
        return true;
    }
    return false;
}
bool CpuFineBoundarySearch::detect(const cv::Mat& gray, CpuVideoResult& value) {
    pending_ = false;
    native_verified_ = false;
    tags_.clear();
    bool uniform = false;
    if (gray.total() > options_.maximum_frame_pixels_ || !bright_field(gray, uniform) ||
        (!uniform && !options_.verify_complex_field_))
        return false;
    const cv::Size size((gray.cols + 1) / 2, (gray.rows + 1) / 2);
    if (!may_have_dark_guide_rim(gray, size, options_.ink_level_))
        return false;
    cv::resize(gray, guide_, size, 0, 0, cv::INTER_NEAREST_EXACT);
    border_.append(guide_, tags_);
    const float sx = float(gray.cols) / size.width, sy = float(gray.rows) / size.height;
    for (auto& tag : tags_)
        tag.corners_px_ = square_tag::source_quad(tag.corners_px_, {sx, sy});
    if (!uniform) {
        border_.align_visible(gray, tags_);
        tags_.erase(std::remove_if(tags_.begin(), tags_.end(),
                                   [&](const auto& tag) {
                                       return !border_.verify_complete_payload(
                                               gray, tag,
                                               options_.complex_field_payload_margin_cells_);
                                   }),
                    tags_.end());
        native_verified_ = true;
        pending_ = !tags_.empty();
        return false;
    }
    pending_ = true;
    if (tags_.empty() || unexplained(gray))
        return false;
    border_.align_visible(gray, tags_);
    publish(value);
    pending_ = false;
    return true;
}
void CpuFineBoundarySearch::publish(CpuVideoResult& value) const {
    value = {};
    value.full_frame_ = true;
    for (const auto& tag : tags_) {
        value.detections_.ids_.push_back(tag.id_);
        value.detections_.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    value.detections_.candidate_count_ = tags_.size();
}
void CpuFineBoundarySearch::supplement(const cv::Mat& gray, CpuVideoResult& value) {
    if (!pending_)
        return;
    pending_ = false;
    for (std::size_t i = 0; i < value.detections_.ids_.size(); ++i) {
        const auto& q = value.detections_.corners_[i];
        const auto center = (q[0] + q[2]) * .5F;
        const float radius2 = .04F * (q[2] - q[0]).dot(q[2] - q[0]);
        const int id = value.detections_.ids_[i];
        auto match = std::find_if(tags_.begin(), tags_.end(), [&](const auto& tag) {
            const auto delta = (tag.corners_px_[0] + tag.corners_px_[2]) * .5F - center;
            return tag.id_ == id && delta.dot(delta) < radius2;
        });
        if (match != tags_.end()) {
            if (native_verified_)
                std::copy_n(q.begin(), 4, match->corners_px_.begin());
            continue;
        }
        apriltag_small_cpu::Detection tag{id, {}, 0};
        std::copy_n(q.begin(), 4, tag.corners_px_.begin());
        tags_.push_back(tag);
    }
    const auto candidates = value.detections_.candidate_count_,
               rejected = value.detections_.rejected_count_;
    if (!native_verified_)
        border_.align_visible(gray, tags_);
    publish(value);
    value.detections_.candidate_count_ = std::max(candidates, tags_.size());
    value.detections_.rejected_count_ = rejected;
}
}  // namespace aruco3cuda::cpu::detail
