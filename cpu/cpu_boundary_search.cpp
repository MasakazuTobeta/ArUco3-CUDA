// SPDX-License-Identifier: Apache-2.0
#include "cpu_boundary_search.hpp"
#include "cpu_video_sampling.hpp"
#include "square_tag_geometry.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace aruco3cuda::cpu::detail {
namespace {
bool bright_boundary(const cv::Mat& guide, const CpuBoundaryFieldOptions& options) {
    int count = 0, bright = 0, transitions = 0, dark_boundary = 0;
    for (int y = 2; y < guide.rows - 2; y += 6) {
        const auto* row = guide.ptr<uchar>(y);
        for (int x = 2; x < guide.cols - 2; x += 6) {
            ++count;
            bright += row[x] > options.bright_level_;
            transitions += std::abs(row[x] - row[x + 2]) > options.strong_transition_;
            if (x < 12 || y < 12 || x + 12 >= guide.cols || y + 12 >= guide.rows)
                dark_boundary += row[x] < options.edge_ink_level_;
        }
    }
    return count && bright >= options.minimum_bright_fraction_ * count &&
           transitions <= options.maximum_transition_fraction_ * count && dark_boundary;
}

cv::Rect unexplained_region(const cv::Mat& guide, const std::vector<cv::Rect>& explained,
                            const CpuBoundaryFieldOptions& options) {
    cv::Rect region;
    for (int y = 0; y < guide.rows; y += 4) {
        const auto* row = guide.ptr<uchar>(y);
        for (int x = 0; x < guide.cols; x += 4) {
            if (row[x] > options.unexplained_ink_level_ &&
                (x + 2 >= guide.cols || std::abs(row[x] - row[x + 2]) < options.local_change_))
                continue;
            const cv::Point point(x, y);
            if (std::none_of(explained.begin(), explained.end(),
                             [&](const cv::Rect& rect) { return rect.contains(point); }))
                region |= cv::Rect(x, y, 1, 1);
        }
    }
    if (region.empty())
        return {};
    return (region + cv::Size(40, 40) - cv::Point(20, 20)) & cv::Rect({}, guide.size());
}
}  // namespace

CpuBoundarySearch::CpuBoundarySearch(const CpuBoundaryFieldOptions& options)
    : options_(options),
      border_(
              [&] {
                  apriltag_small_cpu::BorderConfig config;
                  config.refinement_convergence_px_ = options.refinement_convergence_px_;
                  config.packed_contours_ = options.packed_contours_;
                  return config;
              }(),
              3) {}

Status CpuBoundarySearch::initialize(DetectorConfig config, CpuOptions options,
                                     std::string* message) {
    const auto gray_level = [](int value) { return value >= 0 && value <= 255; };
    const auto fraction = [](double value) { return value >= 0 && value <= 1; };
    if (!gray_level(options_.bright_level_) || !gray_level(options_.edge_ink_level_) ||
        !gray_level(options_.unexplained_ink_level_) || !gray_level(options_.local_change_) ||
        !gray_level(options_.strong_transition_) || !fraction(options_.minimum_bright_fraction_) ||
        !fraction(options_.maximum_transition_fraction_) ||
        options_.interior_min_transitions_ < 0 || options_.interior_min_transitions_ > 49 ||
        !(options_.refinement_convergence_px_ >= 0 && options_.refinement_convergence_px_ <= 4)) {
        if (message)
            *message = "invalid boundary-guide intensity or refinement settings";
        return Status::kInvalidConfig;
    }
    config.min_side_length_canonical_img_px_ = 8;
    config.min_marker_length_ratio_original_img_ = 0;
    options.search_frame_edges_ = false;
    if (options.decode_at_source_resolution_ && options_.interior_min_transitions_ > 0) {
        options.candidate_box_stride_px_ = 2;
        options.local_component_min_transitions_ = options_.interior_min_transitions_;
    }
    return interior_.initialize("DICT_APRILTAG_36h11", config, message, options);
}

bool CpuBoundarySearch::detect(const cv::Mat& image, int guide_side, CpuResult& result) {
    // Skip the large guide allocation on generally dark or textured camera views.
    int bright = 0, count = 0;
    const int dx = std::max(1, image.cols / 16), dy = std::max(1, image.rows / 16);
    for (int y = dy / 2; y < image.rows; y += dy) {
        const auto* row = image.ptr<uchar>(y);
        for (int x = dx / 2; x < image.cols; x += dx) {
            ++count;
            bright += row[x] > options_.bright_level_;
        }
    }
    if (bright < (.75 / .90) * options_.minimum_bright_fraction_ * count)
        return false;
    const int scale = std::max(2, (std::min(image.rows, image.cols) + guide_side - 1) / guide_side);
    const cv::Size size{(image.cols + scale - 1) / scale, (image.rows + scale - 1) / scale};
    if (!may_have_dark_guide_rim(image, size, options_.edge_ink_level_))
        return false;
    cv::resize(image, guide_, size, 0, 0, cv::INTER_NEAREST_EXACT);
    if (!bright_boundary(guide_, options_))
        return false;
    tags_.clear();
    border_.append(guide_, tags_);
    explained_.clear();
    for (const auto& tag : tags_)
        explained_.push_back(cv::boundingRect(tag.corners_px_) + cv::Size(8, 8) - cv::Point(4, 4));
    const auto region = unexplained_region(guide_, explained_, options_);
    if (!region.empty()) {
        CpuResult local;
        if (interior_.detect(guide_(region), &local) != Status::kOk)
            return false;
        for (std::size_t i = 0; i < local.ids_.size(); ++i) {
            auto& corners = local.corners_[i];
            for (auto& p : corners)
                p += cv::Point2f(region.tl());
            const auto center = .5F * (corners[0] + corners[2]);
            const auto radius = .25 * cv::norm(corners[2] - corners[0]);
            if (std::any_of(tags_.begin(), tags_.end(), [&](const auto& t) {
                    return t.id_ == local.ids_[i] &&
                           cv::norm(center - .5F * (t.corners_px_[0] + t.corners_px_[2])) < radius;
                }))
                continue;
            apriltag_small_cpu::Detection tag{local.ids_[i], {}, 0};
            std::copy_n(corners.begin(), 4, tag.corners_px_.begin());
            tags_.push_back(tag);
        }
        result.candidate_count_ = local.candidate_count_;
        result.rejected_count_ = local.rejected_count_;
    }
    // A reduced guide can erase the payload of an interior marker. Let the
    // ordinary source search resolve unexplained ink when the guide has no match.
    if (tags_.empty() && !region.empty())
        return false;
    const float sx = float(image.cols) / guide_.cols, sy = float(image.rows) / guide_.rows;
    for (auto& tag : tags_)
        tag.corners_px_ = square_tag::source_quad(tag.corners_px_, {sx, sy});
    border_.align_visible(image, tags_);
    for (const auto& tag : tags_) {
        result.ids_.push_back(tag.id_);
        result.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    return true;
}
}  // namespace aruco3cuda::cpu::detail
