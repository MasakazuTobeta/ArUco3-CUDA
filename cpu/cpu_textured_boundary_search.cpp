// SPDX-License-Identifier: Apache-2.0
#include "cpu_textured_boundary_search.hpp"
#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "faint_guide.hpp"
#include "luma_distribution.hpp"

#include <algorithm>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
namespace {
using apriltag_small_cpu::Detection;
using apriltag_small_cpu::detail::BorderSearch;
using apriltag_small_cpu::detail::LumaDistribution;
apriltag_small_cpu::Config component_config(int threshold) {
    apriltag_small_cpu::Config search;
    search.components_.emplace();
    search.components_->threshold_ = threshold;
    search.components_->sharp_edge_refinement_ = true;
    return search;
}
void read_sides(BorderSearch& window, const cv::Mat& guide, cv::Rect region, cv::Rect touching,
                cv::Size frame, std::vector<Detection>& result) {
    if (touching.y == 0)
        window.append_window(guide, 0, region, result);
    if (touching.x == 0)
        window.append_window(guide, 3, region, result);
    if (touching.br().x == frame.width)
        window.append_window(guide, 1, region, result);
    if (touching.br().y == frame.height)
        window.append_window(guide, 2, region, result);
}
int ink_floor(const cv::Mat& patch) {
    LumaDistribution::Bins bins{};
    int count = 0;
    for (int y = 0; y < patch.rows; y += 5) {
        const auto* row = patch.ptr<std::uint8_t>(y);
        for (int x = 0; x < patch.cols; x += 5) {
            ++bins[row[x]];
            ++count;
        }
    }
    return LumaDistribution(bins).level_at_rank((count - 1) / 50);
}
}  // namespace
CpuTexturedBoundarySearch::CpuTexturedBoundarySearch(const CpuTexturedBoundaryOptions& options)
    : options_(options),
      components_(component_config(
              apriltag_small_cpu::VideoConfig{}.midtone_boundary_.luma_threshold_)),
      automatic_([] {
          apriltag_small_cpu::Config c;
          c.automatic_.emplace();
          return c;
      }()) {
    const auto level = [](int n) { return n >= 0 && n <= 255; };
    if (!level(options.minimum_median_luma_) ||
        options.minimum_median_luma_ > options.maximum_median_luma_ ||
        options.maximum_median_luma_ > options.maximum_high_luma_ ||
        !level(options.maximum_high_luma_) || options.maximum_rough_per_mille_ < 0 ||
        options.maximum_rough_per_mille_ > 1000 || !level(options.interior_edge_contrast_) ||
        options.maximum_interior_edge_per_mille_ < 0 ||
        options.maximum_interior_edge_per_mille_ > 1000 ||
        !(options.maximum_clipped_side_ratio_ >= 1 && options.maximum_clipped_side_ratio_ <= 16) ||
        options.interior_clearance_ratio_ < 1 || options.interior_clearance_ratio_ > 32 ||
        !level(options.minimum_rim_edge_contrast_) || !level(options.edge_luma_drop_) ||
        !level(options.minimum_rim_span_) || options.guide_short_side_px_ < 64 ||
        options.guide_short_side_px_ > 2048 || !level(options.minimum_light_level_) ||
        !level(options.maximum_dark_level_) || !level(options.cell_contrast_) ||
        options.cell_contrast_ > options.minimum_light_level_ ||
        options.minimum_cell_samples_ < 1 || options.maximum_regions_ < 1 ||
        options.maximum_regions_ > 128 || options.minimum_region_padding_px_ < 1 ||
        options.minimum_region_padding_px_ > 512 || !level(options.dark_exposure_floor_) ||
        options.dark_exposure_floor_ > options.light_exposure_floor_ ||
        !level(options.light_exposure_floor_) ||
        !std::all_of(options.ink_levels_.begin(), options.ink_levels_.end(), level) ||
        !std::all_of(options.cell_radii_px_.begin(), options.cell_radii_px_.end(),
                     [](int r) { return r >= 1 && r <= 32; }))
        throw std::invalid_argument("invalid textured-boundary search settings");
    for (std::size_t i = 0; i < windows_.size(); ++i) {
        auto config = apriltag_small_cpu::VideoConfig{}.midtone_boundary_;
        config.luma_threshold_ = options_.ink_levels_[i];
        config.packed_contours_ = true;
        windows_[i] = std::make_unique<BorderSearch>(config, 3);
    }
    const auto profile = tag36h11_search_config(Tag36h11Search::kMultiscaleComponents);
    std::string message;
    if (native_.initialize("DICT_APRILTAG_36h11", profile.detector_, &message,
                           profile.video_.detector_options_) != Status::kOk)
        throw std::invalid_argument(message);
}
bool CpuTexturedBoundarySearch::field(const cv::Mat& gray) {
    sampled_ = std::min(gray.rows, gray.cols) >= 32;
    if (!sampled_)
        return false;
    samples_.collect(gray, options_.interior_edge_contrast_);
    const int count = samples_.size();
    if (count < 40 ||
        1000 * samples_.interior_edges() >
                options_.maximum_interior_edge_per_mille_ * samples_.interior() ||
        1000 * samples_.edges_at(16) > options_.maximum_rough_per_mille_ * count)
        return false;
    const int median = samples_.rank(count / 2);
    if (median < options_.minimum_median_luma_ || median > options_.maximum_median_luma_ ||
        samples_.rank(count - count / 10) > options_.maximum_high_luma_)
        return false;
    LumaDistribution::Bins bins{};
    int rim = 0, dark = 0, transitions = 0;
    const int threshold = median - options_.edge_luma_drop_;
    const auto read = [&](int value, int next) {
        ++bins[value];
        ++rim;
        dark += value < threshold;
        transitions += std::min(value, next) < threshold &&
                       std::abs(value - next) >= options_.minimum_rim_edge_contrast_;
    };
    const int step = std::max(3, std::min(gray.rows, gray.cols) / 320);
    const int delta = 3 * step;
    for (int x = 0; x < gray.cols; x += step) {
        const int ahead = std::min(x + delta, gray.cols - 1);
        for (int y : {2, gray.rows - 3}) {
            const auto* row = gray.ptr<std::uint8_t>(y);
            read(row[x], row[ahead]);
        }
    }
    for (int y = 0; y < gray.rows; y += step) {
        const auto *row = gray.ptr<std::uint8_t>(y),
                   *ahead = gray.ptr<std::uint8_t>(std::min(y + delta, gray.rows - 1));
        for (int x : {2, gray.cols - 3})
            read(row[x], ahead[x]);
    }
    if (dark < 3 || transitions < 2)
        return false;
    const LumaDistribution perimeter(bins);
    return perimeter.level_at_rank(rim / 2) - perimeter.level_at_rank(rim * 3 / 100) >=
           options_.minimum_rim_span_;
}
void CpuTexturedBoundarySearch::merge(const std::vector<Detection>& found, cv::Point offset,
                                      float sx, float sy) {
    for (auto tag : found) {
        for (auto& p : tag.corners_px_)
            p = {(p.x + offset.x + .5F) * sx - .5F, (p.y + offset.y + .5F) * sy - .5F};
        const auto center = (tag.corners_px_[0] + tag.corners_px_[2]) * .5F;
        const auto width = tag.corners_px_[0] - tag.corners_px_[2];
        const float radius2 = .04F * width.dot(width);
        if (std::none_of(tags_.begin(), tags_.end(), [&](const auto& existing) {
                const auto delta =
                        center - (existing.corners_px_[0] + existing.corners_px_[2]) * .5F;
                return tag.id_ == existing.id_ && delta.dot(delta) < radius2;
            }))
            tags_.push_back(tag);
    }
}
void CpuTexturedBoundarySearch::verify_region(const cv::Mat& gray, const cv::Mat& guide,
                                              cv::Rect region, int scale) {
    const auto patch = guide(region);
    const int base = ink_floor(patch);
    const float sx = float(gray.cols) / guide.cols, sy = float(gray.rows) / guide.rows;
    found_.clear();
    for (std::size_t i = 0; i < windows_.size(); ++i) {
        if ((i == 1 && base >= options_.light_exposure_floor_) ||
            (i == 2 && base < options_.dark_exposure_floor_))
            continue;
        read_sides(*windows_[i], guide, region, region, guide.size(), found_);
        if (!found_.empty()) {
            merge(found_, {}, sx, sy);
            return;
        }
    }
    const auto inside = components_.detect(patch);
    if (!inside.empty()) {
        merge(inside, region.tl(), sx, sy);
        return;
    }
    if (scale == 1) {
        if (!have_half_) {
            cv::resize(gray, half_, {(gray.cols + 1) / 2, (gray.rows + 1) / 2}, 0, 0,
                       cv::INTER_NEAREST_EXACT);
            have_half_ = true;
        }
        cv::Rect small(region.x / 2, region.y / 2, (region.width + 1) / 2, (region.height + 1) / 2);
        small &= cv::Rect({}, half_.size());
        read_sides(*windows_[0], half_, small, region, guide.size(), found_);
        if (!found_.empty()) {
            merge(found_, {}, float(gray.cols) / half_.cols, float(gray.rows) / half_.rows);
            return;
        }
    }
    cv::Rect source(cvRound(double(region.x) * gray.cols / guide.cols),
                    cvRound(double(region.y) * gray.rows / guide.rows),
                    cvRound(double(region.width) * gray.cols / guide.cols),
                    cvRound(double(region.height) * gray.rows / guide.rows));
    source &= cv::Rect({}, gray.size());
    auto input = gray(source);
    if (scale == 1) {
        CpuResult result;
        std::string message;
        if (native_.detect(input, &result, &message) != Status::kOk)
            throw std::runtime_error(message);
        for (std::size_t i = 0; i < result.ids_.size(); ++i) {
            Detection tag{result.ids_[i], {}, 0};
            std::copy_n(result.corners_[i].begin(), 4, tag.corners_px_.begin());
            found_.push_back(tag);
        }
    } else {
        const int step = std::max(1, scale / 2);
        if (step > 1) {
            cv::resize(input, work_,
                       {(input.cols + step - 1) / step, (input.rows + step - 1) / step}, 0, 0,
                       cv::INTER_NEAREST_EXACT);
            input = work_;
        }
        found_ = automatic_.detect(input);
        for (auto& tag : found_)
            for (auto& p : tag.corners_px_)
                p = {(p.x + .5F) * source.width / input.cols - .5F,
                     (p.y + .5F) * source.height / input.rows - .5F};
    }
    merge(found_, source.tl(), 1, 1);
}
bool CpuTexturedBoundarySearch::detect(const cv::Mat& gray, CpuVideoResult& value) {
    supplement_ = {};
    if (!field(gray))
        return false;
    const int scale = std::max(
            1, cvRound(double(std::min(gray.rows, gray.cols)) / options_.guide_short_side_px_));
    auto guide = gray;
    if (scale > 1) {
        apriltag_small_cpu::detail::resize_nearest_guide(gray, guide_, scale,
                                                         cv::INTER_NEAREST_EXACT);
        guide = guide_;
    }
    bool interior = false;
    if (!cells_.find(guide, options_, regions_, interior))
        return false;
    tags_.clear();
    have_half_ = false;
    for (const auto& region : regions_)
        verify_region(gray, guide, region, scale);
    windows_[0]->align_visible(
            gray, tags_, apriltag_small_cpu::VideoConfig{}.midtone_edge_refinement_margin_ratio_,
            options_.maximum_clipped_side_ratio_);
    CpuVideoResult result;
    result.full_frame_ = true;
    for (const auto& tag : tags_) {
        result.detections_.ids_.push_back(tag.id_);
        result.detections_.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    result.detections_.candidate_count_ = tags_.size();
    if (interior) {
        supplement_ = std::move(result.detections_);
        return false;
    }
    value = std::move(result);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
