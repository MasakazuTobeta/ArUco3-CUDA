// SPDX-License-Identifier: Apache-2.0
#include "locked_wide_search.hpp"

#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "optical_print_fit.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

VideoConfig local_config(VideoConfig config) {
    config.locked_wide_.reset();
    return config;
}

constexpr int kTileSide = 32;

}  // namespace

LockedWideSearch::LockedWideSearch(const VideoConfig& config)
    : settings_(*config.locked_wide_), crop_settings_(local_config(config)) {
    const auto& cfg = settings_;
    if (cfg.minimum_frame_pixels_ == 0 || cfg.minimum_frame_pixels_ > cfg.maximum_frame_pixels_ ||
        cfg.maximum_changed_tiles_ < 1 || cfg.maximum_changed_tiles_ > 1024 ||
        cfg.region_padding_px_ < 1 || cfg.region_padding_px_ > 128 ||
        cfg.maximum_region_side_px_ < kTileSide || cfg.maximum_region_side_px_ > 512 ||
        cfg.maximum_reference_age_ == 0 || cfg.residual_luma_delta_ < 1 ||
        cfg.residual_luma_delta_ > 255 || cfg.maximum_unexplained_px_ < 0 ||
        cfg.minimum_outline_area_px2_ < 1 ||
        !(cfg.optical_short_side_px_ >= 8 && cfg.optical_short_side_px_ <= 36) ||
        !(cfg.maximum_opposite_side_ratio_ >= 1 && cfg.maximum_opposite_side_ratio_ <= 3) ||
        cfg.maximum_optical_hypotheses_ < 1 || cfg.maximum_optical_hypotheses_ > 8)
        throw std::invalid_argument("invalid AprilTag locked wide search settings");
}

void LockedWideSearch::reset() noexcept {
    background_.release();
    age_ = 0;
    if (crop_)
        crop_->reset();
}

void LockedWideSearch::observe_empty(const cv::Mat& gray) {
    if (gray.total() >= settings_.minimum_frame_pixels_ &&
        gray.total() <= settings_.maximum_frame_pixels_ && std::max(gray.cols, gray.rows) < 32767) {
        gray.copyTo(background_);
        age_ = 0;
    }
}

std::optional<std::vector<cv::Rect>> LockedWideSearch::changes(const cv::Mat& gray) {
    const int cols = (gray.cols + kTileSide - 1) / kTileSide;
    const int rows = (gray.rows + kTileSide - 1) / kTileSide;
    changed_.assign(static_cast<std::size_t>(cols) * rows, 0);
    int changed = 0;
    for (int y = 0; y < gray.rows; ++y) {
        const auto* current = gray.ptr(y);
        const auto* old = background_.ptr(y);
        if (std::memcmp(current, old, gray.cols) == 0)
            continue;
        auto* status = changed_.data() + (y / kTileSide) * cols;
        for (int tile = 0; tile < cols; ++tile) {
            const int x = kTileSide * tile;
            if (status[tile] ||
                std::memcmp(current + x, old + x, std::min(kTileSide, gray.cols - x)) == 0)
                continue;
            status[tile] = 1;
            if (++changed > settings_.maximum_changed_tiles_)
                return std::nullopt;
        }
    }

    const cv::Rect frame({}, gray.size());
    const int pad = settings_.region_padding_px_;
    std::vector<cv::Rect> regions;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            if (!changed_[y * cols + x])
                continue;
            cv::Rect gathered = cv::Rect(x * kTileSide - pad, y * kTileSide - pad,
                                         kTileSide + 2 * pad, kTileSide + 2 * pad) &
                                frame;
            for (auto it = regions.begin(); it != regions.end();) {
                if ((gathered & *it).empty()) {
                    ++it;
                } else {
                    gathered |= *it;
                    regions.erase(it);
                    it = regions.begin();
                }
            }
            if (std::max(gathered.width, gathered.height) > settings_.maximum_region_side_px_)
                return std::nullopt;
            regions.push_back(gathered);
        }
    }
    return regions;
}

bool LockedWideSearch::covered(const cv::Mat& gray, cv::Rect region,
                               const std::vector<Detection>& tags) const {
    std::vector<cv::Rect> explained;
    for (const auto& tag : tags) {
        auto q = tag.corners_px_;
        const auto center = .25F * (q[0] + q[1] + q[2] + q[3]);
        // Include the quiet zone around each paper print and a small raster halo.
        for (auto& point : q)
            point = center + 1.27F * (point - center);
        explained.push_back(cv::boundingRect(q) + cv::Size(6, 6) - cv::Point(3, 3));
    }
    int unexplained = 0;
    for (int y = region.y; y < region.br().y; ++y) {
        const auto* current = gray.ptr(y);
        const auto* old = background_.ptr(y);
        for (int x = region.x; x < region.br().x; ++x) {
            if (std::abs(current[x] - old[x]) < settings_.residual_luma_delta_)
                continue;
            const bool explained_pixel =
                    std::any_of(explained.begin(), explained.end(),
                                [&](cv::Rect box) { return box.contains(cv::Point(x, y)); });
            if (!explained_pixel && ++unexplained > settings_.maximum_unexplained_px_)
                return false;
        }
    }
    return true;
}

std::optional<Detection> LockedWideSearch::read_outline(const cv::Mat& pixels,
                                                        const cv::Mat& background) {
    cv::absdiff(pixels, background, difference_);
    std::optional<Detection> best;
    std::vector<Detection> narrow;
    int word_id = -1;
    for (const int level : {0, 3, 7, 14, 25, 40}) {
        cv::threshold(difference_, threshold_, level, 255, cv::THRESH_BINARY);
        cv::findContours(threshold_, contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours_) {
            const auto bounds = cv::boundingRect(contour);
            if (std::min(bounds.width, bounds.height) < 9 ||
                cv::contourArea(contour) < settings_.minimum_outline_area_px2_)
                continue;
            cv::convexHull(contour, hull_);
            const auto perimeter = cv::arcLength(hull_, true);
            for (const float tolerance : {.035F, .065F, .09F}) {
                cv::approxPolyDP(hull_, polygon_, tolerance * perimeter, true);
                if (polygon_.size() != 4)
                    continue;
                if (cv::contourArea(polygon_, true) < 0)
                    std::reverse(polygon_.begin(), polygon_.end());
                Quad outline;
                std::copy(polygon_.begin(), polygon_.end(), outline.begin());
                const auto center = .25F * (outline[0] + outline[1] + outline[2] + outline[3]);
                for (const float scale :
                     {.77F, .80F, .73F, .82F, .87F, .95F, 1.02F, .68F, .66F, .60F}) {
                    auto quad = outline;
                    for (auto& point : quad)
                        point = center + scale * (point - center);
                    const auto read = decode<true>(pixels, quad, 20, 5, 1);
                    if (read.id < 0)
                        continue;
                    std::rotate(quad.begin(), quad.begin() + (4 - read.rotation) % 4, quad.end());
                    Detection tag{read.id, quad, read.distance};
                    align_decoded_grid(pixels, tag);
                    const auto bits =
                            verify_payload<true>(pixels, tag.corners_px_, tag.id_, 22, 5, 1);
                    if (!bits)
                        continue;
                    tag.corrected_bits_ = *bits;
                    if (word_id >= 0 && word_id != tag.id_)
                        return std::nullopt;
                    word_id = tag.id_;
                    const auto side = std::min(length(tag.corners_px_[1] - tag.corners_px_[0]),
                                               length(tag.corners_px_[2] - tag.corners_px_[1]));
                    if (side > settings_.optical_short_side_px_) {
                        if (!best || prefers_grid_transition_fit(pixels, tag, *best))
                            best = tag;
                    } else if (std::none_of(
                                       narrow.begin(), narrow.end(), [&](const Detection& known) {
                                           return close_quad(known.corners_px_, tag.corners_px_,
                                                             .22F, .5F, false);
                                       })) {
                        narrow.push_back(tag);
                    }
                }
            }
        }
    }

    std::stable_sort(narrow.begin(), narrow.end(), [&](const Detection& a, const Detection& b) {
        return prefers_grid_transition_fit(pixels, a, b);
    });
    float residual = 1.F;
    const auto count = std::min(narrow.size(),
                                static_cast<std::size_t>(settings_.maximum_optical_hypotheses_));
    for (std::size_t i = 0; i < count; ++i) {
        auto tag = narrow[i];
        float error = 1.F;
        if (!fit_optical_print(pixels, tag, .60F, error) || error >= residual)
            continue;
        if (const auto bits = verify_payload<true>(pixels, tag.corners_px_, tag.id_, 22, 5, 1)) {
            residual = error;
            tag.corrected_bits_ = *bits;
            best = tag;
        }
    }
    return best;
}

std::vector<Detection> LockedWideSearch::read(const cv::Mat& gray, cv::Rect region) {
    const auto pixels = gray(region);
    if (!crop_)
        crop_.emplace(crop_settings_);
    else
        crop_->reset();
    auto tags = crop_->detect(pixels);
    if (tags.empty()) {
        if (auto tag = read_outline(pixels, background_(region)))
            tags.push_back(*tag);
    }
    for (auto& tag : tags) {
        // A strongly asymmetric small footprint needs the full-frame geometry path.
        const auto& q = tag.corners_px_;
        for (int i = 0; i < 2; ++i) {
            const float a = length(q[i] - q[i + 1]), b = length(q[i + 2] - q[(i + 3) % 4]);
            if (!(std::max(a, b) <= std::min(a, b) * settings_.maximum_opposite_side_ratio_))
                return {};
        }
        const auto bits = verify_payload<true>(pixels, tag.corners_px_, tag.id_, 16, 5,
                                               std::max(1, tag.corrected_bits_));
        if (!bits)
            return {};
        tag.corrected_bits_ = *bits;
        for (auto& point : tag.corners_px_)
            point += cv::Point2f(region.tl());
    }
    return tags;
}

std::optional<std::vector<Detection>> LockedWideSearch::find(const cv::Mat& gray) {
    if (background_.empty())
        return std::nullopt;
    if (background_.size() != gray.size() || ++age_ > settings_.maximum_reference_age_) {
        reset();
        return std::nullopt;
    }
    const auto regions = changes(gray);
    if (!regions) {
        reset();
        return std::nullopt;
    }
    std::vector<Detection> detections;
    for (const auto region : *regions) {
        auto tags = read(gray, region);
        if (tags.empty() || !covered(gray, region, tags))
            return std::nullopt;
        detections.insert(detections.end(), tags.begin(), tags.end());
    }
    return detections;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
