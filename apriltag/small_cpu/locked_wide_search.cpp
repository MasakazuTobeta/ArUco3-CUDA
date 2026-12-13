// SPDX-License-Identifier: Apache-2.0
#include "locked_wide_search.hpp"
#include "regional_detection.hpp"

#include "geometry.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kTileSide = 32;

bool valid_regions(const LockedWideConfig& cfg) {
    return cfg.maximum_changed_tiles_ >= 1 && cfg.maximum_changed_tiles_ <= 1024 &&
           cfg.region_padding_px_ >= 1 && cfg.region_padding_px_ <= 128 &&
           cfg.maximum_region_side_px_ >= kTileSide && cfg.maximum_region_side_px_ <= 512;
}

bool valid_background(const LockedWideConfig& cfg) {
    return cfg.maximum_reference_age_ != 0 && cfg.residual_luma_delta_ >= 1 &&
           cfg.residual_luma_delta_ <= 255 && cfg.maximum_unexplained_px_ >= 0;
}

bool valid_legacy_outline_limits(const LockedWideConfig& cfg) {
    return cfg.optical_short_side_px_ >= 8 && cfg.optical_short_side_px_ <= 36 &&
           cfg.maximum_opposite_side_ratio_ >= 1 && cfg.maximum_opposite_side_ratio_ <= 3 &&
           cfg.maximum_optical_hypotheses_ >= 1 && cfg.maximum_optical_hypotheses_ <= 8;
}

void merge_intersecting_regions(cv::Rect& gathered, std::vector<cv::Rect>& regions) {
    for (;;) {
        const auto overlap = std::find_if(regions.begin(), regions.end(), [&](cv::Rect region) {
            return !(gathered & region).empty();
        });
        if (overlap == regions.end())
            return;
        gathered |= *overlap;
        regions.erase(overlap);
    }
}

bool new_tile_change(bool was_changed, const std::uint8_t* current, const std::uint8_t* old,
                     int tile, int columns) {
    const int x = kTileSide * tile;
    return !was_changed && std::memcmp(current + x, old + x, std::min(kTileSide, columns - x)) != 0;
}

}  // namespace

LockedWideSearch::LockedWideSearch(const VideoConfig& config) : settings_(*config.locked_wide_) {
    const auto& cfg = settings_;
    const bool valid_frame = cfg.minimum_frame_pixels_ != 0 &&
                             cfg.minimum_frame_pixels_ <= cfg.maximum_frame_pixels_;
    if (!valid_frame || !valid_regions(cfg) || !valid_background(cfg) ||
        !valid_legacy_outline_limits(cfg) || cfg.minimum_outline_area_px2_ < 1)
        throw std::invalid_argument("invalid AprilTag locked wide search settings");
}

void LockedWideSearch::reset() noexcept {
    background_.release();
    age_ = 0;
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
            if (!new_tile_change(status[tile], current, old, tile, gray.cols))
                continue;
            status[tile] = 1;
            if (++changed > settings_.maximum_changed_tiles_)
                return std::nullopt;
        }
    }

    const cv::Rect frame({}, gray.size());
    const int pad = settings_.region_padding_px_;
    std::vector<cv::Rect> regions;
    for (int i = 0; i < rows * cols; ++i) {
        if (!changed_[i])
            continue;
        const int x = i % cols, y = i / cols;
        cv::Rect gathered = cv::Rect(x * kTileSide - pad, y * kTileSide - pad, kTileSide + 2 * pad,
                                     kTileSide + 2 * pad) &
                            frame;
        merge_intersecting_regions(gathered, regions);
        if (std::max(gathered.width, gathered.height) > settings_.maximum_region_side_px_)
            return std::nullopt;
        regions.push_back(gathered);
    }
    return regions;
}

bool LockedWideSearch::covered(const cv::Mat& gray, cv::Rect region,
                               const std::vector<Detection>& tags) const {
    std::vector<cv::Rect> explained;
    for (const auto& tag : tags) {
        auto q = tag.corners_px_;
        const auto centroid = center(q);
        // Include the quiet zone around each paper print and a small raster halo.
        for (auto& point : q)
            point = centroid + 1.27F * (point - centroid);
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

std::vector<Detection> LockedWideSearch::read(const cv::Mat& pixels) {
    auto tags = this->native_.detect(pixels);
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
        const auto tags = detect_region(
                gray, region, [this](const cv::Mat& pixels) { return this->read(pixels); });
        if (tags.empty() || !covered(gray, region, tags))
            return std::nullopt;
        detections.insert(detections.end(), tags.begin(), tags.end());
    }
    return detections;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
