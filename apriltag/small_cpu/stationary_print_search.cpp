// SPDX-License-Identifier: Apache-2.0
#include "stationary_print_search.hpp"

#include "faint_guide.hpp"
#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "isolated_ink.hpp"
#include "regional_detection.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
constexpr int kScale = 4;
constexpr int kTileRows = 4;
constexpr int kTileCols = 6;
constexpr int kTextureStep = 3;
cv::Rect padded(cv::Rect box, int padding, cv::Size size) {
    return (box + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
           cv::Rect({}, size);
}
cv::Rect native_region(cv::Rect guide) {
    return cv::Rect(guide.tl() * kScale, guide.size() * kScale);
}

bool guide_quad(const std::vector<cv::Point>& contour, cv::Point origin, double tolerance,
                Quad& quad) {
    std::vector<cv::Point> hull, polygon;
    cv::convexHull(contour, hull);
    cv::approxPolyDP(hull, polygon, tolerance * cv::arcLength(hull, true), true);
    if (polygon.size() != 4)
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    for (int i = 0; i < 4; ++i)
        quad[i] = cv::Point2f(polygon[i] + origin) * float(kScale) + cv::Point2f(1.5F, 1.5F);
    return true;
}

bool valid_change_settings(const StationaryPrintConfig& config) {
    return !(config.difference_levels_ < 1 || config.difference_levels_ >= 255 ||
             config.edge_padding_cells_ < 1 || config.edge_padding_cells_ > 128 ||
             !(config.maximum_edge_search_fraction_ > 0 &&
               config.maximum_edge_search_fraction_ <= 1));
}

bool valid_reference_settings(const StationaryPrintConfig& config) {
    return !(config.minimum_guide_side_px_ < 2 || config.minimum_textured_tiles_ < 1 ||
             config.minimum_textured_tiles_ > kTileRows * kTileCols ||
             config.maximum_unexplained_samples_ < 0 ||
             !(config.maximum_changed_fraction_ > 0 && config.maximum_changed_fraction_ < 1));
}

bool valid_rail_settings(const StationaryPrintConfig& config) {
    return !(config.native_radius_px_ < 2 || config.native_radius_px_ > 32 ||
             config.samples_per_edge_ < 12 || config.samples_per_edge_ > 300 ||
             !(config.maximum_rail_residual_ > 0 && config.maximum_rail_residual_ <= 1) ||
             !(config.bright_surround_margin_ratio_ >= 0 &&
               config.bright_surround_margin_ratio_ <= .5F));
}

void classify_changes(const cv::Mat& current, const cv::Mat& reference, int threshold,
                      cv::Mat& changed, cv::Mat& darker) {
    cv::absdiff(current, reference, changed);
    cv::threshold(changed, changed, threshold, 255, cv::THRESH_BINARY);
    cv::subtract(reference, current, darker);
    cv::threshold(darker, darker, threshold, 255, cv::THRESH_BINARY);
}

int phase_sample(const std::uint8_t* row, int x) {
    const auto* cell = row + 8 * x;
    return (cell[0] + cell[1] + cell[2] + cell[3] + 2) / 4;
}

bool scan_smooth_tail(const std::uint8_t* reference, const std::uint8_t* source, int first,
                      int columns, int threshold, int& left, int& right, bool& changed) {
    for (int x = first; x < columns; x += 2) {
        const int delta = reference[x] - source[kScale * x + 1];
        if (delta < -threshold)
            return false;
        if (delta > threshold) {
            left = std::min(left, x);
            right = std::max(right, x + 1);
            changed = true;
        }
    }
    return true;
}

cv::Rect enclosed_changes(int left, int top, int right, int bottom) {
    if (right <= left)
        return {};
    return cv::Rect(left, top, right - left, bottom - top);
}

std::optional<cv::Rect> smooth_change_bounds(const cv::Mat& gray, const cv::Mat& base,
                                             int threshold) {
    int left = base.cols, right = 0, top = base.rows, bottom = 0;
    for (int y = 0; y < base.rows; y += 2) {
        const auto* reference = base.ptr<std::uint8_t>(y);
        const auto* source = gray.ptr<std::uint8_t>(kScale * y + 1);
        bool changed = false;
        if (!scan_smooth_tail(reference, source, 0, base.cols, threshold, left, right, changed))
            return std::nullopt;
        if (changed) {
            top = std::min(top, y);
            bottom = y + 1;
        }
    }
    return enclosed_changes(left, top, right, bottom);
}

struct PhaseBounds {
    int x0, y0, x1, y1;
};

std::vector<std::vector<cv::Point>> find_change_outlines(const cv::Mat& mask, cv::Rect support) {
    const cv::Mat crop = mask(support);
    // Preserve a zero exterior when OpenCV pads the contour input.
    const cv::Mat view(crop.size(), crop.type(), crop.data, crop.step[0]);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(view, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, support.tl());
    return contours;
}

}  // namespace

StationaryPrintSearch::StationaryPrintSearch(const StationaryPrintConfig& config)
    : settings_(config) {
    if (!valid_change_settings(config) || !valid_reference_settings(config) ||
        !valid_rail_settings(config))
        throw std::invalid_argument("invalid stationary print search configuration");
}

void StationaryPrintSearch::reset() noexcept {
    base_.release();
    phase_reference_.release();
    age_ = 0;
    smooth_reference_ = false;
    sampled_region_ = {};
}

void StationaryPrintSearch::set_smooth_reference(const cv::Mat& gray,
                                                 int smooth_grid_minimum_side_px) {
    reset();
    sample_area4(gray, base_);
    smooth_reference_ = true;
    smooth_grid_minimum_side_px_ = smooth_grid_minimum_side_px;
}

bool StationaryPrintSearch::textured_background(const VideoConfig& config) const {
    int textured = 0;
    for (int ty = 0; ty < kTileRows; ++ty) {
        for (int tx = 0; tx < kTileCols; ++tx) {
            int witnesses = 0;
            const int end_y = (ty + 1) * base_.rows / kTileRows - kTextureStep;
            const int end_x = (tx + 1) * base_.cols / kTileCols - kTextureStep;
            for (int y = ty * base_.rows / kTileRows + kTextureStep; y < end_y && witnesses < 3;
                 y += kTextureStep) {
                const auto* row = base_.ptr<std::uint8_t>(y);
                const auto* above = base_.ptr<std::uint8_t>(y - kTextureStep);
                const auto* below = base_.ptr<std::uint8_t>(y + kTextureStep);
                for (int x = tx * base_.cols / kTileCols + kTextureStep; x < end_x;
                     x += kTextureStep) {
                    const int curvature = 4 * row[x] - row[x - kTextureStep] -
                                          row[x + kTextureStep] - above[x] - below[x];
                    witnesses += std::abs(curvature) > 2 * config.faint_background_difference_;
                }
            }
            textured += witnesses >= 3;
            if (textured >= settings_.minimum_textured_tiles_)
                return true;
        }
    }
    return false;
}

void StationaryPrintSearch::save_phase_reference(const cv::Mat& gray) {
    phase_reference_.create((base_.rows + 1) / 2, (base_.cols + 1) / 2, CV_8U);
    for (int y = 0; y < phase_reference_.rows; ++y) {
        const auto* row = gray.ptr<uchar>(8 * y + 1);
        auto* dest = phase_reference_.ptr<uchar>(y);
        for (int x = 0; x < phase_reference_.cols; ++x)
            dest[x] = phase_sample(row, x);
    }
}

void StationaryPrintSearch::update(const cv::Mat& gray, bool textured, bool empty,
                                   const VideoConfig& config) {
    if (empty && textured && gray.cols % kScale == 0 && gray.rows % kScale == 0 &&
        std::min(gray.cols, gray.rows) >= 64) {
        smooth_reference_ = false;
        sample_area4(gray, base_);
        age_ = 0;
        if (!textured_background(config))
            reset();
        else if (settings_.regional_texture_search_) {
            save_phase_reference(gray);
        }
    } else if (!textured || age_ >= config.full_search_interval_) {
        reset();
    }
}

cv::Rect StationaryPrintSearch::difference_masks() {
    classify_changes(current_, base_, settings_.difference_levels_, changed_, darker_);
    return cv::boundingRect(changed_);
}

cv::Rect StationaryPrintSearch::sample_change_masks(const cv::Mat& gray, cv::Rect guide_box,
                                                    const VideoConfig& config) {
    if (guide_box.empty())
        return {};
    const auto support = padded(guide_box, config.faint_background_window_, base_.size());
    const auto threshold = settings_.difference_levels_;
    current_.create(base_.size(), CV_8U);
    changed_.create(base_.size(), CV_8U);
    darker_.create(base_.size(), CV_8U);
    const auto ref = base_(support);
    auto current = current_(support), changed = changed_(support), darker = darker_(support);
    sample_area4(gray(native_region(support)), current);
    classify_changes(current, ref, threshold, changed, darker);
    return support;
}

cv::Rect StationaryPrintSearch::textured_changes(const cv::Mat& gray) const {
    PhaseBounds bounds{phase_reference_.cols, phase_reference_.rows, 0, 0};
    const int threshold = settings_.difference_levels_;
    for (int y = 0; y < phase_reference_.rows; ++y) {
        const auto* row = gray.ptr<uchar>(8 * y + 1);
        const auto* ref = phase_reference_.ptr<uchar>(y);
        for (int x = 0; x < phase_reference_.cols; ++x) {
            const int v = phase_sample(row, x);
            if (std::abs(v - ref[x]) > threshold) {
                bounds.x0 = std::min(bounds.x0, x);
                bounds.x1 = std::max(bounds.x1, x + 1);
                bounds.y0 = std::min(bounds.y0, y);
                bounds.y1 = y + 1;
            }
        }
    }
    if (bounds.x1 <= bounds.x0)
        return {};
    return cv::Rect(2 * bounds.x0, 2 * bounds.y0, 2 * (bounds.x1 - bounds.x0),
                    2 * (bounds.y1 - bounds.y0));
}

bool StationaryPrintSearch::read_contour(const std::vector<cv::Point>& contour, cv::Point origin,
                                         const cv::Mat& gray, const VideoConfig& config,
                                         Detection& detection) const {
    Quad quad;
    if (!guide_quad(contour, origin, .035, quad))
        return false;
    if (!verify_stationary_print(gray, quad, config.faint_decode_contrast_, settings_, detection))
        return false;
    if (smooth_reference_ && !align_smooth_grid(gray, detection, config.faint_decode_contrast_,
                                                smooth_grid_minimum_side_px_)) {
        auto fit = detection.corners_px_;
        if (propose_faint_grid(gray, detection.id_, config.faint_decode_contrast_, fit))
            commit_verified_refit(gray, fit, config.faint_decode_contrast_, detection);
    }
    return true;
}

bool StationaryPrintSearch::read_region(cv::Rect box, const cv::Mat& gray,
                                        const VideoConfig& config, Detection& detection) {
    // A change can include both the quiet zone and the black print. Re-segment inside its box.
    cv::Mat difference, mask;
    cv::subtract(base_(box), current_(box), difference);
    cv::threshold(difference, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> paths;
    const auto read_mask = [&](const cv::Mat& pixels, cv::Point origin, int retrieval) {
        cv::findContours(pixels, paths, retrieval, cv::CHAIN_APPROX_SIMPLE);
        return std::any_of(paths.begin(), paths.end(), [&](const auto& path) {
            return path.size() >= 4 && cv::contourArea(path) > .1 * box.area() &&
                   read_contour(path, origin, gray, config, detection);
        });
    };
    if (read_mask(mask, box.tl(), cv::RETR_EXTERNAL))
        return true;
    const cv::Rect region =
            padded(box, config.faint_background_window_ + 1, current_.size()) & sampled_region_;
    local_ink_mask(current_(region), config.faint_background_window_,
                   config.faint_background_difference_, columns_, local_);
    return read_mask(local_, region.tl(), cv::RETR_LIST);
}

// A textured support can change in both directions when paper covers the original substrate.
// Check whether the phase guide is quiet enough to infer the outline from those changes.
bool StationaryPrintSearch::quiet_paper_background(const cv::Mat& gray) const {
    if (phase_reference_.empty() || settings_.bright_surround_margin_ratio_ <= 0)
        return false;
    int changed = 0, samples = 0;
    const int threshold = std::max(1, settings_.difference_levels_ / 2);
    for (int y = 3; y < phase_reference_.rows; y += 8) {
        const auto* row = gray.ptr<uchar>(8 * y + 1);
        const auto* previous = phase_reference_.ptr<uchar>(y);
        for (int x = 3; x < phase_reference_.cols; x += 9) {
            const int sample = phase_sample(row, x);
            const int difference = std::abs(sample - previous[x]);
            changed += difference >= threshold && difference <= settings_.difference_levels_;
            ++samples;
        }
    }
    return changed <= settings_.maximum_changed_fraction_ * samples;
}

bool StationaryPrintSearch::paper_explains_changes(cv::Rect box, int low, int high) const {
    const int tolerance = settings_.difference_levels_;
    for (int y = 0; y < box.height; ++y) {
        const auto* change = changed_.ptr<uchar>(box.y + y) + box.x;
        const auto* now = current_.ptr<uchar>(box.y + y) + box.x;
        const auto* before = base_.ptr<uchar>(box.y + y) + box.x;
        const auto* mask = paper_mask_.ptr<uchar>(y);
        for (int x = 0; x < box.width; ++x) {
            if (!change[x] || mask[x] == 3)
                continue;
            if (!mask[x])
                return false;
            const int minimum = mask[x] == 1 ? std::min(low, int(before[x])) : low;
            const int maximum = mask[x] == 1 ? std::max(high, int(before[x])) : high;
            if (now[x] < minimum - tolerance || now[x] > maximum + tolerance)
                return false;
        }
    }
    return true;
}

bool StationaryPrintSearch::explained_paper(const cv::Mat& gray, const Detection& tag,
                                            cv::Rect box) {
    const auto& corners = tag.corners_px_;
    const auto center = .25F * (corners[0] + corners[1] + corners[2] + corners[3]);
    const float margin = settings_.bright_surround_margin_ratio_;
    std::array<cv::Point, 4> print, solid, surround;
    int low = 255, high = 0;
    for (int i = 0; i < 4; ++i) {
        const auto radial = corners[i] - center;
        const auto guide = [&](float scale) {
            return cv::Point((center + radial * scale - cv::Point2f(1.5F, 1.5F)) / float(kScale)) -
                   box.tl();
        };
        const float radius = static_cast<float>(cv::norm(radial));
        if (radius < kScale)
            return false;
        print[i] = guide(1.F + float(kScale) / (2.F * radius));
        solid[i] = guide(1.F + margin - 2.F * kScale / radius);
        surround[i] = guide(1.F + 2.F * margin);
        const auto mid = .5F * (corners[i] + corners[(i + 1) % 4]);
        const cv::Point witness(center + (mid - center) * (1.F + .5F * margin));
        if (!cv::Rect({}, gray.size()).contains(witness))
            return false;
        const int value = gray.at<uchar>(witness);
        low = std::min(low, value);
        high = std::max(high, value);
    }
    // The interior of exposed paper must have its observed color. At a soft paper
    // edge, the current sample can be a mixture of that paper and the original
    // field.
    paper_mask_.create(box.size(), CV_8U);
    paper_mask_.setTo(0);
    cv::fillConvexPoly(paper_mask_, surround.data(), 4, cv::Scalar(1));
    cv::fillConvexPoly(paper_mask_, solid.data(), 4, cv::Scalar(2));
    cv::fillConvexPoly(paper_mask_, print.data(), 4, cv::Scalar(3));
    return paper_explains_changes(box, low, high);
}

bool StationaryPrintSearch::read_paper_matte(const cv::Mat& gray, cv::Rect card,
                                             const VideoConfig& config, const Quad& outer,
                                             cv::Point2f center, Detection& detection) {
    // A noisy outline can place a rail outside the native fit radius. The paper
    // bounds a second segmentation using only current intensities. Try the inner
    // paper first to keep textured neighboring pixels out of its mean.
    const auto sampled = current_(card);
    for (float scale : {1.F / (1.F + .5F * settings_.bright_surround_margin_ratio_), 1.F}) {
        std::array<cv::Point, 4> boundary;
        for (int i = 0; i < 4; ++i) {
            const auto corner = center + scale * (outer[i] - center);
            boundary[i] = cv::Point((corner - cv::Point2f(1.5F, 1.5F)) / float(kScale)) - card.tl();
        }
        cv::Mat mask(card.size(), CV_8U, cv::Scalar(0)), ink;
        cv::fillConvexPoly(mask, boundary.data(), 4, cv::Scalar(255));
        cv::compare(sampled, cv::mean(sampled, mask), ink, cv::CMP_LT);
        cv::bitwise_and(ink, mask, ink);
        std::vector<std::vector<cv::Point>> paths;
        cv::findContours(ink, paths, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& path : paths) {
            if (cv::contourArea(path) > .2 * card.area() &&
                read_contour(path, card.tl(), gray, config, detection) &&
                explained_paper(gray, detection, card))
                return true;
        }
    }
    return false;
}

bool StationaryPrintSearch::paper_covers_dark_ink(cv::Rect card, cv::Rect dark) const {
    return !((card & dark) != dark ||
             padded(card, settings_.edge_padding_cells_, base_.size()).area() >
                     settings_.maximum_edge_search_fraction_ * base_.total());
}

bool StationaryPrintSearch::read_paper_seed(const cv::Mat& gray, cv::Rect card,
                                            const VideoConfig& config, const Quad& outer,
                                            Detection& detection) {
    const auto center = .25F * (outer[0] + outer[1] + outer[2] + outer[3]);
    for (const float scale : {1.F, 1.F / (1.F + this->settings_.bright_surround_margin_ratio_)}) {
        Quad seed;
        for (std::size_t i = 0; i < seed.size(); ++i)
            seed[i] = center + (outer[i] - center) * scale;
        if (verify_stationary_print(gray, seed, config.faint_decode_contrast_, this->settings_,
                                    detection) &&
            this->explained_paper(gray, detection, card))
            return true;
    }
    return false;
}

std::optional<cv::Rect> StationaryPrintSearch::read_paper(
        const cv::Mat& gray, cv::Rect dark, const VideoConfig& config,
        const std::vector<std::vector<cv::Point>>& changes, bool include_matte,
        Detection& detection) {
    for (const auto& contour : changes) {
        const cv::Rect card = cv::boundingRect(contour);
        if (!this->paper_covers_dark_ink(card, dark))
            continue;
        Quad outer;
        if (!guide_quad(contour, {}, .04, outer))
            continue;
        if (this->read_paper_seed(gray, card, config, outer, detection))
            return card;
        if (include_matte &&
            this->read_paper_matte(gray, card, config, outer, center(outer), detection))
            return card;
    }
    return std::nullopt;
}

std::optional<cv::Rect> StationaryPrintSearch::changed_support(const cv::Mat& gray,
                                                               const VideoConfig& config) {
    if (!smooth_reference_ && phase_reference_.empty()) {
        sample_area4(gray, current_);
        sampled_region_ = cv::Rect({}, current_.size());
        return difference_masks();
    }
    // Probe the guide for a search window, then classify its samples within the halo.
    const auto bounds = smooth_reference_
                                ? smooth_change_bounds(gray, base_, settings_.difference_levels_)
                                : std::optional<cv::Rect>{textured_changes(gray)};
    if (!bounds)
        return std::nullopt;
    return sampled_region_ = sample_change_masks(gray, *bounds, config);
}

void StationaryPrintSearch::clear_verified_print(cv::Rect box) {
    const int margin =
            cvCeil(settings_.bright_surround_margin_ratio_ * std::max(box.width, box.height));
    if (margin > kScale) {
        // The white paper can extend beyond the verified print. Keep dark changes
        // in its surround visible so an adjacent print still triggers
        // acquisition.
        const auto surround = padded(box, margin, changed_.size());
        cv::bitwise_and(changed_(surround), darker_(surround), changed_(surround));
    }
    changed_(padded(box, kScale, changed_.size())).setTo(0);
}

bool StationaryPrintSearch::verify_paper_region(const cv::Mat& gray, const VideoConfig& config,
                                                cv::Rect box, bool include_matte, Detection& tag,
                                                RecoveryState& state) {
    if (!state.paper_changes) {
        state.paper_changes.emplace();
        if (!phase_reference_.empty() && settings_.bright_surround_margin_ratio_ > 0)
            *state.paper_changes = find_change_outlines(changed_, state.support);
    }
    auto paper = read_paper(gray, box, config, *state.paper_changes, include_matte, tag);
    if (!paper)
        return false;
    append_distinct_print(state.tags, tag);
    changed_(*paper).setTo(0);
    state.verified_paper.push_back(*paper);
    return true;
}

StationaryPrintSearch::RegionRecovery StationaryPrintSearch::recover_region(
        const cv::Mat& gray, const VideoConfig& config, cv::Rect box, Detection& tag,
        RecoveryState& state) {
    if (!state.paper_first)
        state.paper_first = quiet_paper_background(gray);
    const bool paper_first = *state.paper_first;
    // Quiet paper puts the native paper seed first and reserves its matte for last.
    if (paper_first && verify_paper_region(gray, config, box, false, tag, state))
        return RegionRecovery::recorded;
    if (read_region(box, gray, config, tag))
        return RegionRecovery::needs_footprint_check;
    if (!paper_first && verify_paper_region(gray, config, box, true, tag, state))
        return RegionRecovery::recorded;
    if (retry_frame_edge(gray, box, config, state)) {
        changed_(padded(box, kScale, changed_.size())).setTo(0);
        return RegionRecovery::recorded;
    }
    if (paper_first && verify_paper_region(gray, config, box, true, tag, state))
        return RegionRecovery::recorded;
    return RegionRecovery::failed;
}

bool StationaryPrintSearch::recover_contour(const cv::Mat& gray, const VideoConfig& config,
                                            const std::vector<cv::Point>& contour,
                                            RecoveryState& state) {
    const cv::Rect box = cv::boundingRect(contour);
    if (std::min(box.width, box.height) < settings_.minimum_guide_side_px_)
        return true;
    if (std::any_of(state.verified_paper.begin(), state.verified_paper.end(),
                    [&](cv::Rect paper) { return (paper & box) == box; }))
        return true;
    if (smooth_reference_) {
        double low, high;
        cv::minMaxLoc(current_(box), &low, &high);
        if (high - low > config.faint_maximum_scene_span_)
            return false;
    }
    Detection tag;
    if (!read_contour(contour, {}, gray, config, tag)) {
        const auto fallback = recover_region(gray, config, box, tag, state);
        if (fallback == RegionRecovery::failed)
            return false;
        if (fallback == RegionRecovery::recorded)
            return true;
    }
    const auto footprint = cv::boundingRect(tag.corners_px_);
    const auto patch = native_region(box);
    if ((footprint & patch).area() < std::min(footprint.area(), patch.area()) / 2)
        return false;
    append_distinct_print(state.tags, tag);
    clear_verified_print(box);
    return true;
}

bool StationaryPrintSearch::recover_edge_changes(const cv::Mat& gray, const VideoConfig& config,
                                                 RecoveryState& state) {
    const auto remains = find_change_outlines(this->changed_, state.support);
    int isolated = 0, retries = 0;
    for (const auto& path : remains) {
        const auto box = cv::boundingRect(path);
        if (box.area() == 1) {
            if (++isolated > settings_.maximum_unexplained_samples_)
                return false;
            continue;
        }
        if (++retries > config.maximum_changed_regions_ ||
            !retry_frame_edge(gray, box, config, state))
            return false;
    }
    return true;
}

bool StationaryPrintSearch::recover_unexplained(const cv::Mat& gray, const VideoConfig& config,
                                                RecoveryState& state) {
    const cv::Mat unexplained = changed_(state.support);
    const int count = cv::countNonZero(unexplained);
    if (count == 1 && settings_.maximum_unexplained_samples_ == 0)
        return false;
    if (count > 1) {
        // Thin changes directly on the image boundary can be clipped ink. A
        // complete current-frame search of each bounded window can resolve these
        // independently.
        if (count > settings_.maximum_unexplained_samples_ && !settings_.regional_texture_search_)
            return false;
        return recover_edge_changes(gray, config, state);
    }
    return true;
}

void StationaryPrintSearch::refine_recovered_tags(const cv::Mat& gray, const VideoConfig& config,
                                                  RecoveryState& state) const {
    auto& tags = state.tags;
    if (!smooth_reference_ && config.refine_diffuse_edges_)
        refine_diffuse_tags(gray, config.faint_decode_contrast_, tags,
                            config.maximum_diffuse_reseed_cells_);
    if (state.retried_edge) {
        for (auto& tag : tags) {
            auto refined = tag.corners_px_;
            refine_quad(gray, refined, false);
            commit_verified_refit(gray, refined, config.faint_decode_contrast_, tag);
        }
    }
}

bool StationaryPrintSearch::reference_matches(const cv::Mat& gray, const VideoConfig& config) {
    if (base_.empty() || base_.cols * kScale != gray.cols || base_.rows * kScale != gray.rows ||
        ++age_ >= config.full_search_interval_)
        return false;
    return true;
}

std::optional<std::vector<Detection>> StationaryPrintSearch::detect(const cv::Mat& gray,
                                                                    const VideoConfig& config) {
    if (!reference_matches(gray, config))
        return std::nullopt;
    const auto bounds = changed_support(gray, config);
    if (!bounds)
        return std::nullopt;
    const auto support = *bounds;
    if (support.empty())
        return std::vector<Detection>{};
    const auto limit = settings_.maximum_changed_fraction_ * base_.total();
    const auto area = static_cast<std::size_t>(support.width) * support.height;
    if (area > limit && cv::countNonZero(changed_(support)) > limit) {
        reset();
        return std::nullopt;
    }
    const auto contours = find_change_outlines(darker_, support);
    RecoveryState state;
    state.support = support;
    for (const auto& contour : contours)
        if (!recover_contour(gray, config, contour, state))
            return std::nullopt;
    if (!recover_unexplained(gray, config, state))
        return std::nullopt;
    refine_recovered_tags(gray, config, state);
    return std::move(state.tags);
}

bool StationaryPrintSearch::retry_frame_edge(const cv::Mat& gray, cv::Rect box,
                                             const VideoConfig& config, RecoveryState& state) {
    if (!settings_.regional_texture_search_ ||
        (box.x && box.y && box.br().x != base_.cols && box.br().y != base_.rows))
        return false;
    const auto window = padded(box, settings_.edge_padding_cells_, base_.size());
    const auto region = native_region(window);
    if (region.area() > settings_.maximum_edge_search_fraction_ * gray.total())
        return false;
    IsolatedInk ink;
    auto local = config;
    local.faint_guide_side_px_ = std::max(32, std::min(region.width, region.height) / kScale);
    append_distinct_prints(state.tags, detect_region(gray, region, [&](const cv::Mat& pixels) {
                               return ink.find_faint(pixels, local, FaintGuide::adaptive_fallback);
                           }));
    state.retried_edge = true;
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
