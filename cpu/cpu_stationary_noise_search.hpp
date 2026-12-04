// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "automatic_search.hpp"
#include "binary_median.hpp"
#include "cpu_stationary_edge_geometry.hpp"
#include "cpu_stationary_field_options.hpp"
#include "cpu_stationary_noise_grid.hpp"
#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "noisy_ink.hpp"
#include "noisy_print_search.hpp"
#include "small_tag_refinement.hpp"
#include "tag_codebook.hpp"
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace family = apriltag_small_cpu;
/// Track changes to a stationary noisy background and decode current native pixels.
/// Ownership: copies options and owns its image history. Synchronization: synchronous, one frame
/// at a time per instance (applies to all public member functions).
/// Example input: an empty field followed by a new print. Example output: verified current corners.
class StationaryNoiseSearch {
public:
    /// Initialize an empty reference history.
    /// @param options Reference lifetime and contrast limits.
    /// @param print_options Settings for current-frame supplemental print discovery.
    /// Example input: default options. Example output: ready() is false.
    explicit StationaryNoiseSearch(const CpuStationaryNoiseOptions& options,
                                   const family::NoisyPrintConfig& print_options = {})
        : print_(print_options), options_(options) {}

    /// Invalidate the established reference and previously decoded positions.
    /// Example input: a camera cut. Example output: ready() is false.
    void reset() {
        border_active_ = false;
        base_.release();
        last_.clear();
        age_ = 0;
        reference_age_ = 0;
    }
    /// Capture a new background guide and reset the age counters.
    /// @param g Native Gray8 field.
    /// @param strong_prints Prepare the strong-print admission path.
    /// Example input: a 1280×720 empty frame. Example output: a 160×90 reference.
    void set(const cv::Mat& g, bool strong_prints = false) {
        border_active_ = false;
        strong_prints_ = strong_prints;
        if (strong_prints_) {
            adaptive_ = noise_grid::distributed_read_noise(g, options_.adaptive_minimum_residual_);
            moderate_ = false;
        } else {
            select_guide(g);
        }
        guide(g);
        current_.copyTo(base_);
        if (adaptive_)
            anchor_.set(base_);
        last_.clear();
        age_ = 0;
        reference_age_ = 0;
    }
    /// Seed the strong-print path from another search’s established guide.
    /// @param other Search whose background should be copied.
    /// Example input: a confirmed noisy field. Example output: an independent reference at age
    /// zero.
    void set_from(const StationaryNoiseSearch& other) {
        border_active_ = false;
        strong_prints_ = true;
        adaptive_ = other.adaptive_ && !other.moderate_;
        moderate_ = false;
        other.base_.copyTo(base_);
        if (adaptive_)
            anchor_.set(base_);
        age_ = 0;
        reference_age_ = 0;
        last_.clear();
    }
    /// @param gray Candidate Gray8 input.
    /// @return Whether its geometry fits the stored guide.
    /// Example input: a width not divisible by eight. Example output: false.
    bool matches_frame(const cv::Mat& gray) const {
        return gray.cols % 8 == 0 && gray.rows % 8 == 0 &&
               base_.size() == cv::Size(gray.cols / 8, gray.rows / 8);
    }
    // A sponsoring print must span multiple guide cells and darken the native frame.
    // Negative samples defer this frame to the ordinary detector.
    /// @param gray Current frame matching the stored reference.
    /// @param contrast Minimum darkening.
    /// @return True if a sampled 2×2 patch is sufficiently darker than its reference cell.
    /// Example input: unchanged pixels and contrast 10. Example output: false.
    bool has_dark_witness(const cv::Mat& gray, int contrast) const {
        for (int y = 12; y + 1 < gray.rows; y += 40) {
            const auto* row = gray.ptr<uchar>(y);
            const auto* row2 = gray.ptr<uchar>(y + 1);
            const auto* ref = base_.ptr<uchar>(y / 8);
            for (int x = 12; x + 1 < gray.cols; x += 40) {
                const int sum = row[x] + row[x + 1] + row2[x] + row2[x + 1];
                if (4 * ref[x / 8] - sum >= 4 * contrast)
                    return true;
            }
        }
        return false;
    }
    enum class ColdResult { unavailable, tentative, confirmed };
    /// Evaluate a potential empty field without a prior reference.
    /// @param gray Current Gray8 frame.
    /// @param config Read-noise detection settings.
    /// @return Unavailable on unresolved ink, otherwise tentative or independently confirmed.
    /// Example input: a detected noisy print. Example output: ColdResult::unavailable.
    ColdResult cold(const cv::Mat& gray, const family::VideoConfig& config) {
        border_active_ = false;
        strong_prints_ = false;
        select_guide(gray);
        guide(gray);
        cv::blur(current_, delta_, {9, 9});
        cv::subtract(delta_, current_, delta_);
        cv::threshold(delta_, mask_, options_.cold_difference_levels_, 255, cv::THRESH_BINARY);
        family::detail::median_binary3(mask_, clean_);
        const int coarse_count = cv::countNonZero(clean_);
        if (coarse_count > 1 || (coarse_count && !options_.confirm_quiet_cold_frame_))
            return ColdResult::unavailable;
        std::vector<cv::Point> coarse_sites;
        if (coarse_count)
            cv::findNonZero(clean_, coarse_sites);
        cv::Mat fine;
        if (!ink_.find(gray, config, config.read_noise_, &fine, false).empty())
            return ColdResult::unavailable;
        const bool confirmed = options_.confirm_quiet_cold_frame_ && !fine.empty() &&
                               quiet_at_native_scale(gray, fine, coarse_sites,
                                                     config.read_noise_.minimum_contrast_);
        if (coarse_count && !confirmed)
            return ColdResult::unavailable;
        current_.copyTo(base_);
        if (adaptive_)
            anchor_.set(base_);
        age_ = 0;
        reference_age_ = 0;
        return confirmed ? ColdResult::confirmed : ColdResult::tentative;
    }
    /// @return Whether this search holds a background guide.
    /// Example input: a just-reset instance. Example output: false.
    bool ready() const { return !base_.empty(); }
    bool find(const cv::Mat& g, family::VideoConfig config, std::vector<family::Detection>& out,
              std::vector<family::Detection>& verified_edges) {
        if (age_ >= options_.maximum_reference_age_ ||
            (adaptive_ && reference_age_ >= options_.maximum_adaptive_reference_age_) ||
            g.cols % 8 || g.rows % 8) {
            reset();
            return false;
        }
        ++age_;
        if (adaptive_)
            ++reference_age_;
        guide(g);
        if (current_.size() != base_.size()) {
            reset();
            return false;
        }
        if (adaptive_)
            anchor_.restore_local_darkening(base_, options_.difference_levels_,
                                            options_.maximum_crop_fraction_);
        cv::absdiff(base_, current_, delta_);
        cv::threshold(delta_, mask_, options_.difference_levels_, 255, cv::THRESH_BINARY);
        family::detail::median_binary3(mask_, clean_);
        // A 12-pixel entrant can cover only four guide cells. Preserve strong isolated
        // responses that the median would otherwise discard along with sensor noise.
        if (moderate_) {
            cv::threshold(delta_, mask_, 3 * options_.difference_levels_, 255, cv::THRESH_BINARY);
            cv::bitwise_or(clean_, mask_, clean_);
        }
        const int changed = cv::countNonZero(clean_);
        if (!changed && strong_prints_) {
            // An isolated cell may be a newly entered small print. A strong-reference
            // result may report an empty frame only if native acquisition can ignore it.
            cv::threshold(delta_, mask_, 3 * options_.difference_levels_, 255, cv::THRESH_BINARY);
            if (cv::countNonZero(mask_))
                return false;
        }
        if (!changed) {
            if (adaptive_) {
                age_ = 0;
                cv::addWeighted(base_, .5, current_, .5, 0, base_);
            }
            last_.clear();
            border_active_ = false;
            return true;
        }
        if (changed > options_.maximum_changed_fraction_ * base_.total()) {
            reset();
            return false;
        }
        cv::dilate(clean_, close_, {}, cv::Point(-1, -1), 2);
        std::vector<std::vector<cv::Point>> cs;
        cv::findContours(close_, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        current_boundary_ = false;
        if (options_.enhance_edge_changes_)
            collect_edge_prints(g, cs, config.read_noise_.minimum_contrast_, verified_edges);
        for (std::size_t contour_index = 0; contour_index < cs.size(); ++contour_index) {
            const auto& c = cs[contour_index];
            auto box = cv::boundingRect(c);
            if (box.area() < options_.minimum_component_area_)
                continue;
            const int l = std::max(0, (box.x - 2) * 8), t = std::max(0, (box.y - 2) * 8);
            const int r = std::min(g.cols, (box.x + box.width + 2) * 8),
                      b = std::min(g.rows, (box.y + box.height + 2) * 8);
            if ((r - l) * (b - t) > options_.maximum_crop_fraction_ * g.total())
                return false;
            cv::Rect region(l, t, r - l, b - t);
            auto crop = g(region);
            config.faint_guide_side_px_ = std::min(crop.cols, crop.rows) / 4;
            cv::Mat area;
            const auto guide_box = cv::Rect(l / 8, t / 8, (r - l) / 8, (b - t) / 8);
            cv::Mat component = clean_(guide_box);
            if (strong_prints_ && cs.size() > 1) {
                // Overlapping padded boxes can contain pixels from another component.
                // Verify the current contour against only its own changed pixels.
                owned_.create(component.size(), CV_8U);
                owned_.setTo(0);
                cv::drawContours(owned_, cs, static_cast<int>(contour_index), cv::Scalar(255),
                                 cv::FILLED, cv::LINE_8, cv::noArray(), 0, -guide_box.tl());
                cv::bitwise_and(owned_, component, owned_);
                component = owned_;
            }
            if (component.empty())
                return false;

            if (options_.track_edge_changes_ && !strong_prints_ && !verified_edges.empty()) {
                std::vector<family::Detection> local;
                for (auto tag : verified_edges) {
                    if (!cv::Rect2f(region).contains(.5F *
                                                     (tag.corners_px_[0] + tag.corners_px_[2])))
                        continue;
                    for (auto& point : tag.corners_px_)
                        point -= cv::Point2f(region.tl());
                    local.push_back(tag);
                }
                if (!local.empty() && explained(component, local)) {
                    for (auto tag : local) {
                        for (auto& point : tag.corners_px_)
                            point += cv::Point2f(region.tl());
                        out.push_back(tag);
                    }
                    continue;
                }
            }
            family::detail::NoisyInk::Proposals p;
            bool filtered = false;
            const auto filter_crop = [&] {
                if (!filtered) {
                    cv::blur(crop, filtered_, {5, 5}, cv::Point(-1, -1),
                             cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
                    filtered = true;
                }
            };
            if (strong_prints_)
                find_dark_quads(crop, guide_box, p.ordinary_);
            for (const auto& old : last_) {
                if (strong_prints_ && !p.ordinary_.empty())
                    break;
                auto quad = old.corners_px_;
                const auto middle = (quad[0] + quad[2]) * .5F;
                if (!cv::Rect2f(region).contains(middle))
                    continue;
                for (auto& pt : quad)
                    pt -= cv::Point2f(region.tl());
                filter_crop();
                family::detail::refine_quad(filtered_, quad, false);
                auto decoded = family::detail::decode(filtered_, quad, 26,
                                                      config.read_noise_.minimum_contrast_, 1);
                if (decoded.id < 0)
                    continue;
                std::rotate(quad.begin(), quad.begin() + (4 - decoded.rotation) % 4, quad.end());
                family::Detection tag{decoded.id, quad, decoded.distance};
                if (!family::detail::fit_noisy_grid(filtered_, config.read_noise_, tag) ||
                    !family::detail::verify_payload(filtered_, tag.corners_px_, tag.id_, 26,
                                                    config.read_noise_.minimum_contrast_, 1))
                    continue;
                p.ordinary_.push_back(tag);
            }
            for (auto edge : verified_edges) {
                const auto center = .5F * (edge.corners_px_[0] + edge.corners_px_[2]);
                if (cv::Rect2f(region).contains(center)) {
                    for (auto& point : edge.corners_px_)
                        point -= cv::Point2f(region.tl());
                    const bool duplicate = std::any_of(
                            p.ordinary_.begin(), p.ordinary_.end(), [&](const auto& tag) {
                                return family::detail::same_print_location(tag.corners_px_,
                                                                           edge.corners_px_);
                            });
                    if (!duplicate)
                        p.ordinary_.push_back(edge);
                }
            }
            bool accounted = explained(component, p.ordinary_);
            if (options_.track_edge_changes_ && !accounted && p.ordinary_.empty() &&
                edge_geometry::is_truncated(g, base_, clean_, region, options_))
                continue;
            if (!accounted) {
                auto detected = ink_.find(crop, config, config.read_noise_, &area, false);
                family::detail::merge_unique(p.ordinary_, detected.ordinary_, .04);
                p.outline_retries_ = std::move(detected.outline_retries_);
            }
            if (p.ordinary_.empty() && p.outline_retries_.empty())
                print_.append(crop, config, p.ordinary_, area, true);
            family::detail::merge_unique(p.ordinary_, p.outline_retries_, .04);
            if (p.ordinary_.empty()) {
                filter_crop();
                cv::Mat back, contrast;
                cv::resize(base_(cv::Rect(l / 8, t / 8, (r - l) / 8, (b - t) / 8)), back,
                           crop.size(), 0, 0, cv::INTER_LINEAR);
                if (adaptive_)
                    noise_grid::append_residual_prints(
                            crop, filtered_, back, config.read_noise_, options_.difference_levels_,
                            options_.adaptive_minimum_print_side_px_, p.ordinary_);
                if (p.ordinary_.empty()) {
                    const double gain = static_cast<double>(options_.residual_gain_);
                    cv::addWeighted(filtered_, gain, back, -gain, 192, contrast);
                    auto candidates = residual_detector_.detect(contrast);
                    for (auto trial : candidates) {
                        if (!family::detail::verify_payload(
                                    filtered_, trial.corners_px_, trial.id_, 24,
                                    config.read_noise_.minimum_contrast_, 2))
                            continue;
                        if (!family::detail::fit_noisy_grid(filtered_, config.read_noise_, trial))
                            continue;
                        if (family::detail::verify_payload(filtered_, trial.corners_px_, trial.id_,
                                                           26, config.read_noise_.minimum_contrast_,
                                                           1))
                            p.ordinary_.push_back(trial);
                    }
                }
            }
            if (options_.track_edge_changes_ && !strong_prints_ &&
                (current_boundary_ || border_active_ || !verified_edges.empty()) &&
                p.ordinary_.empty()) {
                filter_crop();
                cv::Mat back, norm;
                cv::resize(base_(guide_box), back, crop.size(), 0, 0, cv::INTER_LINEAR);
                cv::addWeighted(filtered_, 4, back, -4, 160, norm);
                for (auto old : last_) {
                    if (!cv::Rect2f(region).contains(.5F *
                                                     (old.corners_px_[0] + old.corners_px_[2])))
                        continue;
                    for (auto& pt : old.corners_px_)
                        pt -= cv::Point2f(region.tl());
                    if (auto tag = edge_geometry::recover_known(
                                filtered_, norm, old, config.read_noise_.minimum_contrast_))
                        p.ordinary_.push_back(*tag);
                }
            }
            if (!accounted)
                accounted = explained(component, p.ordinary_);
            if (!accounted && (l == 0 || t == 0 || r == g.cols || b == g.rows)) {
                // Padding lets the contour tracer follow a whole rail next to the image edge.
                // The extrapolated pixels only propose a quad; every published corner and
                // payload must be supported by the physical frame.
                cv::Mat padded;
                const int margin = options_.edge_proposal_padding_px_;
                cv::copyMakeBorder(crop, padded, margin, margin, margin, margin,
                                   cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
                for (auto tag : residual_detector_.detect(padded)) {
                    for (auto& point : tag.corners_px_)
                        point -= cv::Point2f(margin, margin);
                    const cv::Rect2f bounds(0, 0, crop.cols, crop.rows);
                    if (std::all_of(tag.corners_px_.begin(), tag.corners_px_.end(),
                                    [&](auto point) { return bounds.contains(point); }) &&
                        family::detail::verify_payload<true>(crop, tag.corners_px_, tag.id_, 26,
                                                             config.read_noise_.minimum_contrast_,
                                                             0)) {
                        tag.corrected_bits_ = 0;
                        for (auto& point : tag.corners_px_)
                            point += cv::Point2f(region.tl());
                        verified_edges.push_back(tag);
                    }
                }
                // Other regions have already provided current, independently verified prints.
                if (options_.track_edge_changes_ && !strong_prints_)
                    family::detail::merge_unique(verified_edges, out, .04);
                return false;
            }
            if (!accounted)
                return false;
            for (auto& tag : p.ordinary_) {
                for (auto& pt : tag.corners_px_)
                    pt += cv::Point2f(region.tl());
                out.push_back(tag);
            }
        }
        if (adaptive_)
            noise_grid::update_background(base_, current_, close_);
        border_active_ =
                options_.track_edge_changes_ && (border_active_ || !verified_edges.empty());
        last_ = out;
        family::detail::refine_small_tag_corners(g, out, config.small_tag_refinement_);
        return true;
    }

private:
    void find_dark_quads(const cv::Mat& crop, cv::Rect guide_box,
                         std::vector<family::Detection>& tags) {
        cv::subtract(base_(guide_box), current_(guide_box), dark_);
        double peak = 0;
        cv::minMaxLoc(dark_, nullptr, &peak);
        if (peak <= 24)
            return;
        cv::threshold(dark_, dark_, std::max(12., .4 * peak), 255, cv::THRESH_BINARY);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(dark_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (auto& contour : contours) {
            const auto extent = cv::boundingRect(contour);
            if (extent.width < 3 || extent.height < 3)
                continue;
            for (auto& point : contour)
                point = 8 * point + cv::Point(4, 4);
            if (auto tag = read_strong(crop, contour))
                tags.push_back(*tag);
        }
    }
    // Propose the outer dark rail on the guide, then locate and decode the oriented grid
    // exclusively in the unscaled current crop.
    std::optional<family::Detection> read_strong(const cv::Mat& crop,
                                                 const std::vector<cv::Point>& path) {
        std::vector<cv::Point> hull, poly;
        cv::convexHull(path, hull);
        cv::approxPolyDP(hull, poly, .035 * cv::arcLength(hull, true), true);
        if (poly.size() != 4 || cv::contourArea(poly) < 196)
            return {};
        if (cv::contourArea(poly, true) < 0)
            std::reverse(poly.begin(), poly.end());
        family::detail::Quad seed;
        std::copy(poly.begin(), poly.end(), seed.begin());
        auto center = .25F * (seed[0] + seed[1] + seed[2] + seed[3]);
        for (float scale : {1.F, 1.05F, .96F}) {
            auto q = seed;
            for (auto& pt : q)
                pt = center + scale * (pt - center);
            if (!family::detail::refine_quad(crop, q, false, 4))
                continue;
            auto code = family::detail::decode<true>(crop, q, 26, 18, 1);
            if (code.id < 0)
                continue;
            std::rotate(q.begin(), q.begin() + (4 - code.rotation) % 4, q.end());
            family::Detection tag{code.id, q, code.distance};
            family::detail::align_decoded_grid(crop, tag);
            return tag;
        }
        return {};
    }
    void select_guide(const cv::Mat& gray) {
        const bool strong =
                noise_grid::distributed_read_noise(gray, options_.adaptive_minimum_residual_);
        moderate_ = options_.adaptive_minimum_residual_ && !strong &&
                    options_.moderate_minimum_residual_ &&
                    noise_grid::has_matte_surround(gray, options_.moderate_surround_range_) &&
                    noise_grid::distributed_read_noise(gray, options_.moderate_minimum_residual_);
        adaptive_ = strong || moderate_;
    }
    bool quiet_at_native_scale(const cv::Mat& gray, const cv::Mat& fine,
                               const std::vector<cv::Point>& coarse_sites, int contrast) {
        cv::blur(fine, delta_, {7, 7});
        cv::absdiff(fine, delta_, delta_);
        cv::threshold(delta_, mask_, contrast, 255, cv::THRESH_BINARY);
        // Surviving 2-by-2 groups contain coherent local contrast at quarter resolution.
        cv::erode(mask_, clean_, cv::Matx<uchar, 2, 2>::ones());
        const int count = cv::countNonZero(clean_);
        if (count > options_.maximum_cold_witnesses_)
            return false;
        std::vector<cv::Point> sites;
        if (count)
            cv::findNonZero(clean_, sites);
        for (const auto point : coarse_sites)
            sites.push_back(2 * point);
        for (const auto point : sites) {
            const int margin = 2 * options_.edge_proposal_padding_px_;
            const cv::Rect native(4 * point.x - margin, 4 * point.y - margin, 2 * margin + 4,
                                  2 * margin + 4);
            if (!residual_detector_.detect(gray(native & cv::Rect({}, gray.size()))).empty())
                return false;
        }
        return true;
    }

    bool verify_edge(const cv::Mat& crop, const cv::Mat& filtered, int contrast,
                     family::Detection& tag) const {
        const auto original = tag.corners_px_;
        const auto center = .25F * (original[0] + original[1] + original[2] + original[3]);
        const cv::Rect2f bounds(0, 0, crop.cols, crop.rows);
        // Local normalization can move a small contour across a fraction of a cell.
        // Both physical views must support the oriented word and one must read it exactly.
        for (const float scale : {1.F, .98F, 1.02F, .96F, 1.04F}) {
            for (std::size_t i = 0; i < original.size(); ++i)
                tag.corners_px_[i] = center + scale * (original[i] - center);
            if (!std::all_of(tag.corners_px_.begin(), tag.corners_px_.end(),
                             [&](auto pt) { return bounds.contains(pt); }))
                continue;
            const auto raw = family::detail::verify_payload<true>(crop, tag.corners_px_, tag.id_,
                                                                  26, contrast, 2);
            const auto denoised = family::detail::verify_payload<true>(filtered, tag.corners_px_,
                                                                       tag.id_, 26, contrast, 2);
            if (raw && denoised && (*raw == 0 || *denoised == 0)) {
                tag.corrected_bits_ = *denoised;
                return true;
            }
        }
        return false;
    }

    void collect_edge_prints(const cv::Mat& gray,
                             const std::vector<std::vector<cv::Point>>& contours, int contrast,
                             std::vector<family::Detection>& edges) {
        constexpr int scale = 8;
        for (const auto& contour : contours) {
            const auto box = cv::boundingRect(contour);
            const int side = std::max(box.width, box.height);
            const int distance = std::min(
                    {box.x, box.y, current_.cols - box.br().x, current_.rows - box.br().y});
            if (side < options_.minimum_unexplained_side_ ||
                side > options_.maximum_edge_side_cells_ || distance > side ||
                box.area() > options_.maximum_edge_area_cells_)
                continue;
            const cv::Rect region = cv::Rect(scale * (box.x - 2), scale * (box.y - 2),
                                             scale * (box.width + 4), scale * (box.height + 4)) &
                                    cv::Rect({}, gray.size());
            if (options_.track_edge_changes_ && distance == 0) {
                current_boundary_ = true;
                if (edge_geometry::is_truncated(gray, base_, clean_, region, options_)) {
                    border_active_ = true;
                    continue;
                }
            }
            const auto crop = gray(region);
            cv::GaussianBlur(crop, edge_filtered_, {3, 3}, .65, 0,
                             cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
            if (options_.track_edge_changes_) {
                const auto guide_region = edge_geometry::guide_box(region);
                const auto changed_box = cv::boundingRect(clean_(guide_region));
                const cv::Point2f center(8 * (changed_box.x + .5F * changed_box.width),
                                         8 * (changed_box.y + .5F * changed_box.height));
                const auto verify = [&](auto& tag) {
                    return verify_edge(crop, edge_filtered_, contrast, tag);
                };
                const auto count = edges.size();
                for (const auto& previous : last_) {
                    auto tag = edge_geometry::track_print(edge_filtered_, region, center, previous,
                                                          options_.edge_maximum_tracked_side_px_,
                                                          verify);
                    if (tag && explained(clean_(guide_region), {*tag})) {
                        for (auto& point : tag->corners_px_)
                            point += cv::Point2f(region.tl());
                        edges.push_back(*tag);
                        break;
                    }
                }
                if (edges.size() != count ||
                    edge_geometry::find_dark_prints(crop, edge_filtered_, base_, gray.size(),
                                                    region, contrast, options_, verify, edges))
                    continue;
            }
            cv::blur(edge_filtered_, edge_mean_, {15, 15}, {-1, -1},
                     cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
            const double gain = static_cast<double>(options_.edge_contrast_gain_);
            cv::addWeighted(edge_filtered_, gain, edge_mean_, -gain, 128, edge_normalized_);
            const int padding = options_.edge_proposal_padding_px_;
            cv::copyMakeBorder(edge_normalized_, edge_padded_, padding, padding, padding, padding,
                               cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
            for (auto tag : residual_detector_.detect(edge_padded_)) {
                for (auto& point : tag.corners_px_)
                    point -= cv::Point2f(padding, padding);
                if (verify_edge(crop, edge_filtered_, contrast, tag)) {
                    for (auto& point : tag.corners_px_)
                        point += cv::Point2f(region.tl());
                    edges.push_back(tag);
                }
            }
        }
    }

    // Every connected change large enough for acquisition must be accounted for by
    // a current decoded print. Nearby entrants can share the same dilated component.
    bool explained(const cv::Mat& mask, const std::vector<family::Detection>& tags) {
        if (tags.empty())
            return false;
        mask.copyTo(unexplained_);
        for (const auto& tag : tags) {
            auto corners = tag.corners_px_;
            auto center = (corners[0] + corners[1] + corners[2] + corners[3]) * .25F;
            std::array<cv::Point, 4> pixel{};
            for (unsigned i = 0; i < 4; ++i)
                pixel[i] = (center + (corners[i] - center) * options_.paper_margin_factor_) *
                           (1.F / 8);
            cv::fillConvexPoly(unexplained_, pixel, cv::Scalar(0));
        }
        std::vector<std::vector<cv::Point>> residual;
        cv::findContours(unexplained_, residual, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        return std::none_of(residual.begin(), residual.end(), [&](const auto& path) {
            const auto box = cv::boundingRect(path);
            return box.width >= options_.minimum_unexplained_side_ &&
                   box.height >= options_.minimum_unexplained_side_;
        });
    }
    void guide(const cv::Mat& g) {
        if (adaptive_ && !moderate_ && (!border_active_ || strong_prints_))
            noise_grid::sample_guide<8>(g, current_);
        else
            noise_grid::sample_guide<4>(g, current_);
    }

    family::Detector residual_detector_;
    family::detail::NoisyInk ink_;
    family::detail::NoisyPrintSearch print_;
    std::vector<family::Detection> last_;
    cv::Mat filtered_, edge_filtered_, edge_mean_, edge_normalized_, edge_padded_;
    CpuStationaryNoiseOptions options_;
    cv::Mat unexplained_, base_, current_, delta_, mask_, clean_, close_;
    noise_grid::BackgroundAnchor anchor_;
    cv::Mat owned_, dark_;
    bool current_boundary_ = false;
    bool border_active_ = false;
    bool strong_prints_ = false;
    bool adaptive_ = false;
    bool moderate_ = false;
    int reference_age_ = 0;
    int age_ = 0;
};

}  // namespace aruco3cuda::cpu::detail
