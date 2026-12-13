// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

#include "aruco3cuda/dictionary.hpp"
#include "automatic_search.hpp"
#include "border_search.hpp"
#include "coarse_mask.hpp"
#include "component_candidates.hpp"
#include "cpu_contour_scan.hpp"
#include "cpu_grid_refine.hpp"
#include "geometry.hpp"
#include "gray_view.hpp"
#include "grid_alignment.hpp"
#include "local_payload_fit.hpp"
#include "regional_detection.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aruco3cuda::apriltag_small_cpu {
namespace {

using detail::bilinear;
using detail::center;
using detail::cross;
using detail::length;
using detail::Point;
using detail::Quad;

using detail::Decode;
using detail::decode;
using detail::kBorderSide;
using detail::kPayloadSide;
using detail::kRingSamples;
constexpr int kImageSideLimit = 32768;

bool outside_range(int value, int low, int high) {
    return value < low || value > high;
}

bool outside_half_open(int value, int low, int high) {
    return value < low || value >= high;
}

bool valid_finite_minimum(double value, double minimum) {
    return value >= minimum && std::isfinite(value);
}

bool valid_decode_contrast(float value) {
    return value > 0 && value <= 255;
}

bool valid_dim_sampling(const CoarseConfig& config) {
    return !outside_range(config.dim_sample_floor_, 0, 255) &&
           !outside_range(config.dim_sample_percentage_, 0, 100);
}

void validate_coarse_config(const CoarseConfig& config) {
    if (outside_range(config.sample_stride_px_, 2, 4) || !valid_dim_sampling(config) ||
        outside_range(config.tile_side_samples_, 3, 32) ||
        outside_range(config.tile_minimum_contrast_, 1, 255) ||
        outside_half_open(config.minimum_quad_side_samples_, 3, kImageSideLimit) ||
        outside_range(config.minimum_ring_matches_, 1, kRingSamples) ||
        !valid_decode_contrast(config.minimum_decode_contrast_) ||
        outside_half_open(config.minimum_retry_side_px_, 0, kImageSideLimit) ||
        outside_range(config.grid_radius_px_, 2, 32)) {
        throw std::invalid_argument("Invalid coarse AprilTag candidate parameters");
    }
}

void validate_payload_fit(const ComponentConfig& config) {
    if (config.local_payload_fit_) {
        const auto& fit = *config.local_payload_fit_;
        if (!valid_finite_minimum(fit.minimum_side_px_, 8) ||
            !valid_finite_minimum(fit.minimum_displacement_px_, 0) ||
            !valid_finite_minimum(fit.maximum_displacement_cells_, 0))
            throw std::invalid_argument("Invalid local payload fit settings");
    }
}

void validate_local_threshold(const ComponentConfig& config) {
    const int side = config.local_midrange_side_samples_;
    if ((side != 0 && (side < 3 || side > 31 || side % 2 == 0 || config.exposure_ ||
                       config.alternate_contour_threshold_)) ||
        outside_range(config.local_midrange_offset_, 0, 127)) {
        throw std::invalid_argument("Invalid AprilTag component local threshold configuration");
    }
}

void validate_exposure(const ComponentConfig& config) {
    if (config.exposure_) {
        const auto& exposure = *config.exposure_;
        if (outside_range(exposure.minimum_low_percentile_, 0, 255) ||
            outside_range(exposure.highlight_reference_, 0, 255) ||
            outside_range(exposure.adjustment_percent_, 0, 100) ||
            outside_range(exposure.maximum_adjustment_, 0, 255))
            throw std::invalid_argument("Invalid AprilTag component exposure adjustment");
    }
}

bool valid_component_shape(const ComponentConfig& config) {
    return config.maximum_aspect_ratio_ >= 1 && config.maximum_aspect_ratio_ < kImageSideLimit &&
           config.minimum_fill_ratio_ >= 0 &&
           config.maximum_fill_ratio_ >= config.minimum_fill_ratio_ &&
           config.maximum_fill_ratio_ <= 1 && config.hull_tolerance_ratio_ > 0 &&
           config.hull_tolerance_ratio_ <= 0.5 && config.minimum_quad_hull_ratio_ >= 0 &&
           config.minimum_quad_hull_ratio_ < 1;
}

bool valid_component_sampling(const ComponentConfig& config) {
    return !outside_range(config.sample_stride_px_, 2, 4) &&
           !outside_range(config.threshold_, 0, 255) && config.minimum_quad_side_samples_ >= 3 &&
           !outside_half_open(config.maximum_quad_side_samples_, config.minimum_quad_side_samples_,
                              kImageSideLimit) &&
           !outside_range(config.minimum_ring_matches_, 1, kRingSamples) &&
           !outside_half_open(config.maximum_expansion_side_px_, 0, kImageSideLimit) &&
           (config.grid_radius_px_ == 0 || !outside_range(config.grid_radius_px_, 2, 32));
}

void validate_component_config(const ComponentConfig& config) {
    validate_payload_fit(config);
    validate_local_threshold(config);
    validate_exposure(config);
    if (!valid_component_shape(config) || !valid_component_sampling(config))
        throw std::invalid_argument("Invalid AprilTag component candidate parameters");
}

void validate_adaptive_config(const Config& config) {
    if (config.native_maximum_mixed_percent_ < 0 || config.native_maximum_mixed_percent_ > 100)
        throw std::invalid_argument("Invalid native mixed exposure percentage");
    const int window = config.native_local_window_samples_;
    if ((window != 0 && (window < 3 || window > 31 || window % 2 == 0)) ||
        config.native_local_offset_ < 0 || config.native_local_offset_ > 127)
        throw std::invalid_argument("Invalid native adaptive contour configuration");
}

void validate_edge_retry_config(const Config& config) {
    if (config.native_edge_retry_radius_samples_ < 0 ||
        config.native_edge_retry_radius_samples_ > 4 ||
        config.native_edge_retry_maximum_cell_samples_ < 0 ||
        config.native_edge_retry_maximum_cell_samples_ > 8)
        throw std::invalid_argument("Invalid native edge retry radius");
}

void validate_native_grid_retry_config(const Config& config) {
    if (!(config.native_grid_retry_radius_cells_ >= 0 &&
          config.native_grid_retry_radius_cells_ <= 2))
        throw std::invalid_argument("Invalid native grid retry radius");
}

void validate_native_luma_config(const Config& config) {
    if (config.dark_threshold_ < 0 || config.bright_threshold_ < config.dark_threshold_ ||
        config.bright_threshold_ > 255 || config.bright_sample_floor_ < config.bright_threshold_ ||
        config.bright_sample_floor_ > 255 || config.bright_sample_percentage_ < 0 ||
        config.bright_sample_percentage_ > 100)
        throw std::invalid_argument("Invalid small AprilTag detector parameters");
}

void validate_native_decode_config(const Config& config) {
    if (config.minimum_ring_matches_ < 1 || config.minimum_ring_matches_ > kRingSamples ||
        !(config.minimum_contrast_ > 0 && config.minimum_contrast_ <= 255) ||
        !(config.polygon_tolerance_ratio_ > 0 && config.polygon_tolerance_ratio_ <= 0.5F) ||
        config.maximum_corrected_bits_ < 0 || config.maximum_corrected_bits_ > 3)
        throw std::invalid_argument("Invalid small AprilTag detector parameters");
}

void validate_native_recovery_config(const RecoveryConfig& config) {
    if (config.maximum_tracks_ == 0 || config.maximum_tracks_ > 256 ||
        config.maximum_translation_px_ < 0 || config.maximum_translation_px_ > 32 ||
        config.minimum_ring_matches_ < 16 || config.minimum_ring_matches_ > kRingSamples ||
        !(config.minimum_contrast_ > 0 && config.minimum_contrast_ <= 255))
        throw std::invalid_argument("Invalid AprilTag video recovery parameters");
}

void validate_alternate_contours(const Config& config) {
    const auto& components = *config.components_;
    validate_component_config(components);
    const auto threshold = components.alternate_contour_threshold_;
    if (threshold &&
        (*threshold < 0 || *threshold > 255 || !config.recovery_ ||
         components.sample_stride_px_ != 2 || components.sampled_contours_ || components.exposure_))
        throw std::invalid_argument(
                "Alternate contours require explicit fixed-threshold stride-2 components "
                "and video recovery, with an alternate threshold from 0 to 255");
}

void validate_native_automatic_config(const AutomaticConfig& config) {
    if (config.components_.alternate_contour_threshold_)
        throw std::invalid_argument("Alternate contours require explicit components");
    detail::validate_automatic_config(config);
    validate_coarse_config(config.coarse_);
    validate_component_config(config.components_);
}

void validate_config(const Config& config) {
    validate_native_grid_retry_config(config);
    validate_edge_retry_config(config);
    validate_adaptive_config(config);
    validate_native_luma_config(config);
    validate_native_decode_config(config);
    if (config.border_)
        detail::validate_border_config(*config.border_);
    if (config.recovery_)
        validate_native_recovery_config(*config.recovery_);
    const int search_count = config.coarse_.has_value() + config.components_.has_value() +
                             config.automatic_.has_value();
    if (search_count > 1)
        throw std::invalid_argument("AprilTag candidate searches are mutually exclusive");
    if (config.coarse_)
        validate_coarse_config(*config.coarse_);
    if (config.components_)
        validate_alternate_contours(config);
    if (config.automatic_)
        validate_native_automatic_config(*config.automatic_);
}

std::optional<int> select_threshold(const cv::Mat& gray, const Config& config, bool local) {
    int samples = 0;
    int bright = 0, dark = 0;
    for (int y = 5; y < gray.rows; y += 13) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        for (int x = 5; x < gray.cols; x += 17) {
            ++samples;
            dark += row[x] <= config.dark_threshold_;
            bright += row[x] >= config.bright_sample_floor_;
        }
    }
    // A dark foreground is still selective when the two intensity bands are well separated.
    const int midtones = samples - bright - dark;
    if (local && std::min(dark, midtones) * 100 > samples * config.native_maximum_mixed_percent_)
        return std::nullopt;
    return bright * 100 > samples * config.bright_sample_percentage_ ? config.bright_threshold_
                                                                     : config.dark_threshold_;
}

cv::Rect flat_surround_crop(const cv::Mat& gray, cv::Mat& changed) {
    const cv::Rect full(0, 0, gray.cols, gray.rows);
    const auto* base = gray.ptr<std::uint8_t>(0);
    if (std::memcmp(base, base + 1, gray.cols - 1) != 0 ||
        std::memcmp(base, gray.ptr<std::uint8_t>(gray.rows - 1), gray.cols) != 0) {
        return full;
    }
    int top = 1;
    int bottom = gray.rows - 1;
    while (top < bottom && std::memcmp(base, gray.ptr<std::uint8_t>(top), gray.cols) == 0) {
        ++top;
    }
    if (top >= bottom) {
        return {};
    }
    while (bottom > top + 1 &&
           std::memcmp(base, gray.ptr<std::uint8_t>(bottom - 1), gray.cols) == 0) {
        --bottom;
    }
    if (bottom - top > gray.rows * 3 / 4) {
        return full;
    }

    // Find the full footprint that differs from the shared outer-row value.
    // A short uniform margin keeps the candidate contour inside the crop.
    cv::compare(gray.rowRange(top, bottom), cv::Scalar(base[0]), changed, cv::CMP_NE);
    const auto support = cv::boundingRect(changed) + cv::Point(0, top);
    constexpr int kMarginPx = 3;
    return (support - cv::Point(kMarginPx, kMarginPx) + cv::Size(2 * kMarginPx, 2 * kMarginPx)) &
           full;
}

using detail::project;
using detail::Projection;

// A rectangular one-sample erosion moves a straight boundary inward by the
// support of the 3x3 square along its normal. Account also for the distance
// between the continuous boundary and the center of the last dark sample.
bool undo_erosion(const Quad& corners, int stride, Quad& expanded) {
    std::array<Point, 4> normals;
    std::array<float, 4> offsets;
    for (int i = 0; i < 4; ++i) {
        const Point edge = corners[(i + 1) % 4] - corners[i];
        const Point normal = Point(edge.y, -edge.x) / length(edge);
        normals[i] = normal;
        const float x = std::abs(normal.x), y = std::abs(normal.y);
        offsets[i] = stride * (x + y + .5F * std::max(x, y));
    }
    for (int i = 0; i < 4; ++i) {
        const int previous = (i + 3) % 4;
        const Point a = normals[previous], b = normals[i];
        const float determinant = cross(a, b);
        if (std::abs(determinant) < .12F)
            return false;
        expanded[i] = corners[i] + Point(b.y * offsets[previous] - a.y * offsets[i],
                                         a.x * offsets[i] - b.x * offsets[previous]) /
                                           determinant;
    }
    return true;
}

// The code can still read correctly with a displaced corner. Check the native
// signed transition on every side before accepting the grid fit from a coarse seed.
bool valid_transition(float ink, float paper, float center, float contrast, float slope) {
    return !(ink < 0 || paper < 0 || center < 0 || paper - ink < contrast ||
             slope < .12F * (paper - ink));
}

bool side_aligned(const cv::Mat& gray, const Quad& corners, int i, float minimum_contrast) {
    const Point edge = corners[(i + 1) % 4] - corners[i];
    const float side = length(edge);
    const Point normal = Point(edge.y, -edge.x) / side;
    const float reach = std::clamp(side / 24.F, 2.F, 5.F);
    float signed_sum = 0, absolute_sum = 0;
    int supported = 0;
    for (const float t : {.15F, .325F, .5F, .675F, .85F}) {
        const Point p = corners[i] + t * edge;
        const float ink = bilinear(gray, p - reach * normal);
        const float paper = bilinear(gray, p + reach * normal);
        const float center_intensity = bilinear(gray, p);
        const float slope = .5F * (bilinear(gray, p + normal) - bilinear(gray, p - normal));
        if (!valid_transition(ink, paper, center_intensity, minimum_contrast, slope))
            continue;
        const float offset = (.5F * (paper + ink) - center_intensity) / slope;
        if (std::abs(offset) > 2.F)
            continue;
        signed_sum += offset;
        absolute_sum += std::abs(offset);
        ++supported;
    }
    if (supported < 3 || std::abs(signed_sum) > .4F * supported || absolute_sum > .64F * supported)
        return false;
    return true;
}

bool outer_aligned(const cv::Mat& gray, const Quad& corners, float minimum_contrast) {
    for (int i = 0; i < 4; ++i) {
        if (!side_aligned(gray, corners, i, minimum_contrast))
            return false;
    }
    return true;
}

}  // namespace

class Detector::Impl {
public:
    explicit Impl(const Config& config)
        : config_(config),
          minimum_ring_matches_(config.coarse_       ? config.coarse_->minimum_ring_matches_
                                : config.components_ ? config.components_->minimum_ring_matches_
                                                     : config.minimum_ring_matches_),
          minimum_contrast_(config.coarse_ ? config.coarse_->minimum_decode_contrast_
                                           : config.minimum_contrast_) {}

    std::vector<Detection> detect(const cv::Mat& gray, bool native_samples) {
        if (this->config_.components_)
            return this->detect_components(gray, *this->config_.components_, native_samples);
        if (this->config_.coarse_) {
            const auto& coarse = *this->config_.coarse_;
            cv::Point sample_origin;
            const auto& mask =
                    this->coarse_mask_.build(gray, this->config_, coarse, &sample_origin, true);
            if (mask.empty())
                return {};
            const int stride = coarse.sample_stride_px_;
            const auto origin = sample_origin * stride;
            return this->extract(gray, mask, origin, stride, coarse.minimum_quad_side_samples_,
                                 false);
        }
        NativeSearchState state;
        return this->detect_native_with_fallback(gray, this->config_, state);
    }

    std::vector<Detection> detect_components(const cv::Mat& gray, const ComponentConfig& config,
                                             bool native_samples) {
        if (config.sampled_contours_)
            return this->extract(gray, this->coarse_mask_.build_components(gray, config), {},
                                 config.sample_stride_px_, config.minimum_quad_side_samples_, false,
                                 native_samples);
        this->components_.extract_sampled(gray, config, this->coarse_mask_, this->contours_);
        return this->decode_candidates(gray, {}, config.sample_stride_px_,
                                       config.minimum_quad_side_samples_, false, this->contours_,
                                       native_samples);
    }

    std::vector<Detection> decode_sampled_contours(
            const cv::Mat& gray, const std::vector<std::vector<cv::Point>>& contours) {
        const auto& config = *this->config_.components_;
        return this->decode_candidates(gray, {}, config.sample_stride_px_,
                                       config.minimum_quad_side_samples_, false, contours);
    }

    bool fit_native_grid_seed(const cv::Mat& gray, const Detection& incumbent,
                              Detection& candidate) const {
        candidate.corrected_bits_ = this->config_.maximum_corrected_bits_;
        if (!detail::align_decoded_grid(gray, candidate))
            return false;
        const auto errors = this->verified_errors(gray, candidate.corners_px_, candidate.id_,
                                                  this->config_.maximum_corrected_bits_);
        if (!errors || !detail::prefers_grid_transition_fit(gray, candidate, incumbent))
            return false;
        candidate.corrected_bits_ = *errors;
        return true;
    }

    // A misplaced contour corner can hide a real damaged cell while still reading a
    // corrected word. Retry only after ordinary grid fitting failed; each seed must
    // reread the same oriented ID and improve current-image transition support.
    void retry_native_grid(const cv::Mat& gray, Detection& tag) const {
        if (this->config_.native_grid_retry_radius_cells_ == 0 || tag.corrected_bits_ == 0)
            return;
        const Detection initial = tag;
        const auto& corners = initial.corners_px_;
        const auto centroid = center(corners);
        const float cell =
                std::min(length(corners[1] - corners[0]), length(corners[2] - corners[1])) /
                kBorderSide;
        for (int corner = 0; corner < 4; ++corner) {
            const auto direction = centroid - corners[corner];
            const float distance = length(direction);
            if (distance == 0)
                continue;
            for (const float sign : {-1.F, 1.F}) {
                Detection candidate = initial;
                candidate.corners_px_[corner] += sign *
                                                 this->config_.native_grid_retry_radius_cells_ *
                                                 cell / distance * direction;
                if (this->fit_native_grid_seed(gray, tag, candidate))
                    tag = candidate;
            }
        }
    }

    void refine_native_grid(const cv::Mat& gray, Detection& tag) const {
        Quad fitted;
        if (!detail::propose_visible_grid(gray, tag, fitted)) {
            this->retry_native_grid(gray, tag);
            return;
        }
        const auto errors = this->verified_errors(gray, fitted, tag.id_, tag.corrected_bits_);
        if (errors)
            tag = Detection{tag.id_, fitted, *errors};
    }

    std::vector<Detection> detect_local_contours(const cv::Mat& gray) {
        ComponentConfig local;
        local.local_midrange_side_samples_ = this->config_.native_local_window_samples_;
        local.local_midrange_offset_ = this->config_.native_local_offset_;
        local.sharp_edge_refinement_ = true;
        return this->extract(gray, this->coarse_mask_.build_components(gray, local), {},
                             local.sample_stride_px_, local.minimum_quad_side_samples_, false, true,
                             &local);
    }

    void append_native_exposures(const cv::Mat& gray, const std::array<int, 3>& thresholds,
                                 std::vector<Detection>& tags) {
        Config exposure = this->config_;
        NativeSearchState state;
        for (const int threshold : thresholds) {
            exposure.dark_threshold_ = exposure.bright_threshold_ = threshold;
            exposure.bright_sample_floor_ = std::max(this->config_.bright_sample_floor_, threshold);
            detail::append_distinct_prints(
                    tags, this->detect_native_with_fallback(gray, exposure, state));
        }
    }

    struct NativeSearchState {
        std::optional<cv::Rect> region;
        bool local_searched = false;
    };

    cv::Rect native_region(const cv::Mat& gray, NativeSearchState& state) {
        if (!state.region)
            state.region = this->native_region(gray);
        return *state.region;
    }

    std::vector<Detection> detect_native_with_fallback(const cv::Mat& gray, const Config& exposure,
                                                       NativeSearchState& state) {
        const bool standalone = !this->config_.recovery_ && !this->config_.border_;
        const bool local = standalone && this->config_.native_local_window_samples_ != 0;
        const auto threshold = select_threshold(gray, exposure, local);
        std::vector<Detection> result;
        if (threshold) {
            const cv::Rect roi = this->native_region(gray, state);
            if (roi.empty())
                return {};
            result = this->detect_native_in_region(gray, *threshold, roi);
        }
        if (local && result.empty() && !std::exchange(state.local_searched, true))
            result = this->detect_local_contours(gray);
        if (standalone)
            this->refine_native_grids(gray, result);
        return result;
    }

    void refine_native_grids(const cv::Mat& gray, std::vector<Detection>& tags) const {
        if (this->config_.refine_native_grid_)
            for (auto& tag : tags)
                this->refine_native_grid(gray, tag);
    }

    cv::Rect native_region(const cv::Mat& gray) {
        return this->config_.trim_uniform_surround_ ? flat_surround_crop(gray, this->binary_)
                                                    : cv::Rect(0, 0, gray.cols, gray.rows);
    }

    std::vector<Detection> detect_native(const cv::Mat& gray, int luminance) {
        return this->detect_native_in_region(gray, luminance, this->native_region(gray));
    }

    std::vector<Detection> detect_native_in_region(const cv::Mat& gray, int luminance,
                                                   cv::Rect roi) {
        const cv::Rect full(0, 0, gray.cols, gray.rows);
        if (roi.empty()) {
            return {};
        }
        const bool trimmed = roi.size() != full.size();
        cv::threshold(gray(roi), this->binary_, luminance, 255, cv::THRESH_BINARY_INV);
        return this->extract(gray, this->binary_, roi.tl(), 1, 8, trimmed);
    }

    std::optional<Detection> recover_tag(const cv::Mat& gray, Quad corners, int previous_id,
                                         const RecoveryConfig& config) const {
        for (bool uniform_surround : {true, false}) {
            if (!detail::refine_quad(gray, corners, uniform_surround))
                continue;
            const Decode tag =
                    decode(gray, corners, config.minimum_ring_matches_, config.minimum_contrast_,
                           std::min(2, this->config_.maximum_corrected_bits_));
            if (tag.id < 0 || (tag.distance != 0 && (tag.id != previous_id || tag.rotation != 0)))
                continue;
            return detail::ordered_detection(corners, tag);
        }
        return std::nullopt;
    }

private:
    using CandidateQuad = detail::CandidateQuad;
    void accept_shape(const std::vector<cv::Point>& contour, int minimum_side) {
        CandidateQuad quad;
        if (detail::sampled_quad(contour, minimum_side, config_.polygon_tolerance_ratio_, polygon_,
                                 quad))
            quads_.push_back(quad);
    }

    std::vector<Detection> extract(const cv::Mat& gray, const cv::Mat& mask, cv::Point origin,
                                   int stride, int minimum_side, bool trimmed,
                                   bool native_samples = true,
                                   const ComponentConfig* local = nullptr) {
        if (stride > 1 && !mask.empty() && !mask.isSubmatrix() && cv::getNumThreads() == 1) {
            this->quads_.clear();
            this->contour_scanner_.for_each<cv::CHAIN_APPROX_SIMPLE, true, false, 128>(
                    mask, false,
                    [&](const auto& contour) { this->accept_shape(contour, minimum_side); });
            // RETR_LIST publishes the reverse of raster discovery order.
            std::reverse(this->quads_.begin(), this->quads_.end());
            return this->decode_quads(gray, origin, stride, trimmed, native_samples, local);
        }
        cv::findContours(mask, this->contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        return this->decode_candidates(gray, origin, stride, minimum_side, trimmed, this->contours_,
                                       native_samples, local);
    }

    std::vector<Detection> decode_candidates(const cv::Mat& gray, cv::Point origin, int stride,
                                             int minimum_side, bool trimmed,
                                             const std::vector<std::vector<cv::Point>>& contours,
                                             bool native_samples = true,
                                             const ComponentConfig* local = nullptr) {
        this->quads_.clear();
        for (const auto& contour : contours)
            this->accept_shape(contour, minimum_side);
        return this->decode_quads(gray, origin, stride, trimmed, native_samples, local);
    }

    struct QuadSearch {
        const ComponentConfig* components;
        const CoarseConfig* coarse;
        int stride;
        bool trimmed;
        bool native_samples;
        bool local;
        int grid_radius;
    };

    bool fit_coarse_grid(const cv::Mat& gray, const QuadSearch& search, float shortest_edge,
                         Decode& tag, Quad& corners) {
        const auto* coarse = search.coarse;
        if (!coarse || coarse->grid_radius_px_ <= 0 ||
            shortest_edge < 4 * kBorderSide * search.stride)
            return false;
        Quad expanded;
        if (!undo_erosion(corners, search.stride, expanded))
            return false;
        Decode candidate = tag.id >= 0 ? tag : this->read_cells(gray, expanded);
        if (candidate.id < 0 || !this->polish(gray, candidate, coarse->grid_radius_px_, expanded) ||
            !outer_aligned(gray, expanded, this->minimum_contrast_))
            return false;
        tag = candidate;
        corners = expanded;
        return true;
    }

    bool should_refine(const QuadSearch& search, const Decode& tag, int shorter_side) const {
        // A sampled contour may miss the ring until its edges are measured at source resolution.
        if (search.local)
            return true;
        const bool near_decode = tag.distance <= this->config_.maximum_corrected_bits_ + 2;
        if (tag.supported && (!search.trimmed || near_decode))
            return true;
        return search.coarse && search.coarse->minimum_retry_side_px_ > 0 &&
               shorter_side * search.stride >= search.coarse->minimum_retry_side_px_;
    }

    bool local_fit_matches(const cv::Mat& gray, const LocalPayloadFitConfig& fit,
                           float shortest_edge, const Decode& tag, const Quad& corners,
                           const Quad& refined) const {
        if (fit.maximum_displacement_cells_ <= 0 || shortest_edge < fit.minimum_side_px_)
            return false;
        float movement = 0;
        for (int i = 0; i < 4; ++i)
            movement = std::max(movement, length(refined[i] - corners[i]));
        const auto word = generated::kDictApriltag36h11Table.codes_[4 * tag.id + tag.rotation];
        return movement > fit.minimum_displacement_px_ &&
               movement <= fit.maximum_displacement_cells_ * shortest_edge / kBorderSide &&
               detail::matches_local_payload(gray, refined, word, this->minimum_contrast_);
    }

    static bool same_word_worse_fit(const Decode& tag, const Decode& checked) {
        return tag.id >= 0 && tag.distance > 0 && checked.id == tag.id &&
               checked.rotation == tag.rotation && checked.distance > tag.distance;
    }

    struct EdgeFit {
        Quad corners;
        bool tried_native_robust;
    };

    static EdgeFit fit_edges(const cv::Mat& gray, const QuadSearch& search, Quad refined) {
        if (search.components && search.components->sharp_edge_refinement_ &&
            detail::try_fit_sharp_border(gray, refined))
            return {refined, false};
        const int radius = search.coarse && search.coarse->grid_radius_px_ > 0 ? search.stride : 0;
        detail::refine_quad(gray, refined, search.trimmed, radius);
        return {refined, !search.trimmed && radius == 0};
    }

    template <typename Prepare>
    void retry_scaled_quad(const cv::Mat& gray, const Quad& seed, int stride,
                           const std::array<float, 3>& offsets, Prepare prepare, Decode& tag,
                           Quad& corners) const {
        const Point centroid = center(seed);
        const float side = std::max(1.F, length(seed[1] - seed[0]));
        for (const float offset : offsets) {
            const float scale = 1 + offset * stride / side;
            Quad attempt;
            for (std::size_t i = 0; i < attempt.size(); ++i)
                attempt[i] = centroid + scale * (seed[i] - centroid);
            if (!prepare(attempt, scale))
                continue;
            const Decode checked = this->read_cells(gray, attempt);
            if (checked.id >= 0) {
                tag = checked;
                corners = attempt;
                return;
            }
        }
    }

    void retry_source_edges(const cv::Mat& gray, const QuadSearch& search, const Quad& initial,
                            float shortest_edge, bool tried_native_robust, Decode& tag,
                            Quad& corners) const {
        const float radius = static_cast<float>(this->config_.native_edge_retry_radius_samples_);
        if (tag.id >= 0 || !search.local || radius == 0 ||
            shortest_edge > this->config_.native_edge_retry_maximum_cell_samples_ * kBorderSide *
                                    search.stride)
            return;
        this->retry_scaled_quad(
                gray, initial, search.stride, {0.F, radius, -radius},
                [&](Quad& attempt, float scale) {
                    // A zero offset can reconstruct the same seed already used by the robust fit.
                    const bool repeat = tried_native_robust && scale == 1 && attempt == initial;
                    return scale > 0 && !repeat && detail::refine_quad(gray, attempt, false);
                },
                tag, corners);
    }

    void refine_candidate(const cv::Mat& gray, const QuadSearch& search, float shortest_edge,
                          Decode& tag, Quad& corners) const {
        const Quad initial = corners;
        const auto fit = fit_edges(gray, search, corners);
        const auto& refined = fit.corners;
        auto checked = refined == initial ? tag : this->read_cells(gray, refined);
        const auto* components = search.components;
        if (search.native_samples && components && components->local_payload_fit_ &&
            same_word_worse_fit(tag, checked) &&
            this->local_fit_matches(gray, *components->local_payload_fit_, shortest_edge, tag,
                                    corners, refined))
            checked.distance = 0;
        if (checked.id >= 0 && checked.distance <= tag.distance) {
            tag = checked;
            corners = refined;
        }
        this->retry_source_edges(gray, search, initial, shortest_edge, fit.tried_native_robust, tag,
                                 corners);
    }

    static void retain_detection(std::vector<Detection>& results, const Quad& corners,
                                 const Decode& tag) {
        const auto detection = detail::ordered_detection(corners, tag);
        const auto& ordered = detection.corners_px_;
        const auto near = [&](const Detection& other) {
            const float radius =
                    0.25F * std::min(length(ordered[1] - ordered[0]),
                                     length(other.corners_px_[1] - other.corners_px_[0]));
            return length(center(ordered) - center(other.corners_px_)) <= radius;
        };
        const auto existing = std::find_if(results.begin(), results.end(), near);
        if (existing == results.end()) {
            results.push_back(detection);
        } else if (tag.distance < existing->corrected_bits_) {
            *existing = detection;
        }
    }

    void decode_candidate(const cv::Mat& gray, const QuadSearch& search, cv::Rect bounds,
                          Quad corners, std::vector<Detection>& results) {
        const float shortest_edge =
                std::min({length(corners[1] - corners[0]), length(corners[2] - corners[1]),
                          length(corners[3] - corners[2]), length(corners[0] - corners[3])});
        if (shortest_edge < 6)
            return;
        Decode tag = this->read_cells(gray, corners);
        const auto* components = search.components;
        if (components && tag.id < 0 &&
            std::max(bounds.width, bounds.height) * search.stride <=
                    components->maximum_expansion_side_px_)
            this->retry_expansion(gray, search.stride, tag, corners);
        const bool fitted = this->fit_coarse_grid(gray, search, shortest_edge, tag, corners);
        if (!fitted && this->should_refine(search, tag, std::min(bounds.width, bounds.height)))
            this->refine_candidate(gray, search, shortest_edge, tag, corners);
        if (tag.id < 0)
            return;
        if (!fitted && search.grid_radius > 0)
            this->polish(gray, tag, search.grid_radius, corners);
        retain_detection(results, corners, tag);
    }

    std::vector<Detection> decode_quads(const cv::Mat& gray, cv::Point origin, int stride,
                                        bool trimmed, bool native_samples,
                                        const ComponentConfig* local = nullptr) {
        const auto* components = this->config_.components_ ? &*this->config_.components_ : local;
        const auto* coarse = this->config_.coarse_ ? &*this->config_.coarse_ : nullptr;
        const int radius = coarse       ? coarse->grid_radius_px_
                           : components ? components->grid_radius_px_
                                        : 0;
        const QuadSearch search{components,     coarse,           stride, trimmed,
                                native_samples, local != nullptr, radius};
        std::vector<Detection> results;
        const int sample_center = (stride - 1) / 2;
        for (const auto& candidate : this->quads_)
            this->decode_candidate(gray, search, candidate.bounds_,
                                   detail::source_corners(candidate, gray.size(), origin,
                                                          {stride, stride}, sample_center),
                                   results);
        return results;
    }

    void retry_expansion(const cv::Mat& gray, int stride, Decode& tag, Quad& corners) const {
        this->retry_scaled_quad(
                gray, corners, stride, {1.F, 2.F, -1.F}, [](Quad&, float) { return true; }, tag,
                corners);
    }

    std::optional<int> verified_errors(const cv::Mat& gray, const Quad& corners, int id, int budget,
                                       int rotation = 0) const {
        return detail::verify_payload(gray, corners, id, this->minimum_ring_matches_,
                                      this->minimum_contrast_, budget, rotation);
    }

    Decode read_cells(const cv::Mat& gray, const Quad& corners) const {
        return decode(gray, corners, this->minimum_ring_matches_, this->minimum_contrast_,
                      this->config_.maximum_corrected_bits_);
    }

    bool polish(const cv::Mat& gray, Decode& tag, int radius, Quad& corners) {
        const auto code = generated::kDictApriltag36h11Table.codes_[tag.id * 4 + tag.rotation];
        cv::Matx<std::uint8_t, kBorderSide, kBorderSide> cells{};
        for (int y = 0; y < kPayloadSide; ++y)
            for (int x = 0; x < kPayloadSide; ++x)
                cells(y + 1, x + 1) = (code >> (kPayloadSide * y + x)) & 1U;
        const cv::Mat cell_view(cells, false);
        this->grid_corners_.assign(corners.begin(), corners.end());
        if (!aruco3cuda::cpu::detail::fit_decoded_payload_grid(gray, cell_view, radius,
                                                               this->grid_corners_))
            return false;

        Quad refined;
        std::copy(this->grid_corners_.begin(), this->grid_corners_.end(), refined.begin());
        if (auto errors =
                    this->verified_errors(gray, refined, tag.id, tag.distance, tag.rotation)) {
            tag.distance = *errors;
            corners = refined;
            return true;
        }
        return false;
    }

    const Config config_;
    const int minimum_ring_matches_;
    const float minimum_contrast_;
    detail::CoarseMask coarse_mask_;
    detail::ComponentCandidates components_;
    aruco3cuda::cpu::detail::ContourScanner contour_scanner_;
    std::vector<CandidateQuad> quads_;
    std::vector<Point> grid_corners_;
    cv::Mat binary_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Point> polygon_;
};

class Detector::Recovery {
public:
    explicit Recovery(const RecoveryConfig& config) : config_(config) {
        this->tracks_.reserve(config.maximum_tracks_);
    }

    void reset() noexcept {
        this->tracks_.clear();
        this->frame_size_ = {};
    }

    void append(const cv::Mat& gray, const Impl& decoder, std::vector<Detection>& tags) {
        if (this->frame_size_ == gray.size()) {
            for (const Track& track : this->tracks_) {
                if (occupied(track.tag_.corners_px_, tags))
                    continue;
                Quad proposal = track.tag_.corners_px_;
                const auto translation = this->find_translation(gray, track);
                for (auto& point : proposal)
                    point += Point(translation);
                const auto verified =
                        decoder.recover_tag(gray, proposal, track.tag_.id_, this->config_);
                if (verified && !occupied(verified->corners_px_, tags))
                    tags.push_back(*verified);
            }
        }
        this->save(gray, tags);
    }

private:
    struct Sample {
        cv::Point position_;
        std::uint8_t luma_;
    };

    struct Track {
        Detection tag_;
        std::array<Sample, kBorderSide * kBorderSide / 2> samples_{};
        std::size_t sample_count_ = 0;
    };

    static bool occupied(const Quad& quad, const std::vector<Detection>& tags) {
        const Point centroid = center(quad);
        const float side_px = length(quad[1] - quad[0]);
        return std::any_of(tags.begin(), tags.end(), [&](const Detection& tag) {
            const auto& other = tag.corners_px_;
            const float radius = 0.42F * std::min(side_px, length(other[1] - other[0]));
            const Point delta = centroid - center(other);
            return delta.dot(delta) < radius * radius;
        });
    }

    static int translation_cost(const cv::Mat& gray, const Track& track, cv::Point offset) {
        constexpr int kClippedDifference = 80;
        int sum = 0;
        for (std::size_t i = 0; i < track.sample_count_; ++i) {
            const Sample& sample = track.samples_[i];
            const cv::Point at = sample.position_ + offset;
            if (at.x >= 0 && at.x < gray.cols && at.y >= 0 && at.y < gray.rows) {
                const int luma = gray.ptr<std::uint8_t>(at.y)[at.x];
                sum += std::min(kClippedDifference, std::abs(luma - sample.luma_));
            } else {
                sum += kClippedDifference;
            }
        }
        return sum;
    }

    cv::Point find_translation(const cv::Mat& gray, const Track& track) const {
        constexpr int kGoodMeanDifference = 6;
        constexpr int kGridStepPx = 3;
        const auto& corners = track.tag_.corners_px_;
        const int radius =
                std::min(this->config_.maximum_translation_px_,
                         std::max(6, static_cast<int>(0.30F * length(corners[1] - corners[0]))));
        const auto cost = [&](cv::Point offset) { return translation_cost(gray, track, offset); };
        cv::Point best;
        int best_cost = cost(best);
        if (radius == 0 || best_cost <= static_cast<int>(track.sample_count_) * kGoodMeanDifference)
            return best;
        const auto probe = [&](cv::Point offset) {
            const int value = cost(offset);
            if (value < best_cost) {
                best_cost = value;
                best = offset;
            }
        };
        for (int y = -radius; y <= radius; y += kGridStepPx)
            for (int x = -radius; x <= radius; x += kGridStepPx)
                probe({x, y});
        const cv::Point coarse = best;
        for (int y = std::max(-radius, coarse.y - 2); y <= std::min(radius, coarse.y + 2); ++y)
            for (int x = std::max(-radius, coarse.x - 2); x <= std::min(radius, coarse.x + 2); ++x)
                probe({x, y});
        return best;
    }

    static void sample_track(const cv::Mat& gray, const Projection& projection, Track& track) {
        for (int y = 0; y < kBorderSide; ++y) {
            for (int x = y % 2; x < kBorderSide; x += 2) {
                const float u = (x + 0.5F) / kBorderSide;
                const float v = (y + 0.5F) / kBorderSide;
                const float z = 1 + projection.z_x * u + projection.z_y * v;
                if (z < 1e-5F)
                    continue;
                const Point point = (projection.initial + u * projection.x + v * projection.y) / z;
                if (!(point.x >= 0 && point.x < gray.cols - 1 && point.y >= 0 &&
                      point.y < gray.rows - 1))
                    continue;
                const cv::Point at(cvRound(point.x), cvRound(point.y));
                track.samples_[track.sample_count_++] = {at, gray.ptr<std::uint8_t>(at.y)[at.x]};
            }
        }
    }

    void save(const cv::Mat& gray, const std::vector<Detection>& tags) {
        constexpr std::size_t kMinimumSamples = 20;
        this->tracks_.clear();
        for (const Detection& tag : tags) {
            if (this->tracks_.size() == this->config_.maximum_tracks_)
                break;
            Projection projection;
            if (!project(tag.corners_px_, projection))
                continue;
            Track track{tag};
            sample_track(gray, projection, track);
            if (track.sample_count_ >= kMinimumSamples)
                this->tracks_.push_back(track);
        }
        this->frame_size_ = gray.size();
    }

    const RecoveryConfig config_;
    cv::Size frame_size_;
    std::vector<Track> tracks_;
};

Detector::Detector(const Config& config) {
    validate_config(config);
    if (config.border_)
        this->border_ = std::make_unique<detail::BorderSearch>(*config.border_,
                                                               config.maximum_corrected_bits_);
    if (config.automatic_)
        this->automatic_ = std::make_unique<detail::AutomaticSearch>(config);
    else
        this->impl_ = std::make_unique<Impl>(config);
    if (config.recovery_)
        this->recovery_ = std::make_unique<Recovery>(*config.recovery_);
    if (config.components_ && config.components_->alternate_contour_threshold_) {
        this->alternate_components_ = *config.components_;
        this->alternate_components_->threshold_ = *config.components_->alternate_contour_threshold_;
        this->alternate_components_->sampled_contours_ = true;
        this->alternate_components_->alternate_contour_threshold_.reset();
    }
}

Detector::~Detector() = default;

std::optional<Detection> Detector::recover_translated(const cv::Mat& gray, const Detection& last,
                                                      cv::Point translation) const {
    auto proposal = last.corners_px_;
    for (auto& corner : proposal)
        corner += cv::Point2f(translation);
    return impl_->recover_tag(gray, proposal, last.id_, RecoveryConfig{});
}

std::vector<Detection> Detector::decode_sampled_contours(
        const cv::Mat& gray, const std::vector<std::vector<cv::Point>>& contours) {
    return this->impl_->decode_sampled_contours(gray, contours);
}

std::vector<Detection> Detector::detect_native_with_threshold(const cv::Mat& gray, int threshold) {
    return this->impl_->detect_native(gray, threshold);
}

void Detector::append_native_exposures(const cv::Mat& gray, const std::array<int, 3>& thresholds,
                                       std::vector<Detection>& tags) {
    detail::validate_image(gray);
    this->impl_->append_native_exposures(gray, thresholds, tags);
}

std::vector<Detection> Detector::detect(const cv::Mat& gray) {
    return this->detect(gray, true);
}

std::vector<Detection> Detector::detect(const cv::Mat& gray, bool native_samples) {
    detail::validate_image(gray);
    const bool alternate = this->alternate_components_ && this->alternate_frame_ &&
                           this->alternate_size_ == gray.size();
    auto result = alternate ? this->impl_->detect_components(gray, *this->alternate_components_,
                                                             native_samples)
                  : this->automatic_ ? this->automatic_->detect(gray)
                                     : this->impl_->detect(gray, native_samples);
    if (this->border_)
        this->border_->append(gray, result);
    if (this->recovery_) {
        const Impl& decoder = this->automatic_ ? *this->automatic_->native_.impl_ : *this->impl_;
        this->recovery_->append(gray, decoder, result);
    }
    if (this->alternate_components_) {
        this->alternate_size_ = gray.size();
        this->alternate_frame_ = !alternate;
    }
    return result;
}

void Detector::reset() noexcept {
    if (this->recovery_)
        this->recovery_->reset();
    this->alternate_size_ = {};
    this->alternate_frame_ = false;
}

}  // namespace aruco3cuda::apriltag_small_cpu
