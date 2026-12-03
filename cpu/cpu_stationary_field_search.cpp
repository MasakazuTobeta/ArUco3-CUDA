// SPDX-License-Identifier: Apache-2.0
#include "cpu_stationary_field_search.hpp"
#include "cpu_directional_field.hpp"
#include "cpu_registered_print.hpp"
#include "cpu_small_field_reference.hpp"

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "cpu_field_samples.hpp"
#include "cpu_stationary_noise_search.hpp"
#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "isolated_ink.hpp"
#include "luma_distribution.hpp"
#include "noisy_ink.hpp"
#include "small_tag_refinement.hpp"
#include "stationary_print_search.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace aruco3cuda::cpu::detail {
namespace {
namespace family = apriltag_small_cpu;

void append_unique(CpuResult& destination, const std::vector<family::Detection>& tags) {
    for (const auto& tag : tags) {
        const bool present = std::any_of(
                destination.corners_.begin(), destination.corners_.end(), [&](const auto& known) {
                    if (known.size() != tag.corners_px_.size())
                        return false;
                    family::detail::Quad corners;
                    std::copy_n(known.begin(), corners.size(), corners.begin());
                    return family::detail::same_print_location(corners, tag.corners_px_);
                });
        if (!present) {
            destination.ids_.push_back(tag.id_);
            auto& corners = destination.corners_.emplace_back();
            corners.reserve(tag.corners_px_.size());
            for (const auto point : tag.corners_px_)
                corners.push_back(point);
        }
    }
}
}  // namespace

class CpuStationaryFieldSearch::Impl {
public:
    explicit Impl(const CpuStationaryFieldOptions& options)
        : options_(options),
          config_([&] {
              family::VideoConfig config;
              config.stationary_print_.emplace();
              config.stationary_print_->regional_texture_search_ = options.regional_texture_search_;
              config.stationary_print_->bright_surround_margin_ratio_ =
                      options.bright_surround_margin_ratio_;
              return config;
          }()),
          detector_(config_),
          noise_search_(options.noise_),
          strong_search_([&] {
              auto noise = options.noise_;
              noise.maximum_changed_fraction_ = options.strong_reference_changed_fraction_;
              noise.maximum_crop_fraction_ = options.strong_reference_crop_fraction_;
              return noise;
          }()) {
        const auto& noise = options.noise_;
        if (noise.maximum_reference_age_ < 1 || noise.adaptive_minimum_residual_ < 0 ||
            noise.adaptive_minimum_residual_ > 255 || noise.moderate_minimum_residual_ < 0 ||
            noise.moderate_minimum_residual_ > 255 || noise.moderate_surround_range_ < 1 ||
            noise.moderate_surround_range_ > 255 || noise.maximum_adaptive_reference_age_ < 1 ||
            noise.adaptive_minimum_print_side_px_ < 8 ||
            noise.adaptive_minimum_print_side_px_ > 4096 || noise.cold_difference_levels_ < 1 ||
            noise.cold_difference_levels_ >= 255 || noise.maximum_cold_witnesses_ < 0 ||
            noise.maximum_cold_witnesses_ > 16 || noise.maximum_edge_side_cells_ < 3 ||
            noise.maximum_edge_side_cells_ > 128 || noise.maximum_edge_area_cells_ < 1 ||
            noise.maximum_edge_area_cells_ > 16384 || noise.edge_darkening_levels_ < 1 ||
            noise.edge_darkening_levels_ > 255 || noise.edge_minimum_run_px_ < 1 ||
            noise.edge_minimum_run_px_ > 128 || noise.edge_minimum_print_side_px_ < 8 ||
            noise.edge_minimum_print_side_px_ > 4096 || noise.edge_maximum_tracked_side_px_ < 12 ||
            noise.edge_maximum_tracked_side_px_ > 4096 ||
            !(noise.edge_contrast_gain_ >= 1 && noise.edge_contrast_gain_ <= 16) ||
            noise.difference_levels_ < 1 || noise.difference_levels_ >= 255 ||
            noise.minimum_component_area_ < 1 || noise.edge_proposal_padding_px_ < 1 ||
            noise.edge_proposal_padding_px_ > 64 || noise.minimum_unexplained_side_ < 1 ||
            !(noise.maximum_changed_fraction_ > 0 && noise.maximum_changed_fraction_ <= 1) ||
            !(noise.maximum_crop_fraction_ > 0 && noise.maximum_crop_fraction_ <= 1) ||
            !(noise.paper_margin_factor_ >= 1 && noise.paper_margin_factor_ <= 2) ||
            !(noise.residual_gain_ >= 1 && noise.residual_gain_ <= 16))
            throw std::invalid_argument("invalid stationary noise settings");
        const auto level = [](int value) { return value >= 0 && value <= 255; };
        const auto fraction = [](int value) { return value >= 0 && value <= 1000; };
        const auto& directional = options.directional_;
        if (!level(directional.minimum_span_) || !level(directional.maximum_span_) ||
            directional.minimum_span_ > directional.maximum_span_ ||
            !level(directional.sample_step_) || !level(directional.illumination_curvature_) ||
            directional.maximum_irregular_samples_ < 0 ||
            directional.maximum_irregular_samples_ > 140 || !level(directional.guide_difference_) ||
            directional.minimum_corner_support_ < 1 || directional.minimum_corner_support_ > 64 ||
            !level(directional.native_step_) || !level(directional.native_corner_step_) ||
            !(directional.view_difference_ > 0 && directional.view_difference_ <= 255) ||
            !(directional.minimum_changed_view_fraction_ > 0 &&
              directional.minimum_changed_view_fraction_ <= 1))
            throw std::invalid_argument("invalid directional field thresholds");
        if (options.strong_reference_minimum_side_px_ < 0 ||
            options.strong_reference_minimum_side_px_ > 65536 ||
            !level(options.strong_reference_minimum_contrast_) ||
            options.strong_reference_minimum_contrast_ == 0 ||
            !level(options.strong_reference_minimum_residual_) ||
            options.strong_reference_minimum_residual_ == 0 ||
            !(options.strong_reference_changed_fraction_ > 0 &&
              options.strong_reference_changed_fraction_ <= 1) ||
            !(options.strong_reference_crop_fraction_ > 0 &&
              options.strong_reference_crop_fraction_ <= 1) ||
            !level(options.minimum_background_luma_) || !level(options.maximum_background_luma_) ||
            options.minimum_background_luma_ >= options.maximum_background_luma_ ||
            !level(options.minimum_background_span_) || !level(options.maximum_background_span_) ||
            options.minimum_background_span_ > options.maximum_background_span_ ||

            !level(options.medium_edge_difference_) || options.medium_edge_difference_ == 0 ||
            !fraction(options.medium_maximum_edges_per_mille_) ||
            !(options.compact_refit_maximum_side_px_ >= 0 &&
              options.compact_refit_maximum_side_px_ <= 65536) ||
            options.medium_refine_minimum_side_px_ < 0 ||
            options.medium_refine_minimum_side_px_ > 65536 ||
            !level(options.strong_edge_difference_) ||
            !fraction(options.maximum_strong_edges_per_mille_) ||
            !level(options.stable_difference_) || !level(options.noisy_stable_difference_) ||
            !fraction(options.maximum_changed_per_mille_))
            throw std::invalid_argument("invalid stationary field selection thresholds");
    }

    bool strong_eligible(const cv::Mat& gray) const {
        return options_.early_reference_ && options_.noise_.enabled_ &&
               options_.strong_reference_minimum_side_px_ &&
               gray.total() > options_.compact_reference_maximum_pixels_ && gray.cols % 8 == 0 &&
               gray.rows % 8 == 0;
    }

    void observe_empty(const cv::Mat& gray, const CpuVideoResult& out) {
        if (!out.detections_.ids_.empty() && !strong_active_ && noise_search_.ready()) {
            strong_search_.reset();
            borrow_strong_ = false;
            return;
        }
        if (out.detections_.ids_.empty() && !strong_search_.ready() && !borrow_strong_ &&
            strong_eligible(gray)) {
            strong_age_ = 0;
            // Reuse the confirmed guide until native darkening asks for a strong search.
            // Weak-only sequences keep a single copy of the background.
            if (noise_search_.ready())
                borrow_strong_ = true;
            else if (noise_grid::distributed_read_noise(
                             gray, options_.strong_reference_minimum_residual_))
                strong_search_.set(gray, true);
        }
    }

    bool follow_strong(const cv::Mat& gray, CpuVideoResult& out) {
        if (!borrow_strong_ && !strong_search_.ready())
            return false;
        const auto& reference = borrow_strong_ ? noise_search_ : strong_search_;
        if (!reference.matches_frame(gray) ||
            ++strong_age_ > options_.noise_.maximum_reference_age_) {
            strong_search_.reset();
            strong_active_ = false;
            borrow_strong_ = false;
            return false;
        }
        if (!strong_active_ &&
            !reference.has_dark_witness(gray, 2 * options_.strong_reference_minimum_contrast_))
            return false;
        if (borrow_strong_) {
            strong_search_.set_from(noise_search_);
            borrow_strong_ = false;
        }
        std::vector<family::Detection> current, edges;
        const bool followed =
                strong_eligible(gray) && strong_search_.find(gray, config_, current, edges);
        bool large = false;
        if (followed && edges.empty()) {
            for (const auto& tag : current) {
                const auto& q = tag.corners_px_;
                if (!family::detail::verify_payload<true>(
                            gray, q, tag.id_, 24, options_.strong_reference_minimum_contrast_, 2)) {
                    strong_active_ = false;
                    return false;
                }
                large |= std::min(family::detail::length(q[1] - q[0]),
                                  family::detail::length(q[3] - q[0])) >=
                         options_.strong_reference_minimum_side_px_;
            }
            if (large || (current.empty() && strong_active_)) {
                strong_active_ = true;
                verified_changes_ = true;
                out = {};
                out.full_frame_ = true;
                append_unique(out.detections_, current);
                return true;
            }
        }
        strong_active_ = false;
        return false;
    }

    void reset() noexcept {
        strong_search_.reset();
        borrow_strong_ = false;
        strong_active_ = false;
        verified_changes_ = false;
        texture_ = {};
        reset_field_history();
    }

    void reset_field_history() noexcept {
        small_reference_.reset();
        textured_reference_.reset();
        directional_age_ = 0;
        may_capture_texture_ = false;
        staged_small_ = false;
        noise_search_.reset();
        staged_noise_ = false;
        smooth_.reset();
        detector_.reset();
        previous_.clear();
        pending_.clear();
        size_ = {};
    }

    bool verified_changes() const noexcept {
        return verified_changes_ && (options_.regional_texture_search_ || options_.noise_.enabled_);
    }
    CameraTexture camera_texture() const noexcept { return texture_; }

    bool prepare_medium(const cv::Mat& gray, bool large_plane) {
        if (!options_.smooth_background_ ||
            !(large_plane ? options_.large_smooth_background_ : options_.medium_smooth_background_))
            return false;
        local_samples_.collect(gray, options_.strong_edge_difference_);
        const int count = local_samples_.size();
        if (count < 60)
            return false;
        const int low = local_samples_.rank(count / 10);
        const int high = local_samples_.rank(count - count / 10);
        return low >= options_.minimum_background_luma_ &&
               high <= options_.maximum_background_luma_ &&
               high - low <= options_.maximum_background_span_ &&
               local_samples_.edges_at(options_.medium_edge_difference_) * 1000 <=
                       options_.medium_maximum_edges_per_mille_ * count;
    }

    bool detect_prepared_medium(const cv::Mat& gray, CpuVideoResult& out) {
        return detect(gray, out, &local_samples_, true);
    }

    void align_grid(const cv::Mat& gray, std::vector<family::Detection>& tags, int min_side) {
        if (min_side > 0)
            for (auto& tag : tags)
                family::detail::align_smooth_grid(gray, tag, config_.faint_decode_contrast_,
                                                  min_side);
    }

    bool follow(const cv::Mat& gray, CpuVideoResult& out, int smooth_grid_side) {
        if (noise_search_.ready()) {
            std::vector<family::Detection> current;
            if (noise_search_.find(gray, config_, current, verified_edges_)) {
                verified_changes_ = true;
                out = {};
                out.full_frame_ = true;
                align_grid(gray, current, smooth_grid_side);
                append_unique(out.detections_, current);
                append_unique(out.detections_, verified_edges_);
                return true;
            }
        }
        if (smooth_.has_reference()) {
            if (auto tags = smooth_.detect(gray, config_)) {
                verified_changes_ = true;
                family::detail::refine_small_tag_corners(gray, *tags,
                                                         config_.small_tag_refinement_);
                out = {};
                out.full_frame_ = true;
                append_unique(out.detections_, *tags);
                return true;
            }
            smooth_.reset();
        }
        return false;
    }

    bool confirm_noisy_background(const cv::Mat& gray) {
        if (!options_.noise_.enabled_ || !options_.noise_.confirm_quiet_cold_frame_ ||
            gray.cols % 8 || gray.rows % 8 || gray.cols < 64 || gray.rows < 64)
            return false;
        // Most fields can reject a read-noise acquisition from sixteen native samples.
        int noisy_sites = 0, moderate_sites = 0;
        for (int y = 1; y < 8; y += 2) {
            const int row = y * gray.rows / 8;
            const auto* above = gray.ptr<uchar>(row - 1);
            const auto* current = gray.ptr<uchar>(row);
            const auto* below = gray.ptr<uchar>(row + 1);
            for (int x = 1; x < 8; x += 2) {
                const int col = x * gray.cols / 8;
                const int residual = 4 * current[col] - current[col - 1] - current[col + 1] -
                                     above[col] - below[col];
                noisy_sites += std::abs(residual) >= 4 * config_.faint_decode_contrast_;
                moderate_sites += std::abs(residual) >= options_.noise_.moderate_minimum_residual_;
            }
        }
        const bool moderate_candidate =
                options_.noise_.adaptive_minimum_residual_ &&
                options_.noise_.moderate_minimum_residual_ && moderate_sites >= 4 &&
                noise_grid::has_matte_surround(gray, options_.noise_.moderate_surround_range_);
        if (noisy_sites < 4 && !moderate_candidate)
            return false;
        local_samples_.collect(gray, options_.strong_edge_difference_);
        const int count = local_samples_.size();
        if (count < 60)
            return false;
        const int low = local_samples_.rank(count / 10);
        const int high = local_samples_.rank(count - count / 10);
        const int span = high - low;
        if (low < options_.minimum_background_luma_ || high > options_.maximum_background_luma_ ||
            span < options_.minimum_background_span_ || span > options_.maximum_background_span_)
            return false;
        if (!family::detail::NoisyInk::plausible(
                    gray, config_, config_.read_noise_, std::max(11, gray.rows / 24),
                    std::max(13, gray.cols / 32), count,
                    local_samples_.edges_at(options_.strong_edge_difference_), span) &&
            !(moderate_candidate &&
              noise_grid::distributed_read_noise(gray, options_.noise_.moderate_minimum_residual_)))
            return false;
        const auto cold = noise_search_.cold(gray, config_);
        if (cold != StationaryNoiseSearch::ColdResult::confirmed) {
            if (cold == StationaryNoiseSearch::ColdResult::tentative)
                noise_search_.reset();
            return false;
        }
        previous_ = local_samples_.values();
        smooth_.reset();
        detector_.reset();
        pending_.clear();
        verified_edges_.clear();
        texture_ = {};
        size_ = gray.size();
        verified_changes_ = true;
        return true;
    }

    ReferenceResult follow_reference(const cv::Mat& gray, CpuVideoResult& out) {
        may_capture_texture_ = false;
        if (!options_.early_reference_ || staged_noise_)
            return ReferenceResult::absent;
        if (directional_age_ && ++directional_age_ >= config_.full_search_interval_) {
            reset_field_history();
            return ReferenceResult::ambiguous;
        }
        // Give an established textured reference the first read of its current change regions.
        if (!textured_reference_.has_reference() && follow_strong(gray, out))
            return ReferenceResult::verified;
        const bool tried =
                gray.size() == size_ && (noise_search_.ready() || smooth_.has_reference());
        if (tried) {
            verified_changes_ = false;
            texture_ = {};
            pending_.clear();
            verified_edges_.clear();
            if (follow(gray, out, 0)) {
                observe_empty(gray, out);
                return ReferenceResult::verified;
            }
        }
        if (textured_reference_.has_reference()) {
            if (!tried) {
                auto tags = textured_reference_.detect(gray, config_);
                if (tags) {
                    family::detail::refine_small_tag_corners(gray, *tags,
                                                             config_.small_tag_refinement_);
                    out = {};
                    out.full_frame_ = true;
                    append_unique(out.detections_, *tags);
                    verified_changes_ = true;
                    return ReferenceResult::verified;
                }
            }
            textured_reference_.reset();
        }
        if (small_reference_.active()) {
            if (!staged_small_ &&
                small_reference_.matches(gray, config_.faint_background_difference_ * 2)) {
                auto tags = detector_.detect(gray);
                for (auto& tag : tags)
                    refine_compact_print_area(gray, tag.id_, config_.faint_decode_contrast_,
                                              options_.compact_refit_maximum_side_px_,
                                              tag.corners_px_);
                out = {};
                out.full_frame_ = true;
                append_unique(out.detections_, tags);
                verified_changes_ = true;
                return ReferenceResult::verified;
            }
            reset_field_history();
        }
        if (!tried && options_.directional_.enabled_ && options_.smooth_background_ &&
            options_.regional_texture_search_ &&
            std::min(gray.cols, gray.rows) / 4 >= config_.faint_guide_side_px_ &&
            directional_.plausible(gray, options_.directional_) &&
            quiet_.find_faint(gray, config_, family::detail::FaintGuide::sparse).empty()) {
            textured_reference_.update(gray, true, true, config_);
            if (!textured_reference_.has_reference())
                smooth_.set_smooth_reference(gray, 0);
            size_ = gray.size();
            if (directional_.begins_view(gray, options_.directional_, !directional_age_))
                directional_age_ = 1;
            verified_changes_ = true;
            out = {};
            out.full_frame_ = true;
            observe_empty(gray, out);
            return ReferenceResult::verified;
        }
        if (!noise_search_.ready() && confirm_noisy_background(gray)) {
            out = {};
            out.full_frame_ = true;
            observe_empty(gray, out);
            return ReferenceResult::verified;
        }
        return tried ? ReferenceResult::ambiguous : ReferenceResult::absent;
    }

    bool detect(const cv::Mat& gray, CpuVideoResult& out, const CpuFieldSamples* current_samples,
                bool medium = false, bool tried_reference = false) {
        directional_age_ = 0;
        if (staged_noise_) {
            noise_search_.reset();
            staged_noise_ = false;
        }
        verified_changes_ = false;
        texture_ = {};
        pending_.clear();
        if (!tried_reference)
            verified_edges_.clear();
        if (size_ != gray.size()) {
            reset();
            size_ = gray.size();
        }
        const int smooth_grid_side = medium ? options_.medium_refine_minimum_side_px_ : 0;
        if (!tried_reference && follow(gray, out, smooth_grid_side))
            return true;
        const int row_step = std::max(11, gray.rows / 24);
        const int column_step = std::max(13, gray.cols / 32);
        if (!current_samples) {
            local_samples_.collect(gray, options_.strong_edge_difference_);
            current_samples = &local_samples_;
        }
        const auto& samples = current_samples->values();
        const int count = current_samples->size();
        const int edges = current_samples->edges_at(options_.strong_edge_difference_);
        if (count < 60) {
            reset();
            return false;
        }
        const int low = current_samples->rank(count / 10);
        const int high = current_samples->rank(count - count / 10);
        texture_ = {low, high, 1000 * edges / count};
        const int span = high - low;
        if (low < options_.minimum_background_luma_ || high > options_.maximum_background_luma_ ||
            span < options_.minimum_background_span_ || span > options_.maximum_background_span_) {
            reset_field_history();
            return false;
        }
        const bool noisy =
                family::detail::NoisyInk::plausible(gray, config_, config_.read_noise_, row_step,
                                                    column_step, count, edges, span) ||
                (edges && options_.noise_.adaptive_minimum_residual_ &&
                 options_.noise_.moderate_minimum_residual_ &&
                 noise_grid::has_matte_surround(gray, options_.noise_.moderate_surround_range_) &&
                 noise_grid::distributed_read_noise(gray,
                                                    options_.noise_.moderate_minimum_residual_));
        if (!noisy && 1000 * edges >= count * options_.maximum_strong_edges_per_mille_) {
            reset_field_history();
            return false;
        }
        bool stable = samples.size() == previous_.size();
        if (stable) {
            const int difference =
                    noisy ? options_.noisy_stable_difference_ : options_.stable_difference_;
            int changed = 0;
            for (std::size_t i = 0; i < samples.size(); ++i)
                changed += std::abs(samples[i] - previous_[i]) > difference;
            stable = 1000 * changed <= count * options_.maximum_changed_per_mille_;
        }
        previous_ = samples;
        bool confirm_acquired_empty = false;
        if (!stable) {
            detector_.reset();
            // Preserve the ordinary faint guide's resolution. A native contrast bound and
            // a second, coarse check for diffuse prints must both certify the empty image.
            const int quiet_limit = std::min(config_.faint_decode_contrast_ - 1,
                                             2 * config_.faint_background_difference_);
            if (options_.smooth_background_ && !noisy && !edges && gray.cols % 4 == 0 &&
                gray.rows % 4 == 0 &&
                std::min(gray.cols, gray.rows) / 4 >= config_.faint_guide_side_px_ &&
                quiet_.quiet_outside(gray, {}, quiet_limit) &&
                quiet_.find_faint(gray, config_, family::detail::FaintGuide::sparse).empty()) {
                smooth_.set_smooth_reference(gray, smooth_grid_side);
                out = {};
                out.full_frame_ = true;
                return true;
            }
            // A slightly noisier empty field can still rule out a decodable border.
            // Let native acquisition establish its own background model on this frame.
            if (medium && !noisy && !edges && gray.cols % 4 == 0 && gray.rows % 4 == 0 &&
                std::min(gray.cols, gray.rows) / 4 >= config_.faint_guide_side_px_ &&
                config_.faint_decode_contrast_ - 1 > quiet_limit)
                confirm_acquired_empty =
                        quiet_.quiet_outside(gray, {}, config_.faint_decode_contrast_ - 1) &&
                        quiet_.find_faint(gray, config_, family::detail::FaintGuide::sparse)
                                .empty();
        }
        const bool noisy_grid =
                options_.noise_.enabled_ && noisy && gray.cols % 8 == 0 && gray.rows % 8 == 0;
        if (!noisy_grid)
            noise_search_.reset();
        if (noisy_grid && !noise_search_.ready()) {
            const auto cold = noise_search_.cold(gray, config_);
            if (cold == StationaryNoiseSearch::ColdResult::confirmed) {
                verified_changes_ = true;
                out = {};
                out.full_frame_ = true;
                return true;
            }
            if (cold == StationaryNoiseSearch::ColdResult::tentative) {
                staged_noise_ = true;
                return false;
            }
        }
        pending_ = detector_.detect(gray);
        if (!stable && !medium && !noisy && !edges && options_.early_reference_ &&
            options_.smooth_background_ &&
            gray.total() <= options_.compact_reference_maximum_pixels_ &&
            std::min(gray.cols, gray.rows) / 4 < config_.faint_guide_side_px_ && pending_.empty())
            staged_small_ = small_reference_.capture(gray);
        may_capture_texture_ = !medium && !noisy && options_.early_reference_ &&
                               options_.early_textured_reference_ &&
                               options_.regional_texture_search_ && pending_.empty() &&
                               !smooth_.has_reference() && !noise_search_.ready() &&
                               !small_reference_.active() &&
                               std::min(gray.rows, gray.cols) / 4 >= config_.faint_guide_side_px_;
        align_grid(gray, pending_, smooth_grid_side);
        verified_changes_ = detector_.used_stationary_reference();
        if (noisy_grid && pending_.empty() && !noise_search_.ready()) {
            noise_search_.set(gray);
            staged_noise_ = !stable;
        }
        if (!stable && !(confirm_acquired_empty && pending_.empty()))
            return false;
        out = {};
        out.full_frame_ = true;
        supplement(out);
        return true;
    }

    void finish_acquisition(const cv::Mat& gray, const CpuVideoResult& out) {
        observe_empty(gray, out);
        if (may_capture_texture_ && out.detections_.ids_.empty())
            textured_reference_.update(gray, true, true, config_);
        may_capture_texture_ = false;
    }

    void supplement(CpuVideoResult& out) {
        if (staged_small_) {
            if (!out.detections_.ids_.empty())
                small_reference_.reset();
            staged_small_ = false;
        }
        if (staged_noise_ && !out.detections_.ids_.empty())
            noise_search_.reset();
        staged_noise_ = false;
        append_unique(out.detections_, pending_);
        append_unique(out.detections_, verified_edges_);
        pending_.clear();
        verified_edges_.clear();
    }

private:
    bool verified_changes_ = false;
    CameraTexture texture_;
    CpuStationaryFieldOptions options_;
    family::VideoConfig config_;
    family::VideoDetector detector_;
    family::detail::StationaryPrintSearch textured_reference_{*config_.stationary_print_};
    bool may_capture_texture_ = false;
    DirectionalField directional_;
    int directional_age_ = 0;
    StationaryNoiseSearch noise_search_;
    StationaryNoiseSearch strong_search_;
    bool borrow_strong_ = false;
    bool strong_active_ = false;
    int strong_age_ = 0;
    SmallFieldReference small_reference_;
    bool staged_small_ = false;
    bool staged_noise_ = false;
    std::vector<family::Detection> verified_edges_;
    family::detail::StationaryPrintSearch smooth_{[&] {
        family::StationaryPrintConfig smooth;
        smooth.regional_texture_search_ = options_.regional_texture_search_;
        return smooth;
    }()};
    family::detail::IsolatedInk quiet_;
    CpuFieldSamples local_samples_;
    std::vector<std::uint8_t> previous_;
    std::vector<family::Detection> pending_;
    cv::Size size_;
};

CpuStationaryFieldSearch::CpuStationaryFieldSearch(const CpuStationaryFieldOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}
CpuStationaryFieldSearch::~CpuStationaryFieldSearch() = default;
bool CpuStationaryFieldSearch::detect(const cv::Mat& gray, CpuVideoResult& out,
                                      const CpuFieldSamples* current_samples,
                                      ReferenceResult reference) {
    return impl_->detect(gray, out, current_samples, false,
                         reference == ReferenceResult::ambiguous);
}
CpuStationaryFieldSearch::ReferenceResult CpuStationaryFieldSearch::follow_reference(
        const cv::Mat& gray, CpuVideoResult& out) {
    return impl_->follow_reference(gray, out);
}
bool CpuStationaryFieldSearch::prepare_medium(const cv::Mat& gray, bool large_plane) {
    return impl_->prepare_medium(gray, large_plane);
}
bool CpuStationaryFieldSearch::detect_prepared_medium(const cv::Mat& gray, CpuVideoResult& out) {
    return impl_->detect_prepared_medium(gray, out);
}
void CpuStationaryFieldSearch::finish_acquisition(const cv::Mat& gray, const CpuVideoResult& out) {
    impl_->finish_acquisition(gray, out);
}
void CpuStationaryFieldSearch::supplement(CpuVideoResult& out) {
    impl_->supplement(out);
}
bool CpuStationaryFieldSearch::verified_changes() const noexcept {
    return impl_->verified_changes();
}
CameraTexture CpuStationaryFieldSearch::camera_texture() const noexcept {
    return impl_->camera_texture();
}
void CpuStationaryFieldSearch::reset() noexcept {
    impl_->reset();
}

}  // namespace aruco3cuda::cpu::detail
