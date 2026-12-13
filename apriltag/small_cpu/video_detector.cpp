// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "regional_detection.hpp"

#include "automatic_search.hpp"
#include "border_search.hpp"
#include "cpu_stationary_noise_search.hpp"
#include "curved_edges.hpp"
#include "dense_board_search.hpp"
#include "entering_strip_search.hpp"
#include "exposure_rediscovery.hpp"
#include "faint_guide.hpp"
#include "geometry.hpp"
#include "gradient_reference.hpp"
#include "gray_view.hpp"
#include "grid_alignment.hpp"
#include "isolated_ink.hpp"
#include "kalibr_grid_search.hpp"
#include "large_board_search.hpp"
#include "locked_wide_search.hpp"
#include "luma_distribution.hpp"
#include "motion_regions.hpp"
#include "noisy_ink.hpp"
#include "noisy_print_search.hpp"
#include "returning_views.hpp"
#include "small_tag_refinement.hpp"
#include "stationary_print_search.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace aruco3cuda::apriltag_small_cpu {
namespace {
template <typename T, typename Low, typename High>
bool outside_range(T value, Low low, High high) {
    return value < low || value > high;
}

template <typename T, typename Low, typename High>
bool in_closed_range(T value, Low low, High high) {
    return value >= low && value <= high;
}

template <typename T, typename Low, typename High>
bool in_half_open_range(T value, Low low, High high) {
    return value >= low && value < high;
}

template <typename T, typename Low, typename High>
bool in_open_closed_range(T value, Low low, High high) {
    return value > low && value <= high;
}

void reject_invalid(std::initializer_list<bool> invalid, const char* message) {
    if (std::any_of(invalid.begin(), invalid.end(), [](bool value) { return value; }))
        throw std::invalid_argument(message);
}

bool valid_crop_thresholds(const FieldCropConfig& crop) {
    return !(crop.minimum_frame_pixels_ == 0 ||
             crop.maximum_frame_pixels_ < crop.minimum_frame_pixels_ ||
             crop.luma_thresholds_.front() < 1 || crop.luma_thresholds_.back() > 255 ||
             crop.luma_thresholds_.front() >= crop.luma_thresholds_.back() ||
             crop.minimum_decode_contrast_ < 1 || crop.minimum_decode_contrast_ > 255);
}

bool valid_crop_geometry(const FieldCropConfig& crop) {
    return !(std::any_of(crop.minimum_proposal_area_px2_.begin(),
                         crop.minimum_proposal_area_px2_.end(),
                         [&](float area) {
                             return !(area > 0.F && area <= crop.maximum_proposal_area_px2_);
                         }) ||
             !(crop.maximum_proposal_area_px2_ <= 1600.F) || crop.maximum_seed_side_px_ < 1 ||
             crop.maximum_seed_side_px_ > 40 || crop.maximum_registered_region_side_px_ < 16 ||
             crop.maximum_registered_region_side_px_ > 256);
}

bool valid_crop_cache(const FieldCropConfig& crop) {
    return !(crop.maximum_tiny_side_px_ < 0 || crop.maximum_tiny_side_px_ > 40 ||
             crop.maximum_cached_crops_ > 256);
}

bool valid_cell_sampling(const RepeatedFieldConfig& config) {
    return !(config.minimum_cell_contrast_ < 1 || config.minimum_cell_contrast_ > 255 ||
             config.maximum_border_errors_ < 0 || config.maximum_border_errors_ > 28 ||
             config.maximum_corrected_bits_ < 0 || config.maximum_corrected_bits_ > 5 ||
             !(config.scout_expansion_px_ >= 0 && config.scout_expansion_px_ <= 2));
}

Config alternating_config(const VideoConfig& settings) {
    Config config;
    config.components_.emplace();
    config.components_->local_payload_fit_ = settings.local_payload_fit_;
    config.components_->alternate_contour_threshold_ = settings.alternate_contour_threshold_;
    config.recovery_.emplace();
    return config;
}

Config component_config(const VideoConfig& settings, int window = 0) {
    Config config;
    config.components_.emplace();
    config.components_->sharp_edge_refinement_ = true;
    config.components_->local_payload_fit_ = settings.local_payload_fit_;
    if (window) {
        config.components_->sampled_contours_ = true;
        config.components_->local_midrange_side_samples_ = window;
    }
    return config;
}

struct SceneProfile {
    bool smooth_midtone = false;
    bool bright_field = false;
    bool smooth_gradient = false;
    bool light_surround = false;
    bool compact_contrast = false;
    bool broad_contrast = false;
    bool midtone_edges = false;
    int background_low = 0;
    bool sparse_dark = false;
    bool smooth_ink = false;
    bool smooth_dark_field = false;
    bool two_cell_field = false;
    bool dark_ink_on_light_field = false;
    bool soft_gradient = false;
    bool textured_matte = false;
    bool sparse_edges = false;
    bool noisy_matte = false;
};
bool smooth_midtone(const VideoConfig& config, bool previously_smooth, int low, int high, int span,
                    int rough, int count) {
    // Hysteresis keeps small exposure changes from interrupting alternating discovery.
    const int margin = previously_smooth ? config.smooth_hysteresis_levels_ : 0;
    return low >= config.smooth_low_percentile_floor_ - margin &&
           high <= config.smooth_high_percentile_ceiling_ + margin &&
           span >= config.smooth_minimum_luma_span_ - margin &&
           std::int64_t{rough} * 1000 <=
                   std::int64_t{count} * (config.smooth_max_rough_per_mille_ + 3 * margin);
}

void classify_two_cell_field(SceneProfile& scene, const VideoConfig& config,
                             const detail::LumaDistribution& luma, int low, int high, int rough,
                             int count) {
    const auto at_least = [count](int samples, int per_mille) {
        return std::int64_t{samples} * 1000 >= std::int64_t{count} * per_mille;
    };
    if (config.kalibr_.enabled_) {
        const int dark = luma.below(config.kalibr_.preview_dark_level_ + 1);
        const int light = count - luma.below(config.kalibr_light_level_);
        scene.two_cell_field = low <= config.kalibr_field_low_ &&
                               high <= config.kalibr_field_high_ &&
                               at_least(rough, config.kalibr_minimum_rough_per_mille_) &&
                               at_least(dark, config.kalibr_minimum_dark_per_mille_) &&
                               at_least(light, config.kalibr_minimum_light_per_mille_);
        scene.dark_ink_on_light_field = scene.light_surround && dark > 0;
    }
}

bool has_soft_gradient(const VideoConfig& config, const detail::LumaDistribution& luma,
                       bool light_surround, int low, int high, int relaxed_span,
                       bool gradient_texture, int count) {
    if (config.maximum_isolated_regions_ > 0 && !light_surround && high - low >= relaxed_span &&
        gradient_texture) {
        const int darkest = luma.level_at_rank(1), lightest = luma.level_at_rank(count);
        // A faint print may share the surround with a strong print at one exposure tail.
        return lightest - darkest <= config.faint_maximum_scene_span_ ||
               lightest - high <= config.isolated_luma_margin_ ||
               low - darkest <= config.isolated_luma_margin_;
    }
    return false;
}

void classify_surround(SceneProfile& scene, const VideoConfig& config, int low, int high, int rough,
                       int count, bool low_texture, bool gradient_texture) {
    const int span = high - low;
    scene.bright_field = low >= config.bright_field_minimum_;
    scene.smooth_gradient = span >= config.smooth_minimum_luma_span_ && gradient_texture;
    scene.light_surround = low_texture && low >= config.border_surround_minimum_ &&
                           span <= config.border_surround_maximum_span_;
    scene.compact_contrast = low >= config.board_background_floor_ &&
                             low < config.border_surround_minimum_ &&
                             span >= config.smooth_minimum_luma_span_ &&
                             high > config.smooth_low_percentile_floor_ &&
                             std::int64_t{rough} * 1000 <=
                                     std::int64_t{count} * 2 * config.smooth_max_rough_per_mille_;
}

bool broad_contrast(const VideoConfig& config, const detail::LumaDistribution& luma, int low,
                    int high, int rough, int count) {
    const int midtones = luma.below(180) - luma.below(30);
    return low <= config.large_board_dark_limit_ && high >= config.large_board_bright_floor_ &&
           std::int64_t{midtones} * 1000 >=
                   std::int64_t{count} * config.large_board_midtones_per_mille_ &&
           std::int64_t{rough} * 1000 <=
                   std::int64_t{count} * config.large_board_max_rough_per_mille_;
}

void classify_ink(SceneProfile& scene, const VideoConfig& config,
                  const detail::LumaDistribution& luma, int low, int span, int count, int fine,
                  bool low_texture, int allowed_fine, int relaxed_span) {
    const int isolated_dark = luma.below(low - config.isolated_luma_margin_ + 1);
    scene.sparse_dark = std::int64_t{isolated_dark} * 1000 <=
                        std::int64_t{count} * config.isolated_dark_per_mille_;
    scene.smooth_ink = low >= config.board_background_floor_ && span >= relaxed_span &&
                       !scene.light_surround && low_texture && fine <= allowed_fine;
    scene.smooth_dark_field = low_texture && low < config.smooth_low_percentile_floor_ &&
                              span >= config.smooth_minimum_luma_span_;
}

void classify_texture(SceneProfile& scene, const cv::Mat& gray, const VideoConfig& config,
                      int rough, int moderate, int span, int count, int row_step, int column_step,
                      bool moderate_texture) {
    scene.textured_matte = config.maximum_isolated_regions_ &&
                           span >= config.faint_decode_contrast_ &&
                           span <= config.border_surround_maximum_span_ && moderate_texture &&
                           std::int64_t{moderate} * 1000 >=
                                   std::int64_t{count} * config.faint_minimum_moderate_per_mille_;
    scene.sparse_edges =
            config.sparse_faint_.guide_side_px_ > 0 &&
            std::int64_t{moderate + rough} * 1000 <=
                    std::int64_t{count} * config.sparse_faint_.maximum_changed_per_mille_;
    scene.noisy_matte = !scene.two_cell_field && !scene.light_surround &&
                        detail::NoisyInk::plausible(gray, config, config.read_noise_, row_step,
                                                    column_step, count, rough, span);
}

SceneProfile classify_scene(const cv::Mat& gray, const VideoConfig& config, bool previously_smooth,
                            const detail::LumaDistribution& luma, int row_step, int column_step,
                            int count, int rough, int moderate, int fine, int allowed_rough,
                            int allowed_fine) {
    const int low = luma.percentile(10), high = luma.percentile(90);
    const int span = high - low;
    const auto at_most = [count](int samples, int per_mille) {
        return std::int64_t{samples} * 1000 <= std::int64_t{count} * per_mille;
    };
    const bool low_texture = rough <= allowed_rough;
    const bool gradient_texture = at_most(rough, config.gradient_max_rough_per_mille_);
    const int minimum_span = config.smooth_minimum_luma_span_;
    const int relaxed_span = minimum_span - config.smooth_hysteresis_levels_;

    SceneProfile scene;
    scene.background_low = low;
    scene.smooth_midtone = smooth_midtone(config, previously_smooth, low, high, span, rough, count);
    classify_surround(scene, config, low, high, rough, count, low_texture, gradient_texture);
    scene.broad_contrast = broad_contrast(config, luma, low, high, rough, count);
    const bool moderate_texture = at_most(rough, 3 * config.smooth_max_rough_per_mille_);
    scene.midtone_edges = low > config.midtone_boundary_.luma_threshold_ &&
                          low < config.smooth_low_percentile_floor_ &&
                          high <= config.midtone_boundary_ceiling_ && moderate_texture;
    classify_ink(scene, config, luma, low, span, count, fine, low_texture, allowed_fine,
                 relaxed_span);
    classify_two_cell_field(scene, config, luma, low, high, rough, count);
    scene.soft_gradient = has_soft_gradient(config, luma, scene.light_surround, low, high,
                                            relaxed_span, gradient_texture, count);
    classify_texture(scene, gray, config, rough, moderate, span, count, row_step, column_step,
                     moderate_texture);
    return scene;
}

SceneProfile profile(const cv::Mat& gray, const VideoConfig& config, bool previously_smooth) {
    if (gray.rows < 8 || gray.cols < 8)
        return {};
    detail::LumaDistribution::Bins histogram{};
    int rough = 0, moderate = 0, fine = 0;
    const int row_step = std::max(13, gray.rows / 64);
    const int column_step = std::max(17, gray.cols / 88);
    const int count = (1 + (gray.rows - 8) / row_step) * (1 + (gray.cols - 8) / column_step);
    const int allowed_fine = count * config.isolated_fine_per_mille_ / 1000;
    const int allowed_rough = count * config.smooth_max_rough_per_mille_ / 1000;
    const auto scan_row = [&](auto check_fine, const std::uint8_t* row, const std::uint8_t* next) {
        for (int x = 4; x + 3 < gray.cols; x += column_step) {
            const int value = row[x], across = row[x + 3], below = next[x];
            ++histogram[value];
            const int change = std::max(std::abs(value - across), std::abs(value - below));
            rough += change >= 16;
            moderate += change >= config.faint_background_difference_ && change < 16;
            // A variation of at most two from the anchor bounds all three
            // pair differences by four. Reuse the same current-frame loads.
            if constexpr (decltype(check_fine)::value) {
                if (change >= 3) {
                    const int low = std::min({value, across, below});
                    const int high = std::max({value, across, below});
                    fine += (low >= 80) & (high <= 200) & (high - low >= 5);
                }
            }
        }
    };
    for (int y = 4; y + 3 < gray.rows; y += row_step) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* next = gray.ptr<std::uint8_t>(y + 3);
        if (rough <= allowed_rough && fine <= allowed_fine)
            scan_row(std::true_type{}, row, next);
        else
            scan_row(std::false_type{}, row, next);
    }
    return classify_scene(gray, config, previously_smooth, detail::LumaDistribution(histogram),
                          row_step, column_step, count, rough, moderate, fine, allowed_rough,
                          allowed_fine);
}

using detail::same_location;

void rescale_detections(std::vector<Detection>& detections, cv::Point2f scale,
                        cv::Point origin = {}) {
    for (auto& tag : detections)
        for (auto& p : tag.corners_px_)
            p = square_tag::source_pixel(p, scale) + cv::Point2f(origin);
}

void merge(std::vector<Detection>& results, std::vector<Detection> proposals, cv::Point origin = {},
           int scale = 1) {
    const auto inverse = 1.F / scale;
    rescale_detections(proposals, {inverse, inverse}, origin);
    detail::append_distinct_prints(results, proposals);
}

void merge_noisy(std::vector<Detection>& results, const std::vector<Detection>& proposals) {
    for (const auto& candidate : proposals) {
        const auto prior = std::find_if(results.begin(), results.end(), [&](const Detection& tag) {
            return same_location(tag, candidate);
        });
        if (prior == results.end()) {
            results.push_back(candidate);
            continue;
        }
        if (prior->id_ != candidate.id_ || candidate.corrected_bits_ > prior->corrected_bits_)
            continue;
        const auto& corners = prior->corners_px_;
        const float diagonal = detail::length(corners[2] - corners[0]);
        if (std::equal(corners.begin(), corners.end(), candidate.corners_px_.begin(),
                       [diagonal](cv::Point2f a, cv::Point2f b) {
                           return detail::length(a - b) < .18F * diagonal;
                       }))
            *prior = candidate;
    }
}

std::pair<int, int> sampled_luma_range(const cv::Mat& gray, cv::Rect region, int step) {
    int low = 255, high = 0;
    for (int y = region.y; y < region.br().y; y += step) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        for (int x = region.x; x < region.br().x; x += step) {
            low = std::min(low, int(row[x]));
            high = std::max(high, int(row[x]));
        }
    }
    return {low, high};
}

template <class Select>
void select_tiles(const cv::Mat& gray, int tile, int step, Select select, cv::Mat& mask) {
    mask.create((gray.rows + tile - 1) / tile, (gray.cols + tile - 1) / tile, CV_8U);
    const cv::Rect frame({}, gray.size());
    for (int y = 0; y < mask.rows; ++y) {
        auto* row = mask.ptr<std::uint8_t>(y);
        for (int x = 0; x < mask.cols; ++x) {
            const auto box = cv::Rect(x * tile, y * tile, tile, tile) & frame;
            const auto [low, high] = sampled_luma_range(gray, box, step);
            row[x] = select(low, high) ? 255 : 0;
        }
    }
}

bool constant_luma(const cv::Mat& image) {
    double minimum, maximum;
    cv::minMaxLoc(image, &minimum, &maximum);
    return minimum == maximum;
}

cv::Rect track_region(const Detection& tag, cv::Point translation, const cv::Rect& bounds) {
    const auto& q = tag.corners_px_;
    const cv::Rect box = cv::boundingRect(cv::Mat(q, false));
    const int pad = std::clamp(std::max(box.width, box.height) / 3, 12, 48);
    return square_tag::padded_region(box + translation, pad, bounds);
}

bool small_print(const detail::Quad& corners, float limit_px) {
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto edge = corners[(i + 1) % corners.size()] - corners[i];
        if (edge.dot(edge) > limit_px * limit_px)
            return false;
    }
    return true;
}

// An image edge can truncate the contour. Recover its position from the visible
// payload transitions without changing the geometry retained by the tracker.
void refine_output_grid(const cv::Mat& gray, Detection& tag, bool ordinary, float limit_px) {
    const bool near_boundary =
            std::any_of(tag.corners_px_.begin(), tag.corners_px_.end(), [&](cv::Point2f p) {
                return std::min({p.x, p.y, gray.cols - 1 - p.x, gray.rows - 1 - p.y}) < 3;
            });
    if (!near_boundary)
        return;
    const bool clipped_small = small_print(tag.corners_px_, limit_px);
    Detection fitted = tag;
    if (clipped_small) {
        if (!detail::propose_visible_grid(gray, tag, fitted.corners_px_))
            return;
    } else if (!ordinary || !detail::try_align_sharp_grid(gray, fitted)) {
        return;
    }
    const int budget = clipped_small ? tag.corrected_bits_ : std::max(2, tag.corrected_bits_);
    if (const auto errors =
                detail::verify_payload<true>(gray, fitted.corners_px_, tag.id_, 20, 6, budget)) {
        fitted.corrected_bits_ = *errors;
        tag = fitted;
    }
}

}  // namespace

class VideoDetector::Impl {
public:
    explicit Impl(const VideoConfig& config)
        : settings_(config),
          motion_(config.quiet_difference_, config.noisy_difference_,
                  config.changed_region_padding_px_, 0, config.maximum_changed_regions_),
          full_(alternating_config(config)),
          patch_(component_config(config)),
          local_(component_config(config, config.patch_local_window_)),
          wide_(component_config(config, config.full_frame_local_window_)),
          entry_(config.pan_strip_width_px_, config.pan_strip_threshold_,
                 config.pan_photometric_minimum_contrast_),
          border_(config.boundary_, Config{}.maximum_corrected_bits_),
          pyramid_border_(
                  [&] {
                      auto coarse = config.boundary_;
                      coarse.fit_only_corrected_candidates_ = false;
                      return coarse;
                  }(),
                  Config{}.maximum_corrected_bits_) {
        this->initialize_tracking(config);
        validate_legacy_search_options(config);
        this->initialize_references(config);
        validate_refinement(config);
        validate_preview(config);
        validate_scene(config);
    }

    bool used_stationary_reference() const noexcept { return this->used_stationary_reference_; }

    void refine_published_corners(const cv::Mat& gray, std::vector<Detection>& tags) const {
        detail::refine_small_tag_corners(gray, tags, this->settings_.small_tag_refinement_);
        if (this->settings_.refine_repeated_or_boundary_) {
            const bool ordinary = !this->ordinary_history_skipped_;
            for (auto& tag : tags)
                refine_output_grid(gray, tag, ordinary,
                                   this->settings_.clipped_grid_maximum_side_px_);
        }
        if (!this->locked_size_.empty()) {
            for (auto& tag : tags)
                detail::try_align_optical_grid(gray, tag);
        }
    }

    void reset() noexcept {
        this->used_stationary_reference_ = false;
        if (this->locked_wide_)
            this->locked_wide_->reset();
        this->locked_size_ = {};
        if (this->returning_views_)
            this->returning_views_->reset();
        this->returning_active_ = false;
        this->reset_acquisition();
    }

    void reset_acquisition() noexcept {
        this->exposure_rediscovery_.reset();
        if (stationary_)
            stationary_->reset();
        this->reset_noise_reference();
        if (this->gradient_reference_)
            this->gradient_reference_->reset();
        size_ = {};
        reset_ordinary_history();
    }

    void reset_ordinary_history() noexcept {
        ordinary_history_skipped_ = false;
        localized_last_ = false;
        full_.reset();
        motion_.reset();
        previous_.clear();
        previous_two_cell_field_ = false;
        frame_ = 0;
        previously_smooth_ = false;
        board_frames_left_ = 0;
    }

    void release_locked_view(cv::Size size) {
        if (!this->locked_size_.empty()) {
            auto previous = std::move(this->previous_);
            this->reset_acquisition();
            this->size_ = size;
            if (size == this->locked_size_)
                this->previous_ = std::move(previous);
            if (this->returning_views_)
                this->returning_views_->reset();
            this->returning_active_ = false;
            this->locked_size_ = {};
        }
    }

    std::optional<std::vector<Detection>> acquire_locked_view(const cv::Mat& gray) {
        if (!this->locked_wide_)
            return std::nullopt;
        auto tags = this->locked_wide_->find(gray);
        if (!tags) {
            this->release_locked_view(gray.size());
            return std::nullopt;
        }
        this->locked_size_ = gray.size();
        this->mark_reference_followed();
        this->previous_ = *tags;
        return tags;
    }

    bool ordinary_empty_frame(const std::vector<Detection>& tags) const {
        return tags.empty() && !this->ordinary_history_skipped_ && !this->localized_last_ &&
               !this->returning_active_ && !this->used_stationary_reference_;
    }

    std::vector<Detection> detect(const cv::Mat& gray) {
        this->exposure_rediscovery_.advance();
        if (auto tags = this->acquire_locked_view(gray))
            return std::move(*tags);
        auto tags = this->detect_acquisition(gray);
        if (this->locked_wide_ && this->ordinary_empty_frame(tags))
            this->locked_wide_->observe_empty(gray);
        return tags;
    }

    std::optional<std::vector<Detection>> acquire_returning_view(const cv::Mat& gray) {
        auto current = this->returning_views_->acquire(gray);
        const bool active = current.has_value();
        if (active != this->returning_active_) {
            this->reset_acquisition();
            this->size_ = gray.size();
            this->returning_active_ = active;
        }
        if (active)
            this->ordinary_history_skipped_ = true;
        return current;
    }

    std::optional<std::vector<Detection>> follow_stable_reference(const cv::Mat& gray) {
        auto current = this->follow_existing_reference(gray);
        if (current) {
            if (this->returning_views_)
                this->returning_views_->reset();
            this->returning_active_ = false;
        }
        return current;
    }

    std::optional<std::vector<Detection>> follow_reference(const cv::Mat& gray) {
        if (!this->returning_views_)
            return this->follow_stable_reference(gray);
        // Recent recurrence lets the current view claim the frame before the reference.
        if (this->returning_views_->recently_recurring()) {
            if (auto current = this->acquire_returning_view(gray))
                return current;
            return this->follow_existing_reference(gray);
        }
        if (auto current = this->follow_stable_reference(gray))
            return current;
        return this->acquire_returning_view(gray);
    }

    std::vector<Detection> detect_acquisition(const cv::Mat& gray) {
        this->used_stationary_reference_ = false;
        if (auto current = this->follow_reference(gray))
            return std::move(*current);
        auto tags = this->detect_ordinary(gray);
        if (this->returning_views_)
            this->returning_views_->supplement(gray, tags);
        return tags;
    }

    std::optional<std::vector<Detection>> follow_existing_reference(const cv::Mat& gray) {
        if (gray.size() != this->size_)
            return std::nullopt;
        if (this->gradient_reference_ && this->gradient_reference_->ready()) {
            if (auto current = this->gradient_reference_->follow(gray, this->settings_)) {
                this->mark_reference_followed();
                return std::move(*current);
            }
            this->gradient_reference_->reset();
        }
        if (this->noise_reference_ && this->noise_reference_->ready()) {
            std::vector<Detection> current;
            std::vector<Detection> edges;
            const bool refresh = ++this->noise_age_ >= this->settings_.full_search_interval_;
            if (this->noise_reference_->matches_frame(gray) &&
                this->noise_reference_->find(gray, this->settings_, current, edges)) {
                merge(current, std::move(edges));
                if (refresh)
                    return this->refresh_noise_reference(gray, current);
                this->mark_reference_followed();
                return current;
            }
            this->reset_noise_reference();
        }
        return std::nullopt;
    }

    void update_noise_reference(const cv::Mat& gray, bool empty) {
        if (!empty) {
            this->reset_noise_reference();
        } else {
            if (!this->noise_reference_->ready())
                this->noise_reference_->set(gray);
        }
    }

    void update_references(const cv::Mat& gray, bool empty, bool may_capture_noise_reference,
                           bool gradient_eligible) {
        if (may_capture_noise_reference)
            this->update_noise_reference(gray, empty);
        if (gradient_eligible && empty &&
            (!this->noise_reference_ || !this->noise_reference_->ready())) {
            this->gradient_reference_->acquire_textured(gray, this->settings_);
        }
    }

    bool acquire_quiet_reference(const cv::Mat& gray, bool gradient_eligible) {
        if (gradient_eligible &&
            this->gradient_reference_->acquire_quiet(gray, this->settings_, this->isolated_ink_)) {
            this->reset_noise_reference();
            this->reset_ordinary_history();
            this->size_ = gray.size();
            return true;
        }
        return false;
    }

    void mark_reference_followed() {
        this->ordinary_history_skipped_ = true;
        this->used_stationary_reference_ = true;
    }

    bool can_acquire_gradient(const cv::Mat& gray, bool refresh_noise) {
        return !refresh_noise && this->gradient_reference_ &&
               this->gradient_reference_->eligible(gray, this->settings_);
    }

    std::vector<Detection> detect_ordinary(const cv::Mat& gray, bool refresh_noise = false) {
        if (gray.size() != size_) {
            this->reset_acquisition();
            size_ = gray.size();
        }

        if (this->stationary_) {
            if (auto current = this->stationary_->detect(gray, this->settings_)) {
                this->mark_reference_followed();
                return std::move(*current);
            }
        }
        if (this->ordinary_history_skipped_)
            this->reset_ordinary_history();
        const bool gradient_eligible = this->can_acquire_gradient(gray, refresh_noise);
        if (this->acquire_quiet_reference(gray, gradient_eligible))
            return {};
        return this->detect_with_proposals(gray, gradient_eligible, refresh_noise);
    }

    std::vector<Detection> detect_with_proposals(const cv::Mat& gray, bool gradient_eligible,
                                                 bool refresh_noise) {
        cv::Mat area4;
        std::vector<Detection> outline_retries;
        bool may_capture_noise_reference = false;
        auto tags = this->detect_frame_regions(gray, area4, outline_retries,
                                               may_capture_noise_reference, refresh_noise);
        this->noisy_print_.append(gray, this->settings_, tags, area4, {});
        merge(tags, std::move(outline_retries));
        if (this->settings_.camera_prints_ && !this->stationary_)
            this->exposure_rediscovery_.append(gray, *this->settings_.camera_prints_, tags);
        this->update_references(gray, tags.empty(), may_capture_noise_reference, gradient_eligible);
        if (stationary_)
            stationary_->update(gray, textured_background_, tags.empty(), settings_);
        return tags;
    }

    void merge_uncovered(const cv::Mat& gray, cv::Rect remaining, std::vector<Detection>& tags) {
        if (!remaining.empty())
            merge(tags, native_.detect(gray(remaining)), remaining.tl());
    }

    void merge_kalibr_tags(const cv::Mat& gray, const SceneProfile& scene,
                           std::vector<Detection>& tags) {
        // The ordinary tracker owns one-cell payloads. A newly verified second print
        // convention must not replace that history, including on a mixed board.
        const cv::Rect bounds({}, gray.size());
        const auto region = scene.two_cell_field            ? bounds
                            : scene.dark_ink_on_light_field ? kalibr_.uncovered_region(gray, tags)
                                                            : cv::Rect{};
        // A verified board in the preceding frame can justify the native search.
        // Every returned marker still has to decode from the current frame.
        const bool request_native = scene.two_cell_field && previous_two_cell_field_;
        previous_two_cell_field_ = false;
        if (!region.empty() && (request_native || kalibr_.has_candidate(gray(region)))) {
            const auto& two_cell = kalibr_.detect(gray(region), scene.two_cell_field);
            previous_two_cell_field_ = scene.two_cell_field && !two_cell.empty();
            merge(tags, two_cell, region.tl());
            merge(tags, kalibr_.ordinary_tags(), region.tl());
            if (scene.dark_ink_on_light_field && !two_cell.empty()) {
                const auto remaining = kalibr_.uncovered_region(gray, tags);
                this->merge_uncovered(gray, remaining, tags);
            }
        }
    }

    void refine_texture(const cv::Mat& gray, const SceneProfile& scene,
                        std::vector<Detection>& tags) {
        // A dense board already has native geometry. Straight outer-rail refits
        // on many adjacent prints can bias peripheral corners under lens distortion.
        if (scene.textured_matte && settings_.refine_diffuse_edges_ &&
            tags.size() < settings_.dense_count_)
            detail::refine_diffuse_tags(gray, settings_.faint_decode_contrast_, tags,
                                        settings_.maximum_diffuse_reseed_cells_);
    }

    std::optional<std::vector<Detection>> scout_faint(const cv::Mat& gray,
                                                      const SceneProfile& scene, bool sparse_first,
                                                      cv::Mat* shared_area,
                                                      std::vector<Detection>& faint,
                                                      bool& used_local_mean) {
        using detail::FaintGuide;
        if (scene.soft_gradient) {
            const auto mode = sparse_first ? FaintGuide::sparse
                                           : (scene.textured_matte ? FaintGuide::adaptive_fallback
                                                                   : FaintGuide::exterior);
            faint = isolated_ink_.find_faint(gray, settings_, mode, nullptr, &used_local_mean,
                                             shared_area);
            if (!scene.two_cell_field && !scene.dark_ink_on_light_field &&
                isolated_ink_.quiet_outside(gray, faint, settings_.faint_background_difference_)) {
                full_.reset();
                motion_.reset();
                frame_ = 0;
                board_frames_left_ = 0;
                previously_smooth_ = false;
                previous_ = faint;
                previous_two_cell_field_ = false;
                this->refine_texture(gray, scene, faint);
                return std::move(faint);
            }
        }
        return std::nullopt;
    }

    void retry_faint(const cv::Mat& gray, const SceneProfile& scene, bool sparse, bool sparse_first,
                     bool used_local_mean, cv::Mat* shared_area, std::vector<Detection>& tags) {
        using detail::FaintGuide;
        // A coarse first pass on a large raster can perturb an already accurate native fit.
        // Preserve accepted geometry and consider the sparse guide only for unexplained ink.
        if (scene.soft_gradient && (!used_local_mean || (sparse && !sparse_first))) {
            const auto mode = sparse ? FaintGuide::sparse : FaintGuide::adaptive_fallback;
            merge(tags,
                  isolated_ink_.find_faint(gray, settings_, mode, &tags, nullptr, shared_area));
        }
    }

    std::vector<Detection> detect_faint_and_standard(const cv::Mat& gray, const SceneProfile& scene,
                                                     cv::Mat* shared_area, bool& quiet_frame) {
        using detail::FaintGuide;
        const bool sparse = scene.soft_gradient && scene.sparse_edges;
        const auto& limits = settings_.sparse_faint_;
        const bool sparse_first =
                sparse && std::min(gray.rows, gray.cols) <= std::int64_t{limits.guide_side_px_} *
                                                                    limits.maximum_initial_step_px_;
        bool used_local_mean = false;
        std::vector<Detection> faint;
        if (auto quiet = this->scout_faint(gray, scene, sparse_first, shared_area, faint,
                                           used_local_mean)) {
            quiet_frame = true;
            return std::move(*quiet);
        }
        auto tags = detect_standard(gray, scene);
        this->merge_kalibr_tags(gray, scene, tags);
        if (!scene.soft_gradient && scene.textured_matte)
            merge(tags, isolated_ink_.find_faint(gray, settings_, FaintGuide::adaptive_fallback,
                                                 &tags, nullptr, shared_area));
        if (!faint.empty()) {
            merge(faint, std::move(tags));
            tags = std::move(faint);
        }
        this->retry_faint(gray, scene, sparse, sparse_first, used_local_mean, shared_area, tags);
        this->refine_texture(gray, scene, tags);
        return tags;
    }

    std::vector<Detection> detect_frame_regions(const cv::Mat& gray, cv::Mat& area4,
                                                std::vector<Detection>& outline_retries,
                                                bool& may_capture_noise_reference,
                                                bool refresh_noise) {
        localized_last_ = false;
        const auto scene = profile(gray, settings_, previously_smooth_);
        textured_background_ = scene.soft_gradient || scene.textured_matte;
        may_capture_noise_reference =
                !refresh_noise && this->eligible_for_noise_reference(gray, scene);
        if (may_capture_noise_reference) {
            using ColdResult = cpu::detail::StationaryNoiseSearch::ColdResult;
            if (this->noise_reference_->cold(gray, this->settings_) == ColdResult::confirmed)
                return {};
            this->reset_noise_reference();
        }
        cv::Mat* shared_area = this->settings_.noisy_print_.enabled_ ? &area4 : nullptr;

        bool quiet_frame = false;
        auto tags = this->detect_faint_and_standard(gray, scene, shared_area, quiet_frame);
        if (!quiet_frame && scene.noisy_matte) {
            auto proposals = noisy_ink_.find(gray, settings_, settings_.read_noise_, &area4, true);
            merge_noisy(tags, proposals.ordinary_);
            outline_retries = std::move(proposals.outline_retries_);
        }
        return tags;
    }

private:
    void initialize_tracking(const VideoConfig& config) {
        if (config.stationary_print_)
            stationary_.emplace(*config.stationary_print_);
        if (config.returning_views_ && !config.stationary_print_)
            this->returning_views_.emplace(*config.returning_views_);
        if (config.locked_wide_ && !config.stationary_print_)
            this->locked_wide_.emplace(config);
    }

    static void validate_legacy_search_options(const VideoConfig& config) {
        if (const auto& field = config.repeated_field_; field && !config.stationary_print_) {
            reject_invalid(
                    {outside_range(field->minimum_edges_per_mille_, 0, 1000),
                     outside_range(field->minimum_luma_span_, 0, 255), field->retry_interval_ == 0},
                    "invalid repeated field configuration");
            if (!valid_cell_sampling(*field))
                throw std::invalid_argument("invalid repeated print sampling limits");
            if (const auto& crop = field->native_crops_) {
                if (!valid_crop_thresholds(*crop) || !valid_crop_geometry(*crop) ||
                    !valid_crop_cache(*crop))
                    throw std::invalid_argument("invalid repeated print crop limits");
            }
        }
        if (const auto& camera = config.camera_prints_; camera && !config.stationary_print_) {
            reject_invalid(
                    {camera->minimum_frame_pixels_ > camera->maximum_frame_pixels_,
                     outside_range(camera->minimum_luma_span_, 0, 255),
                     outside_range(camera->minimum_edges_per_mille_, 0, 1000),
                     outside_range(camera->minimum_midtone_per_mille_, 0,
                                   camera->maximum_midtone_per_mille_),
                     camera->maximum_midtone_per_mille_ > 1000, camera->maximum_sparse_tags_ == 0,
                     outside_range(camera->dim_maximum_luma_, 0, 255),
                     outside_range(camera->dim_minimum_luma_span_, 0, 255),
                     outside_range(camera->secondary_band_threshold_, 0, 255),
                     outside_range(camera->secondary_band_stride_px_, 1, 36),
                     camera->secondary_band_seed_side_px_ < 1,
                     outside_range(camera->native_entry_side_px_, 0, camera->native_exit_side_px_)},
                    "Invalid camera print search limits");
        }
    }

    void initialize_references(const VideoConfig& config) {
        if (const auto& limits = config.noisy_reference_) {
            reject_invalid({!limits->minimum_frame_pixels_,
                            limits->minimum_frame_pixels_ > limits->maximum_frame_pixels_},
                           "Invalid noisy background reference area limits");
            if (!config.stationary_print_ && config.read_noise_.enabled_)
                this->noise_reference_.emplace(kNoiseReferenceOptions, config.noisy_print_);
        }
        if (const auto& limits = config.gradient_reference_) {
            reject_invalid({!limits->minimum_frame_pixels_,
                            limits->minimum_frame_pixels_ > limits->maximum_frame_pixels_},
                           "Invalid gradient reference area limits");
            if (!config.stationary_print_)
                this->gradient_reference_.emplace(*limits);
        }
        if (const auto& limits = config.compact_prints_) {
            reject_invalid({!limits->minimum_frame_pixels_,
                            limits->minimum_frame_pixels_ > limits->maximum_frame_pixels_,
                            outside_range(limits->maximum_change_side_px_, 16, 1024),
                            outside_range(limits->minimum_decode_contrast_, 1, 255)},
                           "Invalid compact print search limits");
        }
    }

    static void validate_refinement(const VideoConfig& config) {
        const auto& fit = config.large_tag_refinement_;
        reject_invalid(
                {fit.maximum_tags_ > 512, !in_half_open_range(fit.minimum_side_px_, 8, 32768),
                 !in_open_closed_range(fit.minimum_short_to_long_ratio_, 0, 1),
                 outside_range(fit.search_radius_px_, 1, 16),
                 !in_closed_range(fit.maximum_corner_motion_px_, 0, 128),
                 !in_closed_range(fit.maximum_quadratic_px_, 0, 128),
                 outside_range(fit.board_scanline_spacing_px_, 0, 4096),
                 !in_open_closed_range(fit.minimum_blur_ratio_, 0, 64),
                 outside_range(fit.minimum_ring_matches_, 1, detail::kRingSamples),
                 !in_open_closed_range(fit.minimum_decode_contrast_, 0, 255)},
                "Invalid large-tag refinement settings");
        const auto& small_fit = config.small_tag_refinement_;
        reject_invalid({!(small_fit.minimum_side_px_ >= 8.F &&
                          small_fit.minimum_side_px_ <= small_fit.maximum_side_px_ &&
                          small_fit.maximum_side_px_ <= 128.F),
                        !in_open_closed_range(small_fit.maximum_relative_residual_, 0.F, 1.F)},
                       "Invalid small-tag refinement settings");
        const auto& retry = config.stationary_patch_retry_;
        reject_invalid({retry.minimum_change_side_px_ < 1,
                        retry.small_change_limit_px_ < retry.minimum_change_side_px_,
                        retry.maximum_change_side_px_ < retry.small_change_limit_px_,
                        retry.maximum_change_side_px_ >= 32768,
                        outside_range(retry.minimum_ring_matches_, 1, detail::kRingSamples),
                        !in_open_closed_range(retry.minimum_decode_contrast_, 0, 255)},
                       "Invalid stationary patch retry settings");
    }

    static void validate_preview(const VideoConfig& config) {
        detail::NoisyInk::validate(config.read_noise_);
        reject_invalid({config.kalibr_field_low_ < 0, config.kalibr_field_high_ > 255,
                        config.kalibr_field_low_ > config.kalibr_field_high_,
                        outside_range(config.kalibr_light_level_, 0, 255),
                        outside_range(config.kalibr_minimum_rough_per_mille_, 0, 1000),
                        outside_range(config.kalibr_minimum_dark_per_mille_, 0, 1000),
                        outside_range(config.kalibr_minimum_light_per_mille_, 0, 1000)},
                       "Invalid two-cell preview settings");
        reject_invalid({!std::isfinite(config.maximum_diffuse_reseed_cells_),
                        outside_range(config.maximum_diffuse_reseed_cells_, 0, 1)},
                       "invalid diffuse corner displacement");
        const auto& sparse = config.sparse_faint_;
        reject_invalid(
                {(sparse.guide_side_px_ != 0 &&
                  (sparse.guide_side_px_ < 32 || sparse.guide_side_px_ > 1024)),
                 sparse.maximum_initial_step_px_ < 1,
                 outside_range(sparse.maximum_changed_per_mille_, 0, 1000),
                 !std::isfinite(sparse.maximum_box_aspect_ratio_),
                 sparse.maximum_box_aspect_ratio_ < 1, !std::isfinite(sparse.minimum_hull_fill_),
                 outside_range(sparse.minimum_hull_fill_, 0, 1)},
                "invalid sparse faint-guide configuration");
        reject_invalid({outside_range(config.faint_guide_side_px_, 32, 1024),
                        outside_range(config.faint_maximum_scene_span_, 0, 255),
                        outside_range(config.adaptive_average_minimum_noise_per_mille_, 0, 1000),
                        outside_range(config.faint_background_difference_, 1, 255),
                        outside_range(config.faint_minimum_moderate_per_mille_, 0, 1000),
                        outside_range(config.faint_decode_contrast_, 1, 255),
                        outside_range(config.faint_background_window_, 3, 63),
                        config.faint_background_window_ % 2 == 0},
                       "Invalid faint-ink contrast");
        reject_invalid({outside_range(config.isolated_guide_side_px_, 32, 32767),
                        outside_range(config.isolated_fine_per_mille_, 0, 1000),
                        outside_range(config.isolated_residual_contrast_, 1, 255)},
                       "Invalid smooth-field ink search settings");
    }

    static void validate_scene(const VideoConfig& config) {
        detail::validate_border_config(config.midtone_boundary_);
        reject_invalid({config.midtone_boundary_reference_side_ < 32,
                        outside_range(config.secondary_ink_threshold_, 0,
                                      config.midtone_boundary_.luma_threshold_),
                        outside_range(config.midtone_boundary_ceiling_, 0, 255),
                        !(config.midtone_edge_refinement_margin_ratio_ >= 0 &&
                          config.midtone_edge_refinement_margin_ratio_ <= 1)},
                       "Invalid midtone boundary search configuration");
        detail::validate_border_config(config.boundary_);
        reject_invalid(
                {outside_range(config.isolated_luma_margin_, 0, 255),
                 outside_range(config.isolated_dark_per_mille_, 0, 1000),
                 config.maximum_isolated_regions_ < 0,
                 config.full_search_interval_ < 1,
                 config.maximum_changed_regions_ < 0,
                 config.maximum_upsample_area_px_ < 0,
                 config.full_frame_alignment_side_px_ < 0,
                 config.smooth_low_percentile_floor_ < 0,
                 config.smooth_high_percentile_ceiling_ > 255,
                 config.smooth_low_percentile_floor_ > config.smooth_high_percentile_ceiling_,
                 outside_range(config.smooth_hysteresis_levels_, 0, 64),
                 outside_range(config.bright_field_minimum_, 0, 255),
                 outside_range(config.gradient_max_rough_per_mille_, 0, 1000),
                 config.border_pyramid_reference_side_ < 32,
                 outside_range(config.border_tile_contrast_, 1, 255),
                 outside_range(config.border_surround_minimum_, 0, 255),
                 outside_range(config.border_surround_maximum_span_, 0, 255),
                 config.pan_strip_width_px_ < 0,
                 config.pan_strip_width_px_ >= 32768,
                 outside_range(config.uniform_field_maximum_span_, 0, 255),
                 config.large_board_dark_limit_ < 0,
                 config.large_board_bright_floor_ > 255,
                 config.large_board_dark_limit_ >= config.large_board_bright_floor_,
                 outside_range(config.large_board_midtones_per_mille_, 0, 1000),
                 outside_range(config.large_board_max_rough_per_mille_, 0, 1000),
                 outside_range(config.board_background_floor_, 0, 255),
                 config.board_region_padding_px_ < 0,
                 config.board_region_padding_px_ >= 32768,
                 config.board_dark_level_ < 0,
                 config.board_light_level_ > 255,
                 config.board_dark_level_ >= config.board_light_level_,
                 !(config.compact_board_area_ratio_ >= 0 && config.compact_board_area_ratio_ <= 1),
                 config.dense_maximum_side_px_ < 8,
                 config.dense_seed_count_ < 2,
                 !std::isfinite(config.dispersed_seed_spacing_sides_),
                 config.dispersed_seed_spacing_sides_ < 0,
                 config.board_search_hold_frames_ < 0,
                 config.dense_count_ == 0,
                 outside_range(config.smooth_minimum_luma_span_, 0, 255),
                 outside_range(config.smooth_max_rough_per_mille_, 0, 1000)},
                "Invalid AprilTag video settings");
    }

    std::vector<Detection> refresh_noise_reference(const cv::Mat& gray,
                                                   const std::vector<Detection>& expected) {
        // Scheduled discovery still reads the full current input independently. Agreement
        // allows reuse of the empty background without capturing a frame containing tags.
        this->reset_ordinary_history();
        auto current = this->detect_ordinary(gray, true);
        this->noise_age_ = 0;
        if (!same_noise_observations(expected, current))
            this->reset_noise_reference();
        return current;
    }

    static bool same_noise_observations(const std::vector<Detection>& expected,
                                        const std::vector<Detection>& current) {
        if (expected.size() != current.size())
            return false;
        std::vector<bool> matched(current.size());
        for (const auto& tag : expected) {
            std::size_t index = 0;
            for (; index < current.size(); ++index) {
                const auto& candidate = current[index];
                if (!matched[index] && candidate.id_ == tag.id_ &&
                    detail::close_quad(tag.corners_px_, candidate.corners_px_, 1.5F, 3.F, false))
                    break;
            }
            if (index == current.size())
                return false;
            matched[index] = true;
        }
        return true;
    }

    bool eligible_for_noise_reference(const cv::Mat& gray, const SceneProfile& scene) const {
        if (!this->noise_reference_ || gray.cols % 8 || gray.rows % 8 ||
            gray.total() < this->settings_.noisy_reference_->minimum_frame_pixels_ ||
            gray.total() > this->settings_.noisy_reference_->maximum_frame_pixels_)
            return false;
        namespace noise_grid = cpu::detail::noise_grid;
        return scene.noisy_matte ||
               (!scene.two_cell_field && !scene.light_surround &&
                noise_grid::has_matte_surround(gray,
                                               kNoiseReferenceOptions.moderate_surround_range_) &&
                noise_grid::distributed_read_noise(
                        gray, kNoiseReferenceOptions.moderate_minimum_residual_));
    }

    void reset_noise_reference() noexcept {
        if (this->noise_reference_)
            this->noise_reference_->reset();
        this->noise_age_ = 0;
    }

    void prefer_native_interior(const cv::Mat& gray, const std::vector<Detection>& tags,
                                std::vector<Detection>& boundary) const {
        // Sampled ink components can duplicate a native dense-board result.
        // Keep native geometry for matching interior IDs, retaining the
        // boundary-specific geometry where a corner touches the image edge.
        if (tags.size() >= settings_.dense_count_) {
            for (auto& sampled : boundary) {
                const auto match =
                        std::find_if(tags.begin(), tags.end(), [&](const Detection& tag) {
                            return tag.id_ == sampled.id_ && same_location(tag, sampled);
                        });
                if (match != tags.end() &&
                    std::all_of(match->corners_px_.begin(), match->corners_px_.end(),
                                [&](cv::Point2f p) {
                                    return p.x > 2 && p.y > 2 && p.x < gray.cols - 3 &&
                                           p.y < gray.rows - 3;
                                }))
                    sampled = *match;
            }
        }
    }

    std::vector<Detection> merge_midtone_boundary(const cv::Mat& gray,
                                                  std::vector<Detection> tags) {
        std::vector<Detection> boundary;
        const int scale = std::max(1, cvRound(double(std::min(gray.cols, gray.rows)) /
                                              settings_.midtone_boundary_reference_side_));
        cv::Mat small = gray;
        if (scale > 1) {
            detail::resize_nearest_guide(gray, edge_small_, scale, cv::INTER_NEAREST_EXACT);
            small = edge_small_;
        }
        ink_.append(small, boundary);
        dark_ink_.append(small, boundary);
        // The same exposure can conceal a separate marker wholly inside the frame.
        merge(boundary, ink_components_.detect(small));
        if (scale > 1)
            rescale_detections(boundary,
                               {float(gray.cols) / small.cols, float(gray.rows) / small.rows});
        this->prefer_native_interior(gray, tags, boundary);
        merge(boundary, std::move(tags));
        ink_.align_visible(gray, boundary, settings_.midtone_edge_refinement_margin_ratio_);
        return boundary;
    }

    std::vector<Detection> detect_standard(const cv::Mat& gray, const SceneProfile& scene) {
        const bool isolated_field =
                scene.smooth_ink && !scene.midtone_edges && !scene.light_surround;
        if (isolated_field) {
            std::vector<Detection> isolated;
            if (isolated_ink_.find(gray, scene.background_low, settings_, isolated)) {
                full_.reset();
                motion_.reset();
                previous_ = isolated;
                previously_smooth_ = false;
                board_frames_left_ = 0;
                frame_ = 0;
                return isolated;
            }
        }
        auto tags = detect_frame(gray, scene);
        if (isolated_field) {
            for (auto& tag : tags)
                detail::try_align_curved_grid(gray, tag);
            previous_ = tags;
        }
        if (scene.midtone_edges)
            return this->merge_midtone_boundary(gray, std::move(tags));
        return tags;
    }

private:
    using Tags = std::vector<Detection>;

    void reset_motion() {
        motion_.reset();
        frame_ = 0;
    }

    // During refresh the same location may now carry a different word.
    void verify_missing(const cv::Mat& gray, Tags& tags, bool require_id) {
        for (const auto& prior : previous_) {
            const auto present = [&](const Detection& tag) {
                return (!require_id || tag.id_ == prior.id_) && same_location(prior, tag);
            };
            if (std::any_of(tags.begin(), tags.end(), present))
                continue;
            const auto box = track_region(prior, {}, cv::Rect({}, gray.size()));
            if (!box.empty())
                verify(gray, box, tags);
        }
    }

    bool recover_light_field(const cv::Mat& gray, const SceneProfile& scene, Tags& tags) {
        const bool sparse = scene.sparse_dark && !scene.smooth_midtone && !scene.smooth_gradient;
        return sparse && this->isolated_ink_.find(gray, scene.background_low, settings_, tags);
    }

    std::optional<Tags> search_light_field(const cv::Mat& gray, const SceneProfile& scene) {
        if (!scene.light_surround)
            return std::nullopt;
        Tags tags;
        if (scene.bright_field && constant_luma(gray))
            return tags;
        this->search_boundary(gray, tags);
        if (!tags.empty())
            complete_boundary(gray, tags);
        else if (!this->recover_light_field(gray, scene, tags))
            return std::nullopt;
        border_.align_visible(gray, tags);
        return tags;
    }

    void search_boundary(const cv::Mat& gray, Tags& tags) {
        border_.append(gray, tags);
        const int scale = std::min(gray.rows, gray.cols) / settings_.border_pyramid_reference_side_;
        const bool pyramid = scale >= 2 && has_dark_boundary(gray);
        if (pyramid)
            append_pyramid(gray, scale, tags);
    }

    void append_pyramid(const cv::Mat& gray, int scale, Tags& boundary) {
        detail::resize_nearest_guide(gray, edge_small_, scale, cv::INTER_NEAREST_EXACT);
        std::vector<Detection> coarse;
        pyramid_border_.append(edge_small_, coarse);
        rescale_detections(
                coarse, {float(gray.cols) / edge_small_.cols, float(gray.rows) / edge_small_.rows});
        merge(boundary, std::move(coarse));
    }

    void complete_boundary(const cv::Mat& gray, Tags& tags) {
        this->verify(gray, cv::Rect({}, gray.size()), tags);
        if (tags.size() < 2)
            verify_missing(gray, tags, false);
    }

    Tags search_smooth_field(const cv::Mat& gray, const SceneProfile& scene) {
        reset_motion();
        previous_.clear();
        std::vector<Detection> tags;
        if (!scene.smooth_midtone || !scene.sparse_dark ||
            !isolated_ink_.find(gray, scene.background_low, settings_, tags))
            merge(tags, full_.detect(gray));
        if (scene.light_surround)
            border_.align_visible(gray, tags);
        if (small_tag_count(tags) >= settings_.dense_count_) {
            auto board = search_board(gray, board_region(gray));
            if (small_tag_count(board) >= settings_.dense_count_) {
                merge(board, std::move(tags));
                previous_ = board;
                return board;
            }
        }
        return tags;
    }

    bool hold_board() {
        if (small_tag_count(previous_) >= settings_.dense_count_)
            board_frames_left_ = settings_.board_search_hold_frames_;
        const bool possible_board = board_frames_left_ > 0;
        if (possible_board)
            --board_frames_left_;

        return possible_board;
    }

    Tags search_board_field(const cv::Mat& gray, const SceneProfile& scene,
                            std::optional<cv::Rect> box, bool possible_board) {
        reset_motion();
        previous_.clear();
        if (box)
            previous_ = search_board(gray, *box);
        const bool isolated = previous_.empty() && scene.smooth_gradient && scene.sparse_dark &&
                              isolated_ink_.find(gray, scene.background_low, settings_, previous_);
        if (!isolated && previous_.size() < settings_.dense_count_)
            merge(previous_, full_fallback(gray, !possible_board));
        if (scene.bright_field && previous_.empty())
            previous_ = native_.detect(gray);
        if (scene.light_surround)
            border_.align_visible(gray, previous_);
        return previous_;
    }

    Tags search_large_field(const cv::Mat& gray, const SceneProfile& scene) {
        if (!scene.broad_contrast)
            return {};
        auto tags = large_.detect_mixed(gray);
        if (!tags.empty()) {
            previous_ = tags;
            reset_motion();
            const auto& refinement = settings_.large_tag_refinement_;
            detail::refine_large_tags(gray, tags, refinement, true,
                                      refinement.board_scanline_spacing_px_);
        }
        return tags;
    }

    bool use_smooth_search(const cv::Mat& gray, const SceneProfile& scene,
                           bool possible_board) const {
        return std::min(gray.cols, gray.rows) < 32 || (scene.smooth_midtone && !possible_board);
    }

    Tags detect_frame(const cv::Mat& gray, const SceneProfile& scene) {
        if (auto tags = search_light_field(gray, scene)) {
            reset_motion();
            previously_smooth_ = false;
            previous_ = *tags;
            return std::move(*tags);
        }
        previously_smooth_ = scene.smooth_midtone;
        const bool possible_board = hold_board();
        if (use_smooth_search(gray, scene, possible_board))
            return search_smooth_field(gray, scene);
        auto large = search_large_field(gray, scene);
        if (!large.empty())
            return large;
        return detect_board_or_motion(gray, scene, possible_board);
    }

    std::optional<cv::Rect> board_search_region(const cv::Mat& gray, const SceneProfile& scene,
                                                bool possible_board) {
        if (!possible_board && !scene.compact_contrast)
            return std::nullopt;
        const auto box = board_region(gray);
        if (possible_board ||
            (!box.empty() && box.area() < settings_.compact_board_area_ratio_ * gray.total()))
            return box;
        return std::nullopt;
    }

    Tags detect_board_or_motion(const cv::Mat& gray, const SceneProfile& scene,
                                bool possible_board) {
        const auto box = board_search_region(gray, scene, possible_board);
        if (box || scene.bright_field || scene.smooth_gradient)
            return search_board_field(gray, scene, box, possible_board);
        return detect_motion(gray, scene);
    }

    Tags refresh(const cv::Mat& gray, bool reliable_overlap, bool smooth_dark_field) {
        auto tags = full_fallback(gray, true);
        if (tags.empty() && frame_ == 0 && previous_.empty() && smooth_dark_field) {
            auto board = search_board(gray, {});
            if (small_tag_count(board) >= settings_.dense_seed_count_)
                tags = std::move(board);
        }
        if (reliable_overlap && settings_.full_frame_local_window_ > 0)
            merge(tags, wide_.detect(gray));

        if (frame_ == 0)
            verify_missing(gray, tags, true);
        return tags;
    }

    Tags search_changes(const cv::Mat& gray, std::vector<cv::Rect>& regions,
                        cv::Point translation) {
        Tags tags;

        for (const auto& region : regions)
            verify(gray, region, tags);
        const bool retry = retry_stationary(gray, regions.size(), translation);
        verify_tracks(gray, translation, regions, tags);
        merge(tags, entry_.detect(gray, translation));

        if (retry)
            merge(tags, retry_stationary_patch(gray, regions.front(), tags.empty()));
        return tags;
    }

    bool retry_stationary(const cv::Mat& gray, std::size_t count, cv::Point translation) const {
        const auto& retry = settings_.stationary_patch_retry_;
        return retry.enabled_ && count == 1 && localized_last_ && translation == cv::Point() &&
               gray.total() >= retry.minimum_frame_pixels_;
    }

    void align_sparse(const cv::Mat& gray, Tags& tags, bool localized) {
        if (tags.size() >= settings_.dense_count_)
            return;
        for (auto& tag : tags) {
            const auto& q = tag.corners_px_;
            if (localized || std::max(detail::length(q[0] - q[1]), detail::length(q[1] - q[2])) >
                                     settings_.full_frame_alignment_side_px_)
                detail::align_decoded_grid(gray, tag);
            else
                detail::try_align_sharp_grid(gray, tag);
        }
    }

    Tags detect_motion(const cv::Mat& gray, const SceneProfile& scene) {
        cv::Point translation;
        std::vector<cv::Rect> regions;
        bool reliable_overlap = false;
        const bool localized =
                motion_.update(gray, frame_ == 0, translation, regions, &reliable_overlap);
        localized_last_ = localized && reliable_overlap;
        auto tags = localized ? search_changes(gray, regions, translation)
                              : refresh(gray, reliable_overlap, scene.smooth_dark_field);
        align_sparse(gray, tags, localized);
        if (scene.light_surround)
            border_.align_visible(gray, tags);
        frame_ = (frame_ + 1) % settings_.full_search_interval_;
        previous_ = tags;
        detail::refine_large_tags(gray, tags, settings_.large_tag_refinement_, false);
        return tags;
    }

    bool has_dark_boundary(const cv::Mat& gray) const {
        const int low = settings_.boundary_.luma_threshold_;
        for (int x = 0; x < gray.cols; x += 4)
            if (gray.ptr<std::uint8_t>(0)[x] < low ||
                gray.ptr<std::uint8_t>(gray.rows - 1)[x] < low)
                return true;
        for (int y = 0; y < gray.rows; y += 4)
            if (gray.ptr<std::uint8_t>(y)[0] < low ||
                gray.ptr<std::uint8_t>(y)[gray.cols - 1] < low)
                return true;
        return false;
    }

    std::size_t small_tag_count(const std::vector<Detection>& tags) const {
        return std::count_if(tags.begin(), tags.end(), [&](const Detection& tag) {
            const auto& q = tag.corners_px_;
            return std::max(detail::length(q[1] - q[0]), detail::length(q[2] - q[1])) <=
                   settings_.dense_maximum_side_px_;
        });
    }

    // Use the same tile measurements for a contiguous board search region.
    cv::Rect board_region(const cv::Mat& gray) {
        constexpr int tile = 32;
        select_tiles(
                gray, tile, 4,
                [&](int low, int high) {
                    return low < settings_.board_dark_level_ && high > settings_.board_light_level_;
                },
                islands_);
        if (cv::countNonZero(islands_) < 3)
            return {};
        const auto box = cv::boundingRect(islands_);
        const int pad = this->settings_.board_region_padding_px_;
        return cv::Rect(box.x * tile - pad, box.y * tile - pad, box.width * tile + 2 * pad,
                        box.height * tile + 2 * pad) &
               cv::Rect({}, gray.size());
    }

    std::vector<Detection> search_board(const cv::Mat& gray, cv::Rect region,
                                        bool verify_seeds = false) {
        if (region.empty())
            region = cv::Rect({}, gray.size());
        auto tags = detail::detect_region(gray, region, [&](const cv::Mat& patch) {
            return board_.detect(patch, verify_seeds);
        });
        if (!verify_seeds)
            large_.recover_oblique(gray, tags);
        return tags;
    }

    std::vector<Detection> full_fallback(const cv::Mat& gray, bool discover_board) {
        const detail::BoardSeedPolicy seeds{settings_.dense_seed_count_, settings_.dense_count_,
                                            float(settings_.dense_maximum_side_px_),
                                            settings_.dispersed_seed_spacing_sides_};
        auto tags = fallback_.detect(gray, discover_board ? &seeds : nullptr);
        if (discover_board && small_tag_count(tags) >= settings_.dense_seed_count_) {
            const auto region = board_region(gray);
            const bool verify_seeds = seeds.dispersed(tags);
            auto board = search_board(gray, region, verify_seeds);
            // Keep the original search region: another low-contrast board may be far
            // from the seeds. Any missing or newly decoded print triggers all retries.
            if (verify_seeds &&
                (board.size() != tags.size() ||
                 !std::all_of(board.begin(), board.end(), [&](const Detection& observed) {
                     return std::any_of(tags.begin(), tags.end(), [&](const Detection& seed) {
                         return observed.id_ == seed.id_ && same_location(observed, seed);
                     });
                 })))
                board = search_board(gray, region);
            merge(board, std::move(tags));
            return board;
        }
        return tags;
    }

    void verify_tracks(const cv::Mat& gray, cv::Point translation, std::vector<cv::Rect>& searched,
                       std::vector<Detection>& tags) {
        const cv::Rect bounds({}, gray.size());
        for (const auto& last : previous_) {
            const auto box = track_region(last, translation, bounds);
            if (box.empty() || std::any_of(searched.begin(), searched.end(),
                                           [&](const cv::Rect& r) { return (r & box) == box; }))
                continue;
            // Changed crops already sought every marker they could contain. In an unsearched,
            // unchanged crop the translated quad is a proposal for current-frame decode.
            const bool overlaps =
                    std::any_of(searched.begin(), searched.end(),
                                [&](const cv::Rect& r) { return !(r & box).empty(); });
            if (!overlaps) {
                if (auto current = patch_.recover_translated(gray, last, translation)) {
                    merge(tags, {*current});
                    continue;
                }
            }
            verify(gray, box, tags);
            searched.push_back(box);
        }
    }

    std::vector<Detection> retry_stationary_patch(const cv::Mat& gray, cv::Rect change,
                                                  bool ordinary_search_empty) {
        const auto& settings = this->settings_.stationary_patch_retry_;
        const int shorter = std::min(change.width, change.height);
        const int longer = std::max(change.width, change.height);
        const bool small = longer <= settings.small_change_limit_px_;
        if (shorter < settings.minimum_change_side_px_ ||
            longer > settings.maximum_change_side_px_ || (small && !ordinary_search_empty))
            return {};

        // Payload-only changes can be much narrower than the print. Large changed
        // patches need a smaller relative margin to bound the duplicate search.
        const int margin = small ? longer : (longer + 3) / 4;
        const cv::Rect roi =
                (change - cv::Point(margin, margin) + cv::Size(2 * margin, 2 * margin)) &
                cv::Rect({}, gray.size());
        auto candidates = detail::detect_region(gray, roi, [&](const cv::Mat& patch) {
            auto found = this->fallback_.detect(patch);
            return found.empty() ? this->large_.detect_mixed(patch) : std::move(found);
        });
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&](const Detection& tag) {
                                            return !detail::verify_payload<true>(
                                                    gray, tag.corners_px_, tag.id_,
                                                    settings.minimum_ring_matches_,
                                                    settings.minimum_decode_contrast_, 0);
                                        }),
                         candidates.end());
        return candidates;
    }

    std::pair<Tags, int> read_recovery_patch(const cv::Mat& patch) {
        auto found = patch_.detect(patch);
        if (found.empty())
            found = local_.detect(patch);
        if (!found.empty() || patch.size().area() > settings_.maximum_upsample_area_px_)
            return {std::move(found), 1};

        const int longer_side = std::max(patch.cols, patch.rows);
        if (longer_side < 16384) {
            cv::resize(patch, work_, {}, 2., 2., cv::INTER_CUBIC);
            // Upsampled pixels cannot contribute independent local payload evidence.
            found = local_.detect(work_, false);
            if (found.empty() && longer_side <= 80)
                found = native_.detect(work_);
            if (!found.empty())
                return {std::move(found), 2};
        }
        double low, high;
        cv::minMaxLoc(patch, &low, &high);
        if (!(high - low >= 10 && high - low < 145))
            return {std::move(found), 1};
        const double scale = 220 / (high - low);
        patch.convertTo(work_, CV_8U, scale, 16 - low * scale);
        return {patch_.detect(work_), 1};
    }

    void verify(const cv::Mat& gray, cv::Rect region, Tags& tags) {
        auto [found, scale] = this->read_recovery_patch(gray(region));
        merge(tags, std::move(found), region.tl(), scale);
    }

    static constexpr cpu::CpuStationaryNoiseOptions kNoiseReferenceOptions{};
    VideoConfig settings_;
    std::optional<detail::ReturningViews> returning_views_;
    std::optional<detail::LockedWideSearch> locked_wide_;
    cv::Size locked_size_;
    bool returning_active_ = false;
    std::optional<detail::StationaryPrintSearch> stationary_;
    std::optional<cpu::detail::StationaryNoiseSearch> noise_reference_;
    std::optional<detail::GradientReferenceSearch> gradient_reference_;
    int noise_age_ = 0;
    bool textured_background_ = false;
    bool used_stationary_reference_ = false;
    bool ordinary_history_skipped_ = false;
    bool localized_last_ = false;
    Detector ink_components_{[&] {
        auto config = component_config(settings_);
        config.components_->threshold_ = settings_.midtone_boundary_.luma_threshold_;
        return config;
    }()};
    detail::ExposureRediscovery exposure_rediscovery_;
    detail::NoisyPrintSearch noisy_print_{this->settings_.noisy_print_};
    detail::MotionRegions motion_;
    Detector full_, patch_, local_, wide_, native_;
    cv::Mat islands_;
    detail::KalibrGridSearch kalibr_{settings_.kalibr_};
    detail::IsolatedInk isolated_ink_;
    detail::NoisyInk noisy_ink_;
    detail::EnteringStripSearch entry_;
    detail::BorderSearch border_, pyramid_border_;
    detail::BorderSearch ink_{settings_.midtone_boundary_, Config{}.maximum_corrected_bits_};
    detail::BorderSearch dark_ink_{[&] {
                                       auto config = settings_.midtone_boundary_;
                                       config.luma_threshold_ = settings_.secondary_ink_threshold_;
                                       return config;
                                   }(),
                                   Config{}.maximum_corrected_bits_};
    detail::DenseBoardSearch board_;
    detail::LargeBoardSearch large_;
    detail::AutomaticSearch fallback_{[] {
        Config config;
        config.automatic_.emplace();
        return config;
    }()};
    cv::Mat work_, edge_small_;
    std::vector<Detection> previous_;
    cv::Size size_;
    bool previously_smooth_ = false;
    bool previous_two_cell_field_ = false;
    int frame_ = 0;
    int board_frames_left_ = 0;
};

VideoDetector::VideoDetector(const VideoConfig& config) : impl_(std::make_unique<Impl>(config)) {}
VideoDetector::~VideoDetector() = default;
bool VideoDetector::used_stationary_reference() const noexcept {
    return impl_->used_stationary_reference();
}

void VideoDetector::reset() noexcept {
    impl_->reset();
}
std::vector<Detection> VideoDetector::detect(const cv::Mat& gray) {
    detail::validate_image(gray);
    try {
        auto tags = impl_->detect(gray);
        impl_->refine_published_corners(gray, tags);
        return tags;
    } catch (...) {
        reset();
        throw;
    }
}

}  // namespace aruco3cuda::apriltag_small_cpu
