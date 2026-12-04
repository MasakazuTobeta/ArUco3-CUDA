// SPDX-License-Identifier: Apache-2.0
#include "cpu_tag36h11_video.hpp"
#include <limits>
#include "cpu_camera_reacquisition.hpp"
#include "cpu_compact_board_search.hpp"
#include "cpu_contrast_region_search.hpp"
#include "cpu_dense_field_search.hpp"
#include "cpu_distant_print_search.hpp"
#include "cpu_exposure_bracket.hpp"
#include "cpu_fine_boundary_search.hpp"
#include "cpu_panning_field_search.hpp"
#include "cpu_printed_board_search.hpp"
#include "cpu_registered_region_search.hpp"
#include "cpu_sparse_board_search.hpp"
#include "cpu_stationary_field_search.hpp"
#include "cpu_textured_boundary_search.hpp"

#include <algorithm>
#include <cstdint>

namespace aruco3cuda::cpu {
namespace {
// A scene cut can reveal multiple spatially distinct instances of the same ID.
// Keep the fitted temporal observation when both passes verify a nearby marker.
void append_acquired(CpuResult&& acquired, CpuResult& current) {
    if (current.ids_.empty()) {
        current.candidate_count_ += acquired.candidate_count_;
        current.rejected_count_ += acquired.rejected_count_;
        current.ids_ = std::move(acquired.ids_);
        current.corners_ = std::move(acquired.corners_);
        return;
    }
    for (std::size_t i = 0; i < acquired.ids_.size(); ++i) {
        const auto& candidate = acquired.corners_[i];
        const double radius = .2 * cv::norm(candidate[0] - candidate[2]);
        bool matched = false;
        for (std::size_t j = 0; j < current.ids_.size(); ++j) {
            if (acquired.ids_[i] != current.ids_[j])
                continue;
            const auto& present = current.corners_[j];
            if (cv::norm((candidate[0] + candidate[2] - present[0] - present[2]) * .5) <= radius) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            current.ids_.push_back(acquired.ids_[i]);
            current.corners_.push_back(std::move(acquired.corners_[i]));
        }
    }
    current.candidate_count_ += acquired.candidate_count_;
    current.rejected_count_ += acquired.rejected_count_;
}
// Preserve the ordinary fit and independently confirm any additional position.
void merge_early_arrivals(const cv::Mat& image, CpuResult&& arrivals, CpuResult& current,
                          const detail::CpuReturningViewGuard& guard) {
    const auto needed = current.ids_.size() + arrivals.ids_.size();
    current.ids_.reserve(needed);
    current.corners_.reserve(needed);
    for (std::size_t i = 0; i < arrivals.ids_.size(); ++i) {
        const auto& corners = arrivals.corners_[i];
        const auto center = (corners[0] + corners[2]) * .5F;
        const double radius = .2 * cv::norm(corners[0] - corners[2]);
        const auto occupied = [&](const auto& prior) {
            return cv::norm(center - (prior[0] + prior[2]) * .5F) <= radius;
        };
        if (std::any_of(current.corners_.begin(), current.corners_.end(), occupied))
            continue;
        if (guard.confirms_payload(image, corners, arrivals.ids_[i], 1)) {
            current.ids_.push_back(arrivals.ids_[i]);
            current.corners_.push_back(std::move(arrivals.corners_[i]));
        }
    }
}

std::pair<double, double> observed_side_range(const CpuResult& result) {
    double smallest = std::numeric_limits<double>::infinity(), largest = 0;
    for (const auto& q : result.corners_) {
        double perimeter = 0;
        for (std::size_t i = 0; i < 4; ++i)
            perimeter += cv::norm(q[i] - q[(i + 1) % 4]);
        const double side = perimeter / 4;
        smallest = std::min(smallest, side);
        largest = std::max(largest, side);
    }
    return {smallest, largest};
}

}  // namespace

Tag36h11SearchConfig tag36h11_search_config(Tag36h11Search search) {
    Tag36h11SearchConfig config;
    config.detector_.adaptive_thresh_win_size_step_px_ = 20;
    config.detector_.min_distance_to_border_px_ = 0;
    auto& options = config.video_;
    options.detector_options_.decode_at_source_resolution_ = true;
    options.detector_options_.decoded_grid_radius_px_ = 6;
    if (search == Tag36h11Search::kLocalComponents || search == Tag36h11Search::kMediumComponents ||
        search == Tag36h11Search::kMultiscaleComponents) {
        config.detector_.min_side_length_canonical_img_px_ = 8;
        config.detector_.min_marker_length_ratio_original_img_ = .005F;
        options.detector_options_.candidate_box_stride_px_ = 2;
        options.detector_options_.local_component_min_transitions_ = 7;
        if (search == Tag36h11Search::kMultiscaleComponents) {
            options.detector_options_.local_component_min_side_ = 10;
            options.detector_options_.coarse_components_.emplace();
        }
        if (search == Tag36h11Search::kMediumComponents) {
            options.detector_options_.candidate_box_stride_px_ = 3;
            options.detector_options_.dense_decoded_grid_ = true;
            config.detector_.perspective_remove_pixel_per_cell_ = 3;
            config.detector_.perspective_remove_ignored_margin_per_cell_ = .4;
        }
    } else {
        options.detector_options_.search_frame_edges_ = true;
        if (search == Tag36h11Search::kSmallRegions || search == Tag36h11Search::kBoundaryGuide) {
            options.small_region_max_pixels_ = 40000;
            options.refine_small_tag36h11_ = true;
            options.tile_side_px_ = 24;
            options.padding_px_ = 16;
        }
        if (search == Tag36h11Search::kBoundaryGuide)
            options.boundary_guide_side_px_ = 360;
    }
    return config;
}

float CpuTag36h11VideoOptions::effective_large_marker_length_ratio() const noexcept {
    const float ratio = this->large_.detector_.min_marker_length_ratio_original_img_;
    if (this->contrast_regions_ && ratio == DetectorConfig{}.min_marker_length_ratio_original_img_)
        return this->contrast_regions_->default_marker_length_ratio_;
    return ratio;
}

CpuTag36h11VideoDetector::CpuTag36h11VideoDetector() = default;
CpuTag36h11VideoDetector::~CpuTag36h11VideoDetector() = default;

Status CpuTag36h11VideoDetector::initialize(const CpuTag36h11VideoOptions& options,
                                            std::string* message) {
    if (options.distant_prints_ && !detail::valid_distant_print_options(*options.distant_prints_)) {
        if (message)
            *message = "invalid distant-print search bounds";
        return Status::kInvalidConfig;
    }
    if (options.camera_reacquisition_ &&
        !detail::valid_camera_reacquisition(*options.camera_reacquisition_)) {
        if (message)
            *message = "invalid camera reacquisition options";
        return Status::kInvalidConfig;
    }
    if (options.cut_prints_ && !detail::valid_cut_print_options(*options.cut_prints_)) {
        if (message)
            *message = "invalid small-print cut search bounds";
        return Status::kInvalidConfig;
    }
    if (options.sparse_ink_ && !detail::valid_sparse_ink_options(*options.sparse_ink_)) {
        if (message)
            *message = "invalid sparse ink search configuration";
        return Status::kInvalidConfig;
    }
    const auto& texture = options.camera_texture_;
    if (texture.minimum_span_ < 1 || texture.minimum_span_ > 255 || texture.dim_maximum_luma_ < 0 ||
        texture.dim_maximum_luma_ > 255 || texture.dim_minimum_span_ < 1 ||
        texture.dim_minimum_span_ > 255 || texture.minimum_edges_per_mille_ < 0 ||
        texture.minimum_edges_per_mille_ > 1000) {
        if (message)
            *message = "invalid scene luminance or edge coverage";
        return Status::kInvalidConfig;
    }
    const auto& align = options.alignment_;
    if (align.radius_px_ < 0 || align.radius_px_ > 32 || align.tolerance_ < 0 ||
        align.tolerance_ > 255 || align.minimum_agreement_percent_ < 1 ||
        align.minimum_agreement_percent_ > 100) {
        if (message)
            *message = "invalid camera translation search bounds";
        return Status::kInvalidConfig;
    }
    if (options.cut_native_tiles_ &&
        !(options.cut_small_entry_side_px_ >= 0 &&
          options.cut_small_entry_side_px_ <= options.cut_small_exit_side_px_ &&
          options.cut_small_exit_side_px_ <= 65536)) {
        if (message)
            *message = "invalid small-print acquisition sizes";
        return Status::kInvalidConfig;
    }
    if (options.local_.video_.detector_options_.candidate_box_stride_px_ != 2 ||
        options.medium_.video_.detector_options_.candidate_box_stride_px_ != 3) {
        if (message)
            *message =
                    "bounded local searches require stride-two and stride-three candidate planes";
        return Status::kInvalidConfig;
    }
    if (options.returning_views_ &&
        (!detail::valid_returning_view_guard(options.returning_views_->guard_) ||
         !detail::valid_returning_view_search(options.returning_views_->search_) ||
         options.returning_views_->dense_probe_patch_contrast_ < 0 ||
         options.returning_views_->dense_probe_patch_contrast_ > 255)) {
        if (message)
            *message = "invalid returning-view search configuration";
        return Status::kInvalidConfig;
    }
    try {
        decltype(detectors_) next;
        auto large = options.large_;
        large.detector_.min_marker_length_ratio_original_img_ =
                options.effective_large_marker_length_ratio();
        const std::array<const Tag36h11SearchConfig*, 3> configs{&options.local_, &options.medium_,
                                                                 &large};
        for (std::size_t i = 0; i < next.size(); ++i) {
            next[i] = std::make_unique<CpuVideoDetector>();
            const auto status = next[i]->initialize("DICT_APRILTAG_36h11", configs[i]->detector_,
                                                    message, configs[i]->video_);
            if (status != Status::kOk)
                return status;
        }
        std::unique_ptr<CpuDetector> exposure;
        if (options.cut_exposure_) {
            DetectorConfig config;
            CpuOptions search;
            configure_exposure_bracket(config, search);
            search.exposure_bracket_ = options.cut_exposure_;
            exposure = std::make_unique<CpuDetector>();
            const auto status =
                    exposure->initialize("DICT_APRILTAG_36h11", config, message, search);
            if (status != Status::kOk)
                return status;
        }
        std::unique_ptr<CpuDetector> native, shadow;
        if (exposure && options.cut_native_tiles_) {
            DetectorConfig config;
            CpuOptions search;
            configure_native_tiles(config, search);
            search.exposure_bracket_->native_tiles_ = options.cut_native_tiles_;
            native = std::make_unique<CpuDetector>();
            const auto status = native->initialize("DICT_APRILTAG_36h11", config, message, search);
            if (status != Status::kOk)
                return status;
            configure_exposure_bracket(config, search);
            search.exposure_bracket_ = options.cut_exposure_;
            search.exposure_bracket_->native_tiles_.reset();
            auto& bracket = *search.exposure_bracket_;
            if (bracket.mask_count_ >= 2)
                bracket.thresholds_[0] = (bracket.thresholds_[0] + bracket.thresholds_[1]) / 2;
            bracket.mask_count_ = 1;
            bracket.sample_strides_px_[0] =
                    options.distant_prints_ ? options.distant_prints_->shadow_sample_stride_px_ : 3;
            bracket.prefit_stride_px_ = 1;
            shadow = std::make_unique<CpuDetector>();
            const auto shadow_status =
                    shadow->initialize("DICT_APRILTAG_36h11", config, message, search);
            if (shadow_status != Status::kOk)
                return shadow_status;
        }
        std::unique_ptr<detail::CpuDistantPrintSearch> distant;
        if (native && options.distant_prints_)
            distant = std::make_unique<detail::CpuDistantPrintSearch>(*options.distant_prints_);
        std::unique_ptr<detail::CpuPhotoPrintSearch> photo;
        if (options.photo_prints_)
            photo = std::make_unique<detail::CpuPhotoPrintSearch>(*options.photo_prints_);
        std::unique_ptr<detail::CpuCameraReacquisition> reacquisition;
        if (options.camera_reacquisition_)
            reacquisition = std::make_unique<detail::CpuCameraReacquisition>(
                    *options.camera_reacquisition_);
        std::unique_ptr<detail::CpuRepeatedPrintSearch> repeated;
        if (options.repeated_prints_)
            repeated = std::make_unique<detail::CpuRepeatedPrintSearch>(*options.repeated_prints_);
        std::unique_ptr<detail::CpuStationaryFieldSearch> stationary;
        if (options.stationary_field_)
            stationary =
                    std::make_unique<detail::CpuStationaryFieldSearch>(*options.stationary_field_);
        std::unique_ptr<detail::CpuContrastRegionSearch> contrast;
        if (options.contrast_regions_)
            contrast =
                    std::make_unique<detail::CpuContrastRegionSearch>(*options.contrast_regions_);
        std::unique_ptr<detail::CpuPrintedBoardSearch> board;
        if (options.printed_board_)
            board = std::make_unique<detail::CpuPrintedBoardSearch>(*options.printed_board_);
        std::unique_ptr<detail::CpuSparseBoardSearch> sparse_board;
        if (options.sparse_board_)
            sparse_board = std::make_unique<detail::CpuSparseBoardSearch>(*options.sparse_board_);
        std::unique_ptr<detail::CpuRegisteredRegionSearch> registered;
        if (options.registered_regions_)
            registered = std::make_unique<detail::CpuRegisteredRegionSearch>(
                    *options.registered_regions_);
        std::unique_ptr<detail::CpuDenseFieldSearch> dense;
        if (options.dense_field_) {
            const int patch_contrast =
                    options.returning_views_ ? options.returning_views_->dense_probe_patch_contrast_
                                             : 0;
            dense = std::make_unique<detail::CpuDenseFieldSearch>(*options.dense_field_,
                                                                  patch_contrast);
        }
        std::unique_ptr<detail::CpuCompactBoardSearch> compact;
        if (options.compact_board_)
            compact = std::make_unique<detail::CpuCompactBoardSearch>(*options.compact_board_);
        std::unique_ptr<detail::CpuPanningFieldSearch> panning;
        if (options.panning_field_)
            panning = std::make_unique<detail::CpuPanningFieldSearch>(*options.panning_field_);
        std::unique_ptr<detail::CpuFineBoundarySearch> boundary;
        if (options.fine_boundary_)
            boundary = std::make_unique<detail::CpuFineBoundarySearch>(*options.fine_boundary_);
        std::unique_ptr<detail::CpuTexturedBoundarySearch> textured;
        if (options.textured_boundary_)
            textured = std::make_unique<detail::CpuTexturedBoundarySearch>(
                    *options.textured_boundary_);
        std::unique_ptr<detail::CpuReturningViewGuard> returning_guard;
        std::unique_ptr<detail::CpuReturningViewSearch> returning_search;
        if (options.returning_views_) {
            returning_guard = std::make_unique<detail::CpuReturningViewGuard>(
                    options.returning_views_->guard_);
            returning_search = std::make_unique<detail::CpuReturningViewSearch>(
                    options.returning_views_->search_);
        }
        returning_guard_ = std::move(returning_guard);
        returning_search_ = std::move(returning_search);
        returning_active_ = false;
        compact_board_ = std::move(compact);
        textured_boundary_ = std::move(textured);
        fine_boundary_ = std::move(boundary);
        panning_field_ = std::move(panning);
        dense_field_ = std::move(dense);
        registered_regions_ = std::move(registered);
        printed_board_ = std::move(board);
        sparse_board_ = std::move(sparse_board);
        contrast_regions_ = std::move(contrast);
        repeated_prints_ = std::move(repeated);
        minimum_repeated_count_ =
                options.repeated_prints_
                        ? std::size_t(options.repeated_prints_->minimum_follow_count_)
                        : 0;
        this->camera_reacquisition_ = std::move(reacquisition);
        this->distant_prints_ = std::move(distant);
        photo_prints_ = std::move(photo);
        cut_prints_.reset();
        if (options.cut_prints_)
            cut_prints_.emplace(*options.cut_prints_);
        sparse_ink_ = options.sparse_ink_;
        stationary_ = std::move(stationary);
        stationary_active_ = false;
        exposure_ = std::move(exposure);
        native_tiles_ = std::move(native);
        shadow_ = std::move(shadow);
        dense_marker_count_ = options.cut_dense_marker_count_;
        reset_camera_search();
        small_entry_side_px_ = options.cut_small_entry_side_px_;
        small_exit_side_px_ = options.cut_small_exit_side_px_;
        camera_texture_options_ = options.camera_texture_;
        alignment_options_ = options.alignment_;
        alignment_.reset();
        previous_cut_ = true;
        detectors_ = std::move(next);
        max_local_plane_pixels_ = options.max_local_plane_pixels_;
        previous_search_ = 0;
        return Status::kOk;
    } catch (const std::exception& error) {
        if (message)
            *message = error.what();
        return Status::kInvalidConfig;
    }
}

Status CpuTag36h11VideoDetector::detect_native_current(const cv::Mat& image, CpuResult* out,
                                                       std::string* message) {
    auto* regions = this->distant_prints_ ? this->distant_prints_->native_regions(image) : nullptr;
    return this->native_tiles_->detect_with_regions(image, out, message, regions);
}

std::optional<Status> CpuTag36h11VideoDetector::try_established_camera_search(
        const cv::Mat& image, CpuVideoResult& out, std::string* message) {
    if (!this->distant_prints_ || !this->prefer_native_tiles_ ||
        (!this->follow_small_camera_ && (!this->previous_cut_ || this->consecutive_cuts_ == 0)) ||
        this->previous_search_ != this->detectors_.size())
        return std::nullopt;
    const auto texture = detail::sample_camera_texture(image);
    if (!texture.supports(this->distant_prints_->options().cut_texture_))
        return std::nullopt;
    // A first cut still needs the regular acquisition. Commit the alignment
    // reference only when an established cut or aligned camera route takes over.
    auto next = this->alignment_;
    const bool aligned = next.observe(image, this->alignment_options_);
    if (aligned && (!this->follow_small_camera_ ||
                    !texture.supports(this->distant_prints_->options().search_texture_)))
        return std::nullopt;
    if (!aligned && !this->previous_cut_)
        return std::nullopt;
    this->alignment_ = std::move(next);
    this->previous_cut_ = !aligned;
    this->consecutive_cuts_ = aligned ? 0 : 2;
    CpuVideoResult current;
    current.full_frame_ = true;
    const auto status = this->acquire_cut(image, current.detections_, texture, message);
    if (status != Status::kOk) {
        this->reset_current();
        return status;
    }
    this->follow_small_camera_ = this->prefer_native_tiles_ && !current.detections_.ids_.empty();
    if (this->photo_prints_)
        this->photo_prints_->reset();
    if (this->panning_field_)
        this->panning_field_->reset();
    if (this->dense_field_)
        this->dense_field_->reset();
    if (this->registered_regions_) {
        this->registered_regions_->reset();
        this->registered_regions_->record(current.detections_, image.size());
    }
    if (this->contrast_regions_)
        this->contrast_regions_->reset();
    if (this->stationary_)
        this->stationary_->reset();
    if (this->cut_prints_)
        this->cut_prints_->reset();
    this->following_reference_ = false;
    this->stationary_active_ = false;
    this->detectors_[1]->reset();
    out = std::move(current);
    return status;
}

Status CpuTag36h11VideoDetector::acquire_cut(const cv::Mat& image, CpuResult& current,
                                             const detail::CameraTexture& texture,
                                             std::string* message) {
    if (this->distant_prints_)
        this->distant_prints_->observe_camera(texture);
    if (native_tiles_ && !texture.supports(camera_texture_options_)) {
        const bool dropped = prefer_native_tiles_ && previous_small_count_ != 0 &&
                             texture.supports_exposure_drop(camera_texture_options_);
        reset_camera_search();
        const auto status = exposure_->detect(image, &current, message);
        if (status != Status::kOk || !dropped)
            return status;
        CpuResult small;
        const auto small_status = detect_native_current(image, &small, message);
        if (small_status == Status::kOk)
            append_acquired(std::move(small), current);
        return small_status;
    }
    if (!prefer_native_tiles_) {
        const auto status = exposure_->detect(image, &current, message);
        if (status != Status::kOk || !native_tiles_)
            return status;
        const auto [smallest, largest] = observed_side_range(current);
        const bool has_small = smallest < static_cast<double>(small_entry_side_px_);
        recent_mixed_scales_ =
                ((recent_mixed_scales_ << 1) | static_cast<unsigned>(has_small)) & 7U;
        const bool repeated_small = (recent_mixed_scales_ & (recent_mixed_scales_ - 1)) != 0;
        if (largest >= static_cast<double>(small_entry_side_px_) && !repeated_small)
            return status;
    }
    CpuResult small;
    const auto status = detect_native_current(image, &small, message);
    if (status == Status::kOk) {
        append_acquired(std::move(small), current);
        if (prefer_native_tiles_ && previous_small_count_ >= 2 &&
            current.ids_.size() < previous_small_count_ &&
            observed_side_range(current).second < .5 * static_cast<double>(small_entry_side_px_)) {
            CpuResult dark;
            auto* regions = distant_prints_ ? distant_prints_->native_regions(image) : nullptr;
            const auto dark_status = shadow_->detect_with_regions(image, &dark, message, regions);
            if (dark_status != Status::kOk)
                return dark_status;
            append_acquired(std::move(dark), current);
        }
        previous_small_count_ = current.ids_.size();
        prefer_native_tiles_ =
                current.ids_.size() < dense_marker_count_ &&
                observed_side_range(current).second < static_cast<double>(small_exit_side_px_);
    }
    return status;
}

Status CpuTag36h11VideoDetector::detect(const cv::Mat& image, CpuVideoResult* out,
                                        std::string* message) {
    if (!returning_guard_)
        return detect_ordinary(image, out, message);
    const bool supported = out && returning_search_->supports(image) &&
                           static_cast<std::uint64_t>(image.cols / 2) * (image.rows / 2) <=
                                   max_local_plane_pixels_;
    if (!supported) {
        returning_guard_->reset();
        returning_search_->reset();
        returning_active_ = false;
        return detect_ordinary(image, out, message);
    }
    using Decision = detail::CpuReturningViewGuard::Decision;
    CpuResult early_arrivals;
    try {
        if (returning_guard_->image_size() != image.size()) {
            returning_search_->reset();
            returning_active_ = false;
        }
        const auto decision = returning_guard_->observe(image);
        if (decision != Decision::ordinary) {
            CpuVideoResult local;
            const bool early = decision == Decision::early_view;
            // A speculative result is never the complete reference for a later visit.
            const int slot = early ? -1 : returning_guard_->slot();
            const bool acquired = returning_search_->detect(image, decision != Decision::known_view,
                                                            local.detections_, slot,
                                                            returning_guard_->generation());
            if (acquired && early && !local.detections_.ids_.empty()) {
                early_arrivals = std::move(local.detections_);
            } else if (acquired) {
                // The ordinary tracker did not consume this frame. Retire tracks
                // from the previous view before another ordinary acquisition.
                if (!returning_active_) {
                    reset_current();
                    if (camera_reacquisition_)
                        camera_reacquisition_->reset();
                }
                returning_active_ = true;
                returning_guard_->record(image, local.detections_, false);
                local.full_frame_ = true;
                *out = std::move(local);
                if (message)
                    message->clear();
                return Status::kOk;
            }
        }
    } catch (const std::exception&) {
        returning_guard_->reset();
        returning_search_->reset();
    }
    returning_active_ = false;
    const auto* signature =
            returning_guard_->slot() < 0 ? nullptr : &returning_guard_->current_signature();
    const auto status = detect_ordinary(image, out, message, signature);
    if (status == Status::kOk) {
        try {
            if (!early_arrivals.ids_.empty())
                merge_early_arrivals(image, std::move(early_arrivals), out->detections_,
                                     *returning_guard_);
            returning_guard_->record(image, out->detections_, true);
        } catch (const std::exception&) {
            returning_guard_->reset();
        }
    } else {
        returning_guard_->reset();
        returning_search_->reset();
    }
    return status;
}

Status CpuTag36h11VideoDetector::detect_ordinary(const cv::Mat& image, CpuVideoResult* out,
                                                 std::string* message,
                                                 const detail::CameraViewSignature* signature) {
    if (this->distant_prints_)
        this->distant_prints_->begin_frame();
    const auto status = this->detect_current(image, out, message);
    if (status == Status::kOk && this->distant_prints_) {
        const auto count = out->detections_.ids_.size();
        try {
            this->distant_prints_->supplement(image, *out);
        } catch (const std::exception&) {
            out->detections_.ids_.resize(count);
            out->detections_.corners_.resize(count);
            this->distant_prints_->begin_frame();
        }
    }
    if (!this->camera_reacquisition_)
        return status;
    if (status != Status::kOk) {
        this->camera_reacquisition_->reset();
        return status;
    }
    try {
        auto& current = out->detections_;
        if (const auto recovered = this->camera_reacquisition_->find(image, current, signature)) {
            std::vector<cv::Point2f> corners(recovered->corners_.begin(),
                                             recovered->corners_.end());
            current.ids_.reserve(current.ids_.size() + 1);
            current.corners_.reserve(current.corners_.size() + 1);
            current.ids_.push_back(recovered->id_);
            current.corners_.push_back(std::move(corners));
        }
    } catch (const std::exception&) {
        // The ordinary current-frame output remains valid if the optional retry fails.
        this->camera_reacquisition_->reset();
    }
    return status;
}

Status CpuTag36h11VideoDetector::detect_current(const cv::Mat& image, CpuVideoResult* out,
                                                std::string* message) {
    if (!detectors_[0]) {
        if (message)
            *message = "tag36h11 video detector is not initialized";
        return Status::kNotInitialized;
    }
    if (!out) {
        reset_current();
        if (message)
            *message = "result must not be null";
        return Status::kInvalidArgument;
    }
    const auto within_budget = [&](int stride) {
        const float scale = 1.F / stride;
        const int cols = std::max(1, cvRound(scale * image.cols));
        const int rows = std::max(1, cvRound(scale * image.rows));
        return static_cast<std::uint64_t>(cols) * rows <= max_local_plane_pixels_;
    };
    const std::size_t search = within_budget(2) ? 0 : (within_budget(3) ? 1 : 2);
    const bool valid_gray =
            image.dims == 2 && image.type() == CV_8UC1 && !image.empty() && image.rows <= 65536 &&
            image.cols <= 65536 &&
            image.total() <= static_cast<std::size_t>(std::numeric_limits<int>::max());
    const bool medium = search == 1 && exposure_ && valid_gray;
    const bool use_printed_board = search == 1 && printed_board_ && valid_gray;
    const bool use_contrast_regions = search == 2 && contrast_regions_ && valid_gray;
    const bool fine_stationary = search == 0 && stationary_ && valid_gray;
    try {
        const bool follow_repeated = search == 0 && valid_gray && repeated_prints_ &&
                                     native_tiles_ && previous_repeated_size_ == image.size();
        previous_repeated_size_ = {};
        if (follow_repeated) {
            // Previous observations select the reader only. Search the whole new frame
            // for every dictionary ID before adding any verified copies in its occupied band.
            CpuResult seeds;
            const auto status =
                    repeated_prints_->scout(image, detectors_[0]->full_, seeds, message);
            if (status != Status::kOk) {
                reset_current();
                return status;
            }
            if (seeds.ids_.size() >= 2 &&
                std::all_of(seeds.ids_.begin(), seeds.ids_.end(),
                            [&](int id) { return id == seeds.ids_.front(); })) {
                const auto prior = seeds.ids_.size();
                auto extra = repeated_prints_->detect(image, seeds, *native_tiles_, true);
                append_acquired(std::move(extra), seeds);
                if (seeds.ids_.size() > prior && seeds.ids_.size() >= minimum_repeated_count_) {
                    reset_current();
                    previous_repeated_size_ = image.size();
                    *out = {};
                    out->full_frame_ = true;
                    out->detections_ = std::move(seeds);
                    return Status::kOk;
                }
            }
        }
        if (medium) {
            if (const auto status = this->try_established_camera_search(image, *out, message))
                return *status;
        }
        using Reference = detail::CpuStationaryFieldSearch::ReferenceResult;
        const auto reference =
                fine_stationary ? stationary_->follow_reference(image, *out) : Reference::absent;
        if (reference == Reference::verified) {
            if (!following_reference_) {
                if (cut_prints_)
                    cut_prints_->reset();
                // A later acquisition must start without tracks from before the fixed view.
                reset_other_searches(true);
                following_reference_ = true;
            }
            stationary_active_ = true;
            previous_search_ = detectors_.size();
            if (message)
                message->clear();
            return Status::kOk;
        }
        following_reference_ = false;
        CpuResult regional_ink;
        std::size_t ink_regions = 0;
        if (valid_gray && search == 0 && sparse_ink_ && native_tiles_) {
            const auto crop = detail::sparse_ink_region(image, *sparse_ink_);
            if (!crop.empty()) {
                CpuVideoResult local;
                const auto status = native_tiles_->detect(image(crop), &local.detections_, message);
                if (status != Status::kOk) {
                    reset_current();
                    return status;
                }
                if (!local.detections_.ids_.empty()) {
                    for (auto& corners : local.detections_.corners_)
                        for (auto& point : corners)
                            point += cv::Point2f(crop.tl());
                    reset_current();
                    local.roi_count_ = 1;
                    *out = std::move(local);
                    return Status::kOk;
                }
            }
            if (sparse_ink_->regional_prints_ &&
                regional_ink_.detect(image, *sparse_ink_, *native_tiles_, regional_ink,
                                     ink_regions)) {
                reset_current();
                *out = {};
                out->detections_ = std::move(regional_ink);
                out->roi_count_ = ink_regions;
                if (message)
                    message->clear();
                return Status::kOk;
            }
        }
        if (valid_gray && search == 0 && sparse_board_) {
            CpuResult plane_reads;
            if (sparse_board_->detect_plane(image, native_tiles_.get(), plane_reads)) {
                reset_current();
                *out = {};
                out->full_frame_ = true;
                out->detections_ = std::move(plane_reads);
                append_acquired(std::move(regional_ink), out->detections_);
                if (message)
                    message->clear();
                return Status::kOk;
            }
            if (!plane_reads.ids_.empty()) {
                append_acquired(std::move(plane_reads), regional_ink);
                ++ink_regions;
            }
        }
        CpuResult cut_candidates;
        if (cut_prints_) {
            if (valid_gray && search == 0 && native_tiles_) {
                if (cut_prints_->detect(image, *native_tiles_, cut_candidates) &&
                    cut_prints_->replaces_full_search()) {
                    reset_other_searches();
                    *out = {};
                    out->full_frame_ = true;
                    out->detections_ = std::move(cut_candidates);
                    append_acquired(std::move(regional_ink), out->detections_);
                    if (message)
                        message->clear();
                    return Status::kOk;
                }
            } else {
                cut_prints_->reset();
            }
        }
        const auto supplement_cut = [&](CpuVideoResult& value) {
            if (!cut_candidates.ids_.empty()) {
                const auto count = value.detections_.ids_.size();
                append_acquired(std::move(cut_candidates), value.detections_);
                if (value.detections_.ids_.size() > count) {
                    value.full_frame_ = true;
                    value.roi_count_ = 0;
                }
            }
        };
        if (!medium) {
            reset_camera_search();
        }
        const bool smooth_stationary_field = search != 0 && valid_gray && stationary_ &&
                                             stationary_->prepare_medium(image, search == 2);
        const bool stationary_eligible = fine_stationary || smooth_stationary_field;
        if (stationary_active_ && !stationary_eligible)
            stationary_->reset();
        stationary_active_ = stationary_eligible;
        const auto supplement_ink = [&](CpuVideoResult& value) {
            if (regional_ink.ids_.empty())
                return;
            const auto before = value.detections_.ids_.size();
            append_acquired(std::move(regional_ink), value.detections_);
            if (!value.full_frame_ && value.detections_.ids_.size() > before)
                value.roi_count_ += ink_regions;
        };
        const auto supplement_repeated = [&](CpuVideoResult& value) {
            if (search != 0 || !valid_gray || !repeated_prints_ || !native_tiles_ ||
                value.detections_.ids_.size() < 2)
                return;
            auto reads = repeated_prints_->detect(image, value.detections_, *native_tiles_);
            const auto prior = value.detections_.ids_.size();
            append_acquired(std::move(reads), value.detections_);
            if (!value.full_frame_ && value.detections_.ids_.size() > prior)
                ++value.roi_count_;
            const auto& ids = value.detections_.ids_;
            if (ids.size() > prior && ids.size() >= minimum_repeated_count_ &&
                std::all_of(ids.begin(), ids.end(), [&](int id) { return id == ids.front(); }))
                previous_repeated_size_ = image.size();
        };
        const bool registered_eligible = registered_regions_ && valid_gray;
        const auto supplement_compact_board = [&](CpuVideoResult& value) {
            if (search != 2 || !compact_board_ || !valid_gray)
                return;
            auto group = compact_board_->detect(image, value.detections_);
            if (group.ids_.empty())
                return;
            append_acquired(std::move(group), value.detections_);
            value.full_frame_ = true;
            value.roi_count_ = 0;
        };
        const bool smooth_stationary =
                smooth_stationary_field && stationary_->detect_prepared_medium(image, *out);
        const bool dense_eligible = !smooth_stationary && valid_gray && search < 2 &&
                                    dense_field_ && dense_field_->eligible(image);
        const bool printed =
                !smooth_stationary && use_printed_board && printed_board_->detect(image, *out);
        if (dense_field_ && (printed || !dense_eligible))
            dense_field_->reset();
        const bool dense = !printed && dense_eligible && dense_field_->follow(image, *out);
        const bool boundary_eligible = valid_gray && search == 0 && !dense && fine_boundary_;
        const bool bright_boundary = boundary_eligible && fine_boundary_->detect(image, *out);
        const bool use_texture = valid_gray && !smooth_stationary && !printed && !dense &&
                                 !bright_boundary && textured_boundary_;
        const bool boundary =
                bright_boundary || (use_texture && textured_boundary_->detect(image, *out));
        const detail::CpuFieldSamples* field_samples =
                use_texture ? textured_boundary_->field_samples() : nullptr;
        const auto supplement_textured = [&](CpuVideoResult& value) {
            if (!use_texture || boundary)
                return;
            auto acquired = textured_boundary_->take_supplement();
            if (acquired.ids_.empty())
                return;
            append_acquired(std::move(value.detections_), acquired);
            value.detections_ = std::move(acquired);
            value.full_frame_ = true;
            value.roi_count_ = 0;
        };
        const bool pan_eligible = valid_gray && search == 0 && !dense && !boundary &&
                                  panning_field_ && panning_field_->eligible(image);
        if (panning_field_ && !pan_eligible)
            panning_field_->reset();
        const bool panning = pan_eligible && panning_field_->detect(image, *out);
        const bool stationary = smooth_stationary ||
                                (fine_stationary && !boundary && !panning && !printed && !dense &&
                                 stationary_->detect(image, *out, field_samples, reference));
        const bool specialized = boundary || printed || stationary ||
                                 (use_contrast_regions && contrast_regions_->detect(image, *out));
        if (registered_regions_ && (specialized || dense || panning || !registered_eligible))
            registered_regions_->reset();
        const bool registered = !specialized && !dense && !panning && registered_eligible &&
                                registered_regions_->detect(image, *out);
        CpuResult sparse_prints;
        const bool sparse = !specialized && !registered && !dense && !panning && valid_gray &&
                            search == 1 && sparse_board_ &&
                            sparse_board_->detect(image, sparse_prints);
        if (sparse) {
            *out = {};
            out->full_frame_ = true;
            out->detections_ = std::move(sparse_prints);
        }
        if (specialized || registered || dense || panning || sparse) {
            if (smooth_stationary_field && !smooth_stationary)
                stationary_->supplement(*out);
            if (stationary && dense_eligible && !stationary_->verified_changes()) {
                CpuVideoResult field;
                if (dense_field_->discover(image, *out, field)) {
                    append_acquired(std::move(out->detections_), field.detections_);
                    *out = std::move(field);
                }
            }
            if (stationary && boundary_eligible)
                fine_boundary_->supplement(image, *out);
            if ((dense || panning || boundary) && stationary_eligible)
                stationary_->reset();
            if (registered) {
                if (registered_regions_->needs_full_refresh()) {
                    detectors_[search]->reset();
                    CpuVideoResult whole;
                    const auto status = detectors_[search]->detect(image, &whole, message);
                    if (status != Status::kOk) {
                        reset_current();
                        return status;
                    }
                    append_acquired(std::move(whole.detections_), out->detections_);
                    out->full_frame_ = true;
                    out->roi_count_ = 0;
                }
            }
            supplement_compact_board(*out);
            if (registered)
                registered_regions_->record(out->detections_, image.size());
            supplement_textured(*out);
            supplement_ink(*out);
            supplement_repeated(*out);
            if (boundary && search == 2 && registered_eligible && out->detections_.ids_.empty())
                registered_regions_->observe_empty(image);
            reset_camera_search();
            previous_search_ = detectors_.size();
            previous_cut_ = true;
            alignment_.reset();
            if (photo_prints_) {
                if (registered || dense || boundary)
                    photo_prints_->reset();
                else
                    photo_prints_->supplement(image, *out);
            }
            supplement_cut(*out);
            if (fine_stationary)
                stationary_->finish_acquisition(image, *out);
            if (message)
                message->clear();
            return Status::kOk;
        }
        const bool fine_camera = fine_stationary && native_tiles_ &&
                                 stationary_->camera_texture().supports(camera_texture_options_);
        const bool aligned =
                (medium || fine_camera) && alignment_.observe(image, alignment_options_);
        const bool cut = medium && !aligned;
        consecutive_cuts_ = cut ? std::min(2U, consecutive_cuts_ + 1U) : 0;
        const bool continue_small = medium && !cut && follow_small_camera_;
        const bool exposure_only = (cut && previous_cut_) || continue_small;
        previous_cut_ = cut;
        if (!medium && !fine_camera)
            alignment_.reset();
        if (search != previous_search_ || exposure_only)
            detectors_[search]->reset();
        previous_search_ = exposure_only ? detectors_.size() : search;
        CpuVideoResult value;
        if (!exposure_only) {
            const auto status = detectors_[search]->detect(image, &value, message);
            if (status != Status::kOk) {
                reset_current();
                return status;
            }
        }
        const bool retry_aligned = medium && aligned && !continue_small && prefer_native_tiles_ &&
                                   previous_small_count_ != 0 && value.detections_.ids_.empty();
        const bool camera_search = cut || continue_small;
        detail::CameraTexture texture;
        if ((camera_search || retry_aligned) && native_tiles_)
            texture = detail::sample_camera_texture(image);
        if (camera_search || (retry_aligned && texture.supports(camera_texture_options_))) {
            CpuResult acquired;
            const auto status = acquire_cut(image, acquired, texture, message);
            if (status != Status::kOk) {
                reset_current();
                return status;
            }
            follow_small_camera_ = prefer_native_tiles_ && !acquired.ids_.empty() &&
                                   (follow_small_camera_ || consecutive_cuts_ >= 2);
            if (exposure_only) {
                value.detections_ = std::move(acquired);
                value.full_frame_ = true;
            } else {
                append_acquired(std::move(acquired), value.detections_);
                value.full_frame_ = true;
                value.roi_count_ = 0;
            }
        }
        if (stationary_eligible)
            stationary_->supplement(value);
        if (fine_camera && !aligned && value.detections_.ids_.empty()) {
            CpuResult small;
            const auto status = detect_native_current(image, &small, message);
            if (status != Status::kOk) {
                reset_current();
                return status;
            }
            append_acquired(std::move(small), value.detections_);
            value.full_frame_ = true;
            value.roi_count_ = 0;
        }
        if (use_printed_board) {
            auto isolated = printed_board_->take_isolated();
            if (!isolated.ids_.empty()) {
                append_acquired(std::move(isolated), value.detections_);
                value.full_frame_ = true;
                value.roi_count_ = 0;
            }
        }
        if (use_contrast_regions)
            contrast_regions_->supplement(image, value);
        CpuVideoResult field;
        if (dense_eligible && dense_field_->discover(image, value, field)) {
            append_acquired(std::move(value.detections_), field.detections_);
            value = std::move(field);
        }
        if (!sparse_prints.ids_.empty()) {
            append_acquired(std::move(sparse_prints), value.detections_);
            value.full_frame_ = true;
            value.roi_count_ = 0;
        }
        supplement_compact_board(value);
        supplement_textured(value);
        if (boundary_eligible)
            fine_boundary_->supplement(image, value);
        supplement_ink(value);
        supplement_repeated(value);
        if (registered_eligible)
            registered_regions_->record(value.detections_, image.size());
        if (photo_prints_)
            photo_prints_->supplement(image, value);
        supplement_cut(value);
        if (fine_stationary)
            stationary_->finish_acquisition(image, value);
        *out = std::move(value);
        return Status::kOk;
    } catch (const std::exception& error) {
        reset_current();
        if (message)
            *message = error.what();
        return Status::kInvalidImage;
    }
}

void CpuTag36h11VideoDetector::reset_camera_search() noexcept {
    recent_mixed_scales_ = 0;
    previous_small_count_ = 0;
    consecutive_cuts_ = 0;
    prefer_native_tiles_ = false;
    follow_small_camera_ = false;
}

void CpuTag36h11VideoDetector::reset() noexcept {
    if (returning_guard_)
        returning_guard_->reset();
    if (returning_search_)
        returning_search_->reset();
    returning_active_ = false;
    this->reset_current();
    if (this->camera_reacquisition_)
        this->camera_reacquisition_->reset();
}

void CpuTag36h11VideoDetector::reset_current() noexcept {
    previous_repeated_size_ = {};
    if (cut_prints_)
        cut_prints_->reset();
    reset_other_searches();
}

void CpuTag36h11VideoDetector::reset_other_searches(bool keep_stationary) noexcept {
    if (photo_prints_)
        photo_prints_->reset();
    if (panning_field_)
        panning_field_->reset();
    if (dense_field_)
        dense_field_->reset();
    if (registered_regions_)
        registered_regions_->reset();
    reset_camera_search();
    if (contrast_regions_)
        contrast_regions_->reset();
    if (!keep_stationary) {
        following_reference_ = false;
        if (stationary_)
            stationary_->reset();
        stationary_active_ = false;
    }
    previous_cut_ = true;
    alignment_.reset();
    for (auto& detector : detectors_)
        if (detector)
            detector->reset();
}
}  // namespace aruco3cuda::cpu
