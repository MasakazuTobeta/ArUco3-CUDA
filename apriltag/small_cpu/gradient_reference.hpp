// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_field_samples.hpp"
#include "cpu_stationary_field_options.hpp"
#include "cpu_stationary_noise_grid.hpp"
#include "isolated_ink.hpp"
#include "stationary_print_search.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// Owns the photometric survey and the empty background used by the next frame.
class GradientReferenceSearch {
public:
    explicit GradientReferenceSearch(const GradientReferenceConfig& limits)
        : limits_(limits), stationary_(stationary_config()) {}

    bool ready() const { return this->stationary_.has_reference(); }

    void reset() noexcept { this->stationary_.reset(); }

    std::optional<std::vector<Detection>> follow(const cv::Mat& gray, const VideoConfig& config) {
        return this->stationary_.detect(gray, config);
    }

    bool eligible(const cv::Mat& gray, const VideoConfig& config) {
        if (!frame_eligible(gray, config))
            return false;
        this->samples_.collect(gray, kField.strong_edge_difference_);
        const int count = this->samples_.size();
        if (count < 60)
            return false;
        const int low = this->samples_.rank(count / 10);
        const int high = this->samples_.rank(count - count / 10);
        return low >= kField.minimum_background_luma_ && high <= kField.maximum_background_luma_ &&
               high - low >= kField.minimum_background_span_ &&
               high - low <= kField.maximum_background_span_ &&
               1000 * this->samples_.edges_at(kField.strong_edge_difference_) <
                       count * kField.maximum_strong_edges_per_mille_;
    }

    // The lattice only admits the check. Native pixels and a separate sparse decoder
    // must both support the empty background before following local changes.
    bool acquire_quiet(const cv::Mat& gray, const VideoConfig& config, IsolatedInk& ink) {
        const int quiet_limit = std::min(config.faint_decode_contrast_ - 1,
                                         2 * config.faint_background_difference_);
        if (this->samples_.edges_at(kField.strong_edge_difference_) ||
            cpu::detail::noise_grid::distributed_read_noise(
                    gray, kField.noise_.moderate_minimum_residual_) ||
            !ink.quiet_outside(gray, {}, quiet_limit) ||
            !ink.find_faint(gray, config, FaintGuide::sparse).empty())
            return false;
        constexpr std::size_t kFineFramePixels = 4U * 256U * 1024U;
        this->stationary_.set_smooth_reference(
                gray, gray.total() > kFineFramePixels ? kField.medium_refine_minimum_side_px_ : 0);
        return true;
    }

    // Call only after ordinary acquisition reports an empty frame.
    void acquire_textured(const cv::Mat& gray, const VideoConfig& config) {
        this->stationary_.update(gray, true, true, config);
    }

private:
    bool frame_eligible(const cv::Mat& gray, const VideoConfig& config) const {
        return !(!config.maximum_isolated_regions_ || gray.cols % 4 || gray.rows % 4 ||
                 gray.total() < this->limits_.minimum_frame_pixels_ ||
                 gray.total() > this->limits_.maximum_frame_pixels_ ||
                 std::min(gray.rows, gray.cols) / 4 < config.faint_guide_side_px_);
    }

    static StationaryPrintConfig stationary_config() {
        StationaryPrintConfig settings;
        settings.regional_texture_search_ = true;
        settings.bright_surround_margin_ratio_ = kField.bright_surround_margin_ratio_;
        return settings;
    }

    static constexpr cpu::CpuStationaryFieldOptions kField{};
    GradientReferenceConfig limits_;
    StationaryPrintSearch stationary_;
    cpu::detail::CpuFieldSamples samples_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
