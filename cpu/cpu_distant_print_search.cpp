// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_search.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include "cpu_camera_rim.hpp"
#include "cpu_option_bounds.hpp"
#include "geometry.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace {
namespace tag = apriltag_small_cpu::detail;
bool valid_texture(const CpuCameraTextureOptions& t) {
    return within_bounds({{{t.minimum_span_, t.dim_minimum_span_}, 1, 255},
                          {{t.minimum_edges_per_mille_}, 0, 1000},
                          {{t.dim_maximum_luma_}, 0, 255}});
}

bool valid_oblique(const CpuObliquePrintOptions& p) {
    return p.shadow_threshold_ < p.maximum_shadow_luma_ &&
           within_bounds({{{p.shadow_threshold_}, 1, 253},
                          {{p.maximum_shadow_luma_}, 0, 255},
                          {{p.minimum_shadow_edges_per_mille_}, 0, 1000}}) &&
           p.maximum_shadow_aspect_ >= 1. && p.maximum_shadow_aspect_ < 32768. &&
           p.maximum_camera_dark_luma_ < p.maximum_camera_bright_luma_ &&
           within_bounds({{{p.maximum_camera_dark_luma_, p.maximum_camera_bright_luma_}, 0, 255},
                          {{p.minimum_camera_span_}, 1, 255},
                          {{p.minimum_camera_edges_per_mille_}, 0, 1000},
                          {{p.minimum_rim_side_px_}, 8, p.maximum_rim_side_px_},
                          {{p.maximum_rim_side_px_}, 8, 256}}) &&
           p.minimum_rim_shift_px_ >= 0.F && p.minimum_rim_shift_px_ <= 8.F &&
           p.boundary_shift_ratio_ > 0.F && p.boundary_shift_ratio_ <= .25F;
}

bool valid_payload(const CpuDistantPayloadOptions& p) {
    return within_bounds({{{p.minimum_span_}, 1, p.maximum_span_},
                          {{p.maximum_span_, p.peak_luma_divisor_, p.minimum_cell_span_}, 1, 255},
                          {{p.small_side_px_}, 1, 65536},
                          {{p.small_transitions_, p.large_transitions_}, 0, 30}});
}
bool occupied(const CpuResult& result, cv::Point2f center, float square) {
    return std::any_of(result.corners_.begin(), result.corners_.end(), [&](const auto& q) {
        const auto shift = center - (q[0] + q[2]) * .5F;
        return shift.dot(shift) < square;
    });
}
}  // namespace

bool valid_distant_print_options(const CpuDistantPrintOptions& o) noexcept {
    return (!o.oblique_ || valid_oblique(*o.oblique_)) &&
           (!o.payload_ || valid_payload(*o.payload_)) &&
           o.minimum_frame_pixels_ <= o.maximum_frame_pixels_ &&
           o.minimum_component_side_px_ <= o.maximum_component_side_px_ &&
           within_bounds(
                   {{{o.maximum_known_side_px_}, 1, 65536},
                    {{o.minimum_component_side_px_, o.maximum_component_side_px_}, 3, 64},
                    {{o.compact_side_px_, o.row_stride_px_}, 1, 64},
                    {{o.component_padding_px_, o.band_padding_px_}, 0, 16},
                    {{o.compact_edge_votes_, o.oblique_edge_votes_, o.band_edge_votes_}, 0, 12},
                    {{o.component_edge_contrast_, o.border_edge_contrast_}, 1, 255},
                    {{o.minimum_decode_contrast_}, 1, 255},
                    {{o.band_radius_per_mille_}, 0, 1000},
                    {{o.maximum_border_span_px_}, 8, 63},
                    {{o.dark_threshold_}, 1, 254},
                    {{o.minimum_ring_matches_}, 1, 32},
                    {{o.maximum_code_errors_}, 0, 5},
                    {{o.shadow_sample_stride_px_}, 2, 4}}) &&
           valid_texture(o.search_texture_) && valid_texture(o.cut_texture_);
}

CpuDistantPrintSearch::CpuDistantPrintSearch(const CpuDistantPrintOptions& options)
    : regions_{options, {}} {
    if (!options.oblique_)
        return;
    DetectorConfig config;
    CpuOptions search;
    configure_exposure_bracket(config, search);
    auto& bracket = *search.exposure_bracket_;
    bracket.thresholds_[0] = options.oblique_->shadow_threshold_;
    bracket.thresholds_[1] = std::max(bracket.thresholds_[1], bracket.thresholds_[0] + 1);
    bracket.thresholds_[2] = std::max(bracket.thresholds_[2], bracket.thresholds_[1] + 1);
    bracket.mask_count_ = 1;
    bracket.maximum_component_aspect_ = options.oblique_->maximum_shadow_aspect_;
    this->shadow_ = std::make_unique<CpuDetector>();
    std::string message;
    if (this->shadow_->initialize("DICT_APRILTAG_36h11", config, &message, search) != Status::kOk)
        throw std::invalid_argument(message);
}

void CpuDistantPrintSearch::inspect_isolated_print(const cv::Mat& image, CpuResult& result) {
    if (!this->camera_ || !this->shadow_ || result.ids_.size() > 1)
        return;
    const auto& texture = *this->camera_;
    const auto& config = *this->options().oblique_;
    if (texture.high_ <= config.maximum_shadow_luma_ &&
        texture.edges_per_mille_ >= config.minimum_shadow_edges_per_mille_) {
        cv::Rect band({}, image.size());
        if (!result.corners_.empty()) {
            const auto bounds = cv::boundingRect(result.corners_.front());
            const int margin = std::max(32, 2 * std::max(bounds.width, bounds.height));
            const int top = std::max(0, bounds.y - margin) & ~3;
            band.y = top;
            band.height = std::min(image.rows, bounds.br().y + margin) - top;
        }
        CpuResult extra;
        std::string message;
        if (this->shadow_->detect(image(band), &extra, &message) != Status::kOk)
            throw std::runtime_error(message);
        for (std::size_t i = 0; i < extra.ids_.size(); ++i) {
            auto& q = extra.corners_[i];
            for (auto& p : q)
                p.y += static_cast<float>(band.y);
            const auto diagonal = q[0] - q[2];
            if (!occupied(result, (q[0] + q[2]) * .5F, .04F * diagonal.dot(diagonal))) {
                result.ids_.push_back(extra.ids_[i]);
                result.corners_.push_back(std::move(q));
            }
        }
    }
    if (result.ids_.size() == 1 && texture.low_ <= config.maximum_camera_dark_luma_ &&
        texture.high_ <= config.maximum_camera_bright_luma_ &&
        texture.high_ - texture.low_ >= config.minimum_camera_span_ &&
        texture.edges_per_mille_ >= config.minimum_camera_edges_per_mille_)
        refine_camera_rim(image, result.ids_.front(), result.corners_.front(), this->options());
}
DistantPrintRegions* CpuDistantPrintSearch::native_regions(const cv::Mat& image) noexcept {
    return image.total() >= this->options().minimum_frame_pixels_ &&
                           image.total() <= this->options().maximum_frame_pixels_
                   ? &this->regions_
                   : nullptr;
}

void CpuDistantPrintSearch::trace_window(const cv::Mat& image, cv::Rect window, CpuResult& result) {
    if (window.width > 72 || window.height > 72 || window.width < 6 || window.height < 6)
        return;
    const auto center = cv::Point2f(static_cast<float>(window.x) + window.width * .5F,
                                    static_cast<float>(window.y) + window.height * .5F);
    if (occupied(result, center,
                 .028F * (window.width * window.width + window.height * window.height)))
        return;

    const auto& config = this->options();
    this->trace_.trace(image, window, config.dark_threshold_, [&](const tag::Quad& quad) {
        const auto diagonal = quad[0] - quad[2];
        if (occupied(result, (quad[0] + quad[2]) * .5F, .04F * diagonal.dot(diagonal)))
            return;
        const auto read = tag::decode(image, quad, config.minimum_ring_matches_,
                                      static_cast<float>(config.minimum_decode_contrast_),
                                      config.maximum_code_errors_);
        if (read.id < 0)
            return;
        const auto oriented = tag::ordered_detection(quad, read);
        result.ids_.push_back(oriented.id_);
        result.corners_.emplace_back(oriented.corners_px_.begin(), oriented.corners_px_.end());
    });
}

void CpuDistantPrintSearch::supplement(const cv::Mat& image, CpuVideoResult& value) {
    if (!value.full_frame_ || !this->native_regions(image))
        return;
    const auto& config = this->options();
    auto& result = value.detections_;
    this->inspect_isolated_print(image, result);
    const double maximum = config.maximum_known_side_px_;
    for (const auto& q : result.corners_)
        for (int i = 0; i < 4; ++i)
            if (cv::norm(q[i] - q[(i + 1) % 4]) > maximum)
                return;
    if (!sample_camera_texture(image).supports(config.search_texture_))
        return;
    this->windows_.clear();
    for (auto box : this->regions_.boxes_) {
        const cv::Point2f center(box.x + box.width * .5F, box.y + box.height * .5F);
        if (occupied(result, center, .065F * (box.width * box.width + box.height * box.height)) ||
            !this->regions_.supports_component(image, box))
            continue;
        const int pad = config.component_padding_px_;
        this->windows_.push_back(square_tag::padded_region(box, pad, {{}, image.size()}));
    }
    if (!result.ids_.empty()) {
        this->bands_.clear();
        const int radius = std::max(12, image.rows * config.band_radius_per_mille_ / 1000);
        for (const auto& q : result.corners_) {
            const int y = cvRound((q[0].y + q[1].y + q[2].y + q[3].y) * .25F);
            this->bands_.emplace_back(y - radius, y + radius);
        }
        this->band_search_.find(image, config, this->bands_, this->windows_);
    }
    for (auto window : this->windows_)
        this->trace_window(image, window, result);
}
}  // namespace aruco3cuda::cpu::detail
