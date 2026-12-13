// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "cpu_distant_print_options.hpp"
#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_video_alignment.hpp"
#include "grid_alignment.hpp"
#include "regional_detection.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {

class ExposureRediscovery {
public:
    void reset() noexcept {
        this->previous_.clear();
        this->current_.clear();
    }

    void advance() noexcept {
        this->previous_.swap(this->current_);
        this->current_.clear();
    }

    void append(const cv::Mat& gray, const CameraPrintConfig& config,
                std::vector<Detection>& tags) {
        if (tags.size() >= config.maximum_sparse_tags_ ||
            gray.total() < config.minimum_frame_pixels_ ||
            gray.total() > config.maximum_frame_pixels_ || !supports_exposure_search(gray, config))
            return;

        // Only ambiguous small outlines can justify a second tile grid.
        this->retries_.clear();
        this->pooled_bounds_.clear();
        this->append_mask(gray, this->tiles_, tags, {}, &this->pooled_bounds_);
        this->append_mask(gray, this->exposures_, tags);
        for (const auto region : this->retries_)
            this->append_mask(gray, this->tiles_, tags, region);
        this->append_local_rows(gray, tags);
        if (tags.size() < config.maximum_sparse_tags_)
            this->recover_translated(gray, tags);
        if (tags.size() < config.maximum_sparse_tags_)
            this->current_ = tags;
    }

private:
    static const Detection* unique_exact(const std::vector<Detection>& tags, int id) {
        const Detection* match = nullptr;
        for (const auto& tag : tags) {
            if (tag.id_ != id)
                continue;
            if (match || tag.corrected_bits_)
                return nullptr;
            match = &tag;
        }
        return match;
    }

    static float cell_size(const Quad& corners) {
        float shortest = std::numeric_limits<float>::max();
        for (std::size_t i = 0; i < corners.size(); ++i)
            shortest = std::min(shortest, length(corners[i] - corners[(i + 1) % corners.size()]));
        return shortest / kBorderSide;
    }

    static bool agrees_with_translation(const Quad& former, const Quad& current, Point shift) {
        const float limit = cell_size(current);
        return std::equal(
                former.begin(), former.end(), current.begin(),
                [&](Point before, Point after) { return length(after - before - shift) <= limit; });
    }

    std::optional<Point> translation(const std::vector<Detection>& tags) const {
        const auto match = [&](const Detection& tag) {
            return unique_exact(tags, tag.id_) == &tag ? unique_exact(this->previous_, tag.id_)
                                                       : nullptr;
        };
        // A mismatched view can contain shared IDs. Require agreement on the same motion.
        std::vector<float> dx;
        std::vector<float> dy;
        for (const auto& tag : tags) {
            if (const auto* before = match(tag)) {
                const auto displacement = center(tag.corners_px_) - center(before->corners_px_);
                dx.push_back(displacement.x);
                dy.push_back(displacement.y);
            }
        }
        if (dx.size() < 2)
            return {};
        const auto median = [](std::vector<float>& values) {
            std::sort(values.begin(), values.end());
            return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * .5F;
        };
        const Point shift{median(dx), median(dy)};
        std::size_t support = 0;
        for (const auto& tag : tags) {
            const auto* before = match(tag);
            if (before && agrees_with_translation(before->corners_px_, tag.corners_px_, shift))
                ++support;
        }
        if (support < 2 || support <= dx.size() / 2)
            return {};
        return shift;
    }

    bool verify_motion_tag(const cv::Mat& gray, Detection& tag) const {
        const auto checks_word = [&](const Quad& corners) {
            return verify_payload(gray, corners, tag.id_, this->tiles_.minimum_ring_matches_,
                                  this->tiles_.minimum_ring_contrast_, 0)
                    .has_value();
        };
        const auto seed = tag.corners_px_;
        if (!align_decoded_grid(gray, tag) || !agrees_with_translation(seed, tag.corners_px_, {}) ||
            !checks_word(tag.corners_px_)) {
            if (!checks_word(seed))
                return false;
            tag.corners_px_ = seed;
        }
        tag.corrected_bits_ = 0;
        return true;
    }

    void recover_translated(const cv::Mat& gray, std::vector<Detection>& tags) const {
        if (this->previous_.size() < 3)
            return;
        const auto shift = this->translation(tags);
        if (!shift)
            return;
        for (auto prior : this->previous_) {
            for (auto& corner : prior.corners_px_)
                corner += *shift;
            if (!occupied(prior.corners_px_, tags) && this->verify_motion_tag(gray, prior))
                append_distinct_print(tags, prior);
        }
    }

    static bool supports_exposure_search(const cv::Mat& gray, const CameraPrintConfig& config) {
        const auto texture = cpu::detail::sample_camera_texture(gray);
        const int span = texture.high_ - texture.low_;
        if (texture.high_ <= config.dim_maximum_luma_)
            return span >= config.dim_minimum_luma_span_;

        const auto midtones = std::int64_t{texture.midtone_samples_} * 1000;
        return span >= config.minimum_luma_span_ &&
               texture.edges_per_mille_ >= config.minimum_edges_per_mille_ &&
               midtones >=
                       std::int64_t{config.minimum_midtone_per_mille_} * texture.sample_count_ &&
               midtones <= std::int64_t{config.maximum_midtone_per_mille_} * texture.sample_count_;
    }

    void append_mask(const cv::Mat& gray, const cpu::CpuExposureBracketOptions& options,
                     std::vector<Detection>& tags, cv::Rect region = {},
                     std::vector<cv::Rect>* pooled_bounds = nullptr) {
        const auto image = region.empty() ? gray : gray(region);
        const auto& quads =
                this->source_.find(image, options, kBorderSide, 1, nullptr, nullptr, pooled_bounds);
        this->append_candidates(gray, options, quads, tags, region.tl(),
                                options.native_tiles_.has_value(), pooled_bounds != nullptr);
    }

    void append_candidates(const cv::Mat& gray, const cpu::CpuExposureBracketOptions& options,
                           const std::vector<Quad>& quads, std::vector<Detection>& tags,
                           cv::Point origin, bool pooled, bool collect_retries) {
        for (auto corners : quads) {
            for (auto& point : corners)
                point += cv::Point2f(origin);
            if (occupied(corners, tags))
                continue;
            auto word = read(gray, options, corners);
            if (word.id < 0 && pooled) {
                // A tile mask row pools two source rows. Retry at their center.
                for (auto& point : corners)
                    point.y += .5F;
                word = read(gray, options, corners);
            }
            if (word.id < 0) {
                if (collect_retries)
                    this->add_retry(gray.size(), corners);
                continue;
            }
            auto tag = ordered_detection(corners, word);
            refine(gray, options, tag);
            append_distinct_print(tags, tag);
        }
    }

    void append_local_rows(const cv::Mat& gray, std::vector<Detection>& tags) {
        this->regions_.boxes_.clear();
        for (auto bounds : this->pooled_bounds_) {
            bounds.y *= 2;
            bounds.height = std::min(2 * bounds.height, gray.rows - bounds.y);
            this->regions_.add(bounds);
        }
        const cv::Rect image({}, gray.size());
        const int padding = this->regions_.options_.component_padding_px_;
        for (const auto& box : this->regions_.boxes_) {
            if (!this->regions_.supports_component(gray, box))
                continue;
            const auto window = square_tag::padded_region(box, padding, image);
            const auto& candidates =
                    this->source_.find_window(gray, window, this->tiles_, kBorderSide, 1);
            this->append_candidates(gray, this->tiles_, candidates, tags, {}, false, false);
        }
    }

    void add_retry(cv::Size size, const Quad& quad) {
        const auto diag = quad[0] - quad[2];
        const auto& tile = *this->tiles_.native_tiles_;
        const float limit = tile.subpixel_max_diagonal_px_;
        if (diag.dot(diag) > limit * limit)
            return;
        const int step = tile.tile_side_px_;
        const auto bounds = cv::boundingRect(quad);
        // Preserve the alternate lattice when restricting the scan to a crop.
        const cv::Point phase(step / 2, 1);
        const auto snap = [step](int x, int offset) {
            return offset + std::max(0, x - offset) / step * step;
        };
        const cv::Point begin(snap(bounds.x - step, phase.x), snap(bounds.y - step, phase.y));
        const cv::Point end(snap(bounds.br().x + 2 * step - 1, phase.x),
                            snap(bounds.br().y + 2 * step - 1, phase.y));
        auto region = cv::Rect(begin, end) & cv::Rect({}, size);
        if (region.empty())
            return;
        for (auto previous = this->retries_.begin(); previous != this->retries_.end();) {
            if ((*previous & region).empty()) {
                ++previous;
            } else {
                region |= *previous;
                previous = this->retries_.erase(previous);
            }
        }
        this->retries_.push_back(region);
    }

    static bool occupied(const Quad& corners, const std::vector<Detection>& tags) {
        return std::any_of(tags.begin(), tags.end(), [&](const Detection& tag) {
            return same_print_location(corners, tag.corners_px_);
        });
    }

    static Decode read(const cv::Mat& gray, const cpu::CpuExposureBracketOptions& options,
                       const Quad& corners) {
        constexpr int maximum_corrected_bits = 1;
        const auto word = decode(gray, corners, options.minimum_ring_matches_,
                                 options.minimum_ring_contrast_, maximum_corrected_bits);
        if (word.id >= 0 || !options.native_tiles_)
            return word;

        const auto& tile = *options.native_tiles_;
        const auto bits = cpu::detail::read_tile_payload36(gray, corners, tile,
                                                           tile.subpixel_max_border_errors_);
        if (!bits)
            return {};
        const auto [index, distance] = CodeIndex::match(*bits, maximum_corrected_bits);
        return index < 0 ? Decode{} : Decode{index / 4, index % 4, distance};
    }

    static void refine(const cv::Mat& gray, const cpu::CpuExposureBracketOptions& options,
                       Detection& tag) {
        auto fit = tag;
        if (!align_decoded_grid(gray, fit))
            return;
        if (const auto bits =
                    verify_payload(gray, fit.corners_px_, tag.id_, options.minimum_ring_matches_,
                                   options.minimum_ring_contrast_, tag.corrected_bits_)) {
            fit.corrected_bits_ = *bits;
            tag = fit;
        }
    }

    cpu::CpuExposureBracketOptions tiles_ = [] {
        cpu::CpuExposureBracketOptions options;
        options.native_tiles_.emplace();
        options.minimum_ring_matches_ = 12;
        options.minimum_ring_contrast_ = 6;
        return options;
    }();
    cpu::CpuExposureBracketOptions exposures_;
    cpu::detail::ExposureBracketCandidates source_;
    std::vector<cv::Rect> retries_;
    std::vector<cv::Rect> pooled_bounds_;
    cpu::detail::DistantPrintRegions regions_;
    std::vector<Detection> previous_;
    std::vector<Detection> current_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
