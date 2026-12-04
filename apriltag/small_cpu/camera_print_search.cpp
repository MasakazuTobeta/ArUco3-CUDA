// SPDX-License-Identifier: Apache-2.0
#include "camera_print_search.hpp"
#include "cpu_camera_rim.hpp"
#include "cpu_distant_print_bands.hpp"
#include "cpu_distant_print_options.hpp"
#include "cpu_distant_print_trace.hpp"
#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_video_alignment.hpp"
#include "print_reader.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

namespace aruco3cuda::apriltag_small_cpu::detail {

class CameraPrintSearch::Impl {
public:
    explicit Impl(const CameraPrintConfig& config) : options_(config) {
        this->tiles_.native_tiles_.emplace();
        this->tiles_.minimum_ring_matches_ = 12;
        this->tiles_.minimum_ring_contrast_ = 6;
        this->dark_.thresholds_[0] = 96;
        this->dark_.mask_count_ = 1;
        this->dark_.prefit_stride_px_ = 1;
        this->shadow_.thresholds_[0] = 40;
        this->shadow_.maximum_component_aspect_ = 3.;
        this->shadow_.mask_count_ = 1;
    }

    void reset() noexcept {
        this->alignment_.reset();
        this->have_alignment_ = false;
        this->displaced_frames_ = 0;
        this->aligned_frames_ = 0;
        this->established_ = false;
        reset_acquisition();
    }

    void reset_acquisition() noexcept {
        this->previous_small_count_ = 0;
        this->prefer_tiles_ = false;
        this->recent_mixed_scales_ = 0;
    }

    CameraPrintResult find(const cv::Mat& gray) {
        if (gray.size() != this->size_) {
            reset();
            this->size_ = gray.size();
        }
        if (gray.total() < this->options_.minimum_frame_pixels_ ||
            gray.total() > this->options_.maximum_frame_pixels_) {
            reset();
            return {};
        }
        const bool unconditional = this->options_.minimum_displaced_frames_ == 0;
        if (!unconditional) {
            const bool prior = this->have_alignment_;
            const bool aligned = this->alignment_.observe(gray, {});
            this->have_alignment_ = true;
            if (aligned) {
                this->displaced_frames_ = 0;
                if (this->aligned_frames_ <= this->options_.maximum_aligned_frames_)
                    ++this->aligned_frames_;
                if (this->aligned_frames_ > this->options_.maximum_aligned_frames_)
                    this->established_ = false;
                if (!this->established_) {
                    reset_acquisition();
                    return {};
                }
            } else {
                this->aligned_frames_ = 0;
                if (this->displaced_frames_ < this->options_.minimum_displaced_frames_)
                    ++this->displaced_frames_;
                this->established_ |=
                        this->displaced_frames_ == this->options_.minimum_displaced_frames_;
                // An isolated shift need not displace ordinary local discovery.
                // Collect a second observation before retrying global exposure.
                if (prior && !this->established_ && this->displaced_frames_ == 1)
                    return {};
            }
        }
        const auto texture = cpu::detail::sample_camera_texture(gray);
        const int span = texture.high_ - texture.low_;
        const bool textured = span >= this->options_.minimum_luma_span_ &&
                              texture.edges_per_mille_ >= this->options_.minimum_edges_per_mille_;
        const bool dim = texture.high_ <= this->options_.dim_maximum_luma_ &&
                         span >= this->options_.dim_minimum_luma_span_;
        const int midtones = 1000 * texture.midtone_samples_;
        const bool mixed_surround =
                texture.sample_count_ != 0 &&
                midtones >= this->options_.minimum_midtone_per_mille_ * texture.sample_count_ &&
                midtones <= this->options_.maximum_midtone_per_mille_ * texture.sample_count_;
        if (!dim && (!textured || !mixed_surround)) {
            reset_acquisition();
            return {};
        }
        this->tags_.clear();
        this->verified_rim_ = false;
        this->regions_.boxes_.clear();
        const cpu::CpuCameraTextureOptions texture_limits;
        if (!texture.supports(texture_limits)) {
            const bool dropped = this->prefer_tiles_ && this->previous_small_count_ &&
                                 texture.supports_exposure_drop(texture_limits);
            reset_acquisition();
            acquire(gray, this->exposure_);
            if (dropped)
                acquire(gray, this->tiles_);
        } else {
            if (!this->prefer_tiles_) {
                acquire(gray, this->exposure_);
                const auto [smallest, largest] = side_range();
                this->recent_mixed_scales_ =
                        ((this->recent_mixed_scales_ << 1) |
                         static_cast<unsigned>(smallest < this->options_.native_entry_side_px_)) &
                        7U;
                const bool repeated =
                        (this->recent_mixed_scales_ & (this->recent_mixed_scales_ - 1)) != 0;
                if (largest >= this->options_.native_entry_side_px_ && !repeated) {
                    supplement(gray, texture);
                    return take_sparse_result();
                }
            }
            acquire(gray, this->tiles_);
            if (this->prefer_tiles_ && this->previous_small_count_ >= 2 &&
                this->tags_.size() < this->previous_small_count_ &&
                side_range().second < .5F * this->options_.native_entry_side_px_)
                acquire(gray, this->dark_);
            this->previous_small_count_ = this->tags_.size();
            this->prefer_tiles_ = this->tags_.size() < this->options_.maximum_sparse_tags_ &&
                                  side_range().second < this->options_.native_exit_side_px_;
        }
        supplement(gray, texture);
        return take_sparse_result();
    }

private:
    CameraPrintResult take_sparse_result() {
        // A dense set can indicate a printed board. Its ordinary detector also
        // searches for prints in regularly spaced cells that contain quiet ink.
        if (this->tags_.size() >= this->options_.maximum_sparse_tags_) {
            reset();
            return {};
        }
        return {this->tags_, this->established_ || this->options_.minimum_displaced_frames_ == 0,
                this->verified_rim_};
    }

    std::pair<float, float> side_range() const {
        float smallest = std::numeric_limits<float>::infinity(), largest = 0;
        for (const auto& tag : this->tags_) {
            float side = 0;
            for (int j = 0; j < 4; ++j)
                side += length(tag.corners_px_[j] - tag.corners_px_[(j + 1) % 4]);
            side *= .25F;
            smallest = std::min(smallest, side);
            largest = std::max(largest, side);
        }
        return {smallest, largest};
    }

    bool occupied(cv::Point2f center, float radius_squared) const {
        return std::any_of(this->tags_.begin(), this->tags_.end(), [&](const auto& tag) {
            const auto& q = tag.corners_px_;
            const auto delta = center - (q[0] + q[2]) * .5F;
            return delta.dot(delta) < radius_squared;
        });
    }

    void append(Quad quad, const Decode& read) {
        if (read.id < 0)
            return;
        const auto diagonal = quad[0] - quad[2];
        if (occupied((quad[0] + quad[2]) * .5F, .04F * diagonal.dot(diagonal)))
            return;
        std::rotate(quad.begin(), quad.begin() + (4 - read.rotation) % 4, quad.end());
        this->tags_.push_back({read.id, quad, read.distance});
    }

    void acquire(const cv::Mat& gray, const cpu::CpuExposureBracketOptions& options,
                 cv::Point origin = {}) {
        this->quads_.clear();
        this->paths_.clear();
        this->proposals_.find(gray, options, 8, 1, this->quads_, this->paths_,
                              options.native_tiles_ ? &this->regions_ : nullptr);
        for (const auto& v : this->quads_) {
            Quad quad;
            std::copy_n(v.begin(), 4, quad.begin());
            auto global = quad;
            for (auto& corner : global)
                corner += cv::Point2f(origin);
            const auto diagonal = global[0] - global[2];
            if (occupied((global[0] + global[2]) * .5F, .04F * diagonal.dot(diagonal)))
                continue;

            const auto read = this->reader_.rectify(gray, quad);
            const auto decoded =
                    read.id < 0 && options.native_tiles_
                            ? PrintReader::read_interior(gray, v, *options.native_tiles_)
                            : read;
            append(global, decoded);
        }
    }

    void supplement(const cv::Mat& gray, const cpu::detail::CameraTexture& camera) {
        const auto& config = this->regions_.options_;
        const auto& options = *config.oblique_;
        if (this->tags_.size() <= 1 && camera.high_ <= options.maximum_shadow_luma_ &&
            camera.edges_per_mille_ >= options.minimum_shadow_edges_per_mille_) {
            cv::Rect band({}, gray.size());
            if (!this->tags_.empty()) {
                const auto bounds = cv::boundingRect(this->tags_.front().corners_px_);
                const int margin = std::max(32, 2 * std::max(bounds.width, bounds.height));
                band.y = std::max(0, bounds.y - margin) & ~3;
                band.height = std::min(gray.rows, bounds.br().y + margin) - band.y;
            }
            acquire(gray(band), this->shadow_, band.tl());
        }
        if (this->tags_.size() == 1 && camera.low_ <= options.maximum_camera_dark_luma_ &&
            camera.high_ <= options.maximum_camera_bright_luma_ &&
            camera.high_ - camera.low_ >= options.minimum_camera_span_ &&
            camera.edges_per_mille_ >= options.minimum_camera_edges_per_mille_) {
            auto& tag = this->tags_.front();
            std::vector<cv::Point2f> fitted(tag.corners_px_.begin(), tag.corners_px_.end());
            cpu::detail::refine_camera_rim(gray, tag.id_, fitted, config);
            if (!std::equal(fitted.begin(), fitted.end(), tag.corners_px_.begin())) {
                Quad next;
                std::copy_n(fitted.begin(), 4, next.begin());
                const auto distance = verify_payload(
                        gray, next, tag.id_, config.minimum_ring_matches_,
                        float(config.minimum_decode_contrast_), config.maximum_code_errors_);
                if (distance) {
                    tag.corners_px_ = next;
                    tag.corrected_bits_ = *distance;
                    this->verified_rim_ = true;
                }
            }
        }
        const float maximum = config.maximum_known_side_px_;
        for (const auto& tag : this->tags_)
            for (int j = 0; j < 4; ++j) {
                const auto side = tag.corners_px_[j] - tag.corners_px_[(j + 1) % 4];
                if (side.dot(side) > maximum * maximum)
                    return;
            }
        if (!camera.supports(config.search_texture_))
            return;
        this->windows_.clear();
        for (auto box : this->regions_.boxes_) {
            const cv::Point2f center(box.x + box.width * .5F, box.y + box.height * .5F);
            if (occupied(center, .065F * (box.width * box.width + box.height * box.height)) ||
                !this->regions_.supports_component(gray, box))
                continue;
            const int pad = config.component_padding_px_;
            this->windows_.push_back((box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                                     cv::Rect({}, gray.size()));
        }
        collect_bands(gray, maximum);
        if (!this->bands_.empty())
            this->band_search_.find(gray, config, this->bands_, this->windows_);
        trace_proposals(gray, config);

        if (this->tags_.size() < 3 || this->options_.secondary_band_threshold_ == 0)
            return;
        // Below roughly one and a half pixels per cell, a slight exposure
        // shift can merge the outer border into its surroundings.
        const auto small_side = static_cast<float>(this->options_.secondary_band_seed_side_px_);
        const float limit_squared = small_side * small_side;
        const auto supports_darker_retry = [&](const Detection& tag) {
            const auto& q = tag.corners_px_;
            for (int i = 0; i < 4; ++i) {
                const auto edge = q[i] - q[(i + 1) % 4];
                if (edge.dot(edge) <= limit_squared)
                    return true;
            }
            return false;
        };
        if (std::none_of(this->tags_.begin(), this->tags_.end(), supports_darker_retry))
            return;
        // The first pass can establish a new row of very small prints. Only
        // those rows need the denser search at a darker threshold.
        collect_bands(gray, .5F * this->options_.native_entry_side_px_);
        if (this->bands_.empty())
            return;
        auto dark_band = config;
        dark_band.dark_threshold_ = this->options_.secondary_band_threshold_;
        dark_band.row_stride_px_ = this->options_.secondary_band_stride_px_;
        this->windows_.clear();
        this->band_search_.find(gray, dark_band, this->bands_, this->windows_);
        trace_proposals(gray, dark_band);
    }

    void collect_bands(const cv::Mat& gray, float maximum_side) {
        this->bands_.clear();
        const int radius =
                std::max(12, gray.rows * this->regions_.options_.band_radius_per_mille_ / 1000);
        for (const auto& tag : this->tags_) {
            const auto& q = tag.corners_px_;
            if (std::max(length(q[0] - q[1]), length(q[1] - q[2])) > maximum_side)
                continue;
            const int y = cvRound((q[0].y + q[1].y + q[2].y + q[3].y) * .25F);
            this->bands_.emplace_back(y - radius, y + radius);
        }
    }

    void trace_proposals(const cv::Mat& gray, const cpu::CpuDistantPrintOptions& config) {
        for (const auto window : this->windows_) {
            const cv::Point2f center(window.x + window.width * .5F, window.y + window.height * .5F);
            if (occupied(center,
                         .028F * (window.width * window.width + window.height * window.height)))
                continue;
            this->trace_.trace(gray, window, config.dark_threshold_, [&](const Quad& quad) {
                append(quad,
                       decode(gray, quad, config.minimum_ring_matches_,
                              float(config.minimum_decode_contrast_), config.maximum_code_errors_));
            });
        }
    }

    CameraPrintConfig options_;
    cpu::detail::CpuVideoAlignment alignment_;
    bool have_alignment_ = false;
    int displaced_frames_ = 0;
    int aligned_frames_ = 0;
    bool established_ = false;
    bool verified_rim_ = false;
    cv::Size size_;
    cpu::CpuExposureBracketOptions tiles_, exposure_, dark_, shadow_;
    cpu::detail::DistantPrintRegions regions_;
    cpu::detail::ExposureBracketCandidates proposals_;
    cpu::detail::DistantPrintBands band_search_;
    cpu::detail::DistantPrintTrace trace_;
    std::vector<std::pair<int, int>> bands_;
    std::vector<cv::Rect> windows_;
    std::vector<std::vector<cv::Point2f>> quads_;
    std::vector<std::vector<cv::Point>> paths_;
    std::vector<Detection> tags_;
    PrintReader reader_;
    std::size_t previous_small_count_ = 0;
    unsigned recent_mixed_scales_ = 0;
    bool prefer_tiles_ = false;
};

CameraPrintSearch::CameraPrintSearch(const CameraPrintConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}
CameraPrintSearch::~CameraPrintSearch() = default;
CameraPrintResult CameraPrintSearch::find(const cv::Mat& gray) {
    return this->impl_->find(gray);
}
void CameraPrintSearch::reset() noexcept {
    this->impl_->reset();
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
