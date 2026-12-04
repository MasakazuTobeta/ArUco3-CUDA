// SPDX-License-Identifier: Apache-2.0
#include "repeated_field_search.hpp"

#include "cpu_box_sample.hpp"
#include "cpu_local_component_mask.hpp"
#include "grid_alignment.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
bool plausible_ring(const cv::Mat& gray, const Quad& q) {
    Projection p;
    if (!project(q, p))
        return false;
    int votes = 0, good_sides = 0;
    for (int side = 0; side < 4; ++side) {
        int along = 0;
        for (float phase : {.25F, .5F, .75F}) {
            for (float extra : {.10F, .16F}) {
                float ix, iy, ox, oy;
                switch (side) {
                    case 0:
                        ix = ox = phase;
                        iy = .115F;
                        oy = -extra;
                        break;
                    case 1:
                        iy = oy = phase;
                        ix = .885F;
                        ox = 1 + extra;
                        break;
                    case 2:
                        ix = ox = phase;
                        iy = .885F;
                        oy = 1 + extra;
                        break;
                    default:
                        iy = oy = phase;
                        ix = .115F;
                        ox = -extra;
                }
                const auto in = p.sample(gray, ix, iy), out = p.sample(gray, ox, oy);
                if (in >= 0 && out - in >= 7) {
                    ++along;
                    break;
                }
            }
        }
        votes += along;
        good_sides += along >= 1;
    }
    return good_sides >= 2 && votes >= 4;
}

void clear_searched_band(cv::Mat guide, cv::Point origin, cv::Rect excluded,
                         std::vector<std::uint64_t>& bits) {
    // Keep one maximum-sized candidate on both sides of the clipped mask.
    constexpr int halo = 38;
    const auto words = (guide.cols + 63) / 64;
    if (excluded.x <= origin.x && excluded.br().x >= origin.x + 2 * guide.cols - 1) {
        const int first = std::clamp((excluded.y - origin.y + halo + 1) / 2, 0, guide.rows);
        const int last = std::clamp((excluded.br().y - origin.y - halo) / 2, 0, guide.rows);
        if (first < last)
            std::fill(bits.begin() + std::size_t(first) * words,
                      bits.begin() + std::size_t(last) * words, 0);
    }
}

float longest_side(const Quad& q) {
    float side = 0;
    for (int i = 0; i < 4; ++i)
        side = std::max(side, length(q[i] - q[(i + 1) % 4]));
    return side;
}

// A two-pixel scout preserves cell centres but can discard the quiet border. Estimate
// the two intensity levels from the 64 native samples, including the black frame.
Decode read_centers(const cv::Mat& gray, const Quad& q, const RepeatedFieldConfig& config) {
    Projection projection;
    if (!project(q, projection))
        return {};
    std::array<int, 64> cells{};
    int low = 255;
    int high = 0;
    for (int y = 0; y < 8; ++y) {
        const float v = (3 * y + 1) / 23.F;
        for (int x = 0; x < 8; ++x) {
            const float u = (3 * x + 1) / 23.F;
            const float z = 1 + projection.z_x * u + projection.z_y * v;
            if (z < 1e-5F)
                return {};
            const auto source = (projection.initial + projection.x * u + projection.y * v) / z;
            if (!(source.x > -.5F && source.x < gray.cols - .5F && source.y > -.5F &&
                  source.y < gray.rows - .5F))
                return {};
            const int luma = gray.ptr<std::uint8_t>(cvRound(source.y))[cvRound(source.x)];
            cells[8 * y + x] = luma;
            low = std::min(low, luma);
            high = std::max(high, luma);
        }
    }
    if (high - low < config.minimum_cell_contrast_)
        return {};
    int threshold = (low + high) / 2;
    for (int pass = 0; pass < 2; ++pass) {
        int dark_sum = 0, light_sum = 0, dark_count = 0;
        for (const int luma : cells) {
            if (luma <= threshold) {
                dark_sum += luma;
                ++dark_count;
            } else {
                light_sum += luma;
            }
        }
        if (dark_count == 0 || dark_count == 64)
            return {};
        threshold = (dark_sum / dark_count + light_sum / (64 - dark_count)) / 2;
    }
    MarkerCode bits = 0;
    int border_errors = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            if (cells[8 * y + x] <= threshold)
                continue;
            if (x == 0 || x == 7 || y == 0 || y == 7)
                ++border_errors;
            else
                bits |= MarkerCode{1} << ((y - 1) * 6 + x - 1);
        }
    }
    if (border_errors > config.maximum_border_errors_)
        return {};
    const int maximum_corrections = config.maximum_corrected_bits_;
    const auto [entry, distance] = CodeIndex::match(bits, maximum_corrections);
    return entry >= 0 && distance <= maximum_corrections
                   ? Decode{entry / 4, entry % 4, distance, true}
                   : Decode{};
}

DenseBoardConfig dense_config() {
    DenseBoardConfig config;
    config.minimum_candidates_ = 1;
    config.independent_rim_fit_ = true;
    return config;
}
}  // namespace

RepeatedFieldSearch::RepeatedFieldSearch(const RepeatedFieldConfig& config)
    : config_(config), dense_(dense_config()) {
    if (config.minimum_cell_contrast_ < 1 || config.minimum_cell_contrast_ > 255 ||
        config.maximum_border_errors_ < 0 || config.maximum_border_errors_ > 28 ||
        config.maximum_corrected_bits_ < 0 || config.maximum_corrected_bits_ > 5 ||
        !(config.scout_expansion_px_ >= 0 && config.scout_expansion_px_ <= 2))
        throw std::invalid_argument("invalid repeated print sampling limits");
    if (const auto& crop = config.native_crops_) {
        if (crop->minimum_frame_pixels_ == 0 ||
            crop->maximum_frame_pixels_ < crop->minimum_frame_pixels_ ||
            crop->luma_thresholds_.front() < 1 || crop->luma_thresholds_.back() > 255 ||
            crop->luma_thresholds_.front() >= crop->luma_thresholds_.back() ||
            std::any_of(crop->minimum_proposal_area_px2_.begin(),
                        crop->minimum_proposal_area_px2_.end(),
                        [&](float area) {
                            return !(area > 0.F && area <= crop->maximum_proposal_area_px2_);
                        }) ||
            !(crop->maximum_proposal_area_px2_ <= 1600.F) || crop->maximum_seed_side_px_ < 1 ||
            crop->maximum_seed_side_px_ > 40 || crop->maximum_registered_region_side_px_ < 16 ||
            crop->maximum_registered_region_side_px_ > 256 || crop->minimum_decode_contrast_ < 1 ||
            crop->minimum_decode_contrast_ > 255 || crop->maximum_tiny_side_px_ < 0 ||
            crop->maximum_tiny_side_px_ > 40 || crop->maximum_cached_crops_ > 256)
            throw std::invalid_argument("invalid repeated print crop limits");
    }
    this->tiles_.native_tiles_.emplace();
    this->tiles_.minimum_ring_matches_ = 12;
    this->tiles_.minimum_ring_contrast_ = 6;
}

bool RepeatedFieldSearch::occupied(const Quad& q) const {
    const auto diagonal = q[0] - q[2];
    const float limit = .04F * diagonal.dot(diagonal);
    const auto center = .5F * (q[0] + q[2]);
    return std::any_of(this->tags_.begin(), this->tags_.end(), [&](const Detection& tag) {
        const auto& prev = tag.corners_px_;
        const auto delta = center - .5F * (prev[0] + prev[2]);
        return delta.dot(delta) < limit;
    });
}

void RepeatedFieldSearch::add(Quad q, const Decode& word) {
    if (word.id < 0 || this->occupied(q))
        return;
    std::rotate(q.begin(), q.begin() + (4 - word.rotation) % 4, q.end());
    this->tags_.push_back({word.id, q, word.distance});
}

void RepeatedFieldSearch::scout(const cv::Mat& gray) {
    cpu::detail::sample_box_grid(gray, this->guide_,
                                 {cvRound(gray.cols * .5), cvRound(gray.rows * .5)}, 2);
    cpu::detail::local_component_mask(this->guide_, 7, 20, 7, this->active_, this->bits_);
    ComponentConfig config;
    config.minimum_quad_side_samples_ = 4;
    config.maximum_quad_side_samples_ = 2000;
    this->finder_.extract_packed(this->guide_.size(), this->bits_, config, this->paths_, nullptr);
    for (const auto& path : this->paths_) {
        if (path.size() != 4)
            continue;
        Quad q;
        std::transform(path.begin(), path.end(), q.begin(),
                       [](cv::Point p) { return cv::Point2f(p) * 2.F + cv::Point2f(.5F, .5F); });
        if (cross(q[1] - q[0], q[2] - q[1]) < 0)
            std::swap(q[1], q[3]);
        // Confirm the band with unambiguous native samples. The band search
        // below fits the remaining candidate rims at the original resolution.
        this->add(q, read_centers(gray, q, this->config_));
    }
}

void RepeatedFieldSearch::search_band(const cv::Mat& gray, cv::Rect band,
                                      const std::vector<float>& sides, cv::Rect& bounds) {
    const auto id = this->tags_.front().id_;
    const auto crop = gray(band);
    const cv::Point2f origin(band.tl());
    std::vector<Quad> known, oblique;
    for (auto tag : this->tags_) {
        for (auto& p : tag.corners_px_)
            p -= origin;
        known.push_back(tag.corners_px_);
    }
    const auto append_local = [&](Quad q, const Decode& word) {
        if (word.id != id)
            return;
        for (auto& p : q)
            p += origin;
        bounds |= cv::boundingRect(q);
        this->add(q, word);
    };
    if (sides[sides.size() / 2] <= this->options_.dense_side_px_) {
        const int area = cvFloor(this->options_.minimum_relative_box_area_ * sides[0] * sides[0]);
        for (const auto& tag :
             this->dense_.detect(crop, true, area, known.size() >= 4 ? &known : nullptr))
            append_local(tag.corners_px_, {tag.id_, 0, tag.corrected_bits_});
    } else {
        cpu::detail::RepeatedPrintProposals extra{this->options_, known, oblique};
        this->paths_.clear();
        this->quads_.clear();
        this->proposals_.find(crop, this->tiles_, 8, 1, this->quads_, this->paths_, nullptr,
                              &extra);
        for (const auto& polygon : this->quads_) {
            Quad q;
            std::copy_n(polygon.begin(), 4, q.begin());
            auto word = read_centers(crop, q, this->config_);
            if (word.id < 0)
                word = PrintReader::read_interior(crop, polygon, *this->tiles_.native_tiles_);
            append_local(q, word);
        }
        for (auto& q : oblique) {
            for (auto& p : q)
                p += origin;
            bounds |= cv::boundingRect(q);
        }
    }
    this->rim_.prepare(gray, bounds);
    for (auto& tag : this->tags_) {
        if (!this->rim_.align(gray, tag.corners_px_) && align_decoded_grid(gray, tag))
            this->rim_.align(gray, tag.corners_px_);
    }
    for (auto q : oblique) {
        if (this->occupied(q) || !this->rim_.align(gray, q, true))
            continue;
        const auto word =
                decode(gray, q, this->options_.minimum_ring_matches_,
                       this->options_.minimum_contrast_, this->options_.maximum_corrected_bits_);
        if (word.id == id) {
            this->rim_.align(gray, q);
            this->add(q, word);
        }
    }
    this->neighbors_.supplement(gray, id, this->rim_, this->tags_, {});
}

std::vector<Detection> RepeatedFieldSearch::verify_mixed(const cv::Mat& gray,
                                                         int excluded_id) const {
    std::vector<Detection> verified;
    for (const auto& tag : this->tags_) {
        if (tag.id_ == excluded_id)
            continue;
        auto quad = tag.corners_px_;
        const int limit = std::min(tag.corrected_bits_, this->options_.maximum_corrected_bits_);
        const auto verify = [&](const Quad& q) {
            return verify_payload<true>(gray, q, tag.id_, this->options_.minimum_ring_matches_,
                                        this->options_.minimum_contrast_, limit);
        };
        auto errors = refine_quad(gray, quad, true) ? verify(quad) : std::nullopt;
        if (!errors) {
            quad = tag.corners_px_;
            errors = verify(quad);
        }
        if (errors)
            verified.push_back({tag.id_, quad, *errors});
    }
    return verified;
}

bool RepeatedFieldSearch::crops_eligible(std::size_t pixels) const {
    const auto& crop = this->config_.native_crops_;
    return crop && pixels >= crop->minimum_frame_pixels_ && pixels <= crop->maximum_frame_pixels_;
}

void RepeatedFieldSearch::begin_frame(cv::Size size) {
    if (this->config_.native_crops_)
        this->crops_.begin_frame(size);
}

void RepeatedFieldSearch::reset() noexcept {
    this->crops_.reset();
}

void RepeatedFieldSearch::recover_crops(const cv::Mat& gray, const cv::Mat& guide, cv::Point origin,
                                        cv::Rect excluded, int primary,
                                        std::vector<Detection>& output) {
    ComponentConfig shape;
    shape.minimum_quad_side_samples_ = 4;
    shape.maximum_quad_side_samples_ = 18;
    shape.minimum_fill_ratio_ = .15;
    shape.maximum_fill_ratio_ = 1.;
    shape.minimum_quad_hull_ratio_ = .6;
    shape.hull_tolerance_ratio_ = .065;
    auto center = [](const Quad& q) { return .25F * (q[0] + q[1] + q[2] + q[3]); };
    auto occupied = [&](const Quad& q) {
        const auto at = center(q);
        return std::any_of(output.begin(), output.end(), [&](const Detection& tag) {
            const auto diag = tag.corners_px_[2] - tag.corners_px_[0];
            const auto shift = at - center(tag.corners_px_);
            return shift.dot(shift) < .04F * diag.dot(diag);
        });
    };
    const auto& config = *this->config_.native_crops_;
    for (std::size_t pass = 0; pass < config.luma_thresholds_.size(); ++pass) {
        const int level = config.luma_thresholds_[pass];
        this->finder_.pack_trace_samples(guide, level, 1, this->bits_);
        clear_searched_band(guide, origin, excluded, this->bits_);
        this->finder_.extract_packed(guide.size(), this->bits_, shape, this->paths_, nullptr);
        for (const auto& path : this->paths_) {
            if (path.size() != 4)
                continue;
            Quad rough;
            std::transform(path.begin(), path.end(), rough.begin(), [&](cv::Point p) {
                return 2.F * cv::Point2f(p) + cv::Point2f(origin) + cv::Point2f(.5F, .5F);
            });
            const float area = std::abs(cv::contourArea(rough));
            // A brighter mask can retain a small rim after the half-resolution scout.
            if (area < config.minimum_proposal_area_px2_[pass] ||
                area > config.maximum_proposal_area_px2_ || occupied(rough) ||
                excluded.contains(cv::Point(center(rough))))
                continue;
            if (pass == 1 && !plausible_ring(gray, rough))
                continue;
            auto found = this->crops_.find(gray, rough, level, config, primary);
            if (found && (found->id_ == primary || found->corrected_bits_ == 0) &&
                !occupied(found->corners_px_))
                output.push_back(*found);
        }
    }
}

void RepeatedFieldSearch::recover_registered(const cv::Mat& gray, cv::Rect region,
                                             const std::vector<Detection>& previous,
                                             std::vector<Detection>& current) {
    if (!this->crops_eligible(gray.total()) || previous.size() < 2 ||
        std::min(region.width, region.height) < 16 ||
        std::max(region.width, region.height) >
                this->config_.native_crops_->maximum_registered_region_side_px_)
        return;
    const auto& a = previous.front();
    if (longest_side(a.corners_px_) > 24)
        return;
    const auto another =
            std::find_if(previous.begin() + 1, previous.end(), [&](const Detection& tag) {
                return tag.id_ == a.id_ && longest_side(tag.corners_px_) <= 24 &&
                       length(tag.corners_px_[0] - a.corners_px_[0]) >= 64;
            });
    if (another == previous.end())
        return;
    const cv::Rect bounds({}, gray.size());
    const auto roi = (region + cv::Size(16, 16) - cv::Point(8, 8)) & bounds;
    const cv::Mat patch = gray(roi);
    cpu::detail::sample_box_grid(patch, this->local_guide_,
                                 cv::Size(cvRound(roi.width * .5), cvRound(roi.height * .5)), 2);
    this->recover_crops(gray, this->local_guide_, roi.tl(), {}, a.id_, current);
}

FieldObservations RepeatedFieldSearch::find(const cv::Mat& gray) {
    this->tags_.clear();
    if (gray.rows < 8 || gray.cols < 8)
        return {};
    this->scout(gray);
    if (this->tags_.size() < 2)
        return {};
    int id = this->tags_.front().id_;
    std::vector<Detection> mixed;
    std::vector<Detection> mixed_fallback;
    if (std::any_of(this->tags_.begin() + 1, this->tags_.end(),
                    [id](const Detection& tag) { return tag.id_ != id; })) {
        if (!this->crops_eligible(gray.total()))
            return {this->verify_mixed(gray), false};
        // A strict majority can define a band even when an isolated print differs.
        int balance = 0;
        for (const auto& tag : this->tags_) {
            if (balance == 0)
                id = tag.id_;
            balance += tag.id_ == id ? 1 : -1;
        }
        const auto majority = std::count_if(this->tags_.begin(), this->tags_.end(),
                                            [id](const Detection& tag) { return tag.id_ == id; });
        const auto has_small_seed = [&](const Detection& tag) {
            const float limit = this->config_.native_crops_->maximum_seed_side_px_;
            return tag.id_ == id &&
                   longest_side(tag.corners_px_) + this->config_.scout_expansion_px_ <= limit;
        };
        if (2 * static_cast<std::size_t>(majority) <= this->tags_.size() ||
            std::none_of(this->tags_.begin(), this->tags_.end(), has_small_seed))
            return {this->verify_mixed(gray), false};
        mixed_fallback = this->verify_mixed(gray);
        for (const auto& tag : mixed_fallback)
            if (tag.id_ != id)
                mixed.push_back(tag);
        this->tags_.erase(std::remove_if(this->tags_.begin(), this->tags_.end(),
                                         [id](const Detection& tag) { return tag.id_ != id; }),
                          this->tags_.end());
    }

    cv::Rect bounds, centers;
    std::vector<float> sides;
    for (auto& tag : this->tags_) {
        auto& q = tag.corners_px_;
        // Scout vertices lie inside the rim at half resolution. Expand by one source
        // pixel across the print before searching for its physical boundary.
        const auto centroid = .25F * (q[0] + q[1] + q[2] + q[3]);
        const float scale = this->config_.scout_expansion_px_ / longest_side(q);
        for (auto& corner : q)
            corner += (corner - centroid) * scale;
        bounds |= cv::boundingRect(q);
        const cv::Point center(.25F * (q[0] + q[1] + q[2] + q[3]));
        centers |= cv::Rect(center, cv::Size(1, 1));
        sides.push_back(longest_side(q));
    }
    std::sort(sides.begin(), sides.end());
    const float median = sides[sides.size() / 2];
    if (median > this->options_.maximum_side_px_ ||
        std::max(centers.width, centers.height) < median * this->options_.minimum_span_sides_)
        return {std::move(mixed_fallback), false};
    const float scale = sides.size() == 2 ? this->options_.two_seed_padding_scale_
                                          : this->options_.many_seed_padding_scale_;
    const int pad = cvCeil(median * scale * this->options_.padding_sides_);
    const auto band = centers.width >= centers.height
                              ? cv::Rect(0, centers.y - pad, gray.cols, centers.height + 2 * pad)
                              : cv::Rect(centers.x - pad, 0, centers.width + 2 * pad, gray.rows);
    this->search_band(gray, band & cv::Rect({}, gray.size()), sides, bounds);
    if (this->crops_eligible(gray.total()) &&
        sides.front() <= this->config_.native_crops_->maximum_seed_side_px_)
        this->recover_crops(gray, this->guide_, {}, band, id, this->tags_);
    for (const auto& tag : mixed)
        if (!this->occupied(tag.corners_px_))
            this->tags_.push_back(tag);
    return {this->tags_, true};
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
