// SPDX-License-Identifier: Apache-2.0
#include "cpu_returning_view_guide.hpp"
#include <algorithm>
#include <array>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include "binary_median.hpp"
#include "component_candidates.hpp"
#include "cpu_compact_change_bounds.hpp"
#include "cpu_gray8_input.hpp"

#include "cpu_gray_bits.hpp"
#include "cpu_option_bounds.hpp"
#include "cpu_returning_view_windows.hpp"
#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "guide_average.hpp"
#include "noisy_ink.hpp"
#include "tag_codebook.hpp"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace family = aruco3cuda::apriltag_small_cpu;
namespace tag = family::detail;

namespace {
bool valid_guide_word(const CpuCurrentGuideWordOptions& word) noexcept {
    return within_bounds({{{word.maximum_edge_radius_px_}, 2, 32}}) &&
           word.maximum_corner_shift_px_ > 0.F && word.maximum_corner_shift_px_ <= 32.F &&
           within_bounds(
                   {{{word.minimum_payload_contrast_, word.minimum_edge_contrast_}, 1, 255}}) &&
           word.near_edge_sample_px_ >= .5F && word.near_edge_sample_px_ <= 4.F &&
           word.minimum_sharp_edge_fraction_ > 0.F && word.minimum_sharp_edge_fraction_ <= 1.F &&
           within_bounds({{{word.required_samples_per_edge_}, 1, 6}});
}

bool valid_returning_windows(const CpuReturningWindowOptions& w) noexcept {
    return within_bounds({{{w.change_levels_, w.contrast_growth_}, 1, 255},
                          {{w.changed_samples_}, 1, 64},
                          {{w.padding_px_}, 0, 65536},
                          {{w.maximum_regions_}, 1},
                          {{w.maximum_gradual_crop_side_px_}, 0}}) &&
           w.maximum_frame_fraction_ > 0 && w.maximum_frame_fraction_ <= 1;
}
}  // namespace

bool valid_returning_view_search(const CpuReturningViewSearchOptions& o) noexcept {
    return (!o.current_guide_word_ || valid_guide_word(*o.current_guide_word_)) &&
           (!o.windows_ || valid_returning_windows(*o.windows_)) &&
           within_bounds(
                   {{{o.minimum_frame_pixels_}, 1, o.maximum_frame_pixels_},
                    {{o.maximum_quads_, o.maximum_unread_crops_, o.maximum_bright_crops_,
                      o.maximum_word_crop_pixels_, o.maximum_matte_crop_pixels_,
                      o.maximum_matte_contours_, o.maximum_novel_zoom_pixels_},
                     1},
                    {{o.guide_shade_margin_, o.matte_shade_margin_, o.novel_contrast_,
                      o.native_crop_contrast_, o.matte_crop_contrast_, o.minimum_word_span_,
                      o.residual_edge_contrast_, o.changed_guide_luma_},
                     1,
                     255},
                    {{o.maximum_crop_side_px_}, 14, 65536},
                    {{o.matte_noise_step_}, 1, 510},
                    {{o.minimum_noisy_patches_}, 1, 64},
                    {{o.maximum_changed_guide_side_}, 3, 256},
                    {{o.maximum_novel_guide_side_, o.unresolved_small_side_guide_px_}, 0, 256},
                    {{o.preliminary_edge_samples_}, 0, 300}}) &&
           o.maximum_native_edge_shift_px_ >= 0.F && o.maximum_native_edge_shift_px_ <= 4.F;
}

struct ReturningViewGuide::Impl {
    struct Reference {
        ReturningWindowReference windows;
        bool matte_limit_reached = false;
        cv::Mat guide;
        std::uint64_t generation = 0;
    };

    Impl(const CpuReturningViewSearchOptions& options, CropReader reader)
        : options_(options), crop_reader_(std::move(reader)) {
        if (!valid_returning_view_search(options))
            throw std::invalid_argument("invalid returning view search options");
    }
    bool supports(const cv::Mat& frame) const noexcept {
        const int short_guide_side = std::min(frame.cols, frame.rows) / 4;
        // Use the same guide limits as the ordinary noisy-ink search.
        return detail::has_gray8_rows(frame) && detail::has_complete_gray8_storage(frame) &&
               frame.rows % 4 == 0 && frame.cols % 4 == 0 && short_guide_side >= 32 &&
               short_guide_side <= 1024 &&
               frame.total() >= static_cast<std::size_t>(options_.minimum_frame_pixels_) &&
               frame.total() <= static_cast<std::size_t>(options_.maximum_frame_pixels_);
    }

    bool acquire(const cv::Mat& frame, bool first_view, int slot, std::uint64_t generation) {
        if (!supports(frame))
            return false;
        matte_contours_ready_ = false;
        family::VideoConfig config;
        config.faint_guide_side_px_ = std::min(frame.cols, frame.rows) / 4;
        const auto levels = inspect_luma(frame);
        const bool bright = levels[0] >= 200 && levels[2] - levels[0] <= 33;
        config.refine_diffuse_edges_ = levels[1] >= 129 && levels[1] <= 167;
        tag::average_gray4x4(frame, guide_);
        const bool matte = recognized_matte(guide_);
        const auto [reference, returning, use_windows] =
                select_reference(slot, generation, first_view);
        if (!preflight_returning_matte(frame, reference, returning, matte) ||
            (first_view && !check_new_view(frame)))
            return false;
        if (use_windows && acquire_regions(frame, config, bright, matte, *reference)) {
            finish_acquisition(frame, reference, generation, false);
            std::swap(guide_, reference->guide);
            return true;
        }
        return acquire_full(frame, config, bright, matte, reference, returning, generation);
    }

    struct ReferenceUse {
        Reference* reference;
        bool returning;
        bool use_windows;
    };

    ReferenceUse select_reference(int slot, std::uint64_t generation, bool first_view) {
        if (slot < 0 || slot >= static_cast<int>(references_.size()))
            return {};
        auto& reference = references_[slot];
        const bool returning = !first_view && reference.generation == generation &&
                               reference.guide.size() == guide_.size();
        return {&reference, returning,
                returning && options_.windows_ && reference.windows.complete};
    }

    bool preflight_returning_matte(const cv::Mat& frame, Reference* reference, bool returning,
                                   bool matte) {
        if (!reference)
            return true;
        const bool retry = reference->matte_limit_reached;
        reference->windows.complete = false;
        reference->matte_limit_reached = false;
        if (!returning || !matte || fits_matte_budget(frame, *reference, retry))
            return true;
        guide_.copyTo(reference->guide);
        reference->matte_limit_reached = true;
        return false;
    }

    bool fits_matte_budget(const cv::Mat& frame, const Reference& reference, bool retry) {
        if (retry) {
            Detections preview;
            return read_quads(frame, guide_, preview, nullptr) &&
                   prepare_matte_windows(frame, preview);
        }
        return !options_.preflight_noisy_matte_budget_ || !noisy_matte(frame) ||
               matte_budget_fits(frame, reference.windows.prior_bounds);
    }

    bool check_new_view(const cv::Mat& frame) {
        Detections preview;
        cv::Rect unexplained;
        return read_quads(frame, guide_, preview, nullptr) &&
               !novel_ink_exceeds_limit(guide_, preview, unexplained) &&
               (unexplained.empty() || read_novel_region(frame, unexplained));
    }

    bool acquire_regions(const cv::Mat& frame, const family::VideoConfig& config, bool bright,
                         bool matte, Reference& reference) {
        if (!region_search_.locate(guide_, reference.guide, reference.windows, *options_.windows_,
                                   frame.size(), regions_))
            return false;
        if (read_regions(frame, config, bright, reference.guide, reference.windows) &&
            recover_changed_print(frame, reference.guide) && read_matte(frame, matte, nullptr))
            return true;
        result_ = {};
        return false;
    }

    bool acquire_full(const cv::Mat& frame, const family::VideoConfig& config, bool bright,
                      bool matte, Reference* reference, bool returning, std::uint64_t generation) {
        ReadBudget budget;
        if (!read_current(frame, guide_, noisy_, config, bright, budget))
            return false;
        if (reference) {
            const bool complete = !returning || recover_changed_print(frame, reference->guide);
            guide_.copyTo(reference->guide);
            reference->generation = generation;
            if (!complete)
                return false;
        }
        if (!read_matte(frame, matte, reference))
            return false;
        finish_acquisition(frame, reference, generation, !returning);
        return true;
    }

    bool read_matte(const cv::Mat& frame, bool matte, Reference* reference) {
        if (!matte)
            return true;
        if (prepare_matte_windows(frame, result_))
            return read_windows(frame, result_);
        if (reference)
            reference->matte_limit_reached = true;
        return false;
    }

    void finish_acquisition(const cv::Mat& frame, Reference* reference, std::uint64_t generation,
                            bool new_reference) {
        selective_edge(frame);
        if (!reference || !options_.windows_)
            return;
        bounds_.clear();
        for (const auto& detection : result_)
            bounds_.push_back(cv::boundingRect(detection.corners_px_));
        reference->windows.update(guide_, bounds_, generation, new_reference);
    }

    struct ReadBudget {
        std::size_t quads = 0;
        std::size_t crops = 0;
        int word_pixels = 0;
    };
    bool read_current(const cv::Mat& frame, cv::Mat& guide, tag::NoisyInk& reader,
                      const family::VideoConfig& config, bool bright, ReadBudget& budget) {
        const auto proposals = reader.find_with_rims(
                frame, config, config.read_noise_, &guide, true, &current_cues_,
                options_.maximum_native_edge_shift_px_, options_.preliminary_edge_samples_,
                options_.current_guide_word_ ? &*options_.current_guide_word_ : nullptr);
        append(proposals.ordinary_);
        append(proposals.outline_retries_);
        std::vector<cv::Rect> candidates;
        if (!read_quads(frame, guide, result_, bright ? nullptr : &candidates))
            return false;
        budget.quads += quads_.size();
        if (budget.quads > static_cast<std::size_t>(options_.maximum_quads_))
            return false;
        if (bright && !unexplained_ink(guide, candidates))
            return false;
        budget.crops += candidates.size();
        if (budget.crops > static_cast<std::size_t>(bright ? options_.maximum_bright_crops_
                                                           : options_.maximum_unread_crops_))
            return false;
        if (!recover_supported_words(frame, guide, candidates, bright, budget.word_pixels))
            return false;
        for (const auto& area : candidates)
            acquire_patch(frame, area, bright);
        return true;
    }
    bool read_regions(const cv::Mat& frame, family::VideoConfig config, bool bright,
                      const cv::Mat& previous, const ReturningWindowReference& reference) {
        ReadBudget budget;
        Detections combined;
        for (const auto& crop : regions_) {
            const cv::Rect tile(crop.x / 4, crop.y / 4, crop.width / 4, crop.height / 4);
            auto guide = guide_(tile);
            config.faint_guide_side_px_ = std::min(tile.width, tile.height);
            const cv::Mat patch = frame(crop);
            if (!read_current(patch, guide, local_noisy_, config, bright, budget))
                return false;
            const auto& options = *options_.windows_;
            if (result_.empty() &&
                std::max(crop.width, crop.height) <= options.maximum_gradual_crop_side_px_ &&
                region_search_.has_gradual_growth(guide_, previous, reference, options, tile) &&
                !read_enlarged(patch, cv::Rect({}, patch.size()), 2, cv::INTER_LINEAR, false))
                return false;
            for (auto current : result_) {
                for (auto& point : current.corners_px_)
                    point += cv::Point2f(crop.tl());
                append_to(combined, current);
            }
            result_ = {};
        }
        result_ = std::move(combined);
        return true;
    }
    bool read_quads(const cv::Mat& gray, const cv::Mat& current_guide, Detections& output,
                    std::vector<cv::Rect>* unexplained) {
        const auto size = prepare_current_guide(current_guide);
        family::ComponentConfig config;
        config.minimum_quad_side_samples_ = 3;
        config.maximum_quad_side_samples_ = std::min(640, std::max(size.width, size.height));
        config.minimum_fill_ratio_ = .16;
        config.maximum_fill_ratio_ = 1;
        config.maximum_aspect_ratio_ = 4.25;
        config.minimum_quad_hull_ratio_ = .66;
        components_.extract_packed(size, bits_, config, quads_, nullptr);
        if (quads_.size() > static_cast<std::size_t>(options_.maximum_quads_))
            return false;
        for (const auto& geometry : quads_) {
            tag::Quad quad;
            for (std::size_t j = 0; j < quad.size(); ++j)
                quad[j] = cv::Point2f(geometry[j] * 4) + cv::Point2f(2.F, 2.F);
            if (cv::contourArea(quad, true) < 0)
                std::reverse(quad.begin(), quad.end());
            const auto center = (quad[0] + quad[1] + quad[2] + quad[3]) * .25F;
            const float side =
                    std::min(tag::length(quad[1] - quad[0]), tag::length(quad[2] - quad[1]));
            if (side < 8.F || covered(output, center, side))
                continue;
            const float factor = 1 + 3.2F / side;
            for (auto& point : quad)
                point = center + (point - center) * factor;
            if (const auto detection = read_native_quad(gray, quad))
                output.push_back(*detection);
            else if (!record_unread_quad(quad, unexplained))
                return false;
        }
        return true;
    }

    static std::optional<family::Detection> read_native_quad(const cv::Mat& gray, tag::Quad& quad) {
        constexpr int kRingMatches = 22;
        constexpr int kContrast = 8;
        auto read = tag::decode(gray, quad, kRingMatches, kContrast, 1);
        if (read.id < 0 && read.supported && tag::try_fit_sharp_border(gray, quad))
            read = tag::decode(gray, quad, kRingMatches, kContrast, 1);
        if (read.id < 0)
            return std::nullopt;
        auto current = tag::ordered_detection(quad, read);
        auto candidate = current;
        if (tag::align_decoded_grid(gray, candidate))
            tag::commit_verified_refit(gray, candidate.corners_px_, kContrast, current,
                                       kRingMatches);
        return current;
    }

    bool record_unread_quad(const tag::Quad& quad, std::vector<cv::Rect>* unexplained) const {
        if (!unexplained)
            return true;
        const auto patch = cv::boundingRect(quad);
        if (std::max(patch.width, patch.height) > options_.maximum_crop_side_px_ ||
            std::min(patch.width, patch.height) < 14)
            return true;
        if (unexplained->size() >= static_cast<std::size_t>(options_.maximum_unread_crops_))
            return false;
        unexplained->push_back(patch);
        return true;
    }

    static bool covered(const Detections& out, const cv::Point2f& middle, float side) {
        for (const auto& detection : out) {
            const auto& other = detection.corners_px_;
            const auto offset = middle - .5F * (other[0] + other[2]);
            if (offset.dot(offset) < .10F * side * side)
                return true;
        }
        return false;
    }

    // Both guide masks threshold against the middle two of the four tile samples.
    static int tile_cutoff(const uchar* top, const uchar* bottom, int left, int right, int margin) {
        const int max_of_minima =
                std::max(std::min(top[left], top[right]), std::min(bottom[left], bottom[right]));
        const int min_of_maxima =
                std::min(std::max(top[left], top[right]), std::max(bottom[left], bottom[right]));
        return (max_of_minima + min_of_maxima) / 2 - margin;
    }

    cv::Size prepare_current_guide(const cv::Mat& current) {
        const int words = (current.cols + 63) / 64;
        bits_.assign(current.rows * words, 0);
        const int tile = 16;
        for (int y = 0; y < current.rows; y += tile) {
            const int last_y = std::min(y + tile, current.rows);
            const int ly = (last_y - y) / 8;
            const auto* top = current.ptr<uchar>(y + ly);
            const auto* bottom = current.ptr<uchar>(last_y - ly - 1);
            int x = 0;
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__AARCH64EL__))
            // Four adjacent tiles fill one packed word, including any tiles with a negative cutoff.
            for (; current.cols - x >= 64; x += 64) {
                std::array<int, 4> cutoffs;
                std::uint64_t valid = 0;
                for (int k = 0; k < 4; ++k) {
                    const int offset = x + tile * k;
                    cutoffs[k] = tile_cutoff(top, bottom, offset + 2, offset + 13,
                                             this->options_.guide_shade_margin_);
                    if (cutoffs[k] >= 0)
                        valid |= std::uint64_t{0xffff} << (tile * k);
                }
#if defined(__aarch64__) && defined(__AARCH64EL__)
                const GrayComparisonBits comparison;
                uint8x16_t limits[4];
                for (int k = 0; k < 4; ++k)
                    limits[k] = vdupq_n_u8(static_cast<std::uint8_t>(cutoffs[k]));
                for (int row = y; row < last_y; ++row) {
                    const auto* input = current.ptr<uchar>(row) + x;
                    const auto select = [&](int k) {
                        return vcleq_u8(vld1q_u8(input + tile * k), limits[k]);
                    };
                    bits_[row * words + x / 64] =
                            comparison.pack(select(0), select(1), select(2), select(3)) & valid;
                }
#else
                const auto limits = [&](int k) {
                    return _mm256_set_m128i(_mm_set1_epi8(static_cast<char>(cutoffs[k + 1])),
                                            _mm_set1_epi8(static_cast<char>(cutoffs[k])));
                };
                const auto lo = limits(0);
                const auto hi = limits(2);
                for (int row = y; row < last_y; ++row) {
                    const auto* input =
                            reinterpret_cast<const __m256i*>(current.ptr<uchar>(row) + x);
                    const auto mask = [](__m256i v, __m256i limit) {
                        return static_cast<std::uint32_t>(_mm256_movemask_epi8(
                                _mm256_cmpeq_epi8(_mm256_min_epu8(v, limit), v)));
                    };
                    const auto a = mask(_mm256_loadu_si256(input), lo);
                    const auto b = mask(_mm256_loadu_si256(input + 1), hi);
                    bits_[row * words + x / 64] = (a | (std::uint64_t{b} << 32)) & valid;
                }
#endif
            }
#endif
            for (; x < current.cols; x += tile) {
                const int last_x = std::min(x + tile, current.cols);
                const int lx = (last_x - x) / 8;
                const int left = x + lx;
                const int right = last_x - 1 - lx;
                const int shade =
                        tile_cutoff(top, bottom, left, right, this->options_.guide_shade_margin_);
                if (shade < 0)
                    continue;
                for (int row = y; row < last_y; ++row) {
                    const auto* line = current.ptr<uchar>(row);
                    int col = x;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (x % 16 == 0 && last_x - x == 16) {
                        const auto range =
                                vcleq_u8(vld1q_u8(line + x), vdupq_n_u8(static_cast<uchar>(shade)));
                        constexpr std::array<std::uint8_t, 8> weights{1, 2, 4, 8, 16, 32, 64, 128};
                        const auto scale = vld1_u8(weights.data());
                        const unsigned low = vaddv_u8(vand_u8(scale, vget_low_u8(range)));
                        const unsigned high = vaddv_u8(vand_u8(scale, vget_high_u8(range)));
                        bits_[row * words + x / 64] |= static_cast<std::uint64_t>((high << 8) | low)
                                                       << (x % 64);
                        col += 16;
                    }
#elif defined(__SSE2__)
                    if (last_x - x == 16) {
                        const auto input =
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(line + x));
                        const auto limit = _mm_set1_epi8(static_cast<char>(shade));
                        const auto selected = _mm_cmpeq_epi8(_mm_min_epu8(input, limit), input);
                        bits_[row * words + x / 64] |=
                                static_cast<std::uint64_t>(_mm_movemask_epi8(selected)) << (x % 64);
                        col += 16;
                    }
#endif
                    for (; col < last_x; ++col)
                        if (line[col] <= shade)
                            bits_[row * words + col / 64] |= std::uint64_t{1} << (col % 64);
                }
            }
        }
        return current.size();
    }

    // Five changed pixels in a 3x3 neighborhood survive the binary median. Two
    // such guide cells far enough apart prove the changed box exceeds its budget.
    // The sampling stride affects only how often the full scan can be skipped.
    static bool changes_exceed_span(const cv::Mat& previous, const cv::Mat& current, int contrast,
                                    int maximum_span) {
        constexpr int kProbeStride = 16;
        int left = current.cols, right = -1, top = current.rows;
        for (int y = 1; y + 1 < current.rows; y += kProbeStride) {
            const auto* prior_row = previous.ptr<uchar>(y);
            const auto* current_row = current.ptr<uchar>(y);
            for (int x = 1; x + 1 < current.cols; x += kProbeStride) {
                if (std::abs(prior_row[x] - current_row[x]) <= contrast)
                    continue;
                int changed = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const auto* prior = previous.ptr<uchar>(y + dy);
                    const auto* now = current.ptr<uchar>(y + dy);
                    for (int dx = -1; dx <= 1; ++dx)
                        changed += std::abs(prior[x + dx] - now[x + dx]) > contrast;
                }
                if (changed < 5)
                    continue;
                left = std::min(left, x);
                right = std::max(right, x);
                top = std::min(top, y);
                if (right - left >= maximum_span || y - top >= maximum_span)
                    return true;
            }
        }
        return false;
    }

    cv::Rect changed_guide_bounds(const cv::Mat& previous) {
        const int contrast = this->options_.changed_guide_luma_;
        const int max_side = this->options_.maximum_changed_guide_side_;
#if defined(__GNUC__) && defined(__x86_64__)
        if (this->guide_.cols % 32 == 0 && __builtin_cpu_supports("avx2"))
            return compact_change_bounds(previous, this->guide_, contrast, max_side,
                                         this->packed_change_);
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (this->guide_.cols % 32 == 0)
            return compact_change_bounds(previous, this->guide_, contrast, max_side,
                                         this->packed_change_);
#endif
        cv::absdiff(previous, this->guide_, this->change_);
        cv::threshold(this->change_, this->change_, contrast, 255, cv::THRESH_BINARY);
        const cv::Rect bounds = cv::boundingRect(this->change_);
        if (std::max(bounds.width, bounds.height) <= max_side)
            return bounds;
        // Independent sensor noise can join distant outliers into one frame-sized box.
        tag::median_binary3(this->change_, this->filtered_change_);
        return cv::boundingRect(this->filtered_change_);
    }

    // A matched view can localize a newly changed print. Decode the proposed
    // crop again from the current source; the old guide contributes only bounds.
    bool recover_changed_print(const cv::Mat& frame, const cv::Mat& previous) {
        if (changes_exceed_span(previous, guide_, options_.changed_guide_luma_,
                                options_.maximum_changed_guide_side_))
            return true;
        const cv::Rect bounds = this->changed_guide_bounds(previous);
        if (std::min(bounds.width, bounds.height) < 3 ||
            std::max(bounds.width, bounds.height) > options_.maximum_changed_guide_side_)
            return true;
        const auto middle = cv::Point2f(4.F * bounds.x + 2.F * bounds.width,
                                        4.F * bounds.y + 2.F * bounds.height);
        for (const auto& detection : result_)
            if (cv::pointPolygonTest(detection.corners_px_, middle, false) >= 0)
                return true;
        const cv::Rect patch = (cv::Rect(4 * bounds.x - 28, 4 * bounds.y - 28,
                                         4 * bounds.width + 56, 4 * bounds.height + 56) &
                                cv::Rect({}, frame.size()));
        cv::resize(frame(patch), zoomed_, {}, 2, 2, cv::INTER_LINEAR);
        Detections current;
        if (!crop_reader_(zoomed_, false, current))
            return false;
        for (auto& detection : current) {
            auto& quad = detection.corners_px_;
            for (auto& point : quad)
                point = (point + cv::Point2f(.5F, .5F)) * .5F - cv::Point2f(.5F, .5F) +
                        cv::Point2f(patch.tl());
            const auto distance = tag::verify_payload(frame, quad, detection.id_, 22, 8, 1);
            if (!distance)
                return false;
            detection.corrected_bits_ = *distance;
            append_one(detection);
        }
        return true;
    }

    bool noisy_matte(const cv::Mat& gray) const {
        int strong = 0;
        for (int y = 1; y <= 8; ++y) {
            const auto* row = gray.ptr<std::uint8_t>(gray.rows * y / 9);
            for (int x = 1; x <= 8; ++x) {
                const auto* pixels = row + gray.cols * x / 9;
                strong += std::abs(pixels[0] - pixels[1]) + std::abs(pixels[2] - pixels[3]) >=
                          options_.matte_noise_step_;
            }
        }
        return strong >= options_.minimum_noisy_patches_;
    }

    // Historical bounds only estimate which windows could be covered. Publish
    // detections exclusively through a current-image reader or ordinary acquisition.
    bool matte_budget_fits(const cv::Mat& frame, const std::vector<cv::Rect>& previous) {
        Detections preview;
        if (prepare_matte_windows(frame, preview))
            return true;
        if (!read_quads(frame, guide_, preview, nullptr))
            return false;
        for (const auto& bounds : previous) {
            const cv::Point2f first(bounds.tl()), last(bounds.br());
            preview.push_back({-1, {first, {last.x, first.y}, last, {first.x, last.y}}, 0});
        }
        return prepare_matte_windows(frame, preview);
    }
    bool prepare_matte_windows(const cv::Mat& gray, const Detections& out) {
        crop_pixels_ = 0;
        if (!matte_contours_ready_) {
            if (noisy_matte(gray)) {
                tile_guide(guide_);
            } else {
                sample_minimum_guide(gray);
                tile_guide(matte_guide_);
            }
            cv::findContours(matte_mask_, contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            matte_contours_ready_ = true;
        }
        if (contours_.size() > static_cast<std::size_t>(options_.maximum_matte_contours_))
            return false;
        windows_.clear();
        for (const auto& component : contours_) {
            const auto support = cv::boundingRect(component);
            if (std::min(support.width, support.height) < 3)
                continue;
            const cv::Rect patch(support.x * 4, support.y * 4, support.width * 4,
                                 support.height * 4);
            if (!add_window(gray, out, patch))
                return false;
        }
        return true;
    }
    void sample_minimum_guide(const cv::Mat& gray) {
        matte_guide_.create(gray.rows / 4, gray.cols / 4, CV_8UC1);
        for (int y = 0; y < matte_guide_.rows; ++y) {
            const auto* upper = gray.ptr<uchar>(4 * y + 1);
            const auto* lower = gray.ptr<uchar>(4 * y + 2);
            auto* out = matte_guide_.ptr<uchar>(y);
            int x = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (; x + 16 <= matte_guide_.cols; x += 16) {
                const auto a = vld4q_u8(upper + 4 * x);
                const auto b = vld4q_u8(lower + 4 * x);
                vst1q_u8(out + x,
                         vminq_u8(vminq_u8(a.val[1], a.val[2]), vminq_u8(b.val[1], b.val[2])));
            }
#endif
            for (; x < matte_guide_.cols; ++x)
                out[x] = std::min(
                        {upper[4 * x + 1], upper[4 * x + 2], lower[4 * x + 1], lower[4 * x + 2]});
        }
    }
    bool add_window(const cv::Mat& gray, const Detections& out, cv::Rect patch) {
        const auto center = cv::Point2f(patch.x + .5F * patch.width, patch.y + .5F * patch.height);
        const float side = static_cast<float>(std::max(patch.width, patch.height));
        if (matte_covered(center, side, out))
            return true;
        if (side > options_.maximum_crop_side_px_)
            return false;
        constexpr int margin = 14;
        patch = (patch + cv::Size(2 * margin, 2 * margin) - cv::Point(margin, margin)) &
                cv::Rect({}, gray.size());
        for (const auto& window : windows_)
            if ((window & patch).area() == patch.area())
                return true;
        if (patch.area() > options_.maximum_matte_crop_pixels_ - crop_pixels_)
            return false;
        crop_pixels_ += patch.area();
        windows_.push_back(patch);
        return true;
    }
    bool read_windows(const cv::Mat& gray, Detections& out) {
        bool complete = true;
        for (const auto& patch : windows_) {
            Detections current;
            if (!crop_reader_(gray(patch), true, current)) {
                complete = false;
                continue;
            }
            float reduction = 1;
            if (current.empty() && std::max(patch.height, patch.width) <= 64) {
                cv::resize(gray(patch), zoomed_, {}, 3, 3, cv::INTER_CUBIC);
                if (!crop_reader_(zoomed_, true, current)) {
                    complete = false;
                    continue;
                }
                reduction = 3;
            }
            for (auto& detection : current) {
                auto& quad = detection.corners_px_;
                for (auto& point : quad)
                    point = (point + cv::Point2f(.5F, .5F)) * (1.F / reduction) -
                            cv::Point2f(.5F, .5F) + cv::Point2f(patch.tl());
                const auto center = .5F * (quad[0] + quad[2]);
                if (matte_covered(center, std::sqrt((quad[1] - quad[0]).dot(quad[1] - quad[0])),
                                  out))
                    continue;
                if (const auto distance =
                            tag::verify_payload(gray, quad, detection.id_, 26, 8, 0)) {
                    detection.corrected_bits_ = *distance;
                    out.push_back(detection);
                }
            }
        }
        return complete;
    }
    void tile_guide(const cv::Mat& source) {
        matte_mask_.create(source.size(), CV_8UC1);
        constexpr int tile_side = 16;
        for (int y = 0; y < source.rows; y += tile_side) {
            const int rows = std::min(tile_side, source.rows - y);
            const auto* above = source.ptr<std::uint8_t>(y + rows / 8);
            const auto* below = source.ptr<std::uint8_t>(y + rows - rows / 8 - 1);
            for (int x = 0; x < source.cols; x += tile_side) {
                const int cols = std::min(tile_side, source.cols - x);
                const int left = x + cols / 8, right = x + cols - cols / 8 - 1;
                const int cutoff =
                        tile_cutoff(above, below, left, right, this->options_.matte_shade_margin_);
                for (int row = y; row < y + rows; ++row) {
                    const auto* src = source.ptr<std::uint8_t>(row) + x;
                    auto* dst = matte_mask_.ptr<std::uint8_t>(row) + x;
                    for (int col = 0; col < cols; ++col)
                        dst[col] = static_cast<std::uint8_t>(src[col] <= cutoff ? 255 : 0);
                }
            }
        }
    }
    static bool matte_covered(cv::Point2f current, float side, const Detections& out) {
        for (const auto& detection : out) {
            const auto& quad = detection.corners_px_;
            const auto d = current - .5F * (quad[0] + quad[2]);
            const auto span = quad[1] - quad[0];
            if (d.dot(d) < .12F * std::max(side * side, span.dot(span)))
                return true;
        }
        return false;
    }
    bool read_enlarged(const cv::Mat& frame, const cv::Rect& crop, int scale, int interpolation,
                       bool matte) {
        cv::resize(frame(crop), zoomed_, {}, scale, scale, interpolation);
        Detections enlarged;
        if (!crop_reader_(zoomed_, matte, enlarged))
            return false;
        for (auto& detection : enlarged) {
            auto& quad = detection.corners_px_;
            for (auto& point : quad)
                point = (point + cv::Point2f(.5F, .5F)) / float(scale) - cv::Point2f(.5F, .5F) +
                        cv::Point2f(crop.tl());
            if (const auto distance = tag::verify_payload(frame, quad, detection.id_, 22, 8, 1)) {
                detection.corrected_bits_ = *distance;
                append_one(detection);
            }
        }
        return true;
    }
    bool read_novel_region(const cv::Mat& frame, const cv::Rect& ink) {
        constexpr int kScale = 4;
        constexpr int kPaddingPx = 40;
        constexpr int kZoom = 3;
        const cv::Rect crop = cv::Rect(kScale * ink.x - kPaddingPx, kScale * ink.y - kPaddingPx,
                                       kScale * ink.width + 2 * kPaddingPx,
                                       kScale * ink.height + 2 * kPaddingPx) &
                              cv::Rect({}, frame.size());
        if (crop.area() > options_.maximum_novel_zoom_pixels_ / (kZoom * kZoom))
            return false;
        native_crop(frame, crop);
        noisy_crop(frame, crop);
        // A native-scale read can find a large print beside a separate small entrant.
        // Verify the enlarged crop even when native acquisition already decoded a word.
        if (!read_enlarged(frame, crop, kZoom, cv::INTER_CUBIC, true))
            return false;
        if (std::max(ink.width, ink.height) > options_.unresolved_small_side_guide_px_)
            return true;
        // A compact fragment outside a known print still needs ordinary acquisition.
        return std::any_of(result_.begin(), result_.end(), [&](const auto& detection) {
            const auto& quad = detection.corners_px_;
            const auto middle = (quad[0] + quad[2]) * .5F;
            return ink.contains(cv::Point(static_cast<int>(middle.x / kScale),
                                          static_cast<int>(middle.y / kScale)));
        });
    }

    bool novel_ink_exceeds_limit(const cv::Mat& guide, const Detections& decoded,
                                 cv::Rect& unexplained) const {
        if (guide.empty() || guide.cols < 5 || guide.rows < 5)
            return true;
        const int contrast = options_.novel_contrast_;
        std::vector<cv::Rect> explained;
        for (const auto& detection : decoded) {
            const auto b = cv::boundingRect(detection.corners_px_);
            explained.emplace_back(b.x / 4 - 2, b.y / 4 - 2, (b.width + 3) / 4 + 5,
                                   (b.height + 3) / 4 + 5);
        }
        const auto extends_beyond_limit = [&](int x, int y) {
            const cv::Point cell{x, y};
            // Contrast compares guide cells two steps apart. Include their native
            // support, but keep neighboring ink outside the oriented print visible.
            const cv::Point2f pixel{4.F * x + 1.5F, 4.F * y + 1.5F};
            for (std::size_t i = 0; i < explained.size(); ++i)
                if (explained[i].contains(cell) &&
                    cv::pointPolygonTest(decoded[i].corners_px_, pixel, true) >= -11.)
                    return false;
            unexplained |= cv::Rect(x, y, 1, 1);
            return std::max(unexplained.width, unexplained.height) >
                   options_.maximum_novel_guide_side_;
        };
        // A partial mark can occupy only the first or last two guide cells.
        // Use one-sided support where a two-cell contrast probe meets the image edge.
        const auto edge_exceeds_limit = [&](int x, int y) {
            const auto* row = guide.ptr<uchar>(y);
            const auto h = std::minmax(
                    {row[x], row[std::max(0, x - 2)], row[std::min(x + 2, guide.cols - 1)]});
            const auto v = std::minmax({row[x], guide.ptr<uchar>(std::max(0, y - 2))[x],
                                        guide.ptr<uchar>(std::min(y + 2, guide.rows - 1))[x]});
            return std::min(h.second - h.first, v.second - v.first) >= contrast &&
                   extends_beyond_limit(x, y);
        };
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < guide.cols; ++x)
                if (edge_exceeds_limit(x, y) || edge_exceeds_limit(x, guide.rows - 1 - y))
                    return true;
        for (int y = 2; y + 2 < guide.rows; ++y)
            for (int x = 0; x < 2; ++x)
                if (edge_exceeds_limit(x, y) || edge_exceeds_limit(guide.cols - 1 - x, y))
                    return true;
        for (int y = 2; y + 2 < guide.rows; ++y) {
            const auto* center = guide.ptr<uchar>(y);
            const auto* up = guide.ptr<uchar>(y - 2);
            const auto* down = guide.ptr<uchar>(y + 2);
            int x = 2;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (; x + 18 <= guide.cols; x += 16) {
                const auto c = vld1q_u8(center + x), l = vld1q_u8(center + x - 2),
                           r = vld1q_u8(center + x + 2), u = vld1q_u8(up + x),
                           d = vld1q_u8(down + x);
                const auto hspan =
                        vsubq_u8(vmaxq_u8(c, vmaxq_u8(l, r)), vminq_u8(c, vminq_u8(l, r)));
                const auto vspan =
                        vsubq_u8(vmaxq_u8(c, vmaxq_u8(u, d)), vminq_u8(c, vminq_u8(u, d)));
                const auto mask =
                        vcgeq_u8(vminq_u8(hspan, vspan), vdupq_n_u8(static_cast<uchar>(contrast)));
                if (!vmaxvq_u8(mask))
                    continue;
                if (explained.empty() && options_.maximum_novel_guide_side_ == 0)
                    return true;
                std::array<uchar, 16> pixels;
                vst1q_u8(pixels.data(), mask);
                for (int k = 0; k < 16; ++k)
                    if (pixels[k] && extends_beyond_limit(x + k, y))
                        return true;
            }
#elif defined(__SSE2__)
            const auto cutoff = _mm_set1_epi8(static_cast<char>(contrast - 1));
            for (; x + 18 <= guide.cols; x += 16) {
                const auto load = [](const uchar* p) {
                    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                };
                const auto c = load(center + x);
                const auto span = [c](__m128i a, __m128i b) {
                    return _mm_sub_epi8(_mm_max_epu8(c, _mm_max_epu8(a, b)),
                                        _mm_min_epu8(c, _mm_min_epu8(a, b)));
                };
                const auto h = span(load(center + x - 2), load(center + x + 2));
                const auto v = span(load(up + x), load(down + x));
                const auto excess = _mm_subs_epu8(_mm_min_epu8(h, v), cutoff);
                unsigned mask = 0xffffU ^ static_cast<unsigned>(_mm_movemask_epi8(
                                                  _mm_cmpeq_epi8(excess, _mm_setzero_si128())));
                while (mask != 0) {
                    if (extends_beyond_limit(x + __builtin_ctz(mask), y))
                        return true;
                    mask &= mask - 1;
                }
            }
#endif
            for (; x + 2 < guide.cols; ++x) {
                const auto h = std::minmax({center[x], center[x - 2], center[x + 2]});
                const auto v = std::minmax({center[x], up[x], down[x]});
                if (std::min(h.second - h.first, v.second - v.first) >= contrast &&
                    extends_beyond_limit(x, y))
                    return true;
            }
        }
        return false;
    }

    static cv::Vec3i inspect_luma(const cv::Mat& gray) {
        std::array<int, 16> samples;
        std::size_t i = 0;
        for (int sy = 1; sy <= 4; ++sy)
            for (int sx = 1; sx <= 4; ++sx) {
                const int top = sy * gray.rows / 5, left = sx * gray.cols / 5;
                const auto* row = gray.ptr<uchar>(top);
                samples[i++] = (row[left] + row[std::min(left + 1, gray.cols - 1)]) / 2;
            }
        std::sort(samples.begin(), samples.end());
        return {samples[2], samples[8], samples[13]};
    }
    static bool recognized_matte(const cv::Mat& guide) {
        std::array<uchar, 16> samples;
        std::size_t i = 0;
        for (int sy = 1; sy <= 4; ++sy)
            for (int sx = 1; sx <= 4; ++sx)
                samples[i++] = guide.ptr<uchar>(sy * guide.rows / 5)[sx * guide.cols / 5];
        std::sort(samples.begin(), samples.end());
        return samples[13] - samples[2] <= 25 && samples[2] >= 136 && samples[13] <= 228;
    }
    bool unexplained_ink(const cv::Mat& guide, std::vector<cv::Rect>& candidates) {
        if (guide.cols < 24 || guide.rows < 24)
            return true;
        std::array<uchar, 64> luma;
        std::size_t i = 0;
        for (int sy = 1; sy <= 8; ++sy)
            for (int sx = 1; sx <= 8; ++sx)
                luma[i++] = guide.ptr<uchar>(sy * guide.rows / 9)[sx * guide.cols / 9];
        std::sort(luma.begin(), luma.end());
        const bool narrow_bright = luma[54] - luma[8] <= 27;
        int cutoff = luma[16] - (narrow_bright ? 14 : 30);
        if (luma[54] >= 200 && narrow_bright)
            cutoff = std::min(150, cutoff);
        if (cutoff < 32)
            return true;
        cv::threshold(guide, ink_mask_, cutoff, 255, cv::THRESH_BINARY_INV);
        if (cv::countNonZero(ink_mask_) > static_cast<int>(ink_mask_.total() / 8))
            return true;
        cv::findContours(ink_mask_, ink_contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        ink_boxes_.clear();
        for (const auto& contour : ink_contours_) {
            const auto b = cv::boundingRect(contour);
            if (std::min(b.height, b.width) < 4 || std::max(b.height, b.width) > 48 ||
                3 * std::min(b.height, b.width) < std::max(b.height, b.width) ||
                cv::contourArea(contour) < .18 * b.area())
                continue;
            const cv::Rect box(b.x * 4, b.y * 4, b.width * 4, b.height * 4);
            const auto center = .5F * cv::Point2f(box.tl() + box.br());
            bool covered = false;
            for (const auto& current : result_) {
                const auto& corners = current.corners_px_;
                const auto d = center - .5F * (corners[0] + corners[2]);
                const auto side = corners[0] - corners[1];
                covered |= d.dot(d) < .10F * side.dot(side);
            }
            if (!covered)
                ink_boxes_.push_back(box);
        }
        std::stable_sort(ink_boxes_.begin(), ink_boxes_.end(),
                         [](const auto& a, const auto& b) { return a.area() > b.area(); });
        for (const auto& b : ink_boxes_) {
            if (candidates.size() >= static_cast<std::size_t>(options_.maximum_bright_crops_))
                return false;
            candidates.push_back(b);
        }
        return true;
    }
    static int sampled_span(const cv::Mat& gray, const cv::Rect& b) {
        const auto box = b & cv::Rect({}, gray.size());
        if (box.width < 8 || box.height < 8)
            return 0;
        std::array<uchar, 36> values;
        std::size_t i = 0;
        for (int y = 1; y <= 6; ++y) {
            const auto* row = gray.ptr<uchar>(box.y + y * box.height / 7);
            for (int x = 1; x <= 6; ++x)
                values[i++] = row[box.x + x * box.width / 7];
        }
        std::sort(values.begin(), values.end());
        return values[32] - values[3];
    }
    bool recover_supported_words(const cv::Mat& frame, const cv::Mat& guide,
                                 const std::vector<cv::Rect>& ordinary_boxes, bool bright,
                                 int& budget) {
        const auto center = [](const cv::Rect& area) {
            return .5F * cv::Point2f(area.tl() + area.br());
        };
        std::stable_sort(
                current_cues_.begin(), current_cues_.end(),
                [](const auto& a, const auto& b) { return a.bounds.area() > b.bounds.area(); });
        for (const auto& cue : current_cues_) {
            const auto& box = cue.bounds;
            if (box.width < 12 || box.height < 12 || std::max(box.width, box.height) > 220)
                continue;
            if (box.x < 10 || box.y < 10 || box.br().x + 10 > frame.cols ||
                box.br().y + 10 > frame.rows)
                continue;
            if (bright &&
                std::any_of(ordinary_boxes.begin(), ordinary_boxes.end(), [&](const auto& crop) {
                    return crop.contains(cv::Point(center(box)));
                }))
                continue;
            bool covered = false;
            for (const auto& current : result_) {
                const auto& corners = current.corners_px_;
                const auto q = cv::boundingRect(corners);
                const auto intersection = q & box;
                covered |= 4 * intersection.area() >= 3 * box.area();
            }
            if (covered)
                continue;
            {
                const auto evidence =
                        guide.size() == cv::Size(frame.cols / 4, frame.rows / 4)
                                ? sampled_span(guide, cv::Rect(box.x / 4, box.y / 4, box.width / 4,
                                                               box.height / 4))
                                : sampled_span(frame, box);
                if (evidence < options_.minimum_word_span_)
                    continue;
            }
            {
                auto q = cue.corners;
                if (cv::contourArea(q, true) < 0)
                    std::reverse(q.begin(), q.end());
                const auto id = tag::decode(frame, q, 25, 8, 0);
                if (id.id >= 0) {
                    auto fit = tag::ordered_detection(q, id);
                    if (tag::align_decoded_grid(frame, fit) &&
                        tag::verify_payload(frame, fit.corners_px_, id.id, 26, 8, 0)) {
                        append_one(fit);
                        continue;
                    }
                }
            }
            const auto side = std::min(box.width, box.height);
            const int margin = std::max(16, std::min(32, side / 3));
            const auto patch =
                    (box + cv::Size(2 * margin, 2 * margin) - cv::Point(margin, margin)) &
                    cv::Rect({}, frame.size());
            if (patch.area() > options_.maximum_word_crop_pixels_ - budget)
                return false;
            budget += patch.area();
            const auto before = result_.size();
            native_crop(frame, patch);
            if (result_.size() == before)
                noisy_crop(frame, patch);
        }
        // The remaining quad crops can belong to prints independent of every rim retry.
        return true;
    }

    static std::pair<int, int> native_rim(const cv::Mat& frame, const tag::Quad& q) {
        const auto center = .25F * (q[0] + q[1] + q[2] + q[3]);
        int weakest = 255, sum = 0;
        for (int j = 0; j < 4; ++j) {
            const auto d = q[(j + 1) % 4] - q[j];
            const float side = tag::length(d);
            if (side < 8)
                return {0, 0};
            cv::Point2f normal{-d.y / side, d.x / side};
            if (normal.dot(center - .5F * (q[j] + q[(j + 1) % 4])) > 0)
                normal *= -1;
            const float delta = std::clamp(side * .010F, 1.F, 3.F);
            std::array<int, 7> contrasts{};
            for (int k = 0; k < 7; ++k) {
                const auto site = q[j] + (.17F + .11F * k) * d;
                const auto outer = site + delta * normal;
                const auto inner = site - delta * normal;
                const cv::Point hi(cvRound(outer.x), cvRound(outer.y));
                const cv::Point lo(cvRound(inner.x), cvRound(inner.y));
                if (static_cast<unsigned>(hi.x) < static_cast<unsigned>(frame.cols) &&
                    static_cast<unsigned>(hi.y) < static_cast<unsigned>(frame.rows) &&
                    static_cast<unsigned>(lo.x) < static_cast<unsigned>(frame.cols) &&
                    static_cast<unsigned>(lo.y) < static_cast<unsigned>(frame.rows))
                    contrasts[k] = int(frame.ptr<uchar>(hi.y)[hi.x]) - frame.ptr<uchar>(lo.y)[lo.x];
            }
            std::sort(contrasts.begin(), contrasts.end());
            weakest = std::min(weakest, contrasts[3]);
            sum += contrasts[3];
        }
        return {weakest, sum};
    }
    void selective_edge(const cv::Mat& frame) {
        auto& out = result_;
        const int cut = options_.residual_edge_contrast_;
        for (auto& detection : out) {
            const auto& q = detection.corners_px_;
            const auto bounds = cv::boundingRect(q);
            if (bounds.area() < 900 || bounds.area() > 95000)
                continue;
            const auto near = native_rim(frame, q);
            if (near.first >= cut || sampled_span(frame, bounds) < 64)
                continue;
            auto moved = q;
            if (!tag::refine_quad(frame, moved, false, 0))
                continue;
            const auto next = native_rim(frame, moved);
            if (next.first <= near.first + 5 || next.second < near.second + 10 ||
                !tag::verify_payload(frame, moved, detection.id_, 28, 15, 0))
                continue;
            detection.corners_px_ = moved;
            detection.corrected_bits_ = 0;
        }
    }

    void noisy_crop(const cv::Mat& frame, const cv::Rect& crop) {
        const auto options = family::VideoConfig{};
        auto found = local_noisy_.find(frame(crop), options, options.read_noise_);
        const auto transfer = [&](std::vector<family::Detection>& tags) {
            for (auto& tag : tags)
                for (auto& c : tag.corners_px_)
                    c += cv::Point2f(crop.tl());
            append(tags);
        };
        transfer(found.ordinary_);
        transfer(found.outline_retries_);
    }
    void native_crop(const cv::Mat& frame, const cv::Rect& crop) {
        Detections tags;
        if (!crop_reader_(frame(crop), false, tags))
            throw std::runtime_error("native crop detection failed");
        for (auto& detection : tags) {
            for (auto& point : detection.corners_px_)
                point += cv::Point2f(crop.tl());
            if (const auto distance = tag::verify_payload(frame, detection.corners_px_,
                                                          detection.id_, 22, 8, 1)) {
                detection.corrected_bits_ = *distance;
                append_one(detection);
            }
        }
    }
    void acquire_patch(const cv::Mat& frame, const cv::Rect& area, bool use_local) {
        const int padding = 16;
        const cv::Rect crop =
                (area + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
                cv::Rect({}, frame.size());
        if (crop.empty())
            return;
        if (use_local)
            noisy_crop(frame, crop);
        native_crop(frame, crop);
    }
    static void append_to(Detections& output, const family::Detection& current) {
        const auto center = .5F * (current.corners_px_[0] + current.corners_px_[2]);
        const auto side = current.corners_px_[0] - current.corners_px_[1];
        if (std::any_of(output.begin(), output.end(), [&](const auto& detection) {
                const auto& other = detection.corners_px_;
                const auto delta = .5F * (other[0] + other[2]) - center;
                return delta.dot(delta) < .1F * side.dot(side);
            }))
            return;
        output.push_back(current);
    }
    void append_one(const family::Detection& current) { append_to(result_, current); }
    void append(const std::vector<family::Detection>& tags) {
        for (const auto& current : tags)
            append_one(current);
    }

    std::array<Reference, 4> references_;
    ReturningViewWindows region_search_;
    std::vector<cv::Rect> regions_;
    cv::Mat change_;
    cv::Mat filtered_change_;
#if (defined(__GNUC__) && defined(__x86_64__)) || (defined(__aarch64__) && defined(__ARM_NEON))
    std::vector<unsigned> packed_change_;
#endif
    CpuReturningViewSearchOptions options_;
    Detections result_;
    CropReader crop_reader_;
    tag::NoisyInk noisy_, local_noisy_;
    tag::ComponentCandidates components_;
    std::vector<std::uint64_t> bits_;
    std::vector<std::vector<cv::Point>> quads_, contours_, ink_contours_;
    std::vector<cv::Rect> windows_, ink_boxes_, bounds_;
    std::vector<tag::NoisyInk::UnreadRim> current_cues_;
    cv::Mat guide_, matte_guide_, matte_mask_, zoomed_, ink_mask_;
    int crop_pixels_ = 0;
    bool matte_contours_ready_ = false;
};
ReturningViewGuide::ReturningViewGuide(const CpuReturningViewSearchOptions& options,
                                       CropReader reader)
    : impl_(std::make_unique<Impl>(options, std::move(reader))) {}
ReturningViewGuide::~ReturningViewGuide() = default;
void ReturningViewGuide::reset() noexcept {
    impl_->result_ = {};
    for (auto& reference : impl_->references_)
        reference = {};
}
bool ReturningViewGuide::supports(const cv::Mat& image) const noexcept {
    return impl_->supports(image);
}
bool ReturningViewGuide::detect(const cv::Mat& image, bool first_view, Detections& result, int slot,
                                std::uint64_t generation) {
    impl_->result_ = {};
    try {
        if (!impl_->acquire(image, first_view, slot, generation))
            return false;
    } catch (const cv::Exception&) {
        return false;
    } catch (const std::runtime_error&) {
        return false;
    }
    result = std::move(impl_->result_);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
