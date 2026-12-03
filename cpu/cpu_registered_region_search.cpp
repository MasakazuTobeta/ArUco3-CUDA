// SPDX-License-Identifier: Apache-2.0
#include "cpu_registered_region_search.hpp"

#include <opencv2/imgproc.hpp>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#include "cpu_exposure_bracket.hpp"
#include "cpu_registered_print.hpp"
#include "cubic_patch.hpp"
#include "grid_alignment.hpp"
#include "small_tag_refinement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
namespace {
const std::array<cv::Point, 8> confirmation_offsets = {
        cv::Point(-2, 2), cv::Point(2, -3), cv::Point(-3, -2), cv::Point(3, 3),
        cv::Point(-3, 0), cv::Point(0, 3),  cv::Point(0, -3),  cv::Point(3, 0)};
// For a translated image select a sampling phase that lands exactly on
// the stored reference grid. No native-resolution frame is retained.
void sample_guide(const cv::Mat& image, cv::Point phase, int step, cv::Mat& storage,
                  cv::Mat& output) {
    const int width = image.cols - phase.x;
    const int rows = (image.rows - phase.y + step - 1) / step;
    const int cols = (width + step - 1) / step;
    if (rows == 0 || cols == 0) {
        output.release();
        return;
    }
    // Keep the owned allocation across changes in image dimensions. The
    // logical guide uses a tight shape over its initialized prefix.
    if (storage.cols < rows * cols)
        storage.create(1, rows * cols, CV_8U);
    output = storage.colRange(0, rows * cols).reshape(1, rows);
    for (int y = 0; y < output.rows; ++y) {
        const auto* row = image.ptr<uchar>(phase.y + step * y) + phase.x;
        auto* dst = output.ptr<uchar>(y);
        int x = 0;
        if (step == 4) {
            for (; 4 * x + 64 <= width; x += 16) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                const auto* p = row + 4 * x;
                const auto a = vuzp1q_u8(vld1q_u8(p), vld1q_u8(p + 16));
                const auto b = vuzp1q_u8(vld1q_u8(p + 32), vld1q_u8(p + 48));
                vst1q_u8(dst + x, vuzp1q_u8(a, b));
#elif defined(__SSE2__)
                const auto first_byte = [&](int pos) {
                    return _mm_and_si128(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 4 * x + pos)),
                            _mm_set1_epi32(255));
                };
                const auto a = _mm_packs_epi32(first_byte(0), first_byte(16));
                const auto b = _mm_packs_epi32(first_byte(32), first_byte(48));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi16(a, b));
#else
                for (int i = 0; i < 16; ++i)
                    dst[x + i] = row[4 * (x + i)];
#endif
            }
        }
        for (; x < output.cols; ++x)
            dst[x] = row[step * x];
    }
}
cv::Rect padded(cv::Rect region, cv::Size size, int minimum, int maximum) {
    const int padding = std::clamp(std::max(region.width, region.height) / 2, minimum, maximum);
    return (region + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
           cv::Rect({}, size);
}
void detect_crop(CpuDetector& detector, const cv::Mat& crop, CpuResult& result, CpuResult& totals) {
    std::string error;
    if (detector.detect(crop, &result, &error) != Status::kOk)
        throw std::runtime_error(error);
    totals.candidate_count_ += result.candidate_count_;
    totals.rejected_count_ += result.rejected_count_;
}
}  // namespace

CpuRegisteredRegionSearch::CpuRegisteredRegionSearch(const CpuRegisteredRegionOptions& options)
    : options_(options) {
    if (!(options.empty_reference_maximum_changed_fraction_ > 0 &&
          options.empty_reference_maximum_changed_fraction_ <= 1) ||
        !(options.empty_reference_confirmation_score_ > 0 &&
          options.empty_reference_confirmation_score_ <= 64) ||
        options.empty_reference_padding_limit_px_ < 0 ||
        options.empty_reference_padding_limit_px_ > 2048 ||
        options.empty_reference_normalization_area_ < 0 ||
        options.maximum_reacquisition_side_px_ < 0 || options.guide_stride_px_ < 1 ||
        options.guide_stride_px_ > 16 || options.search_radius_px_ < 1 ||
        options.search_radius_px_ > 16 || options.maximum_shift_px_ < options.search_radius_px_ ||
        options.maximum_shift_px_ > 64 || options.anchor_interval_ < 1 ||
        options.anchor_interval_ > 1024 || options.minimum_textured_samples_ < 1 ||
        options.minimum_textured_samples_ > 368 || options.minimum_local_change_ < 0 ||
        options.minimum_local_change_ > 510 || options.maximum_mean_registration_error_ < 0 ||
        options.maximum_mean_registration_error_ > 15 ||
        !(options.minimum_motion_support_ >= 0 && options.minimum_motion_support_ <= 1) ||
        options.residual_threshold_ < 1 || options.residual_threshold_ > 255 ||
        !(options.maximum_changed_fraction_ > 0 && options.maximum_changed_fraction_ <= 1) ||
        options.maximum_regions_ < 1 || options.maximum_regions_ > 1024 ||
        options.minimum_padding_px_ < 0 ||
        options.maximum_padding_px_ < options.minimum_padding_px_ ||
        options.maximum_padding_px_ > 2048 || options.local_normalization_area_ < 0 ||
        options.upsample_area_ < 0)
        throw std::invalid_argument("invalid registered region search settings");
    DetectorConfig config;
    CpuOptions scan;
    configure_exposure_bracket(config, scan);
    scan.exposure_bracket_->sample_strides_px_ = {2, 2, 2};
    std::string error;
    if (exposure_.initialize("DICT_APRILTAG_36h11", config, &error, scan) != Status::kOk)
        throw std::invalid_argument(error);
    config = {};
    config.min_side_length_canonical_img_px_ = 8;
    config.min_marker_length_ratio_original_img_ = 0;
    config.min_distance_to_border_px_ = 0;
    scan = {};
    scan.decode_at_source_resolution_ = true;
    scan.decoded_grid_radius_px_ = 3;
    if (contours_.initialize("DICT_APRILTAG_36h11", config, &error, scan) != Status::kOk)
        throw std::invalid_argument(error);
}

void CpuRegisteredRegionSearch::reset() noexcept {
    reference_.release();
    anchor_size_ = {};
    tracks_.clear();
    previous_prints_.clear();
    empty_reference_mode_ = false;
    anchor_verified_empty_ = false;
    offset_ = velocity_ = {};
    age_ = 0;
}
void CpuRegisteredRegionSearch::anchor(const cv::Mat& image) {
    sample_guide(image, {}, options_.guide_stride_px_, reference_storage_, reference_);
    anchor_size_ = image.size();
    anchor_verified_empty_ = false;
    anchor_samples_ = samples_;
    if (empty_reference_mode_ || options_.use_large_empty_reference_) {
        anchor_neighborhoods_.resize(sample_points_.size());
        for (std::size_t i = 0; i < sample_points_.size(); ++i) {
            for (std::size_t j = 0; j < confirmation_offsets.size(); ++j) {
                const auto p = sample_points_[i] + confirmation_offsets[j];
                anchor_neighborhoods_[i][j] = image.ptr<uchar>(p.y)[p.x];
            }
        }
    }
    anchor_validation_.clear();
    for (const auto p : sample_points_)
        anchor_validation_.push_back(image.ptr<uchar>(p.y + 3)[p.x + 3]);
    offset_ = velocity_ = {};
    age_ = 0;
}
bool CpuRegisteredRegionSearch::collect_samples(const cv::Mat& image) {
    const int margin = options_.maximum_shift_px_ + 3;
    if (image.cols <= 2 * margin || image.rows <= 2 * margin)
        return false;
    sample_points_.clear();
    samples_.clear();
    int textured = 0;
    const int dx = std::max(12, image.cols / 23), dy = std::max(12, image.rows / 16);
    for (int y = margin, j = 0; y < image.rows - margin; y += dy, ++j) {
        const auto* row = image.ptr<uchar>(y);
        const auto* below = image.ptr<uchar>(y + 3);
        // Stagger columns to avoid sampling only one phase of a regular texture.
        for (int x = margin + (j * 73) % dx; x < image.cols - margin; x += dx) {
            textured += std::abs(row[x] - row[x + 3]) + std::abs(row[x] - below[x]) >
                        options_.minimum_local_change_;
            sample_points_.emplace_back(x, y);
            samples_.push_back(row[x]);
        }
    }
    return textured >= options_.minimum_textured_samples_;
}
bool CpuRegisteredRegionSearch::register_samples(const cv::Mat& image, cv::Point& offset) const {
    constexpr int clipped_error = 16;
    const int count = static_cast<int>(sample_points_.size());
    const auto cost = [&](cv::Point trial, int bound) {
        if (std::abs(trial.x) > options_.maximum_shift_px_ ||
            std::abs(trial.y) > options_.maximum_shift_px_)
            return clipped_error * count + 1;
        int sum = 0;
        for (std::size_t i = 0; i < sample_points_.size() && sum < bound; ++i) {
            const auto p = sample_points_[i] - trial;
            sum += std::min(clipped_error,
                            std::abs(anchor_samples_[i] - image.ptr<uchar>(p.y)[p.x]));
        }
        return sum;
    };
    const auto prediction = offset_ + velocity_;
    const bool may_prefer_prediction =
            empty_reference_mode_ && options_.use_large_empty_reference_ &&
            image.total() >= options_.minimum_frame_pixels_ && prediction != cv::Point() &&
            std::abs(prediction.x) <= options_.maximum_shift_px_ &&
            std::abs(prediction.y) <= options_.maximum_shift_px_;
    const int minimum_mean_cost = options_.maximum_mean_registration_error_ * count;
    // Outside the large-frame prediction comparison, a losing hypothesis
    // whose partial cost exceeds the admissible score cannot affect the result.
    const int bound = may_prefer_prediction ? clipped_error * count + 1
                                            : std::max(minimum_mean_cost, count / 8) + 1;
    offset = prediction;
    int best = cost(offset, bound);
    if (best > count / 8) {
        const int radius = options_.search_radius_px_;
        const auto consider = [&](cv::Point trial, int candidate) {
            if (candidate < best) {
                best = candidate;
                offset = trial;
            }
        };
        for (int y = -radius; y <= radius; ++y) {
            const int shifted_row = offset_.y + y;
            if (std::abs(shifted_row) > options_.maximum_shift_px_)
                continue;
            int x = std::max(-radius, -options_.maximum_shift_px_ - offset_.x);
            const int last = std::min(radius, options_.maximum_shift_px_ - offset_.x);
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (count <= std::numeric_limits<std::uint16_t>::max() / clipped_error) {
                const auto maximum = vdup_n_u8(clipped_error);
                for (; x + 7 <= last; x += 8) {
                    uint16x8_t totals = vdupq_n_u16(0);
                    const int rightmost = offset_.x + x + 7;
                    for (std::size_t i = 0; i < sample_points_.size(); ++i) {
                        const auto p = sample_points_[i];
                        const auto* row = image.ptr<uchar>(p.y - shifted_row);
                        const auto pixels = vld1_u8(row + p.x - rightmost);
                        const auto errors = vabd_u8(pixels, vdup_n_u8(anchor_samples_[i]));
                        totals = vaddw_u8(totals, vmin_u8(errors, maximum));
                    }
                    std::array<std::uint16_t, 8> scored{};
                    vst1q_u16(scored.data(), totals);
                    // Pixels run left to right, while x shifts increase right to left.
                    for (int j = 0; j < 8; ++j)
                        consider({offset_.x + x + j, shifted_row}, scored[7 - j]);
                }
            }
#elif defined(__SSE2__)
            if (count <= std::numeric_limits<std::uint16_t>::max() / clipped_error) {
                const auto maximum = _mm_set1_epi8(clipped_error);
                const auto zero = _mm_setzero_si128();
                for (; x + 7 <= last; x += 8) {
                    auto totals = zero;
                    const int rightmost = offset_.x + x + 7;
                    for (std::size_t i = 0; i < sample_points_.size(); ++i) {
                        const auto p = sample_points_[i];
                        const auto* row = image.ptr<uchar>(p.y - shifted_row);
                        const auto pixels = _mm_loadl_epi64(
                                reinterpret_cast<const __m128i*>(row + p.x - rightmost));
                        const auto anchor = _mm_set1_epi8(static_cast<char>(anchor_samples_[i]));
                        const auto errors = _mm_or_si128(_mm_subs_epu8(pixels, anchor),
                                                         _mm_subs_epu8(anchor, pixels));
                        totals = _mm_add_epi16(
                                totals, _mm_unpacklo_epi8(_mm_min_epu8(errors, maximum), zero));
                    }
                    std::array<std::uint16_t, 8> scored{};
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(scored.data()), totals);
                    for (int j = 0; j < 8; ++j)
                        consider({offset_.x + x + j, shifted_row}, scored[7 - j]);
                }
            }
#endif
            for (; x <= last; ++x) {
                const cv::Point trial(offset_.x + x, shifted_row);
                consider(trial, cost(trial, std::min(best, bound)));
            }
        }
    }
    // Compare the predicted velocity and the fitted shift on independent samples.
    if (may_prefer_prediction && prediction != offset) {
        int predicted_cost = 0, fitted_cost = 0;
        for (std::size_t i = 0; i < sample_points_.size(); ++i) {
            for (std::size_t j = 0; j < confirmation_offsets.size(); ++j) {
                const auto point = sample_points_[i] + confirmation_offsets[j];
                const auto a = point - prediction, b = point - offset;
                const int anchor = anchor_neighborhoods_[i][j];
                predicted_cost +=
                        std::min(clipped_error, std::abs(anchor - image.ptr<uchar>(a.y)[a.x]));
                fitted_cost +=
                        std::min(clipped_error, std::abs(anchor - image.ptr<uchar>(b.y)[b.x]));
            }
        }
        if (predicted_cost < fitted_cost) {
            offset = prediction;
            best = cost(offset, clipped_error * count + 1);
        }
    }
    if (best > options_.maximum_mean_registration_error_ * count)
        return false;
    if (offset == cv::Point())
        return true;
    // Choosing the best of many shifts also reduces error on independent
    // sensor noise. Require spatial agreement that the motion explains pixels.
    int support = 0;
    for (std::size_t i = 0; i < sample_points_.size(); ++i) {
        // Keep the confirmation pixels separate from those used to fit the shift.
        const auto fixed = sample_points_[i] + cv::Point(3, 3);
        const auto shifted = fixed - offset;
        const int gain = std::abs(anchor_validation_[i] - image.ptr<uchar>(fixed.y)[fixed.x]) -
                         std::abs(anchor_validation_[i] - image.ptr<uchar>(shifted.y)[shifted.x]);
        support += (gain >= 2) - (gain <= -2);
    }
    // Test on disjoint pixels. A correct fit should improve the holdout
    // even when it has fewer texture edges than the fitting sample.
    if (support <= 0)
        return false;
    for (std::size_t i = 0; i < sample_points_.size(); ++i) {
        const auto p = sample_points_[i] - offset;
        const int gain = std::abs(anchor_samples_[i] - samples_[i]) -
                         std::abs(anchor_samples_[i] - image.ptr<uchar>(p.y)[p.x]);
        support += (gain >= 2) - (gain <= -2);
    }
    return support >= 2 * options_.minimum_motion_support_ * count ||
           (empty_reference_mode_ && confirm_weak_translation(image, offset));
}
bool CpuRegisteredRegionSearch::confirm_weak_translation(const cv::Mat& image,
                                                         cv::Point offset) const {
    // On weak texture most unchanged samples are uninformative. Verify a single proposed
    // shift against nearby source pixels that did not participate in the search.
    std::array<int, 4> quadrant_support{};
    int votes = 0;
    for (std::size_t i = 0; i < sample_points_.size(); ++i) {
        const auto center = sample_points_[i];
        const int quadrant = (center.x >= image.cols / 2) + 2 * (center.y >= image.rows / 2);
        for (std::size_t j = 0; j < confirmation_offsets.size(); ++j) {
            const auto fixed = center + confirmation_offsets[j], shifted = fixed - offset;
            const int anchor_value = anchor_neighborhoods_[i][j];
            const int gain = std::abs(anchor_value - image.ptr<uchar>(fixed.y)[fixed.x]) -
                             std::abs(anchor_value - image.ptr<uchar>(shifted.y)[shifted.x]);
            if (std::abs(gain) >= 2) {
                ++votes;
                quadrant_support[quadrant] += gain > 0 ? 1 : -1;
            }
        }
    }
    const int support = std::accumulate(quadrant_support.begin(), quadrant_support.end(), 0);
    return std::count_if(quadrant_support.begin(), quadrant_support.end(),
                         [](int n) { return n > 0; }) >= 3 &&
           votes > 0 &&
           support >= options_.empty_reference_confirmation_score_ * std::sqrt(double(votes));
}
bool CpuRegisteredRegionSearch::propose(const cv::Mat& image, cv::Point offset) {
    const int step = options_.guide_stride_px_;
    const auto phase_for = [step](int displacement) {
        return ((-displacement) % step + step) % step;
    };
    const cv::Point phase(phase_for(offset.x), phase_for(offset.y));
    sample_guide(image, phase, step, current_storage_, current_guide_);
    const cv::Point delta((offset.x + phase.x) / step, (offset.y + phase.y) / step);
    const cv::Rect extent({}, current_guide_.size());
    const auto overlap = extent & (cv::Rect({}, reference_.size()) - delta);
    if (overlap.empty())
        return false;
    residual_.create(current_guide_.size(), CV_8U);
    if (overlap != extent)
        residual_.setTo(0);
    cv::Mat destination = residual_(overlap);
    cv::absdiff(current_guide_(overlap), reference_(overlap + delta), destination);
    cv::threshold(destination, destination, options_.residual_threshold_, 255, cv::THRESH_BINARY);
    const double changed_fraction = empty_reference_mode_
                                            ? options_.empty_reference_maximum_changed_fraction_
                                            : options_.maximum_changed_fraction_;
    if (cv::countNonZero(residual_) > static_cast<double>(residual_.total()) * changed_fraction)
        return false;
    proposals_.clear();
    if (!empty_reference_mode_)
        proposals_ = tracks_;
    cv::dilate(residual_, grouped_, cv::Mat(), {-1, -1}, 2);
    cv::findContours(grouped_, paths_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& path : paths_) {
        const auto r = cv::boundingRect(path);
        if (r.area() < 30 || std::max(r.width, r.height) < 6)
            continue;
        const cv::Rect bounds(phase.x + r.x * step, phase.y + r.y * step, r.width * step,
                              r.height * step);
        const int maximum_padding = empty_reference_mode_
                                            ? std::min(options_.empty_reference_padding_limit_px_,
                                                       options_.maximum_padding_px_)
                                            : options_.maximum_padding_px_;
        const auto region =
                padded(bounds, image.size(),
                       std::min(options_.minimum_padding_px_, maximum_padding), maximum_padding);
        if (static_cast<std::size_t>(empty_reference_mode_ ? bounds.area() : region.area()) >
            image.total() / 5)
            return false;
        proposals_.push_back(region);
    }
    std::sort(proposals_.begin(), proposals_.end(),
              [](const auto& a, const auto& b) { return a.area() > b.area(); });
    zones_.clear();
    for (const auto& r : proposals_) {
        const auto other = std::find_if(zones_.begin(), zones_.end(), [&](const auto& z) {
            return (z & r).area() > .35 * r.area();
        });
        if (other == zones_.end()) {
            zones_.push_back(r);
            if (zones_.size() > static_cast<std::size_t>(options_.maximum_regions_))
                return false;
        } else
            *other |= r;
    }
    return true;
}
void CpuRegisteredRegionSearch::normalize_crop(const cv::Mat& crop) {
    cv::erode(crop, low_, cv::Mat(), {-1, -1}, 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::dilate(crop, high_, cv::Mat(), {-1, -1}, 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    normalized_.create(crop.size(), CV_8U);
    for (int y = 0; y < crop.rows; ++y) {
        const auto* lo = low_.ptr<uchar>(y);
        const auto* hi = high_.ptr<uchar>(y);
        const auto* src = crop.ptr<uchar>(y);
        auto* dst = normalized_.ptr<uchar>(y);
        for (int x = 0; x < crop.cols; ++x)
            dst[x] = static_cast<uchar>(255 * (src[x] - lo[x]) / (hi[x] - lo[x] + 1));
    }
}
void CpuRegisteredRegionSearch::read(const cv::Mat& image, const cv::Rect& zone, CpuResult& out) {
    const auto crop = image(zone);
    CpuResult local;
    if (empty_reference_mode_) {
        read_registered_prints(crop, local);
        out.candidate_count_ += local.candidate_count_;
        out.rejected_count_ += local.rejected_count_;
    }
    if (local.ids_.empty())
        detect_crop(exposure_, crop, local, out);
    const bool can_enlarge =
            crop.rows <= 32768 && crop.cols <= 32768 &&
            crop.total() <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4;
    int factor = 1;
    if (can_enlarge && local.ids_.empty() &&
        zone.area() < (empty_reference_mode_ ? options_.empty_reference_normalization_area_
                                             : options_.local_normalization_area_)) {
        normalize_crop(crop);
        factor = 2;
        apriltag_small_cpu::detail::enlarge_patch_cubic(normalized_, enlarged_, cubic_rows_);
        detect_crop(exposure_, enlarged_, local, out);
    }
    if (local.ids_.empty()) {
        factor = can_enlarge && zone.area() < options_.upsample_area_ ? 2 : 1;
        if (factor == 1)
            detect_crop(contours_, crop, local, out);
        else {
            apriltag_small_cpu::detail::enlarge_patch_cubic(crop, enlarged_, cubic_rows_);
            detect_crop(contours_, enlarged_, local, out);
        }
    }
    for (std::size_t i = 0; i < local.ids_.size(); ++i) {
        auto& q = local.corners_[i];
        for (auto& corner : q)
            corner = (corner + cv::Point2f(.5F, .5F)) / factor + cv::Point2f(zone.tl()) -
                     cv::Point2f(.5F, .5F);
        if (empty_reference_mode_)
            refine_registered_print(image, local.ids_[i], q);
        if (cv::norm(q[0] - q[1]) < 36) {
            apriltag_small_cpu::Detection tag{local.ids_[i], {}, 0};
            std::copy_n(q.begin(), 4, tag.corners_px_.begin());
            std::vector<apriltag_small_cpu::Detection> tags{tag};
            apriltag_small_cpu::detail::refine_small_tag_corners(image, tags, {});
            // A small projected print can have a weak outer edge even after
            // aperture refinement. The oriented internal edges constrain all four corners.
            if (empty_reference_mode_)
                apriltag_small_cpu::detail::align_decoded_grid(image, tags.front());
            std::copy_n(tags.front().corners_px_.begin(), 4, q.begin());
        }
        bool duplicate = false;
        for (std::size_t j = 0; j < out.ids_.size(); ++j)
            if (out.ids_[j] == local.ids_[i] && cv::norm(q[0] - out.corners_[j][0]) < 5) {
                duplicate = true;
                break;
            }
        if (!duplicate) {
            out.ids_.push_back(local.ids_[i]);
            out.corners_.push_back(std::move(q));
        }
    }
}
void CpuRegisteredRegionSearch::observe_empty(const cv::Mat& image) {
    if (!options_.use_large_empty_reference_ || image.total() < options_.minimum_frame_pixels_ ||
        !collect_samples(image))
        return;
    anchor(image);
    anchor_verified_empty_ = true;
}
void CpuRegisteredRegionSearch::record(const CpuResult& detections, cv::Size size) {
    tracks_.clear();
    previous_prints_.clear();
    if (reference_.empty() || anchor_size_ != size)
        return;
    if (age_ == 0)
        anchor_verified_empty_ = detections.ids_.empty();
    if (empty_reference_mode_) {
        for (const auto& corners : detections.corners_) {
            if (cv::norm(corners[0] - corners[1]) <= options_.maximum_reacquisition_side_px_)
                previous_prints_.push_back(corners);
        }
    } else {
        for (const auto& q : detections.corners_)
            tracks_.push_back(padded(cv::boundingRect(q), size, options_.minimum_padding_px_,
                                     options_.maximum_padding_px_));
    }
}
bool CpuRegisteredRegionSearch::detect(const cv::Mat& image, CpuVideoResult& out) {
    const bool smaller = image.total() < options_.minimum_frame_pixels_;
    empty_reference_mode_ =
            smaller || (options_.use_large_empty_reference_ && anchor_verified_empty_);
    if ((smaller && (options_.minimum_empty_reference_pixels_ == 0 ||
                     image.total() < options_.minimum_empty_reference_pixels_)) ||
        !collect_samples(image)) {
        reset();
        return false;
    }
    cv::Point offset;
    if (anchor_size_ != image.size() || (empty_reference_mode_ && !anchor_verified_empty_) ||
        !register_samples(image, offset)) {
        anchor(image);
        return false;
    }
    velocity_ = offset - offset_;
    offset_ = offset;
    // With no measured displacement the ordinary stationary or full-frame
    // search retains its history. Reuse the owned anchor until its refresh.
    if (offset == cv::Point()) {
        if (++age_ >= options_.anchor_interval_)
            anchor(image);
        return false;
    }
    if (!propose(image, offset)) {
        anchor(image);
        return false;
    }
    CpuVideoResult result;
    for (const auto& zone : zones_)
        read(image, zone, result.detections_);
    for (const auto& previous : previous_prints_) {
        const auto center = (previous[0] + previous[2]) * .5F;
        const bool changed = std::any_of(zones_.begin(), zones_.end(), [&](const auto& zone) {
            return zone.contains(cv::Point(center));
        });
        const auto& current = result.detections_.corners_;
        const bool located = std::any_of(current.begin(), current.end(), [&](const auto& corners) {
            return cv::norm((corners[0] + corners[2]) * .5F - center) <
                   .35 * cv::norm(previous[0] - previous[2]);
        });
        if (changed && !located)
            recover_registered_print(image, previous, result.detections_);
    }
    result.roi_count_ = zones_.size();
    if (++age_ >= options_.anchor_interval_)
        anchor(image);
    out = std::move(result);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
