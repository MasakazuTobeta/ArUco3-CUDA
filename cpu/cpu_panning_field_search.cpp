// SPDX-License-Identifier: Apache-2.0
#include "cpu_panning_field_search.hpp"
#include "cpu_gray_bits.hpp"

#include <algorithm>
#include <array>
#include <limits>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
CpuPanningFieldSearch::CpuPanningFieldSearch(const CpuPanningFieldOptions& options)
    : options_(options) {
    if (options.maximum_shift_px_ < 1 || options.maximum_shift_px_ > 32 ||
        options.minimum_gradient_ < 1 || options.minimum_gradient_ > 255 ||
        options.minimum_agreement_percent_ < 50 || options.minimum_agreement_percent_ > 100 ||
        options.minimum_gain_percent_ < 1 || options.minimum_gain_percent_ > 100 ||
        options.minimum_anchors_ < 4 || options.minimum_anchors_ > 120)
        throw std::invalid_argument("invalid small-frame pan search settings");
}
void CpuPanningFieldSearch::reset() noexcept {
    anchors_.clear();
    size_ = {};
    shift_ = {};
    if (following_)
        detector_->reset();
    following_ = false;
}
void CpuPanningFieldSearch::sample(const cv::Mat& gray) {
    anchors_.clear();
    const int margin = std::max(3, options_.maximum_shift_px_);
    for (int y = margin; y < gray.rows - margin; y += std::max(6, gray.rows / 10)) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* lower = gray.ptr<std::uint8_t>(y + 3);
        for (int x = margin; x < gray.cols - margin; x += std::max(6, gray.cols / 12)) {
            if (std::max(std::abs(row[x + 3] - row[x]), std::abs(lower[x] - row[x])) >=
                options_.minimum_gradient_)
                anchors_.push_back({{x, y}, row[x]});
        }
    }
    size_ = gray.size();
}
int CpuPanningFieldSearch::agreement(const cv::Mat& gray, cv::Point offset,
                                     int maximum_misses) const {
    int misses = 0;
    for (const auto& anchor : anchors_) {
        const auto pos = anchor.point + offset;
        if (gray.ptr<std::uint8_t>(pos.y)[pos.x] != anchor.value && ++misses > maximum_misses)
            return 0;
    }
    return static_cast<int>(anchors_.size()) - misses;
}
bool CpuPanningFieldSearch::translated(const cv::Mat& gray) {
    const int count = static_cast<int>(anchors_.size());
    if (size_ != gray.size() || count < options_.minimum_anchors_)
        return false;
    const int need = (options_.minimum_agreement_percent_ * count + 99) / 100;
    const int gain = (options_.minimum_gain_percent_ * count + 99) / 100;
    const int radius = options_.maximum_shift_px_;
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__SSE2__)
    if (radius >= 8 && radius <= 15 && count <= std::numeric_limits<std::uint8_t>::max()) {
        const auto stride = static_cast<std::ptrdiff_t>(gray.step[0]);
        std::array<const std::uint8_t*, 255> zero_shift;
        int at_rest = 0;
        for (int i = 0; i < count; ++i) {
            const auto& anchor = anchors_[i];
            auto* pixel = gray.ptr<std::uint8_t>(anchor.point.y) + anchor.point.x;
            zero_shift[i] = pixel;
            at_rest += *pixel == anchor.value;
        }
        if (at_rest + gain > count)
            return false;
        const int threshold = std::max(need, at_rest + gain);
        const int maximum_misses = count - threshold;
        const auto matches = [&](cv::Point delta) {
            if (delta == cv::Point() || std::max(std::abs(delta.x), std::abs(delta.y)) > radius)
                return false;
            const auto shift = delta.y * stride + delta.x;
            int misses = 0;
            for (int i = 0; i < count; ++i)
                if (zero_shift[i][shift] != anchors_[i].value && ++misses > maximum_misses)
                    return false;
            shift_ = delta;
            return true;
        };
        if (matches(shift_))
            return true;

        // The two sixteen-pixel rows overlap. Their least significant bits
        // refer to horizontal shifts -radius and radius - 15 respectively.
        const int second = 2 * radius - 15;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        const auto hard_cap = vdupq_n_u8(maximum_misses + 1);
        const auto zero = vdupq_n_u8(0);
        const GrayComparisonBits bit_pack;
#else
        const auto zero = _mm_setzero_si128();
        const auto ones = _mm_cmpeq_epi8(zero, zero);
        const auto ceiling = _mm_set1_epi8(static_cast<char>(maximum_misses));
        const auto eligibility = [&](const __m128i& misses) {
            return _mm_cmpeq_epi8(_mm_subs_epu8(misses, ceiling), zero);
        };
#endif
        const auto all_matches = [&](int dy) -> std::uint32_t {
            const auto row = dy * stride;
#if defined(__aarch64__) && defined(__AARCH64EL__)
            auto left = zero, right = zero;
            for (int i = 0; i < count; ++i) {
                const auto* pixel = zero_shift[i] + row;
                const auto expected = vdupq_n_u8(anchors_[i].value);
                left = vsubq_u8(left, vmvnq_u8(vceqq_u8(vld1q_u8(pixel - radius), expected)));
                right = vsubq_u8(right,
                                 vmvnq_u8(vceqq_u8(vld1q_u8(pixel + radius - 15), expected)));
                if ((i & 3U) == 3U && vminvq_u8(vminq_u8(left, right)) > maximum_misses)
                    return 0;
            }
            const auto packed =
                    bit_pack.pack(vcltq_u8(left, hard_cap), vcltq_u8(right, hard_cap), zero, zero);
#else
            auto left = zero, right = zero;
            for (int i = 0; i < count; ++i) {
                const auto* pixel = zero_shift[i] + row;
                const auto expected = _mm_set1_epi8(static_cast<char>(anchors_[i].value));
                const auto mismatch = [&](int dx) {
                    const auto bytes =
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel + dx));
                    return _mm_xor_si128(_mm_cmpeq_epi8(bytes, expected), ones);
                };
                left = _mm_sub_epi8(left, mismatch(-radius));
                right = _mm_sub_epi8(right, mismatch(radius - 15));
                if ((i & 3U) == 3U &&
                    _mm_movemask_epi8(eligibility(_mm_min_epu8(left, right))) == 0)
                    return 0;
            }
            const auto packed =
                    static_cast<std::uint32_t>(_mm_movemask_epi8(eligibility(left))) |
                    (static_cast<std::uint32_t>(_mm_movemask_epi8(eligibility(right))) << 16);
#endif
            return static_cast<std::uint32_t>(packed & 65535U) |
                   (static_cast<std::uint32_t>(packed >> 16) << second);
        };
        const auto has_shift = [radius](std::uint32_t mask, int dx) {
            return (mask & (std::uint32_t{1} << (radius + dx))) != 0;
        };
        // Preserve the previous-shift and axis priority. Keep the diagonal
        // rows from the axis search so a failed pan scans each row only once.
        const auto horizontal = all_matches(0);
        std::array<std::uint32_t, 31> accepted{};
        for (int step = 1; step <= radius; ++step) {
            for (const int dx : {step, -step})
                if (has_shift(horizontal, dx)) {
                    shift_ = {dx, 0};
                    return true;
                }
            for (const int dy : {step, -step}) {
                auto& row = accepted[radius + dy];
                row = all_matches(dy);
                if (has_shift(row, 0)) {
                    shift_ = {0, dy};
                    return true;
                }
            }
        }
        for (int dy = -radius; dy <= radius; ++dy) {
            if (dy == 0)
                continue;
            const auto row = accepted[radius + dy];
            if (row == 0)
                continue;
            for (int dx = -radius; dx <= radius; ++dx)
                if (dx != 0 && has_shift(row, dx)) {
                    shift_ = {dx, dy};
                    return true;
                }
        }
        return false;
    }
#endif
    const int at_rest = agreement(gray, {}, count);
    if (at_rest + gain > count)
        return false;
    const int threshold = std::max(need, at_rest + gain);
    const auto matches = [&](cv::Point delta) {
        if (delta == cv::Point() || std::max(std::abs(delta.x), std::abs(delta.y)) > radius)
            return false;
        if (agreement(gray, delta, count - threshold) < threshold)
            return false;
        shift_ = delta;
        return true;
    };
    if (matches(shift_))
        return true;
    for (int step = 1; step <= radius; ++step)
        if (matches({step, 0}) || matches({-step, 0}) || matches({0, step}) || matches({0, -step}))
            return true;
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx)
            if (dx != 0 && dy != 0 && matches({dx, dy}))
                return true;
    return false;
}
bool CpuPanningFieldSearch::detect(const cv::Mat& gray, CpuVideoResult& value) {
    const bool pan = translated(gray);
    sample(gray);
    if (!pan) {
        shift_ = {};
        if (following_)
            detector_->reset();
        following_ = false;
        return false;
    }
    if (!detector_) {
        apriltag_small_cpu::VideoConfig native;
        native.noisy_reference_.reset();
        native.gradient_reference_.reset();
        native.compact_prints_.reset();
        native.camera_prints_.reset();
        native.returning_views_.reset();
        native.locked_wide_.reset();
        native.repeated_field_.reset();
        native.refine_repeated_or_boundary_ = false;
        native.large_tag_refinement_.board_scanline_spacing_px_ = 0;
        detector_ = std::make_unique<apriltag_small_cpu::VideoDetector>(native);
    }
    const auto tags = detector_->detect(gray);
    following_ = true;
    CpuVideoResult result;
    // The family backend exposes detections only, so report the full-frame request.
    result.full_frame_ = true;
    result.detections_.ids_.reserve(tags.size());
    result.detections_.corners_.reserve(tags.size());
    for (const auto& tag : tags) {
        result.detections_.ids_.push_back(tag.id_);
        result.detections_.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    result.detections_.candidate_count_ = tags.size();
    value = std::move(result);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
