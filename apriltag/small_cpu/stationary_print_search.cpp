// SPDX-License-Identifier: Apache-2.0
#include "stationary_print_search.hpp"

#include "faint_guide.hpp"
#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "tag_codebook.hpp"

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include "isolated_ink.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
constexpr int kScale = 4;
constexpr int kTileRows = 4;
constexpr int kTileCols = 6;
constexpr int kTextureStep = 3;
#if defined(__aarch64__) && defined(__AARCH64EL__)
constexpr int kPrefetchRows = 4;
#endif

cv::Rect padded(cv::Rect box, int padding, cv::Size size) {
    return (box + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
           cv::Rect({}, size);
}
bool guide_quad(const std::vector<cv::Point>& contour, cv::Point origin, double tolerance,
                Quad& quad) {
    std::vector<cv::Point> hull, polygon;
    cv::convexHull(contour, hull);
    cv::approxPolyDP(hull, polygon, tolerance * cv::arcLength(hull, true), true);
    if (polygon.size() != 4)
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    for (int i = 0; i < 4; ++i)
        quad[i] = cv::Point2f(polygon[i] + origin) * float(kScale) + cv::Point2f(1.5F, 1.5F);
    return true;
}

}  // namespace

StationaryPrintSearch::StationaryPrintSearch(const StationaryPrintConfig& config)
    : settings_(config) {
    if (config.difference_levels_ < 1 || config.difference_levels_ >= 255 ||
        config.edge_padding_cells_ < 1 || config.edge_padding_cells_ > 128 ||
        !(config.maximum_edge_search_fraction_ > 0 && config.maximum_edge_search_fraction_ <= 1) ||
        config.minimum_guide_side_px_ < 2 || config.minimum_textured_tiles_ < 1 ||
        config.minimum_textured_tiles_ > kTileRows * kTileCols ||
        config.maximum_unexplained_samples_ < 0 ||
        !(config.maximum_changed_fraction_ > 0 && config.maximum_changed_fraction_ < 1) ||
        config.native_radius_px_ < 2 || config.native_radius_px_ > 32 ||
        config.samples_per_edge_ < 12 || config.samples_per_edge_ > 300 ||
        !(config.maximum_rail_residual_ > 0 && config.maximum_rail_residual_ <= 1) ||
        !(config.bright_surround_margin_ratio_ >= 0 && config.bright_surround_margin_ratio_ <= .5F))
        throw std::invalid_argument("invalid stationary print search configuration");
}

void StationaryPrintSearch::reset() noexcept {
    base_.release();
    phase_reference_.release();
    age_ = 0;
    smooth_reference_ = false;
    sampled_region_ = {};
}

void StationaryPrintSearch::set_smooth_reference(const cv::Mat& gray,
                                                 int smooth_grid_minimum_side_px) {
    reset();
    sample_area4(gray, base_);
    smooth_reference_ = true;
    smooth_grid_minimum_side_px_ = smooth_grid_minimum_side_px;
}

bool StationaryPrintSearch::textured_background(const VideoConfig& config) const {
    int textured = 0;
    for (int ty = 0; ty < kTileRows; ++ty) {
        for (int tx = 0; tx < kTileCols; ++tx) {
            int witnesses = 0;
            const int end_y = (ty + 1) * base_.rows / kTileRows - kTextureStep;
            const int end_x = (tx + 1) * base_.cols / kTileCols - kTextureStep;
            for (int y = ty * base_.rows / kTileRows + kTextureStep; y < end_y && witnesses < 3;
                 y += kTextureStep) {
                const auto* row = base_.ptr<std::uint8_t>(y);
                const auto* above = base_.ptr<std::uint8_t>(y - kTextureStep);
                const auto* below = base_.ptr<std::uint8_t>(y + kTextureStep);
                for (int x = tx * base_.cols / kTileCols + kTextureStep; x < end_x;
                     x += kTextureStep) {
                    const int curvature = 4 * row[x] - row[x - kTextureStep] -
                                          row[x + kTextureStep] - above[x] - below[x];
                    witnesses += std::abs(curvature) > 2 * config.faint_background_difference_;
                }
            }
            textured += witnesses >= 3;
            if (textured >= settings_.minimum_textured_tiles_)
                return true;
        }
    }
    return false;
}

void StationaryPrintSearch::update(const cv::Mat& gray, bool textured, bool empty,
                                   const VideoConfig& config) {
    if (empty && textured && gray.cols % kScale == 0 && gray.rows % kScale == 0 &&
        std::min(gray.cols, gray.rows) >= 64) {
        smooth_reference_ = false;
        sample_area4(gray, base_);
        age_ = 0;
        if (!textured_background(config))
            reset();
        else if (settings_.regional_texture_search_) {
            phase_reference_.create((base_.rows + 1) / 2, (base_.cols + 1) / 2, CV_8U);
            for (int y = 0; y < phase_reference_.rows; ++y) {
                const auto* row = gray.ptr<uchar>(8 * y + 1);
                auto* dest = phase_reference_.ptr<uchar>(y);
                for (int x = 0; x < phase_reference_.cols; ++x)
                    dest[x] =
                            (row[8 * x] + row[8 * x + 1] + row[8 * x + 2] + row[8 * x + 3] + 2) / 4;
            }
        }
    } else if (!textured || age_ >= config.full_search_interval_) {
        reset();
    }
}

// Fusing the two change masks also bounds contour work to the affected guide rectangle.
cv::Rect StationaryPrintSearch::difference_masks() {
    changed_.create(base_.size(), CV_8U);
    darker_.create(base_.size(), CV_8U);
    int left = base_.cols, right = 0, top = base_.rows, bottom = 0;
    for (int y = 0; y < base_.rows; ++y) {
        const auto* reference = base_.ptr<std::uint8_t>(y);
        const auto* current = current_.ptr<std::uint8_t>(y);
        auto* changed = changed_.ptr<std::uint8_t>(y);
        auto* darker = darker_.ptr<std::uint8_t>(y);
        int start = base_.cols, end = 0, x = 0;
#if CV_SIMD128
        const auto threshold =
                cv::v_setall_u8(static_cast<std::uint8_t>(settings_.difference_levels_));
        for (; x + 16 <= base_.cols; x += 16) {
            const auto r = cv::v_load(reference + x), c = cv::v_load(current + x);
            const auto delta = cv::v_gt(cv::v_absdiff(r, c), threshold);
            cv::v_store(changed + x, delta);
            cv::v_store(darker + x, cv::v_gt(cv::v_sub(r, c), threshold));
            if (cv::v_check_any(delta)) {
                start = std::min(start, x);
                end = x + 16;
            }
        }
#endif
        for (; x < base_.cols; ++x) {
            const int delta = reference[x] - current[x];
            changed[x] = std::abs(delta) > settings_.difference_levels_ ? 255 : 0;
            darker[x] = delta > settings_.difference_levels_ ? 255 : 0;
            if (changed[x]) {
                start = std::min(start, x);
                end = x + 1;
            }
        }
        if (end) {
            top = std::min(top, y);
            bottom = y + 1;
            left = std::min(left, start);
            right = std::max(right, end);
        }
    }
    return bottom > top ? cv::Rect(left, top, right - left, bottom - top) : cv::Rect{};
}

// On a verified smooth surround, a printed black rail darkens the guide. Probe alternate
// guide samples to bound the region, then classify every guide sample within its halo.
std::optional<cv::Rect> StationaryPrintSearch::smooth_masks(const cv::Mat& gray,
                                                            const VideoConfig& config) {
    int left = base_.cols, right = 0, top = base_.rows, bottom = 0;
    const int threshold = settings_.difference_levels_;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    // Each sampled column retains its largest darkening across all rows. A row's
    // largest brightening rejects the reference; its largest darkening sets the
    // vertical extent. This preserves both bounds without reducing every block.
    const int blocks = base_.cols / 32;
    cv::AutoBuffer<std::uint8_t, 512> column_max(16 * blocks);
    std::fill_n(column_max.data(), 16 * blocks, std::uint8_t{0});
    for (int y = 0; y < base_.rows; y += 2) {
        const auto* reference = base_.ptr<std::uint8_t>(y);
        const auto* source = gray.ptr<std::uint8_t>(kScale * y + 1);
        const int next = y + 2 * kPrefetchRows;
        if (next < base_.rows) {
            const auto* future = gray.ptr<std::uint8_t>(kScale * next + 1);
            for (int x = 0; x < gray.cols; x += 64)
                __builtin_prefetch(future + x, 0, 3);
        }
        auto darker = vdupq_n_u8(0), brighter = vdupq_n_u8(0);
#pragma GCC unroll 4
        for (int block = 0; block < blocks; ++block) {
            const auto* pixels = source + 128 * block;
            const auto current = vuzp1q_u8(vld4q_u8(pixels).val[1], vld4q_u8(pixels + 64).val[1]);
            const auto prior = vld2q_u8(reference + 32 * block).val[0];
            const auto down = vqsubq_u8(prior, current);
            auto* columns = column_max.data() + 16 * block;
            vst1q_u8(columns, vmaxq_u8(vld1q_u8(columns), down));
            darker = vmaxq_u8(darker, down);
            brighter = vmaxq_u8(brighter, vqsubq_u8(current, prior));
        }
        if (vmaxvq_u8(brighter) > threshold)
            return std::nullopt;
        bool changed = vmaxvq_u8(darker) > threshold;
        for (int x = 32 * blocks; x < base_.cols; x += 2) {
            const int delta = reference[x] - source[kScale * x + 1];
            if (delta < -threshold)
                return std::nullopt;
            if (delta > threshold) {
                left = std::min(left, x);
                right = std::max(right, x + 1);
                changed = true;
            }
        }
        if (changed) {
            top = std::min(top, y);
            bottom = y + 1;
        }
    }
    const uint8x16_t offsets = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    for (int block = 0; block < blocks; ++block) {
        const auto mask = vcgtq_u8(vld1q_u8(column_max.data() + 16 * block), vdupq_n_u8(threshold));
        if (!vmaxvq_u8(mask))
            continue;
        left = std::min(left, 32 * block + vminvq_u8(vorrq_u8(offsets, vmvnq_u8(mask))));
        right = std::max(right, 32 * block + vmaxvq_u8(vandq_u8(offsets, mask)) + 1);
    }
#else
    for (int y = 0; y < base_.rows; y += 2) {
        const auto* reference = base_.ptr<std::uint8_t>(y);
        const auto* source = gray.ptr<std::uint8_t>(kScale * y + 1);
#if defined(__AVX2__)
        const auto prefetch_block = [&](int x) {
            if (y + 6 < base_.rows) {
                const auto* ahead = gray.ptr<std::uint8_t>(kScale * (y + 6) + 1) + kScale * x;
                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(ahead + 64), _MM_HINT_T0);
            }
        };
#endif
        int x = 0;
#if defined(__AVX512VBMI__) && defined(__AVX512VL__)
        for (; x + 32 <= base_.cols; x += 32) {
            const auto* block = source + 4 * x;
            prefetch_block(x);
            // Keep native columns 1, 9, ... across two adjacent cache lines.
            const auto map =
                    _mm512_setr_epi64(0x3931292119110901LL, 0x7971696159514941LL, 0, 0, 0, 0, 0, 0);
            const auto current = _mm512_castsi512_si128(_mm512_permutex2var_epi8(
                    _mm512_loadu_si512(block), map, _mm512_loadu_si512(block + 64)));
            const auto prior = _mm256_cvtepi16_epi8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(reference + x)));
            const auto cutoff = _mm_set1_epi8(static_cast<char>(threshold));
            if (_mm_cmpgt_epu8_mask(_mm_subs_epu8(current, prior), cutoff))
                return std::nullopt;
            unsigned bits = _mm_cmpgt_epu8_mask(_mm_subs_epu8(prior, current), cutoff);
            if (bits) {
                left = std::min(left, x + 2 * __builtin_ctz(bits));
                right = std::max(right, x + 2 * (31 - __builtin_clz(bits)) + 1);
                top = std::min(top, y);
                bottom = y + 1;
            }
        }
#elif defined(__AVX2__)
        // Each group of 32 source bytes contributes four evenly spaced samples.
        const auto phase_indices = _mm256_broadcastsi128_si256(
                _mm_setr_epi8(1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        const auto four = [&](const std::uint8_t* ptr) {
            return _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),
                                       phase_indices);
        };
        const auto bias = _mm_set1_epi8(-128);
        const auto cutoff = _mm_set1_epi8(static_cast<char>(threshold - 128));
        for (; x + 32 <= base_.cols; x += 32) {
            const auto* block = source + kScale * x;
            prefetch_block(x);
            const auto lo = _mm256_unpacklo_epi16(four(block), four(block + 32));
            const auto hi = _mm256_unpacklo_epi16(four(block + 64), four(block + 96));
            const auto grouped = _mm256_unpacklo_epi32(lo, hi);
            const auto current = _mm_unpacklo_epi16(_mm256_castsi256_si128(grouped),
                                                    _mm256_extracti128_si256(grouped, 1));
            const auto even = _mm_set1_epi16(255);
            const auto load = [&](int offset) {
                return _mm_and_si128(
                        even,
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(reference + x + offset)));
            };
            const auto prior = _mm_packus_epi16(load(0), load(16));
            const auto down = _mm_subs_epu8(prior, current);
            const auto up = _mm_subs_epu8(current, prior);
            const auto changed =
                    _mm_cmpgt_epi8(_mm_xor_si128(_mm_max_epu8(up, down), bias), cutoff);
            const unsigned bits = static_cast<unsigned>(_mm_movemask_epi8(changed));
            if (bits) {
                if (_mm_movemask_epi8(_mm_cmpgt_epi8(_mm_xor_si128(up, bias), cutoff)))
                    return std::nullopt;
                left = std::min(left, x + 2 * __builtin_ctz(bits));
                right = std::max(right, x + 2 * (31 - __builtin_clz(bits)) + 1);
                top = std::min(top, y);
                bottom = y + 1;
            }
        }
#endif
        for (; x < base_.cols; x += 2) {
            const int delta = source[kScale * x + 1] - reference[x];
            if (delta > threshold)
                return std::nullopt;
            if (delta < -threshold) {
                left = std::min(left, x);
                right = std::max(right, x + 1);
                top = std::min(top, y);
                bottom = y + 1;
            }
        }
    }
#endif
    if (right <= left)
        return cv::Rect{};
    return sample_change_masks(gray, {left, top, right - left, bottom - top}, config);
}

cv::Rect StationaryPrintSearch::sample_change_masks(const cv::Mat& gray, cv::Rect guide_box,
                                                    const VideoConfig& config) {
    if (guide_box.empty())
        return {};
    const auto support = padded(guide_box, config.faint_background_window_, base_.size());
    const auto threshold = settings_.difference_levels_;
    const cv::Rect native(kScale * support.x, kScale * support.y, kScale * support.width,
                          kScale * support.height);
    current_.create(base_.size(), CV_8U);
    changed_.create(base_.size(), CV_8U);
    darker_.create(base_.size(), CV_8U);
#if !defined(__aarch64__) || !defined(__AARCH64EL__)
    const auto ref = base_(support);
    auto current = current_(support), changed = changed_(support), darker = darker_(support);
#endif
#if defined(__aarch64__) && defined(__AARCH64EL__)
    // Form the rounded average and its two masks while the samples are still in registers.
    // Fill every support cell because contour fallbacks also inspect the native guide.
    for (int y = 0; y < support.height; ++y) {
        const auto* top = gray.ptr<std::uint8_t>(native.y + 4 * y + 1) + native.x;
        const auto* bottom = gray.ptr<std::uint8_t>(native.y + 4 * y + 2) + native.x;
        const auto* old = base_.ptr<std::uint8_t>(support.y + y) + support.x;
        auto* sample = current_.ptr<std::uint8_t>(support.y + y) + support.x;
        auto* all = changed_.ptr<std::uint8_t>(support.y + y) + support.x;
        auto* dark = darker_.ptr<std::uint8_t>(support.y + y) + support.x;
        int x = 0;
        const int future_y = std::min(y + kPrefetchRows, support.height - 1);
        const auto* future = gray.ptr<uchar>(native.y + 4 * future_y + 1) + native.x;
        const auto cut = vdupq_n_u8(static_cast<std::uint8_t>(threshold));
        const auto sample_block = [&](int index) {
            __builtin_prefetch(future + 4 * index, 0, 3);
            __builtin_prefetch(future + gray.step[0] + 4 * index, 0, 3);
            // Keep the two central bytes of each four-pixel group. Add the two
            // guide rows before rounding the 2x2 sample once.
            const auto middle = [](const std::uint8_t* p) {
                return vreinterpretq_u8_u16(
                        vshrn_high_n_u32(vshrn_n_u32(vreinterpretq_u32_u8(vld1q_u8(p)), 8),
                                         vreinterpretq_u32_u8(vld1q_u8(p + 16)), 8));
            };
            const auto average_eight = [&](int off) {
                return vrshrn_n_u16(vpadalq_u8(vpaddlq_u8(middle(top + 4 * index + off)),
                                               middle(bottom + 4 * index + off)),
                                    2);
            };
            const auto value = vcombine_u8(average_eight(0), average_eight(32));
            const auto before = vld1q_u8(old + index);
            const auto difference = vcgtq_u8(vabdq_u8(before, value), cut);
            vst1q_u8(sample + index, value);
            vst1q_u8(all + index, difference);
            vst1q_u8(dark + index, vandq_u8(difference, vcgtq_u8(before, value)));
        };
        for (; x + 16 <= support.width; x += 16)
            sample_block(x);
        // Overlapping stores use exactly the same source samples and reference values.
        if (x > 0 && x < support.width) {
            sample_block(support.width - 16);
            continue;
        }
        for (; x < support.width; ++x) {
            const auto first = 4 * x + 1;
            const int value =
                    (top[first] + top[first + 1] + bottom[first] + bottom[first + 1] + 2) / 4;
            sample[x] = static_cast<std::uint8_t>(value);
            const int delta = old[x] - value;
            all[x] = std::abs(delta) > threshold ? 255 : 0;
            dark[x] = delta > threshold ? 255 : 0;
        }
    }
#elif defined(__AVX2__)
    const auto bias = _mm_set1_epi8(-128);
    const auto cutoff = _mm_set1_epi8(static_cast<char>(threshold - 128));
    for (int y = 0; y < support.height; ++y) {
        const auto* top = gray.ptr<std::uint8_t>(native.y + 4 * y + 1) + native.x;
        const auto* bottom = gray.ptr<std::uint8_t>(native.y + 4 * y + 2) + native.x;
        const auto* old = ref.ptr<std::uint8_t>(y);
        auto* sample = current.ptr<std::uint8_t>(y);
        auto* all = changed.ptr<std::uint8_t>(y);
        auto* dark = darker.ptr<std::uint8_t>(y);
        int x = 0;
        const auto sample_block = [&](int x) {
#if defined(__AVX512VNNI__)
            // Byte weights keep only the central two columns in each 4x4 block.
            const auto weights = _mm512_set1_epi32(0x00010100);
            const auto a = _mm512_dpbusd_epi32(_mm512_set1_epi32(2),
                                               _mm512_loadu_si512(top + 4 * x), weights);
            const auto b = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(bottom + 4 * x), weights);
            const auto value = _mm512_cvtepi32_epi8(_mm512_srli_epi32(b, 2));
            if (y + 3 < support.height) {
                _mm_prefetch(reinterpret_cast<const char*>(top + 12 * gray.step[0] + 4 * x),
                             _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bottom + 12 * gray.step[0] + 4 * x),
                             _MM_HINT_T0);
            }
#else
            const auto value = sample_sixteen_area4(top + 4 * x, bottom + 4 * x);
#endif
            const auto before = _mm_loadu_si128(reinterpret_cast<const __m128i*>(old + x));
            const auto darken = _mm_subs_epu8(before, value);
            const auto brighten = _mm_subs_epu8(value, before);
            const auto difference = _mm_max_epu8(darken, brighten);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(sample + x), value);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(all + x),
                             _mm_cmpgt_epi8(_mm_xor_si128(difference, bias), cutoff));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dark + x),
                             _mm_cmpgt_epi8(_mm_xor_si128(darken, bias), cutoff));
        };
        for (; x + 16 <= support.width; x += 16)
            sample_block(x);
        // The final overlap rewrites identical current values and remains inside the ROI.
        if (x > 0 && x < support.width) {
            sample_block(support.width - 16);
            continue;
        }
        for (; x < support.width; ++x) {
            const int first = 4 * x + 1;
            const int value =
                    (top[first] + top[first + 1] + bottom[first] + bottom[first + 1] + 2) / 4;
            sample[x] = static_cast<std::uint8_t>(value);
            const int delta = old[x] - value;
            all[x] = std::abs(delta) > threshold ? 255 : 0;
            dark[x] = delta > threshold ? 255 : 0;
        }
    }
#else
    sample_area4(gray(native), current);
    cv::absdiff(current, ref, changed);
    cv::threshold(changed, changed, threshold, 255, cv::THRESH_BINARY);
    cv::subtract(ref, current, darker);
    cv::threshold(darker, darker, threshold, 255, cv::THRESH_BINARY);
#endif
    return support;
}

cv::Rect StationaryPrintSearch::textured_changes(const cv::Mat& gray) const {
    int x0 = phase_reference_.cols, y0 = phase_reference_.rows, x1 = 0, y1 = 0;
    const int threshold = settings_.difference_levels_;
    for (int y = 0; y < phase_reference_.rows; ++y) {
        const auto* row = gray.ptr<uchar>(8 * y + 1);
        const auto* ref = phase_reference_.ptr<uchar>(y);
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        const uint8x16_t cols = {0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27};
        const uint8x8_t pos = {0, 1, 2, 3, 4, 5, 6, 7};
        for (; x + 8 <= phase_reference_.cols && x * 8 + 64 <= gray.cols; x += 8) {
            const auto* ptr = row + x * 8;
            const auto lo = vqtbl2q_u8(vld1q_u8_x2(ptr), cols);
            const auto hi = vqtbl2q_u8(vld1q_u8_x2(ptr + 32), cols);
            const auto values = vrshrn_n_u16(vpaddq_u16(vpaddlq_u8(lo), vpaddlq_u8(hi)), 2);
            const auto m = vcgt_u8(vabd_u8(values, vld1_u8(ref + x)), vdup_n_u8(threshold));
            if (vmaxv_u8(m)) {
                x0 = std::min(x0, x + vminv_u8(vorr_u8(pos, vmvn_u8(m))));
                x1 = std::max(x1, x + vmaxv_u8(vand_u8(pos, m)) + 1);
                y0 = std::min(y0, y);
                y1 = y + 1;
            }
        }
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
        for (; x + 16 <= phase_reference_.cols && x * 8 + 128 <= gray.cols; x += 16) {
            const auto* block = row + x * 8;
            const auto lo = _mm512_loadu_si512(block);
            const auto hi = _mm512_loadu_si512(block + 64);
            const auto bytes = _mm512_set1_epi8(1);
            const auto a =
                    _mm512_srli_epi32(_mm512_dpbusd_epi32(_mm512_set1_epi32(2), lo, bytes), 2);
            const auto b =
                    _mm512_srli_epi32(_mm512_dpbusd_epi32(_mm512_set1_epi32(2), hi, bytes), 2);
            // The phase reference takes the first four pixels of each eight-pixel group.
            const auto idx =
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const auto value = _mm512_cvtepi32_epi8(_mm512_permutex2var_epi32(a, idx, b));
            const auto before = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ref + x));
            const auto delta =
                    _mm_or_si128(_mm_subs_epu8(value, before), _mm_subs_epu8(before, value));
            const auto bits = static_cast<unsigned>(
                    _mm_cmpgt_epu8_mask(delta, _mm_set1_epi8(static_cast<char>(threshold))));
            if (y + 4 < phase_reference_.rows) {
                const auto* future = gray.ptr<uchar>(8 * (y + 4) + 1) + 8 * x;
                _mm_prefetch(reinterpret_cast<const char*>(future), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(future + 64), _MM_HINT_T0);
            }
            if (bits) {
                x0 = std::min(x0, x + __builtin_ctz(bits));
                x1 = std::max(x1, x + 32 - __builtin_clz(bits));
                y0 = std::min(y0, y);
                y1 = y + 1;
            }
        }
#elif defined(__AVX2__)
        const auto first_four = _mm256_set1_epi64x(0xFFFFFFFFLL);
        const auto round = _mm_set1_epi32(2);
        const auto bias = _mm_set1_epi8(-128);
        const auto cutoff = _mm_set1_epi8(static_cast<char>(threshold - 128));
        const auto indices = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
        const auto sums = [&](const std::uint8_t* at) {
            const auto source = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at));
            const auto total =
                    _mm256_sad_epu8(_mm256_and_si256(source, first_four), _mm256_setzero_si256());
            const auto gathered =
                    _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(total, indices));
            return _mm_srli_epi32(_mm_add_epi32(gathered, round), 2);
        };
        for (; x + 8 <= phase_reference_.cols && 8 * x + 64 <= gray.cols; x += 8) {
            const auto a = sums(row + 8 * x), b = sums(row + 8 * x + 32);
            const auto value = _mm_packus_epi16(_mm_packus_epi32(a, b), _mm_setzero_si128());
            const auto before = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ref + x));
            const auto difference =
                    _mm_max_epu8(_mm_subs_epu8(before, value), _mm_subs_epu8(value, before));
            const auto change = _mm_cmpgt_epi8(_mm_xor_si128(difference, bias), cutoff);
            const unsigned mask = static_cast<unsigned>(_mm_movemask_epi8(change)) & 255U;
            if (mask) {
                x0 = std::min(x0, x + __builtin_ctz(mask));
                x1 = std::max(x1, x + 32 - __builtin_clz(mask));
                y0 = std::min(y0, y);
                y1 = y + 1;
            }
        }
#endif
        for (; x < phase_reference_.cols; ++x) {
            const int v = (row[8 * x] + row[8 * x + 1] + row[8 * x + 2] + row[8 * x + 3] + 2) / 4;
            if (std::abs(v - ref[x]) > threshold) {
                x0 = std::min(x0, x);
                x1 = std::max(x1, x + 1);
                y0 = std::min(y0, y);
                y1 = y + 1;
            }
        }
    }
    if (x1 <= x0)
        return {};
    return cv::Rect(2 * x0, 2 * y0, 2 * (x1 - x0), 2 * (y1 - y0));
}

bool StationaryPrintSearch::read_contour(const std::vector<cv::Point>& contour, cv::Point origin,
                                         const cv::Mat& gray, const VideoConfig& config,
                                         Detection& detection) const {
    Quad quad;
    if (!guide_quad(contour, origin, .035, quad))
        return false;
    if (!verify_stationary_print(gray, quad, config.faint_decode_contrast_, settings_, detection))
        return false;
    if (smooth_reference_ && !align_smooth_grid(gray, detection, config.faint_decode_contrast_,
                                                smooth_grid_minimum_side_px_)) {
        auto fit = detection.corners_px_;
        if (propose_faint_grid(gray, detection.id_, config.faint_decode_contrast_, fit)) {
            const auto corrected =
                    verify_payload(gray, fit, detection.id_, 26, config.faint_decode_contrast_, 1);
            if (corrected) {
                detection.corners_px_ = fit;
                detection.corrected_bits_ = *corrected;
            }
        }
    }
    return true;
}

bool StationaryPrintSearch::read_region(cv::Rect box, const cv::Mat& gray,
                                        const VideoConfig& config, Detection& detection) {
    // A change can include both the quiet zone and the black print. Re-segment inside its box.
    cv::Mat difference, mask;
    cv::subtract(base_(box), current_(box), difference);
    cv::threshold(difference, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> paths;
    const auto read_paths = [&](cv::Point origin) {
        return std::any_of(paths.begin(), paths.end(), [&](const auto& path) {
            return path.size() >= 4 && cv::contourArea(path) > .1 * box.area() &&
                   read_contour(path, origin, gray, config, detection);
        });
    };
    cv::findContours(mask, paths, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (read_paths(box.tl()))
        return true;
    const cv::Rect region =
            padded(box, config.faint_background_window_ + 1, current_.size()) & sampled_region_;
    local_ink_mask(current_(region), config.faint_background_window_,
                   config.faint_background_difference_, columns_, local_);
    cv::findContours(local_, paths, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    return read_paths(region.tl());
}

// A textured support can change in both directions when paper covers the original substrate.
// Check whether the phase guide is quiet enough to infer the outline from those changes.
bool StationaryPrintSearch::quiet_paper_background(const cv::Mat& gray) const {
    if (phase_reference_.empty() || settings_.bright_surround_margin_ratio_ <= 0)
        return false;
    int changed = 0, samples = 0;
    const int threshold = std::max(1, settings_.difference_levels_ / 2);
    for (int y = 3; y < phase_reference_.rows; y += 8) {
        const auto* row = gray.ptr<uchar>(8 * y + 1);
        const auto* previous = phase_reference_.ptr<uchar>(y);
        for (int x = 3; x < phase_reference_.cols; x += 9) {
            const auto* cell = row + 8 * x;
            const int sample = (cell[0] + cell[1] + cell[2] + cell[3] + 2) / 4;
            const int difference = std::abs(sample - previous[x]);
            changed += difference >= threshold && difference <= settings_.difference_levels_;
            ++samples;
        }
    }
    return changed <= settings_.maximum_changed_fraction_ * samples;
}

bool StationaryPrintSearch::explained_paper(const cv::Mat& gray, const Detection& tag,
                                            cv::Rect box) {
    const auto& corners = tag.corners_px_;
    const auto center = .25F * (corners[0] + corners[1] + corners[2] + corners[3]);
    const float margin = settings_.bright_surround_margin_ratio_;
    std::array<cv::Point, 4> print, solid, surround;
    int low = 255, high = 0;
    for (int i = 0; i < 4; ++i) {
        const auto radial = corners[i] - center;
        const auto guide = [&](float scale) {
            return cv::Point((center + radial * scale - cv::Point2f(1.5F, 1.5F)) / float(kScale)) -
                   box.tl();
        };
        const float radius = static_cast<float>(cv::norm(radial));
        if (radius < kScale)
            return false;
        print[i] = guide(1.F + float(kScale) / (2.F * radius));
        solid[i] = guide(1.F + margin - 2.F * kScale / radius);
        surround[i] = guide(1.F + 2.F * margin);
        const auto mid = .5F * (corners[i] + corners[(i + 1) % 4]);
        const cv::Point witness(center + (mid - center) * (1.F + .5F * margin));
        if (!cv::Rect({}, gray.size()).contains(witness))
            return false;
        const int value = gray.at<uchar>(witness);
        low = std::min(low, value);
        high = std::max(high, value);
    }
    // The interior of exposed paper must have its observed color. At a soft paper
    // edge, the current sample can be a mixture of that paper and the original
    // field.
    paper_mask_.create(box.size(), CV_8U);
    paper_mask_.setTo(0);
    cv::fillConvexPoly(paper_mask_, surround.data(), 4, cv::Scalar(1));
    cv::fillConvexPoly(paper_mask_, solid.data(), 4, cv::Scalar(2));
    cv::fillConvexPoly(paper_mask_, print.data(), 4, cv::Scalar(3));
    const int tolerance = settings_.difference_levels_;
    for (int y = 0; y < box.height; ++y) {
        const auto* change = changed_.ptr<uchar>(box.y + y) + box.x;
        const auto* now = current_.ptr<uchar>(box.y + y) + box.x;
        const auto* before = base_.ptr<uchar>(box.y + y) + box.x;
        const auto* mask = paper_mask_.ptr<uchar>(y);
        for (int x = 0; x < box.width; ++x) {
            if (!change[x] || mask[x] == 3)
                continue;
            if (!mask[x])
                return false;
            const int minimum = mask[x] == 1 ? std::min(low, int(before[x])) : low;
            const int maximum = mask[x] == 1 ? std::max(high, int(before[x])) : high;
            if (now[x] < minimum - tolerance || now[x] > maximum + tolerance)
                return false;
        }
    }
    return true;
}

std::optional<cv::Rect> StationaryPrintSearch::read_paper(
        const cv::Mat& gray, cv::Rect dark, const VideoConfig& config,
        const std::vector<std::vector<cv::Point>>& changes, bool include_matte,
        Detection& detection) {
    for (const auto& contour : changes) {
        const cv::Rect card = cv::boundingRect(contour);
        if ((card & dark) != dark ||
            padded(card, settings_.edge_padding_cells_, base_.size()).area() >
                    settings_.maximum_edge_search_fraction_ * base_.total())
            continue;
        Quad outer;
        if (!guide_quad(contour, {}, .04, outer))
            continue;
        const auto center = .25F * (outer[0] + outer[1] + outer[2] + outer[3]);
        for (const float scale : {1.F, 1.F / (1.F + settings_.bright_surround_margin_ratio_)}) {
            Quad seed;
            for (int i = 0; i < 4; ++i)
                seed[i] = center + (outer[i] - center) * scale;
            if (verify_stationary_print(gray, seed, config.faint_decode_contrast_, settings_,
                                        detection) &&
                explained_paper(gray, detection, card))
                return card;
        }
        if (!include_matte)
            continue;
        // A noisy outline can place a rail outside the native fit radius. The paper
        // bounds a second segmentation using only current intensities. Try the inner
        // paper first to keep textured neighboring pixels out of its mean.
        const auto sampled = current_(card);
        for (float scale : {1.F / (1.F + .5F * settings_.bright_surround_margin_ratio_), 1.F}) {
            std::array<cv::Point, 4> boundary;
            for (int i = 0; i < 4; ++i) {
                const auto corner = center + scale * (outer[i] - center);
                boundary[i] =
                        cv::Point((corner - cv::Point2f(1.5F, 1.5F)) / float(kScale)) - card.tl();
            }
            cv::Mat mask(card.size(), CV_8U, cv::Scalar(0)), ink;
            cv::fillConvexPoly(mask, boundary.data(), 4, cv::Scalar(255));
            cv::compare(sampled, cv::mean(sampled, mask), ink, cv::CMP_LT);
            cv::bitwise_and(ink, mask, ink);
            std::vector<std::vector<cv::Point>> paths;
            cv::findContours(ink, paths, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            for (const auto& path : paths) {
                if (cv::contourArea(path) > .2 * card.area() &&
                    read_contour(path, card.tl(), gray, config, detection) &&
                    explained_paper(gray, detection, card))
                    return card;
            }
        }
    }
    return std::nullopt;
}

std::optional<std::vector<Detection>> StationaryPrintSearch::detect(const cv::Mat& gray,
                                                                    const VideoConfig& config) {
    if (base_.empty() || base_.cols * kScale != gray.cols || base_.rows * kScale != gray.rows ||
        ++age_ >= config.full_search_interval_)
        return std::nullopt;
    cv::Rect support;
    if (smooth_reference_) {
        const auto result = smooth_masks(gray, config);
        if (!result)
            return std::nullopt;
        sampled_region_ = support = *result;
    } else if (!phase_reference_.empty()) {
        sampled_region_ = support = sample_change_masks(gray, textured_changes(gray), config);
    } else {
        sample_area4(gray, current_);
        sampled_region_ = cv::Rect({}, current_.size());
        support = difference_masks();
    }
    bool retried_edge = false;
    std::vector<Detection> tags;
    if (support.empty())
        return tags;
    const auto limit = settings_.maximum_changed_fraction_ * base_.total();
    const auto area = static_cast<std::size_t>(support.width) * support.height;
    if (area > limit && cv::countNonZero(changed_(support)) > limit) {
        reset();
        return std::nullopt;
    }
    const cv::Mat crop = darker_(support);
    // Preserve a zero exterior when OpenCV pads the contour input.
    const cv::Mat view(crop.size(), crop.type(), crop.data, crop.step[0]);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(view, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, support.tl());
    std::optional<std::vector<std::vector<cv::Point>>> paper_changes;
    std::optional<bool> paper_first;
    std::vector<cv::Rect> verified_paper;
    for (const auto& contour : contours) {
        const cv::Rect box = cv::boundingRect(contour);
        if (std::min(box.width, box.height) < settings_.minimum_guide_side_px_)
            continue;
        if (std::any_of(verified_paper.begin(), verified_paper.end(),
                        [&](cv::Rect paper) { return (paper & box) == box; }))
            continue;
        if (smooth_reference_) {
            double low, high;
            cv::minMaxLoc(current_(box), &low, &high);
            if (high - low > config.faint_maximum_scene_span_)
                return std::nullopt;
        }
        Detection tag;
        if (!read_contour(contour, {}, gray, config, tag)) {
            if (!paper_first)
                paper_first = quiet_paper_background(gray);
            // On a noisy substrate, give the ordinary regional fit its usual priority.
            if (*paper_first || !read_region(box, gray, config, tag)) {
                if (!paper_changes) {
                    paper_changes.emplace();
                    if (!phase_reference_.empty() && settings_.bright_surround_margin_ratio_ > 0) {
                        const auto changed = changed_(support);
                        const cv::Mat isolated(changed.size(), CV_8U, changed.data, changed.step);
                        cv::findContours(isolated, *paper_changes, cv::RETR_EXTERNAL,
                                         cv::CHAIN_APPROX_SIMPLE, support.tl());
                    }
                }
                const auto verify_paper = [&](bool include_matte) {
                    auto paper = read_paper(gray, box, config, *paper_changes, include_matte, tag);
                    if (!paper)
                        return false;
                    if (std::none_of(tags.begin(), tags.end(), [&](const auto& prior) {
                            return same_print_location(prior.corners_px_, tag.corners_px_);
                        }))
                        tags.push_back(tag);
                    changed_(*paper).setTo(0);
                    verified_paper.push_back(*paper);
                    return true;
                };
                if (verify_paper(!*paper_first))
                    continue;
                if (!*paper_first || !read_region(box, gray, config, tag)) {
                    if (!retry_frame_edge(gray, box, config, tags)) {
                        // On quiet paper, try the native region and frame edge before
                        // segmenting the matte. Those fits preserve more precise geometry.
                        if (*paper_first && verify_paper(true))
                            continue;
                        return std::nullopt;
                    }
                    retried_edge = true;
                    changed_(padded(box, kScale, changed_.size())).setTo(0);
                    continue;
                }
            }
        }
        const auto footprint = cv::boundingRect(tag.corners_px_);
        const cv::Rect patch(box.x * kScale, box.y * kScale, box.width * kScale,
                             box.height * kScale);
        if ((footprint & patch).area() < std::min(footprint.area(), patch.area()) / 2)
            return std::nullopt;
        if (std::none_of(tags.begin(), tags.end(), [&](const auto& prior) {
                return same_print_location(prior.corners_px_, tag.corners_px_);
            }))
            tags.push_back(tag);
        const int margin =
                cvCeil(settings_.bright_surround_margin_ratio_ * std::max(box.width, box.height));
        if (margin > kScale) {
            // The white paper can extend beyond the verified print. Keep dark changes
            // in its surround visible so an adjacent print still triggers
            // acquisition.
            const auto surround = padded(box, margin, changed_.size());
            cv::bitwise_and(changed_(surround), darker_(surround), changed_(surround));
        }
        changed_(padded(box, kScale, changed_.size())).setTo(0);
    }
    const cv::Mat unexplained = changed_(support);
    const int count = cv::countNonZero(unexplained);
    if (count == 1 && settings_.maximum_unexplained_samples_ == 0)
        return std::nullopt;
    if (count > 1) {
        // Thin changes directly on the image boundary can be clipped ink. A
        // complete current-frame search of each bounded window can resolve these
        // independently.
        if (count > settings_.maximum_unexplained_samples_ && !settings_.regional_texture_search_)
            return std::nullopt;
        std::vector<std::vector<cv::Point>> remains;
        cv::findContours(unexplained, remains, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE,
                         support.tl());
        int isolated = 0, retries = 0;
        for (const auto& path : remains) {
            const auto box = cv::boundingRect(path);
            if (box.area() == 1) {
                if (++isolated > settings_.maximum_unexplained_samples_)
                    return std::nullopt;
                continue;
            }
            if (++retries > config.maximum_changed_regions_ ||
                !retry_frame_edge(gray, box, config, tags))
                return std::nullopt;
            retried_edge = true;
        }
    }
    if (!smooth_reference_ && config.refine_diffuse_edges_)
        refine_diffuse_tags(gray, config.faint_decode_contrast_, tags,
                            config.maximum_diffuse_reseed_cells_);
    if (retried_edge) {
        for (auto& tag : tags) {
            auto refined = tag.corners_px_;
            refine_quad(gray, refined, false);
            const auto corrected =
                    verify_payload(gray, refined, tag.id_, 26, config.faint_decode_contrast_, 1);
            if (corrected) {
                tag.corners_px_ = refined;
                tag.corrected_bits_ = *corrected;
            }
        }
    }
    return tags;
}

bool StationaryPrintSearch::retry_frame_edge(const cv::Mat& gray, cv::Rect box,
                                             const VideoConfig& config,
                                             std::vector<Detection>& tags) {
    if (!settings_.regional_texture_search_ ||
        (box.x && box.y && box.br().x != base_.cols && box.br().y != base_.rows))
        return false;
    const auto window = padded(box, settings_.edge_padding_cells_, base_.size());
    const cv::Rect region(kScale * window.x, kScale * window.y, kScale * window.width,
                          kScale * window.height);
    if (region.area() > settings_.maximum_edge_search_fraction_ * gray.total())
        return false;
    IsolatedInk ink;
    auto local = config;
    local.faint_guide_side_px_ = std::max(32, std::min(region.width, region.height) / kScale);
    for (auto tag : ink.find_faint(gray(region), local, FaintGuide::adaptive_fallback)) {
        for (auto& corner : tag.corners_px_)
            corner += cv::Point2f(region.tl());
        if (std::none_of(tags.begin(), tags.end(), [&](const auto& prior) {
                return same_print_location(prior.corners_px_, tag.corners_px_);
            }))
            tags.push_back(tag);
    }
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
