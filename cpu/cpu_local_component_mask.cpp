// SPDX-License-Identifier: Apache-2.0
#include "cpu_local_component_mask.hpp"
#include "cpu_gray_bits.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
constexpr int kTile = 16;
constexpr int kSampleStep = 2;

#if defined(__aarch64__) && defined(__AARCH64EL__)
int full_tile_contrast(const cv::Mat& gray, int left, int top, int difference) {
    const auto cutoff = vdup_n_u8(static_cast<std::uint8_t>(difference));
    const auto lanes = vset_lane_u8(0, vdup_n_u8(255), 7);
    auto xp = vdup_n_u8(0), xm = xp, yp = xp, ym = xp;
    auto current = vld2_u8(gray.ptr<std::uint8_t>(top) + left).val[0];
    for (int y = top; y < top + kTile - kSampleStep; y += kSampleStep) {
        const auto below = vld2_u8(gray.ptr<std::uint8_t>(y + kSampleStep) + left).val[0];
        const auto right = vext_u8(current, current, 1);
        xp = vsub_u8(xp, vcgt_u8(vqsub_u8(right, current), cutoff));
        xm = vsub_u8(xm, vcgt_u8(vqsub_u8(current, right), cutoff));
        yp = vsub_u8(yp, vcgt_u8(vqsub_u8(below, current), cutoff));
        ym = vsub_u8(ym, vcgt_u8(vqsub_u8(current, below), cutoff));
        current = below;
    }
    return std::min({vaddv_u8(vand_u8(xp, lanes)), vaddv_u8(vand_u8(xm, lanes)),
                     vaddv_u8(vand_u8(yp, lanes)), vaddv_u8(vand_u8(ym, lanes))});
}
#elif defined(__SSE2__)
int full_tile_contrast(const cv::Mat& gray, int left, int top, int difference) {
    const auto even = _mm_set1_epi16(255);
    const auto cutoff = _mm_set1_epi16(static_cast<short>(difference));
    const auto sampled = [&](int y) {
        const auto* p = gray.ptr<std::uint8_t>(y) + left;
        return _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), even);
    };
    auto xp = _mm_setzero_si128(), xm = xp, yp = xp, ym = xp;
    auto current = sampled(top);
    for (int y = top; y < top + kTile - kSampleStep; y += kSampleStep) {
        const auto below = sampled(y + kSampleStep);
        const auto right = _mm_srli_si128(current, 2);
        xp = _mm_sub_epi16(xp, _mm_cmpgt_epi16(_mm_sub_epi16(right, current), cutoff));
        xm = _mm_sub_epi16(xm, _mm_cmpgt_epi16(_mm_sub_epi16(current, right), cutoff));
        yp = _mm_sub_epi16(yp, _mm_cmpgt_epi16(_mm_sub_epi16(below, current), cutoff));
        ym = _mm_sub_epi16(ym, _mm_cmpgt_epi16(_mm_sub_epi16(current, below), cutoff));
        current = below;
    }
    const auto sum = [](__m128i counts) {
        // The eighth column has no right-hand neighbour inside this tile.
        const auto valid = _mm_set_epi16(0, 255, 255, 255, 255, 255, 255, 255);
        const auto parts = _mm_sad_epu8(_mm_and_si128(counts, valid), _mm_setzero_si128());
        return _mm_cvtsi128_si32(_mm_add_epi64(parts, _mm_srli_si128(parts, 8)));
    };
    return std::min({sum(xp), sum(xm), sum(yp), sum(ym)});
}
#endif

#if defined(__aarch64__) && defined(__AARCH64EL__)
void paired_tiles(const cv::Mat& gray, int left, int top, int difference, int minimum,
                  std::uint8_t* flags) {
    const auto cutoff = vdupq_n_u8(static_cast<std::uint8_t>(difference));
    // The last sampled column in each tile cannot compare with its neighbour.
    const auto lane = vcreate_u8(UINT64_C(0x00ffffffffffffff));
    const auto lanes = vcombine_u8(lane, lane);
    auto xp = vdupq_n_u8(0), xm = xp, yp = xp, ym = xp;
    auto current = vld2q_u8(gray.ptr<std::uint8_t>(top) + left).val[0];
    for (int y = top; y < top + kTile - kSampleStep; y += kSampleStep) {
        const auto below = vld2q_u8(gray.ptr<std::uint8_t>(y + kSampleStep) + left).val[0];
        const auto right = vextq_u8(current, current, 1);
        xp = vsubq_u8(xp, vcgtq_u8(vqsubq_u8(right, current), cutoff));
        xm = vsubq_u8(xm, vcgtq_u8(vqsubq_u8(current, right), cutoff));
        yp = vsubq_u8(yp, vcgtq_u8(vqsubq_u8(below, current), cutoff));
        ym = vsubq_u8(ym, vcgtq_u8(vqsubq_u8(current, below), cutoff));
        current = below;
    }
    const auto sum = [=](uint8x16_t counts) {
        return vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vandq_u8(counts, lanes))));
    };
    const auto a = sum(xp), b = sum(xm), c = sum(yp), d = sum(ym);
    flags[0] = std::min({vgetq_lane_u64(a, 0), vgetq_lane_u64(b, 0), vgetq_lane_u64(c, 0),
                         vgetq_lane_u64(d, 0)}) >= static_cast<std::uint64_t>(minimum)
                       ? 255
                       : 0;
    flags[1] = std::min({vgetq_lane_u64(a, 1), vgetq_lane_u64(b, 1), vgetq_lane_u64(c, 1),
                         vgetq_lane_u64(d, 1)}) >= static_cast<std::uint64_t>(minimum)
                       ? 255
                       : 0;
}
#elif defined(__AVX2__)
void paired_tiles(const cv::Mat& gray, int left, int top, int difference, int minimum,
                  std::uint8_t* flags) {
    const auto even = _mm256_set1_epi16(255);
    const auto cutoff = _mm256_set1_epi16(static_cast<short>(difference));
    const auto sampled = [&](int y) {
        const auto* p = gray.ptr<std::uint8_t>(y) + left;
        return _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), even);
    };
    auto xp = _mm256_setzero_si256(), xm = xp, yp = xp, ym = xp;
    auto current = sampled(top);
    for (int y = top; y < top + kTile - kSampleStep; y += kSampleStep) {
        const auto below = sampled(y + kSampleStep);
        const auto right = _mm256_srli_si256(current, 2);
        xp = _mm256_sub_epi16(xp, _mm256_cmpgt_epi16(_mm256_sub_epi16(right, current), cutoff));
        xm = _mm256_sub_epi16(xm, _mm256_cmpgt_epi16(_mm256_sub_epi16(current, right), cutoff));
        yp = _mm256_sub_epi16(yp, _mm256_cmpgt_epi16(_mm256_sub_epi16(below, current), cutoff));
        ym = _mm256_sub_epi16(ym, _mm256_cmpgt_epi16(_mm256_sub_epi16(current, below), cutoff));
        current = below;
    }
    const auto sum = [](__m256i counts) {
        const auto valid =
                _mm256_broadcastsi128_si256(_mm_set_epi16(0, 255, 255, 255, 255, 255, 255, 255));
        const auto parts = _mm256_sad_epu8(_mm256_and_si256(counts, valid), _mm256_setzero_si256());
        return _mm256_add_epi64(parts, _mm256_srli_si256(parts, 8));
    };
    const auto a = sum(xp), b = sum(xm), c = sum(yp), d = sum(ym);
    const auto ab = _mm256_min_epi16(a, b);
    const auto cd = _mm256_min_epi16(c, d);
    const auto least = _mm256_min_epi16(ab, cd);
    flags[0] = _mm256_extract_epi16(least, 0) >= minimum ? 255 : 0;
    flags[1] = _mm256_extract_epi16(least, 8) >= minimum ? 255 : 0;
}
#endif

int tile_contrast(const cv::Mat& gray, int left, int top, int difference) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if (left + kTile <= gray.cols && top + kTile <= gray.rows)
        return full_tile_contrast(gray, left, top, difference);
#elif defined(__SSE2__)
    if (left + kTile <= gray.cols && top + kTile <= gray.rows)
        return full_tile_contrast(gray, left, top, difference);
#endif
    std::array<int, 4> counts{};
    const int end_y = std::min(gray.rows, top + kTile) - kSampleStep;
    const int end_x = std::min(gray.cols, left + kTile) - kSampleStep;
    for (int y = top; y < end_y; y += kSampleStep) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* below = gray.ptr<std::uint8_t>(y + kSampleStep);
        for (int x = left; x < end_x; x += kSampleStep) {
            const int dx = row[x + kSampleStep] - row[x], dy = below[x] - row[x];
            counts[0] += dx > difference;
            counts[1] += dx < -difference;
            counts[2] += dy > difference;
            counts[3] += dy < -difference;
        }
    }
    return *std::min_element(counts.begin(), counts.end());
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
uint8x8_t dark_eight(const std::uint8_t* above, const std::uint8_t* row, const std::uint8_t* below,
                     uint16x8_t offset, bool left_edge, bool right_edge) {
    const auto center = [](const std::uint8_t* p) { return vld1_u8(p); };
    const auto left = [&](const std::uint8_t* p) {
        if (!left_edge)
            return vld1_u8(p - 1);
        const auto c = center(p);
        return vext_u8(vdup_lane_u8(c, 0), c, 7);
    };
    const auto right = [&](const std::uint8_t* p) {
        if (!right_edge)
            return vld1_u8(p + 1);
        const auto c = center(p);
        return vext_u8(c, vdup_lane_u8(c, 7), 1);
    };
    auto sum = vaddl_u8(left(above), center(above));
    sum = vaddw_u8(sum, right(above));
    sum = vaddw_u8(sum, left(row));
    sum = vaddw_u8(sum, right(row));
    sum = vaddw_u8(sum, left(below));
    sum = vaddw_u8(sum, center(below));
    sum = vaddw_u8(sum, right(below));
    return vmovn_u16(vcgeq_u16(sum, vaddq_u16(vshll_n_u8(center(row), 3), offset)));
}
#endif

std::uint64_t dark_word(const cv::Mat& gray, int x, int y, int limit,
                        [[maybe_unused]] std::uint64_t enabled) {
    const auto* above = gray.ptr<std::uint8_t>(std::max(0, y - 1));
    const auto* row = gray.ptr<std::uint8_t>(y);
    const auto* below = gray.ptr<std::uint8_t>(std::min(gray.rows - 1, y + 1));
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if ((x > 0 && x + 64 < gray.cols) ||
        (x + 64 <= gray.cols && limit >= 0 && limit <= 65535 - 8 * 255)) {
        const auto offset = vdupq_n_u16(static_cast<std::uint16_t>(limit));
        const auto eight = [&](int i) {
            return dark_eight(above + i, row + i, below + i, offset, i == 0, i + 8 == gray.cols);
        };
        const auto dark = [&](int i) {
            if ((enabled & (0xffffULL << (i - x))) == 0)
                return vdupq_n_u8(0);
            return vcombine_u8(eight(i), eight(i + 8));
        };
        return GrayComparisonBits().pack(dark(x), dark(x + 16), dark(x + 32), dark(x + 48));
    }
#elif defined(__SSE2__)
    if ((x > 0 && x + 64 < gray.cols) ||
        (x + 64 <= gray.cols && limit >= 0 && limit <= 32767 - 8 * 255 + 1)) {
        const auto load = [](const std::uint8_t* p) {
            return _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)),
                                     _mm_setzero_si128());
        };
        const auto dark = [&](int i) {
            const auto left = [&](const std::uint8_t* p) {
                const auto* a = p + i;
                if (i > 0)
                    return load(a - 1);
                const auto center = load(a);
                return _mm_or_si128(
                        _mm_slli_si128(center, 2),
                        _mm_and_si128(center, _mm_setr_epi16(255, 0, 0, 0, 0, 0, 0, 0)));
            };
            const auto right = [&](const std::uint8_t* p) {
                const auto* a = p + i;
                if (i + 8 < gray.cols)
                    return load(a + 1);
                const auto center = load(a);
                return _mm_or_si128(_mm_srli_si128(center, 2),
                                    _mm_and_si128(center, _mm_set_epi16(255, 0, 0, 0, 0, 0, 0, 0)));
            };
            const auto sum_three = [&](const std::uint8_t* p) {
                return _mm_add_epi16(_mm_add_epi16(left(p), load(p + i)), right(p));
            };
            const auto sides = _mm_add_epi16(left(row), right(row));
            const auto neighbors =
                    _mm_add_epi16(sides, _mm_add_epi16(sum_three(above), sum_three(below)));
            const auto threshold = _mm_add_epi16(_mm_slli_epi16(load(row + i), 3),
                                                 _mm_set1_epi16(static_cast<short>(limit - 1)));
            return _mm_cmpgt_epi16(neighbors, threshold);
        };
        std::uint64_t bits = 0;
        for (int i = 0; i < 64; i += 16) {
            if ((enabled & (0xffffULL << i)) == 0)
                continue;
            const auto packed = _mm_packs_epi16(dark(x + i), dark(x + i + 8));
            bits |= static_cast<std::uint64_t>(_mm_movemask_epi8(packed)) << i;
        }
        return bits;
    }
#endif
    std::uint64_t result = 0;
    for (int i = x; i < std::min(x + 64, gray.cols); ++i) {
        const int prev = std::max(0, i - 1), next = std::min(gray.cols - 1, i + 1);
        const int neighbors = above[prev] + above[i] + above[next] + row[prev] + row[next] +
                              below[prev] + below[i] + below[next];
        result |= static_cast<std::uint64_t>(neighbors >= 8 * row[i] + limit) << (i - x);
    }
    return result;
}
#if defined(__aarch64__) && defined(__AARCH64EL__)
struct RowSums {
    uint8x16_t center;
    uint16x8_t low, high;
};

RowSums horizontal_sum(const std::uint8_t* pixel, bool left_edge, bool right_edge) {
    const auto center = vld1q_u8(pixel);
    const auto left =
            left_edge ? vextq_u8(vdupq_laneq_u8(center, 0), center, 15) : vld1q_u8(pixel - 1);
    const auto right =
            right_edge ? vextq_u8(center, vdupq_laneq_u8(center, 15), 1) : vld1q_u8(pixel + 1);
    return {center, vaddw_u8(vaddl_u8(vget_low_u8(left), vget_low_u8(center)), vget_low_u8(right)),
            vaddw_high_u8(vaddl_high_u8(left, center), right)};
}

std::uint16_t dark_from_rows(const RowSums& above, const RowSums& current, const RowSums& below,
                             int limit) {
    const auto cutoff = vdupq_n_u16(static_cast<std::uint16_t>(limit));
    const auto low_limit = vmlaq_n_u16(cutoff, vmovl_u8(vget_low_u8(current.center)), 9);
    const auto high_limit = vmlaq_n_u16(cutoff, vmovl_high_u8(current.center), 9);
    const auto low = vcgeq_u16(vaddq_u16(vaddq_u16(above.low, current.low), below.low), low_limit);
    const auto high =
            vcgeq_u16(vaddq_u16(vaddq_u16(above.high, current.high), below.high), high_limit);
    const auto packed = vcombine_u8(vmovn_u16(low), vmovn_u16(high));
    const auto weights = vcreate_u8(UINT64_C(0x8040201008040201));
    return static_cast<std::uint16_t>(vaddv_u8(vand_u8(vget_low_u8(packed), weights))) |
           (static_cast<std::uint16_t>(vaddv_u8(vand_u8(vget_high_u8(packed), weights))) << 8);
}
#elif defined(__AVX2__) && defined(__BMI2__)
struct RowSums {
    __m256i center, horizontal;
};

RowSums horizontal_sum(const std::uint8_t* pixel, bool left_edge, bool right_edge) {
    const auto middle = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel));
    const auto left = left_edge ? _mm_or_si128(_mm_slli_si128(middle, 1),
                                               _mm_and_si128(middle, _mm_cvtsi32_si128(255)))
                                : _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel - 1));
    const auto right =
            right_edge ? _mm_or_si128(
                                 _mm_srli_si128(middle, 1),
                                 _mm_and_si128(middle, _mm_slli_si128(_mm_cvtsi32_si128(255), 15)))
                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel + 1));
    const auto center = _mm256_cvtepu8_epi16(middle);
    return {center, _mm256_add_epi16(_mm256_add_epi16(_mm256_cvtepu8_epi16(left), center),
                                     _mm256_cvtepu8_epi16(right))};
}

std::uint16_t dark_from_rows(const RowSums& above, const RowSums& current, const RowSums& below,
                             int limit) {
    const auto nine = _mm256_add_epi16(current.center, _mm256_slli_epi16(current.center, 3));
    const auto threshold = _mm256_add_epi16(nine, _mm256_set1_epi16(static_cast<short>(limit - 1)));
    const auto area = _mm256_add_epi16(_mm256_add_epi16(above.horizontal, current.horizontal),
                                       below.horizontal);
    const auto candidates = _mm256_cmpgt_epi16(area, threshold);
    return static_cast<std::uint16_t>(
            _pext_u32(static_cast<unsigned>(_mm256_movemask_epi8(candidates)), 0x55555555U));
}
#elif defined(__SSE2__)
struct RowSums {
    __m128i center;
    __m128i low, high;
};

RowSums horizontal_sum(const std::uint8_t* pixel, bool left_edge, bool right_edge) {
    const auto center = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel));
    const auto left = left_edge ? _mm_or_si128(_mm_slli_si128(center, 1),
                                               _mm_and_si128(center, _mm_cvtsi32_si128(255)))
                                : _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel - 1));
    const auto right =
            right_edge ? _mm_or_si128(
                                 _mm_srli_si128(center, 1),
                                 _mm_and_si128(center, _mm_slli_si128(_mm_cvtsi32_si128(255), 15)))
                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixel + 1));
    const auto zero = _mm_setzero_si128();
    return {center,
            _mm_add_epi16(
                    _mm_add_epi16(_mm_unpacklo_epi8(left, zero), _mm_unpacklo_epi8(center, zero)),
                    _mm_unpacklo_epi8(right, zero)),
            _mm_add_epi16(
                    _mm_add_epi16(_mm_unpackhi_epi8(left, zero), _mm_unpackhi_epi8(center, zero)),
                    _mm_unpackhi_epi8(right, zero))};
}

std::uint16_t dark_from_rows(const RowSums& above, const RowSums& current, const RowSums& below,
                             int limit) {
    const auto zero = _mm_setzero_si128();
    const auto cutoff = _mm_set1_epi16(static_cast<short>(limit - 1));
    const auto threshold = [&](const __m128i& center) {
        return _mm_add_epi16(cutoff, _mm_add_epi16(center, _mm_slli_epi16(center, 3)));
    };
    const auto low =
            _mm_cmpgt_epi16(_mm_add_epi16(_mm_add_epi16(above.low, current.low), below.low),
                            threshold(_mm_unpacklo_epi8(current.center, zero)));
    const auto high =
            _mm_cmpgt_epi16(_mm_add_epi16(_mm_add_epi16(above.high, current.high), below.high),
                            threshold(_mm_unpackhi_epi8(current.center, zero)));
    return static_cast<std::uint16_t>(_mm_movemask_epi8(_mm_packs_epi16(low, high)));
}
#endif

#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__SSE2__)
void apply_full_word(const cv::Mat& gray, int y0, int y1, int word, int words, int limit,
                     std::uint64_t enabled, std::vector<std::uint64_t>& packed) {
    for (int lane = 0; lane < 64; lane += 16) {
        if ((enabled & (UINT64_C(0xffff) << lane)) == 0)
            continue;
        const int x = word * 64 + lane;
        const bool left_edge = x == 0, right_edge = x + 16 == gray.cols;
        const auto horizontal = [&](int y) {
            return horizontal_sum(gray.ptr<std::uint8_t>(y) + x, left_edge, right_edge);
        };
        auto current = horizontal(y0);
        auto above = y0 > 0 ? horizontal(y0 - 1) : current;
        for (int y = y0; y < y1; ++y) {
            const auto below = y + 1 < gray.rows ? horizontal(y + 1) : current;
            const auto mask = dark_from_rows(above, current, below, limit);
            packed[static_cast<std::size_t>(y) * words + word] |= static_cast<std::uint64_t>(mask)
                                                                  << lane;
            above = current;
            current = below;
        }
    }
}
#endif
// The flags are 0 or 255. For up to 64 tile columns one word gives
// the same centered rectangular dilation as the default
// OpenCV border. A row is read before any preceding result replaces it.
void dilate_small_tile_grid(cv::Mat& tiles) {
    if (tiles.cols > 64) {
        cv::dilate(tiles, tiles, cv::Mat());
        return;
    }
    const auto horizontal = [&](int y) {
        const auto* row = tiles.ptr<std::uint8_t>(y);
        std::uint64_t bits = 0;
        int x = 0;
#if defined(__SSE2__)
        for (; x + 16 <= tiles.cols; x += 16)
            bits |= static_cast<std::uint64_t>(_mm_movemask_epi8(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + x))))
                    << x;
#endif
        for (; x < tiles.cols; ++x)
            bits |= static_cast<std::uint64_t>(row[x] != 0) << x;
        return bits | (bits << 1) | (bits >> 1);
    };
    static constexpr auto levels = [] {
        std::array<std::array<std::uint8_t, 8>, 256> lookup{};
        for (std::size_t v = 0; v < lookup.size(); ++v)
            for (std::size_t k = 0; k < lookup[v].size(); ++k)
                lookup[v][k] = (v & (1U << k)) != 0 ? 255 : 0;
        return lookup;
    }();
    std::uint64_t above = 0;
    auto current = horizontal(0);
    for (int y = 0; y < tiles.rows; ++y) {
        const auto below = y + 1 < tiles.rows ? horizontal(y + 1) : std::uint64_t{0};
        const auto flags = above | current | below;
        auto* row = tiles.ptr<std::uint8_t>(y);
        int x = 0;
        for (; x + 8 <= tiles.cols; x += 8)
            std::memcpy(row + x, levels[(flags >> x) & 255U].data(), 8);
        for (; x < tiles.cols; ++x)
            row[x] = ((flags >> x) & 1U) ? 255 : 0;
        above = current;
        current = below;
    }
}
}  // namespace

void local_component_mask(const cv::Mat& gray, int min_count, int contrast, int mean_offset,
                          cv::Mat& tiles, std::vector<std::uint64_t>& packed) {
    tiles.create((gray.rows + kTile - 1) / kTile, (gray.cols + kTile - 1) / kTile, CV_8UC1);
    for (int y = 0; y < tiles.rows; ++y) {
        auto* row = tiles.ptr<std::uint8_t>(y);
        int x = 0;
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__AVX2__)
        if ((y + 1) * kTile <= gray.rows && min_count >= 0 && contrast >= 0 && contrast <= 255)
            for (; (x + 2) * kTile <= gray.cols; x += 2)
                paired_tiles(gray, x * kTile, y * kTile, contrast, min_count, row + x);
#endif
        for (; x < tiles.cols; ++x)
            row[x] = tile_contrast(gray, x * kTile, y * kTile, contrast) >= min_count ? 255 : 0;
    }
    dilate_small_tile_grid(tiles);
    const int words = (gray.cols + 63) / 64;
    packed.assign(static_cast<std::size_t>(words) * gray.rows, 0);
    // For the rounded mean of nine pixels, center <= mean - offset iff the
    // eight neighbors sum to at least 8*center + 9*offset - 4.
    const int limit = 9 * mean_offset - 4;
    for (int ty = 0; ty < tiles.rows; ++ty) {
        const auto* active = tiles.ptr<std::uint8_t>(ty);
        for (int w = 0; w < words; ++w) {
            std::uint64_t enabled = 0;
            for (int i = 0; i < 4 && w * 4 + i < tiles.cols; ++i)
                if (active[w * 4 + i])
                    enabled |= UINT64_C(0xffff) << (kTile * i);
            if (enabled == 0)
                continue;
            const int y0 = ty * kTile, y1 = std::min(gray.rows, (ty + 1) * kTile);
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__SSE2__)
            if (w * 64 + 64 <= gray.cols && limit >= 0 && limit <= 9 * 255) {
                apply_full_word(gray, y0, y1, w, words, limit, enabled, packed);
                continue;
            }
#endif
            for (int y = y0; y < y1; ++y)
                packed[static_cast<std::size_t>(y) * words + w] =
                        enabled & dark_word(gray, w * 64, y, limit, enabled);
        }
    }
}
}  // namespace aruco3cuda::cpu::detail
