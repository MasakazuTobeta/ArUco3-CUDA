// SPDX-License-Identifier: Apache-2.0
#include "cpu_dense_field_search.hpp"
#include <algorithm>
#include <stdexcept>

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
// Opposite-sided contrast suppresses single edges and highlights alternating print cells.
int extremum(int center, int minus, int plus) {
    return std::max(std::min(minus, plus) - center, center - std::max(minus, plus));
}
#if defined(__aarch64__) && defined(__AARCH64EL__)
int score_dense_tile(const cv::Mat& gray, int left, int top, int bottom, int axis, int cross) {
    const auto axis_limit = vdupq_n_u8(static_cast<std::uint8_t>(axis));
    const auto cross_limit = vdupq_n_u8(static_cast<std::uint8_t>(cross));
    uint8x16_t scores = vdupq_n_u8(0);
    for (int y = top + 4; y < bottom - 4; y += 6) {
        const auto* row = gray.ptr<std::uint8_t>(y) + left;
        const auto* above = gray.ptr<std::uint8_t>(y - 3) + left;
        const auto* below = gray.ptr<std::uint8_t>(y + 3) + left;
        // The 16th lane would be outside the scalar tile's interior. The first
        // 15 centers and their horizontal neighbors are all in these 96 pixels.
        const auto a = vld3q_u8(row).val[1], b = vld3q_u8(row + 48).val[1];
        const auto before = vuzp1q_u8(a, b), center = vuzp2q_u8(a, b);
        const auto after = vextq_u8(before, before, 1);
        const auto upper = vuzp2q_u8(vld3q_u8(above).val[1], vld3q_u8(above + 48).val[1]);
        const auto lower = vuzp2q_u8(vld3q_u8(below).val[1], vld3q_u8(below + 48).val[1]);
        const auto h = vmaxq_u8(vqsubq_u8(vminq_u8(before, after), center),
                                vqsubq_u8(center, vmaxq_u8(before, after)));
        const auto v = vmaxq_u8(vqsubq_u8(vminq_u8(upper, lower), center),
                                vqsubq_u8(center, vmaxq_u8(upper, lower)));
        scores = vsubq_u8(scores, vcgtq_u8(vmaxq_u8(h, v), axis_limit));
        const auto doubles = vcgtq_u8(vminq_u8(h, v), cross_limit);
        scores = vsubq_u8(vsubq_u8(scores, doubles), doubles);
    }
    return vaddlvq_u8(vsetq_lane_u8(0, scores, 15));
}
#elif defined(__AVX2__)
int score_dense_tile(const cv::Mat& gray, int left, int top, int bottom, int axis, int cross) {
    const auto axis_limit = _mm256_set1_epi8(static_cast<char>(axis ^ 128));
    const auto cross_limit = _mm256_set1_epi8(static_cast<char>(cross ^ 128));
    const auto sign = _mm256_set1_epi8(static_cast<char>(128));
    const auto load = [](const unsigned char* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto extremum_bytes = [](__m256i center, __m256i minus, __m256i plus) {
        const auto dark = _mm256_subs_epu8(_mm256_min_epu8(minus, plus), center);
        const auto light = _mm256_subs_epu8(center, _mm256_max_epu8(minus, plus));
        return _mm256_max_epu8(dark, light);
    };
    int total = 0;
    for (int y = top + 4; y < bottom - 4; y += 6) {
        const auto* row = gray.ptr<uchar>(y) + left;
        const auto* above = gray.ptr<uchar>(y - 3) + left;
        const auto* below = gray.ptr<uchar>(y + 3) + left;
        const auto score = [&](int start, unsigned int lanes) {
            const auto center = load(row + start);
            const auto h = extremum_bytes(center, load(row + start - 3), load(row + start + 3));
            const auto v = extremum_bytes(center, load(above + start), load(below + start));
            const auto single =
                    _mm256_cmpgt_epi8(_mm256_xor_si256(_mm256_max_epu8(h, v), sign), axis_limit);
            const auto both =
                    _mm256_cmpgt_epi8(_mm256_xor_si256(_mm256_min_epu8(h, v), sign), cross_limit);
            return __builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(single)) & lanes) +
                   2 * __builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(both)) &
                                          lanes);
        };
        // A 96-pixel tile has 15 eligible centers at 4, 10, ..., 88.
        // The last load starts four pixels early so its neighbors remain in the tile.
        constexpr unsigned int stride_six = 1U | (1U << 6) | (1U << 12) | (1U << 18) | (1U << 24);
        total += score(4, stride_six) + score(34, stride_six) + score(60, stride_six << 4);
    }
    return total;
}
#endif
apriltag_small_cpu::detail::DenseBoardConfig probe_config() {
    apriltag_small_cpu::detail::DenseBoardConfig config;
    config.minimum_candidates_ = 1;
    config.curvature_probe_tags_ = 0;
    return config;
}
}  // namespace
CpuDenseFieldSearch::CpuDenseFieldSearch(const CpuDenseFieldOptions& options, int patch_contrast)
    : options_(options), patch_contrast_(patch_contrast), probe_(probe_config()) {
    if (patch_contrast < 0 || patch_contrast > 255 || options.minimum_tags_ < 2 ||
        options.minimum_field_tags_ < options.minimum_tags_ || options.minimum_high_luma_ < 0 ||
        options.minimum_high_luma_ > 255 || options.maximum_background_span_ < 0 ||
        options.maximum_background_span_ > 255 || !(options.maximum_seed_side_px_ > 0) ||
        options.hold_frames_ < 1 || options.tile_side_px_ < 16 || options.tile_side_px_ > 8192 ||
        options.probe_radius_px_ < 1 || options.probe_radius_px_ >= options.tile_side_px_ / 2 ||
        options.probe_stride_px_ < 1 || options.probe_stride_px_ > options.tile_side_px_ ||
        options.maximum_probe_tiles_ < 1 || options.probe_padding_px_ < 0 ||
        options.probe_padding_px_ > options.tile_side_px_ || options.minimum_axis_contrast_ < 0 ||
        options.minimum_axis_contrast_ > 255 || options.minimum_cross_contrast_ < 0 ||
        options.minimum_cross_contrast_ > 255)
        throw std::invalid_argument("invalid dense field search options");
}
bool CpuDenseFieldSearch::has_dark_patch(const cv::Mat& crop) {
    // A compact dark print depresses the mean of a patch relative to both flanks.
    // A single edge or smooth gradient cannot satisfy this test on its gradient axis.
    constexpr int side = 4, offset = 3, rows = 2 * offset + 1;
    const int width = crop.cols / side, height = crop.rows / side;
    if (width < rows || height < rows)
        return true;
    patch_rows_.create(rows, width, CV_16U);
    const int required = patch_contrast_ * side * side;
    for (int y = 0; y < height; ++y) {
        const auto* a = crop.ptr<uchar>(side * y);
        const auto* b = crop.ptr<uchar>(side * y + 1);
        const auto* c = crop.ptr<uchar>(side * y + 2);
        const auto* d = crop.ptr<uchar>(side * y + 3);
        auto* lower = patch_rows_.ptr<std::uint16_t>(y % rows);
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int i = side * x; i < side * x + side; ++i)
                sum += a[i] + b[i] + c[i] + d[i];
            lower[x] = static_cast<std::uint16_t>(sum);
        }
        if (y < rows - 1)
            continue;
        const auto* upper = patch_rows_.ptr<std::uint16_t>((y + 1) % rows);
        const auto* middle = patch_rows_.ptr<std::uint16_t>((y - offset) % rows);
        for (int x = offset; x < width - offset; ++x) {
            const int horizontal = std::min(middle[x - offset], middle[x + offset]);
            const int vertical = std::min(upper[x], lower[x]);
            if (std::max(horizontal, vertical) - middle[x] >= required)
                return true;
        }
    }
    return false;
}
bool CpuDenseFieldSearch::probe(const cv::Mat& gray) {
    tiles_.clear();
    const int tile = options_.tile_side_px_, r = options_.probe_radius_px_,
              step = options_.probe_stride_px_;
    for (int top = 0; top < gray.rows; top += tile)
        for (int left = 0; left < gray.cols; left += tile) {
            const int right = std::min(gray.cols, left + tile),
                      bottom = std::min(gray.rows, top + tile);
            int score = 0;
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__AVX2__)
            if (tile == 96 && right - left == tile && r == 3 && step == 6) {
                score = score_dense_tile(gray, left, top, bottom, options_.minimum_axis_contrast_,
                                         options_.minimum_cross_contrast_);
            } else
#endif
                for (int y = top + r + 1; y < bottom - r - 1; y += step) {
                    const auto *row = gray.ptr<uchar>(y), *above = gray.ptr<uchar>(y - r),
                               *below = gray.ptr<uchar>(y + r);
                    for (int x = left + r + 1; x < right - r - 1; x += step) {
                        const int h = extremum(row[x], row[x - r], row[x + r]);
                        const int v = extremum(row[x], above[x], below[x]);
                        score += (std::max(h, v) > options_.minimum_axis_contrast_);
                        score += 2 * (std::min(h, v) > options_.minimum_cross_contrast_);
                    }
                }
            if (score >= options_.minimum_tags_)
                tiles_.push_back({score, {left, top, right - left, bottom - top}});
        }
    const auto count =
            std::min(tiles_.size(), static_cast<std::size_t>(options_.maximum_probe_tiles_));
    std::partial_sort(tiles_.begin(), tiles_.begin() + static_cast<std::ptrdiff_t>(count),
                      tiles_.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    const int pad = options_.probe_padding_px_;
    int found = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& tile_box = tiles_[i].region;
        const cv::Rect region = (tile_box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                                cv::Rect({}, gray.size());
        const cv::Mat crop = gray(region);
        if (patch_contrast_ > 0 && !has_dark_patch(crop))
            continue;
        for (const auto& tag : probe_.detect(crop)) {
            const auto center =
                    (tag.corners_px_[0] + tag.corners_px_[2]) * .5F + cv::Point2f(region.tl());
            // Adjacent probe crops overlap; only the tile containing the center counts this print.
            if (cv::Rect2f(tile_box).contains(center) && ++found >= options_.minimum_tags_)
                return true;
        }
    }
    return false;
}
bool CpuDenseFieldSearch::verify(const cv::Mat& gray, CpuVideoResult& value) {
    const auto& tags = dense_.detect(gray);
    if (tags.size() < static_cast<std::size_t>(options_.minimum_field_tags_))
        return false;
    CpuVideoResult next;
    next.full_frame_ = true;
    for (const auto& tag : tags) {
        next.detections_.ids_.push_back(tag.id_);
        next.detections_.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    next.detections_.candidate_count_ = tags.size();
    value = std::move(next);
    remaining_ = options_.hold_frames_;
    return true;
}
bool CpuDenseFieldSearch::follow(const cv::Mat& gray, CpuVideoResult& value) {
    if (gray.size() != size_) {
        reset();
        size_ = gray.size();
    }
    if (remaining_ <= 0)
        return false;
    --remaining_;
    return verify(gray, value);
}
bool CpuDenseFieldSearch::discover(const cv::Mat& gray, const CpuVideoResult& ordinary,
                                   CpuVideoResult& value) {
    if (remaining_ > 0)
        return false;
    const auto& quads = ordinary.detections_.corners_;
    const auto compact = std::count_if(quads.begin(), quads.end(), [&](const auto& q) {
        return cv::norm(q[1] - q[0]) < static_cast<double>(options_.maximum_seed_side_px_);
    });
    if (compact < options_.minimum_field_tags_) {
        if (gray.total() < options_.minimum_probe_frame_pixels_ ||
            static_cast<std::size_t>(compact) != quads.size() || !ordinary.full_frame_)
            return false;
        const auto texture = sample_camera_texture(gray);
        if (texture.high_ < options_.minimum_high_luma_ ||
            texture.high_ - texture.low_ > options_.maximum_background_span_ || !probe(gray))
            return false;
    }
    return verify(gray, value);
}
}  // namespace aruco3cuda::cpu::detail
