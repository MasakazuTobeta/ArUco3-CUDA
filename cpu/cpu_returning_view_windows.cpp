// SPDX-License-Identifier: Apache-2.0
#include "cpu_returning_view_windows.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
constexpr int kTile = 8;
constexpr int kGuideScale = 4;
constexpr int kAlignment = 64;

cv::Size tile_size(const cv::Mat& guide) {
    return {(guide.cols + kTile - 1) / kTile, (guide.rows + kTile - 1) / kTile};
}

uchar select_tile(int changed, int contrast, uchar& floor,
                  const CpuReturningWindowOptions& options) {
    // An initially textured tile can clear. Ignore smaller downward fluctuations
    // while retaining a quiet reference for prints that appear over many visits.
    if (contrast + options.contrast_growth_ <= floor)
        floor = static_cast<uchar>(contrast);
    return changed >= options.changed_samples_ || contrast >= floor + options.contrast_growth_ ? 255
                                                                                               : 0;
}

void classify(const cv::Mat& current, const cv::Mat& previous, cv::Mat& floors,
              const CpuReturningWindowOptions& options, cv::Mat& output) {
    for (int y = 0; y < current.rows; y += kTile) {
        const int height = std::min(kTile, current.rows - y);
        auto* floor = floors.ptr<uchar>(y / kTile);
        auto* selected = output.ptr<uchar>(y / kTile);
        int x = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const auto level = vdupq_n_u8(options.change_levels_);
        for (; x + 16 <= current.cols; x += 16) {
            auto counts = vdupq_n_u8(0), low = vdupq_n_u8(255), high = vdupq_n_u8(0);
            for (int dy = 0; dy < height; ++dy) {
                const auto a = vld1q_u8(current.ptr<uchar>(y + dy) + x);
                const auto b = vld1q_u8(previous.ptr<uchar>(y + dy) + x);
                low = vminq_u8(low, a);
                high = vmaxq_u8(high, a);
                counts = vsubq_u8(counts, vcgtq_u8(vabdq_u8(a, b), level));
            }
            const int tile = x / kTile;
            selected[tile] = select_tile(vaddv_u8(vget_low_u8(counts)),
                                         vmaxv_u8(vget_low_u8(high)) - vminv_u8(vget_low_u8(low)),
                                         floor[tile], options);
            selected[tile + 1] =
                    select_tile(vaddv_u8(vget_high_u8(counts)),
                                vmaxv_u8(vget_high_u8(high)) - vminv_u8(vget_high_u8(low)),
                                floor[tile + 1], options);
        }
#elif defined(__SSE2__)
        const auto zero = _mm_setzero_si128();
        const auto level = _mm_set1_epi8(static_cast<char>(options.change_levels_));
        for (; x + 16 <= current.cols; x += 16) {
            auto counts = zero, low = _mm_set1_epi8(-1), high = zero;
            for (int dy = 0; dy < height; ++dy) {
                const auto a = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(current.ptr<uchar>(y + dy) + x));
                const auto b = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(previous.ptr<uchar>(y + dy) + x));
                low = _mm_min_epu8(low, a);
                high = _mm_max_epu8(high, a);
                const auto delta = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
                const auto quiet = _mm_cmpeq_epi8(_mm_min_epu8(delta, level), delta);
                counts = _mm_sub_epi8(counts, _mm_xor_si128(quiet, _mm_set1_epi8(-1)));
            }
            const auto sums = _mm_sad_epu8(counts, zero);
            // Reduce the two horizontal eight-pixel tiles independently.
            low = _mm_min_epu8(low, _mm_srli_epi64(low, 32));
            low = _mm_min_epu8(low, _mm_srli_epi64(low, 16));
            low = _mm_min_epu8(low, _mm_srli_epi64(low, 8));
            high = _mm_max_epu8(high, _mm_srli_epi64(high, 32));
            high = _mm_max_epu8(high, _mm_srli_epi64(high, 16));
            high = _mm_max_epu8(high, _mm_srli_epi64(high, 8));
            const auto range = _mm_sub_epi8(high, low);
            const int tile = x / kTile;
            selected[tile] = select_tile(_mm_cvtsi128_si32(sums), _mm_cvtsi128_si32(range) & 255,
                                         floor[tile], options);
            selected[tile + 1] = select_tile(_mm_cvtsi128_si32(_mm_srli_si128(sums, 8)),
                                             _mm_cvtsi128_si32(_mm_srli_si128(range, 8)) & 255,
                                             floor[tile + 1], options);
        }
#endif
        for (; x < current.cols; x += kTile) {
            const int width = std::min(kTile, current.cols - x);
            int count = 0, low = 255, high = 0;
            for (int dy = 0; dy < height; ++dy) {
                const auto* a = current.ptr<uchar>(y + dy) + x;
                const auto* b = previous.ptr<uchar>(y + dy) + x;
                for (int dx = 0; dx < width; ++dx) {
                    low = std::min(low, int(a[dx]));
                    high = std::max(high, int(a[dx]));
                    count += std::abs(a[dx] - b[dx]) > options.change_levels_;
                }
            }
            selected[x / kTile] = select_tile(count, high - low, floor[x / kTile], options);
        }
    }
}
}  // namespace

void ReturningWindowReference::update(const cv::Mat& guide, const CpuResult& result,
                                      std::uint64_t current_generation, bool new_view) {
    const auto size = tile_size(guide);
    if (new_view || generation != current_generation || size != contrast_floor.size()) {
        contrast_floor.create(size, CV_8U);
        for (int y = 0; y < guide.rows; y += kTile) {
            for (int x = 0; x < guide.cols; x += kTile) {
                int low = 255, high = 0;
                for (int dy = 0; dy < std::min(kTile, guide.rows - y); ++dy) {
                    const auto* row = guide.ptr<uchar>(y + dy) + x;
                    for (int dx = 0; dx < std::min(kTile, guide.cols - x); ++dx) {
                        low = std::min(low, int(row[dx]));
                        high = std::max(high, int(row[dx]));
                    }
                }
                contrast_floor.at<uchar>(y / kTile, x / kTile) = high - low;
            }
        }
        generation = current_generation;
    }
    prior_bounds.clear();
    for (const auto& quad : result.corners_)
        prior_bounds.push_back(cv::boundingRect(quad));
    complete = true;
}

bool ReturningViewWindows::has_gradual_growth(const cv::Mat& guide, const cv::Mat& previous,
                                              const ReturningWindowReference& reference,
                                              const CpuReturningWindowOptions& options,
                                              const cv::Rect& region) const {
    // Native crop alignment keeps the guide-space origin on a tile boundary.
    const int bottom = region.y + region.height, right = region.x + region.width;
    for (int y = region.y; y < bottom; y += kTile) {
        const auto* selected = changed_tiles_.ptr<uchar>(y / kTile);
        const auto* floor = reference.contrast_floor.ptr<uchar>(y / kTile);
        for (int x = region.x; x < right; x += kTile) {
            if (!selected[x / kTile])
                continue;
            int low = 255, high = 0, delta = 0;
            for (int dy = y; dy < std::min(bottom, y + kTile) && delta <= options.change_levels_;
                 ++dy) {
                const auto* now = guide.ptr<uchar>(dy);
                const auto* old = previous.ptr<uchar>(dy);
                for (int dx = x; dx < std::min(right, x + kTile); ++dx) {
                    low = std::min(low, int(now[dx]));
                    high = std::max(high, int(now[dx]));
                    delta = std::max(delta, std::abs(int(now[dx]) - old[dx]));
                }
            }
            if (delta <= options.change_levels_ &&
                high - low >= floor[x / kTile] + options.contrast_growth_)
                return true;
        }
    }
    return false;
}

bool ReturningViewWindows::locate(const cv::Mat& guide, const cv::Mat& previous,
                                  ReturningWindowReference& reference,
                                  const CpuReturningWindowOptions& options, const cv::Size& native,
                                  std::vector<cv::Rect>& regions) {
    changed_tiles_.create(tile_size(guide), CV_8U);
    classify(guide, previous, reference.contrast_floor, options, changed_tiles_);
    constexpr int scale = kTile * kGuideScale;
    for (const auto& box : reference.prior_bounds)
        cv::rectangle(changed_tiles_, box.tl() / scale, box.br() / scale, cv::Scalar(255),
                      cv::FILLED);
    cv::findContours(changed_tiles_, paths_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (paths_.size() > static_cast<std::size_t>(options.maximum_regions_))
        return false;
    regions.clear();
    for (const auto& path : paths_) {
        const auto b = cv::boundingRect(path);
        const int pad = options.padding_px_;
        const int x = std::max(0, b.x * scale - pad) / kAlignment * kAlignment;
        const int y = std::max(0, b.y * scale - pad) / kAlignment * kAlignment;
        const int right =
                std::min(native.width,
                         ((b.br().x * scale + pad + kAlignment - 1) / kAlignment) * kAlignment);
        const int bottom =
                std::min(native.height,
                         ((b.br().y * scale + pad + kAlignment - 1) / kAlignment) * kAlignment);
        cv::Rect crop(x, y, right - x, bottom - y);
        for (auto it = regions.begin(); it != regions.end();) {
            const auto joined = crop | *it;
            if (joined.area() <= crop.area() + it->area() + kAlignment * kAlignment) {
                crop = joined;
                it = regions.erase(it);
            } else
                ++it;
        }
        regions.push_back(crop);
    }
    std::size_t area = 0;
    for (const auto& crop : regions)
        area += crop.area();
    return area <= options.maximum_frame_fraction_ * native.area();
}
}  // namespace aruco3cuda::cpu::detail
