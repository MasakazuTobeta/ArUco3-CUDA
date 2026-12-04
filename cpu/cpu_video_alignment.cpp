// SPDX-License-Identifier: Apache-2.0
#include "cpu_video_alignment.hpp"
#include "luma_distribution.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
bool CameraTexture::supports(const CpuCameraTextureOptions& options) const {
    const int span = high_ - low_;
    return (span >= options.minimum_span_ &&
            edges_per_mille_ >= options.minimum_edges_per_mille_) ||
           (high_ <= options.dim_maximum_luma_ && span >= options.dim_minimum_span_);
}

bool CameraTexture::supports_exposure_drop(const CpuCameraTextureOptions& options) const {
    const int minimum_span =
            std::min(options.minimum_span_, std::max(options.dim_minimum_span_, high_ / 2));
    return high_ - low_ >= minimum_span && edges_per_mille_ >= options.minimum_edges_per_mille_;
}

CameraTexture sample_camera_texture(const cv::Mat& image) {
    apriltag_small_cpu::detail::LumaDistribution::Bins histogram{};
    int edges = 0, count = 0;
    const int dx = std::max(13, image.cols / 32), dy = std::max(11, image.rows / 24);
    for (int y = 5; y + 4 < image.rows; y += dy) {
        const auto* a = image.ptr<std::uint8_t>(y);
        const auto* b = image.ptr<std::uint8_t>(y + 3);
        for (int x = 5; x + 4 < image.cols; x += dx) {
            ++histogram[a[x]];
            edges += std::max(std::abs(a[x + 3] - a[x]), std::abs(b[x] - a[x])) >= 16;
            ++count;
        }
    }
    if (count < 60)
        return {};
    const apriltag_small_cpu::detail::LumaDistribution luma(histogram);
    return {luma.level_at_rank(count / 10), luma.level_at_rank(count - count / 10),
            1000 * edges / count, luma.below(215) - luma.below(100), count};
}

bool CpuVideoAlignment::observe(const cv::Mat& image, const CpuVideoAlignmentOptions& options) {
    const int r = options.radius_px_, side = 2 * r + 1, area = side * side;
    if (image.dims != 2 || image.type() != CV_8UC1 || image.cols < side || image.rows < side) {
        reset();
        return false;
    }
    std::array<cv::Point, kSamples> points;
    std::array<int, kSamples> reference;
    for (int y = 0; y < kRows; ++y) {
        const int py = r + (image.rows - side) * y / (kRows - 1);
        const auto* row = image.ptr<std::uint8_t>(py);
        for (int x = 0; x < kColumns; ++x) {
            const int i = y * kColumns + x;
            const int px = r + (image.cols - side) * x / (kColumns - 1);
            points[i] = {px, py};
            reference[i] = row[px];
        }
    }
    const int minimum = (options.minimum_agreement_percent_ * kSamples + 99) / 100;
    const int origin = r * side + r;
    const auto agreement = [&](int offset) {
        int count = 0;
        for (int i = 0; i < kSamples; ++i)
            count += std::abs(reference[i] - patches_[i * area + offset]) <= options.tolerance_;
        return count;
    };
    bool aligned = false;
    if (size_ == image.size() && static_cast<int>(patches_.size()) == area * kSamples) {
        if (agreement(previous_offset_) >= minimum)
            aligned = true;
        else if (previous_offset_ != origin && agreement(origin) >= minimum) {
            aligned = true;
            previous_offset_ = origin;
        } else {
#if defined(__aarch64__)
            // Adjacent candidate translations are contiguous within each saved patch.
            // Preserve the first maximum if several offsets receive the same votes.
            int best_score = -1;
            int best_position = origin;
            int j = 0;
            const auto tolerance = vdupq_n_u8(static_cast<std::uint8_t>(options.tolerance_));
            for (; j + 16 <= area; j += 16) {
                auto scores = vdupq_n_u8(0);
                for (int i = 0; i < kSamples; ++i) {
                    const auto patch = vld1q_u8(patches_.data() + i * area + j);
                    const auto target = vdupq_n_u8(static_cast<std::uint8_t>(reference[i]));
                    scores = vsubq_u8(scores, vcleq_u8(vabdq_u8(patch, target), tolerance));
                }
                const int block_max = vmaxvq_u8(scores);
                if (block_max > best_score) {
                    std::array<std::uint8_t, 16> counts;
                    vst1q_u8(counts.data(), scores);
                    const auto pos = std::find(counts.begin(), counts.end(), block_max);
                    best_score = block_max;
                    best_position = j + static_cast<int>(pos - counts.begin());
                }
            }
            for (; j < area; ++j) {
                const int score = agreement(j);
                if (score > best_score) {
                    best_score = score;
                    best_position = j;
                }
            }
            aligned = best_score >= minimum;
            previous_offset_ = aligned ? best_position : origin;
#elif defined(__AVX2__)
            const int allowed = options.tolerance_;
            if (allowed >= 0 && allowed <= 255) {
                int best_score = minimum - 1, best_position = origin, offset = 0;
                const auto tolerance = _mm256_set1_epi8(static_cast<char>(allowed));
                const auto zero = _mm256_setzero_si256();
                const auto largest = [](__m256i scores) {
                    auto halves = _mm_max_epu8(_mm256_castsi256_si128(scores),
                                               _mm256_extracti128_si256(scores, 1));
                    halves = _mm_max_epu8(halves, _mm_srli_si128(halves, 8));
                    halves = _mm_max_epu8(halves, _mm_srli_si128(halves, 4));
                    halves = _mm_max_epu8(halves, _mm_srli_si128(halves, 2));
                    halves = _mm_max_epu8(halves, _mm_srli_si128(halves, 1));
                    return _mm_extract_epi8(halves, 0);
                };
                for (; offset + 32 <= area; offset += 32) {
                    auto scores = zero;
                    const auto count = [&](int i) {
                        const auto patch = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                this->patches_.data() + i * area + offset));
                        const auto target = _mm256_set1_epi8(static_cast<char>(reference[i]));
                        const auto delta = _mm256_max_epu8(_mm256_subs_epu8(patch, target),
                                                           _mm256_subs_epu8(target, patch));
                        const auto excess = _mm256_subs_epu8(delta, tolerance);
                        scores = _mm256_sub_epi8(scores, _mm256_cmpeq_epi8(excess, zero));
                    };
                    constexpr int first_batch = kSamples / 2;
                    for (int i = 0; i < first_batch; ++i)
                        count(i);
                    // Even unanimous remaining votes cannot bring a deficient
                    // block above the first qualifying offset already seen.
                    if (largest(scores) + kSamples - first_batch <= best_score)
                        continue;
                    for (int i = first_batch; i < kSamples; ++i)
                        count(i);
                    const int candidate = largest(scores);
                    if (candidate > best_score) {
                        const auto equal = _mm256_cmpeq_epi8(
                                scores, _mm256_set1_epi8(static_cast<char>(candidate)));
                        const auto bits = static_cast<unsigned>(_mm256_movemask_epi8(equal));
                        best_score = candidate;
#if defined(__GNUC__) || defined(__clang__)
                        best_position = offset + __builtin_ctz(bits);
#else
                        best_position = offset;
                        for (auto mask = bits; !(mask & 1U); mask >>= 1)
                            ++best_position;
#endif
                    }
                }
                for (; offset < area; ++offset) {
                    const int score = agreement(offset);
                    if (score > best_score) {
                        best_score = score;
                        best_position = offset;
                    }
                }
                aligned = best_score >= minimum;
                this->previous_offset_ = best_position;
            } else {
                this->previous_offset_ = origin;
            }
#else
            scores_.assign(area, 0);
            for (int i = 0; i < kSamples; ++i) {
                const auto* patch = patches_.data() + i * area;
                for (int j = 0; j < area; ++j)
                    scores_[j] += std::abs(reference[i] - patch[j]) <= options.tolerance_;
            }
            const auto best = std::max_element(scores_.begin(), scores_.end());
            aligned = *best >= minimum;
            previous_offset_ = aligned ? static_cast<int>(best - scores_.begin()) : origin;
#endif
        }
    } else {
        previous_offset_ = origin;
    }
    patches_.resize(area * kSamples);
    for (int i = 0; i < kSamples; ++i) {
        auto* dst = patches_.data() + i * area;
        const auto origin_point = points[i] - cv::Point(r, r);
        for (int y = 0; y < side; ++y) {
            const auto* source = image.ptr<std::uint8_t>(origin_point.y + y) + origin_point.x;
            if (side == 17)
                std::memcpy(dst + y * side, source, 17);
            else
                std::memcpy(dst + y * side, source, side);
        }
    }
    size_ = image.size();
    return aligned;
}
}  // namespace aruco3cuda::cpu::detail
