// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_stationary_field_options.hpp"
#include "faint_guide.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <opencv2/imgproc.hpp>

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace aruco3cuda::cpu::detail {

/// Tests for diffuse illumination and spatially isolated, one-directional strokes.
/// The caller also searches for faint payloads before accepting a new reference.
/// Ownership: owns the quarter guide, padded storage and view signature.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a gently graded image with isolated directional strokes.
/// Example output: eligibility for the directional field checks.
class DirectionalField {
public:
    /// Test the illumination and local horizontal/vertical gradient evidence.
    /// @param gray Current Gray8 frame.
    /// @param limits Contrast and neighborhood gates.
    /// @return True if the image qualifies for the subsequent payload search.
    /// Example input: a frame smaller than 64 pixels on either side. Example output: false.
    bool plausible(const cv::Mat& gray, const CpuDirectionalFieldOptions& limits) {
        if (gray.cols < 64 || gray.rows < 64 || gray.cols % 4 || gray.rows % 4 ||
            !graded_background(gray, limits))
            return false;
        apriltag_small_cpu::detail::sample_area4(gray, quarter_);
        // The last partial tile repeats the physical edge. A two-cell halo
        // supplies the symmetric differences on the first and last scanline.
        cv::copyMakeBorder(quarter_, padded_, 2, 9, 2, 9, cv::BORDER_REPLICATE);
        bool has_stroke = false;
        for (int y = 0; y < quarter_.rows; y += 8) {
            int x = 0;
#if defined(__AVX2__)
            const auto zero = _mm256_setzero_si256();
            const auto cutoff = _mm256_set1_epi8(static_cast<char>(limits.guide_difference_));
            // Count samples inside the quiet interval. Each 64-bit SAD lane
            // reduces exactly one original eight-column tile.
            const auto quiet_step = [&](const std::uint8_t* a, const std::uint8_t* b) {
                const auto u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
                const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
                const auto delta = _mm256_or_si256(_mm256_subs_epu8(u, v), _mm256_subs_epu8(v, u));
                return _mm256_cmpeq_epi8(_mm256_subs_epu8(delta, cutoff), zero);
            };
            for (; x + 32 <= quarter_.cols; x += 32) {
                auto across = zero, down = zero;
                for (int j = 0; j < 8; ++j) {
                    const auto* row = padded_.ptr<uchar>(y + j + 2) + x + 2;
                    const auto stride = padded_.step[0];
                    across = _mm256_sub_epi8(across, quiet_step(row - 2, row + 2));
                    down = _mm256_sub_epi8(down, quiet_step(row - 2 * stride, row + 2 * stride));
                }
                std::array<std::uint64_t, 4> quiet_x, quiet_y;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(quiet_x.data()),
                                    _mm256_sad_epu8(across, zero));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(quiet_y.data()),
                                    _mm256_sad_epu8(down, zero));
                for (int tile = 0; tile < 4; ++tile) {
                    const int a = 64 - static_cast<int>(quiet_x[tile]),
                              b = 64 - static_cast<int>(quiet_y[tile]);
                    const int minor = std::min(a, b), major = std::max(a, b);
                    if (minor >= limits.minimum_corner_support_ && 3 * minor >= major)
                        return false;
                    has_stroke |= major >= 2;
                }
            }
#endif
            for (; x < quarter_.cols; x += 8) {
                int across = 0, down = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
                auto nx = vdup_n_u8(0), ny = nx;
                const auto limit = vdup_n_u8(static_cast<uchar>(limits.guide_difference_));
#endif
                for (int j = 0; j < 8; ++j) {
                    const auto* row = padded_.ptr<uchar>(y + j + 2) + x + 2;
                    const auto* above = padded_.ptr<uchar>(y + j) + x + 2;
                    const auto* below = padded_.ptr<uchar>(y + j + 4) + x + 2;
#if defined(__aarch64__) && defined(__AARCH64EL__)
                    nx = vsub_u8(nx, vcgt_u8(vabd_u8(vld1_u8(row - 2), vld1_u8(row + 2)), limit));
                    ny = vsub_u8(ny, vcgt_u8(vabd_u8(vld1_u8(above), vld1_u8(below)), limit));
#else
                    for (int i = 0; i < 8; ++i) {
                        across += std::abs(row[i - 2] - row[i + 2]) > limits.guide_difference_;
                        down += std::abs(above[i] - below[i]) > limits.guide_difference_;
                    }
#endif
                }
#if defined(__aarch64__) && defined(__AARCH64EL__)
                across = vaddv_u8(nx);
                down = vaddv_u8(ny);
#endif
                const auto minor = std::min(across, down), major = std::max(across, down);
                if (minor >= limits.minimum_corner_support_ && 3 * minor >= major)
                    return false;
                has_stroke |= major >= 2;
            }
        }
        return has_stroke && native_steps_are_quiet(gray, limits);
    }

    /// Require a distributed change in patch sums before storing a new signature.
    /// A local insertion must not renew the ordinary acquisition interval.
    /// @param gray Current Gray8 frame.
    /// @param limits Thresholds for a distributed view change.
    /// @param first True to establish the initial eligible view.
    /// @return True when a new signature is stored.
    /// Example input: an unchanged frame with first=false. Example output: false.
    bool begins_view(const cv::Mat& gray, const CpuDirectionalFieldOptions& limits, bool first) {
        if (gray.cols < 64 || gray.rows < 64)
            return false;
        std::array<std::uint16_t, 16 * 12> current{};
        int changed = 0;
        for (int j = 0; j < 12; ++j) {
            const int top = (2 * j + 1) * gray.rows / 24 - 2;
            for (int i = 0; i < 16; ++i) {
                const int left = (2 * i + 1) * gray.cols / 32 - 2;
                int sum = 0;
                for (int y = top; y < top + 4; ++y) {
                    const auto* row = gray.ptr<uchar>(y) + left;
                    sum += row[0] + row[1] + row[2] + row[3];
                }
                const int index = 16 * j + i;
                current[index] = static_cast<std::uint16_t>(sum);
                changed += std::abs(sum - signature_[index]) > 16 * limits.view_difference_;
            }
        }
        if (!first && view_size_ == gray.size() &&
            changed < limits.minimum_changed_view_fraction_ * current.size())
            return false;
        signature_ = current;
        view_size_ = gray.size();
        return true;
    }

private:
    static bool graded_background(const cv::Mat& gray, const CpuDirectionalFieldOptions& limits) {
        int irregular = 0, high = 0, low = 255;
        const int dx = gray.cols / 16, dy = gray.rows / 12;
        for (int j = 1; j < 11; ++j) {
            const auto* row = gray.ptr<uchar>(j * dy);
            const auto* near = gray.ptr<uchar>(j * dy + 2);
            const auto* above = gray.ptr<uchar>((j - 1) * dy);
            const auto* below = gray.ptr<uchar>((j + 1) * dy);
            for (int i = 1; i < 15; ++i) {
                const int x = i * dx, v = row[x];
                if (std::max(std::abs(near[x] - v), std::abs(row[x + 2] - v)) > limits.sample_step_)
                    return false;
                high = std::max(high, v);
                low = std::min(low, v);
                const int cx = std::abs(2 * v - row[x - dx] - row[x + dx]);
                const int cy = std::abs(2 * v - above[x] - below[x]);
                irregular += std::max(cx, cy) > limits.illumination_curvature_;
                if (irregular > limits.maximum_irregular_samples_)
                    return false;
            }
        }
        return high - low >= limits.minimum_span_ && high - low <= limits.maximum_span_;
    }

    static bool native_steps_are_quiet(const cv::Mat& gray,
                                       const CpuDirectionalFieldOptions& limits) {
        for (int y = 0; y < gray.rows; ++y) {
            const auto* row = gray.ptr<uchar>(y);
            const auto* below = gray.ptr<uchar>(std::min(y + 2, gray.rows - 1));
            int x = 0;
#if CV_SIMD128
            auto peak = cv::v_setzero_u8(), corner = cv::v_setzero_u8();
            for (; x + 18 <= gray.cols; x += 16) {
                const auto center = cv::v_load(row + x);
                const auto dx = cv::v_absdiff(center, cv::v_load(row + x + 2));
                const auto dy = cv::v_absdiff(center, cv::v_load(below + x));
                peak = cv::v_max(peak, cv::v_max(dx, dy));
                corner = cv::v_max(corner, cv::v_min(dx, dy));
            }
            if (cv::v_reduce_max(peak) > limits.native_step_ ||
                cv::v_reduce_max(corner) > limits.native_corner_step_)
                return false;
#endif
            for (; x < gray.cols; ++x) {
                const int dx = std::abs(row[x] - row[std::min(x + 2, gray.cols - 1)]);
                const int dy = std::abs(row[x] - below[x]);
                if (std::max(dx, dy) > limits.native_step_ ||
                    std::min(dx, dy) > limits.native_corner_step_)
                    return false;
            }
        }
        return true;
    }

    cv::Mat quarter_, padded_;
    cv::Size view_size_;
    std::array<std::uint16_t, 16 * 12> signature_{};
};
}  // namespace aruco3cuda::cpu::detail
