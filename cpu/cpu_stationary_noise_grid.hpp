// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "geometry.hpp"
#include "guide_average.hpp"
#include "noisy_ink.hpp"
#include "tag_codebook.hpp"

#include <array>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <vector>
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace noise_grid {
namespace family = apriltag_small_cpu;

// The noise survey selects either all eight rows or the four odd rows of each 8x8 cell.
template <int rows>
/// Average four odd rows or all eight rows in complete 8×8 source tiles.
/// @param gray Native Gray8 input.
/// @param guide Destination Gray8 grid.
/// Ownership: caller supplies distinct input and output storage. Synchronization: synchronous.
/// Example input: a constant 64×64 image. Example output: an 8×8 guide with the same intensity.
inline void sample_guide(const cv::Mat& gray, cv::Mat& guide) {
    static_assert(rows == 4 || rows == 8);
    guide.create(gray.rows / 8, gray.cols / 8, CV_8U);
    for (int y = 0; y < guide.rows; ++y) {
        auto* out = guide.ptr<unsigned char>(y);
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        for (; x + 8 <= guide.cols; x += 8) {
            uint16x8_t acc[4] = {vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0)};
            for (int r = 0; r < rows; ++r) {
                const auto* col =
                        gray.ptr<unsigned char>(y * 8 + (rows == 4 ? 1 + r * 2 : r)) + x * 8;
                for (int i = 0; i < 4; ++i)
                    acc[i] = vpadalq_u8(acc[i], vld1q_u8(col + i * 16));
            }
            const auto lo = vpaddq_u16(vpaddq_u16(acc[0], acc[1]), vpaddq_u16(acc[2], acc[3]));
            vst1_u8(out + x, vrshrn_n_u16(lo, rows == 4 ? 5 : 6));
        }
#elif defined(__AVX2__)
        const auto zero = _mm256_setzero_si256();
        const auto rounding = _mm256_set1_epi64x(4 * rows);
        const auto indices = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
        const auto averages = [&](const __m256i sums) {
            const auto rounded = _mm256_srli_epi16(sums, rows == 4 ? 5 : 6);
            return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(rounded, indices));
        };
        for (; x + 8 <= guide.cols; x += 8) {
            auto left = rounding, right = rounding;
            for (int r = 0; r < rows; ++r) {
                const auto* row = gray.ptr<uchar>(y * 8 + (rows == 4 ? 2 * r + 1 : r)) + x * 8;
                // Each SAD lane accumulates exactly one eight-column cell.
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
                const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 32));
                left = _mm256_add_epi16(left, _mm256_sad_epu8(a, zero));
                right = _mm256_add_epi16(right, _mm256_sad_epu8(b, zero));
            }
            const auto words = _mm_packus_epi32(averages(left), averages(right));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x),
                             _mm_packus_epi16(words, _mm_setzero_si128()));
        }
#endif
        for (; x < guide.cols; ++x) {
            int v = 0;
            for (int r = 0; r < rows; ++r) {
                const auto* row =
                        gray.ptr<unsigned char>(y * 8 + (rows == 4 ? 1 + r * 2 : r)) + x * 8;
                for (int k = 0; k < 8; ++k)
                    v += row[k];
            }
            out[x] = (v + 4 * rows) / (8 * rows);
        }
    }
}

// Saturate individual Laplacian samples so a few printed edges cannot select this path.
/// @param gray Native Gray8 frame.
/// @param minimum_residual Mean absolute Laplacian threshold.
/// @return True when the survey passes the global and all four quadrant thresholds.
/// Ownership: borrows the frame. Synchronization: synchronous.
/// Example input: a uniform field and positive threshold. Example output: false.
inline bool distributed_read_noise(const cv::Mat& gray, int minimum_residual) {
    if (!minimum_residual || gray.rows < 32 || gray.cols < 32)
        return false;
    std::array<int, 4> sums{}, counts{};
    const int step_y = gray.rows / 16, step_x = std::max(1, gray.cols / 24);
    for (int y = 3; y < gray.rows - 1; y += step_y) {
        const auto* above = gray.ptr<uchar>(y - 1);
        const auto* row = gray.ptr<uchar>(y);
        const auto* below = gray.ptr<uchar>(y + 1);
        for (int x = 3; x < gray.cols - 1; x += step_x) {
            const int quadrant = 2 * (y >= gray.rows / 2) + (x >= gray.cols / 2);
            const int residual = 4 * row[x] - row[x - 1] - row[x + 1] - above[x] - below[x];
            sums[quadrant] += std::min(3 * minimum_residual, std::abs(residual));
            ++counts[quadrant];
        }
    }
    const int quadrant_floor = (4 * minimum_residual + 4) / 5;
    for (int i = 0; i < 4; ++i)
        if (sums[i] < quadrant_floor * counts[i])
            return false;
    return std::accumulate(sums.begin(), sums.end(), 0) >=
           minimum_residual * std::accumulate(counts.begin(), counts.end(), 0);
}

// Reject a patterned substrate before the full noise survey. Four separated native
// neighborhoods test whether a moderately noisy scene has a locally uniform surround.
/// @param gray Native Gray8 frame.
/// @param maximum_range Maximum local variation in luma levels.
/// @return True when two separated neighborhoods satisfy the range limit.
/// Ownership: borrows the frame. Synchronization: synchronous.
/// Example input: a uniform 128×128 frame. Example output: true.
inline bool has_matte_surround(const cv::Mat& gray, int maximum_range) {
    const int radius = std::min({40, gray.rows / 16, gray.cols / 24});
    if (radius < 2)
        return false;
    const auto sum = [&](int x, int y) {
        const auto* a = gray.ptr<uchar>(y) + x;
        const auto* b = gray.ptr<uchar>(y + 1) + x;
        return a[0] + a[1] + b[0] + b[1];
    };
    int quiet = 0;
    for (int y : {gray.rows / 4, 3 * gray.rows / 4}) {
        for (int x : {gray.cols / 4, 3 * gray.cols / 4}) {
            const std::array<int, 5> samples = {sum(x, y), sum(x - radius, y), sum(x + radius, y),
                                                sum(x, y - radius), sum(x, y + radius)};
            const auto range = std::minmax_element(samples.begin(), samples.end());
            if (*range.second - *range.first <= 4 * maximum_range && ++quiet == 2)
                return true;
        }
    }
    return false;
}

// Keep the initially searched field at both guide scales. A fading print can move
// the adaptive mean by small steps without crossing the inter-frame threshold.
/// Preserve the initial brightness of a stationary field for gradual-arrival checks.
/// Ownership: owns copies of its reference and work images. Synchronization: synchronous, with
/// one frame at a time per anchor (applies to all public member functions).
/// Example input: a slowly darkening patch. Example output: the original local background.
class BackgroundAnchor {
public:
    /// Capture a new background at guide and coarse resolution.
    /// @param guide Current empty-field guide.
    /// Example input: a uniform guide. Example output: independent stored reference images.
    void set(const cv::Mat& guide) {
        guide.copyTo(initial_);
        family::detail::average_gray4x4(guide, initial_means_);
    }

    /// Restore bounded darkening regions after removing broad illumination changes.
    /// @param guide Mutable adaptive background matching the anchor size.
    /// @param difference Minimum brightness change, in levels, before coarse scaling.
    /// @param maximum_fraction Upper fraction of the coarse grid covered by a change.
    /// Example input: uniform brightness drift. Example output: no local restoration.
    void restore_local_darkening(cv::Mat& guide, int difference, float maximum_fraction) {
        constexpr int scale = 4;
        family::detail::average_gray4x4(guide, means_);
        cv::subtract(initial_means_, means_, drift_, cv::noArray(), CV_16S);
        // Subtract the broad brightness shift so a changing illumination gradient
        // does not restore the entire old field. Each cell spans 32 native pixels.
        cv::blur(drift_, surround_, {5, 5});
        cv::subtract(drift_, surround_, darkening_);
        cv::compare(darkening_, std::max(1, (difference + 1) / 2), mask_, cv::CMP_GE);
        if (!cv::countNonZero(mask_))
            return;
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours) {
            const auto box = cv::boundingRect(contour);
            if (box.area() < 2 || box.area() > maximum_fraction * mask_.total())
                continue;
            constexpr int margin = scale + 1;
            const cv::Rect region =
                    cv::Rect(scale * box.x - margin, scale * box.y - margin,
                             scale * box.width + 2 * margin, scale * box.height + 2 * margin) &
                    cv::Rect({}, guide.size());
            initial_(region).copyTo(guide(region));
        }
    }

private:
    cv::Mat initial_, initial_means_, means_, drift_, surround_, darkening_, mask_;
};

// Update stable background cells only after all foreground changes have been explained.
inline void update_background(cv::Mat& reference, const cv::Mat& current,
                              const cv::Mat& foreground) {
    for (int y = 0; y < reference.rows; ++y) {
        auto* base = reference.ptr<uchar>(y);
        const auto* row = current.ptr<uchar>(y);
        const auto* mask = foreground.ptr<uchar>(y);
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        for (; x + 16 <= reference.cols; x += 16) {
            const auto old = vld1q_u8(base + x);
            const auto mean = vrhaddq_u8(old, vld1q_u8(row + x));
            vst1q_u8(base + x, vbslq_u8(vld1q_u8(mask + x), old, mean));
        }
#endif
        for (; x < reference.cols; ++x)
            if (!mask[x])
                base[x] = (base[x] + row[x] + 1) / 2;
    }
}

inline std::optional<family::Detection> read_contour(const cv::Mat& crop, const cv::Mat& filtered,
                                                     const std::vector<cv::Point>& contour,
                                                     const family::ReadNoiseConfig& noise,
                                                     int minimum_side) {
    const auto box = cv::boundingRect(contour);
    if (box.width < minimum_side || box.height < minimum_side)
        return {};
    std::vector<cv::Point> hull, polygon;
    cv::convexHull(contour, hull);
    cv::approxPolyDP(hull, polygon, .035 * cv::arcLength(hull, true), true);
    if (polygon.size() != 4 ||
        std::abs(cv::contourArea(polygon)) < .625 * minimum_side * minimum_side)
        return {};
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    family::detail::Quad seed;
    std::copy(polygon.begin(), polygon.end(), seed.begin());
    const auto center = .25F * (seed[0] + seed[1] + seed[2] + seed[3]);
    cv::Mat fine;
    for (float scale : {1.F, .97F, 1.03F, .94F, 1.06F}) {
        auto corners = seed;
        for (auto& point : corners)
            point = center + (point - center) * scale;
        family::detail::refine_quad(filtered, corners, false);
        const auto decoded =
                family::detail::decode(filtered, corners, 26, noise.minimum_contrast_, 2);
        if (decoded.id < 0)
            continue;
        std::rotate(corners.begin(), corners.begin() + (4 - decoded.rotation) % 4, corners.end());
        family::Detection tag{decoded.id, corners, decoded.distance};
        if (!family::detail::fit_noisy_grid(filtered, noise, tag) ||
            !family::detail::verify_payload(filtered, tag.corners_px_, tag.id_, 26,
                                            noise.minimum_contrast_, 1))
            continue;
        // Check the fitted word again on a smaller footprint in the current native image.
        if (fine.empty())
            cv::blur(crop, fine, {3, 3}, {-1, -1}, cv::BORDER_ISOLATED | cv::BORDER_REPLICATE);
        if (family::detail::verify_payload(fine, tag.corners_px_, tag.id_, 26,
                                           noise.minimum_contrast_, 2))
            return tag;
    }
    return {};
}

inline void append_residual_prints(const cv::Mat& crop, const cv::Mat& filtered,
                                   const cv::Mat& background, const family::ReadNoiseConfig& noise,
                                   int difference, int minimum_side,
                                   std::vector<family::Detection>& tags) {
    cv::Mat residual, mask;
    cv::subtract(background, filtered, residual);
    for (const int threshold : {difference, std::max(1, difference - 1), difference + 1}) {
        cv::threshold(residual, mask, threshold, 255, cv::THRESH_BINARY);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, {});
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours)
            if (auto tag = read_contour(crop, filtered, contour, noise, minimum_side))
                tags.push_back(*tag);
        if (!tags.empty())
            return;
    }
}
}  // namespace noise_grid
}  // namespace aruco3cuda::cpu::detail
