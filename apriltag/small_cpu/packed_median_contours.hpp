// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "guide_contours.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aruco3cuda::apriltag_small_cpu::detail {

#if defined(__AVX2__)
// Each bit corresponds to one binary guide pixel. The majority and parity of
// a vertical three-pixel column are the high and low bits of its count.
struct MedianColumnCounts {
    std::uint64_t low;
    std::uint64_t high;
};

inline std::uint64_t majority_bits(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    return (a & b) | (c & (a ^ b));
}

inline void median_words(const std::uint64_t* above, const std::uint64_t* row,
                         const std::uint64_t* below, int words, std::uint64_t* filtered) {
    const auto column_counts = [&](int j) -> MedianColumnCounts {
        return {above[j] ^ row[j] ^ below[j], majority_bits(above[j], row[j], below[j])};
    };
    auto center = column_counts(0);
    // Replicate the first and last input columns across the word boundary.
    MedianColumnCounts previous{center.low << 63, center.high << 63};
    for (int j = 0; j < words; ++j) {
        const auto next = j + 1 < words ? column_counts(j + 1)
                                        : MedianColumnCounts{center.low >> 63, center.high >> 63};
        const auto low_left = (center.low << 1) | (previous.low >> 63);
        const auto low_right = (center.low >> 1) | (next.low << 63);
        const auto high_left = (center.high << 1) | (previous.high >> 63);
        const auto high_right = (center.high >> 1) | (next.high << 63);
        // Five votes require three pairs, two pairs and any odd vote, or
        // one pair and three odd votes. All columns use their original counts.
        filtered[j] =
                (high_left & center.high & high_right) |
                (majority_bits(high_left, center.high, high_right) &
                 (low_left | center.low | low_right)) |
                ((high_left | center.high | high_right) & (low_left & center.low & low_right));
        previous = center;
        center = next;
    }
}

// Fill unused input bits with the final visible pixel for the replicated median
// boundary. The contour scanner receives zero padding after the median.
inline std::uint64_t pack_replicated_tail(const std::uint8_t* pixels, int length) {
    std::uint64_t word = 0;
    int x = 0;
    if (length >= 32) {
        const auto block = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pixels));
        word = static_cast<std::uint32_t>(_mm256_movemask_epi8(block));
        x = 32;
    }
    if (length - x >= 16) {
        const auto block = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixels + x));
        word |= std::uint64_t(_mm_movemask_epi8(block)) << x;
        x += 16;
    }
    for (; x < length; ++x)
        word |= std::uint64_t(pixels[x] >> 7) << x;
    if (pixels[length - 1] & 128)
        word |= ~std::uint64_t{0} << length;
    return word;
}

inline void pack_guide_row(const std::uint8_t* pixels, int width, std::uint64_t* out) {
    const int full = width / 64, tail = width % 64;
    for (int j = 0; j < full; ++j) {
        const auto* block = reinterpret_cast<const __m256i*>(pixels + 64 * j);
        const auto low =
                static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_loadu_si256(block)));
        const auto high =
                static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_loadu_si256(block + 1)));
        out[j] = low | (std::uint64_t(high) << 32);
    }
    if (tail)
        out[full] = pack_replicated_tail(pixels + 64 * full, tail);
}

inline void trace_packed_median(cv::Size size, const std::vector<std::uint64_t>& source,
                                std::vector<std::uint64_t>& filtered,
                                aruco3cuda::cpu::detail::ContourScanner& scanner,
                                std::vector<std::vector<cv::Point>>& contours) {
    const int full = size.width / 64, tail = size.width % 64;
    const int words = full + (tail != 0);
    for (int y = 0; y < size.height; ++y) {
        const auto offset = std::size_t(y) * words;
        const auto* row = source.data() + offset;
        median_words(y ? row - words : row, row, y + 1 < size.height ? row + words : row, words,
                     filtered.data() + offset);
        if (tail)
            filtered[offset + full] &= (std::uint64_t{1} << tail) - 1;
    }
    contours.clear();
    scanner.for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(
            size, filtered, [&](const std::vector<cv::Point>& path) {
                const auto box = cv::boundingRect(path);
                if (std::min(box.width, box.height) >= kMinimumGuideContourSide)
                    contours.push_back(path);
            });
    std::reverse(contours.begin(), contours.end());
}

inline bool try_packed_median_contours(const cv::Mat& input,
                                       aruco3cuda::cpu::detail::ContourScanner& scanner,
                                       std::vector<std::vector<cv::Point>>& contours) {
    if (!cv::useOptimized() || cv::getNumThreads() != 1 || input.empty())
        return false;
    const int full = input.cols / 64, tail = input.cols % 64;
    const int words = full + (tail != 0);
    std::vector<std::uint64_t> source(std::size_t(input.rows) * words), filtered(source.size());
    for (int y = 0; y < input.rows; ++y) {
        const auto* pixels = input.ptr<std::uint8_t>(y);
        auto* out = source.data() + std::size_t(y) * words;
        pack_guide_row(pixels, input.cols, out);
    }
    trace_packed_median(input.size(), source, filtered, scanner, contours);
    return true;
}
#endif
}  // namespace aruco3cuda::apriltag_small_cpu::detail
