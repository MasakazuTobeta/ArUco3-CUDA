// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_bands.hpp"
#include "cpu_gray_bits.hpp"

#include <algorithm>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
using Word = std::uint64_t;

// Zero guard words let paired edges cross a 64-pixel boundary.
inline void pack_dark_row(const std::uint8_t* pixels, int width, int threshold,
                          std::vector<Word>& row) {
    row.assign(static_cast<std::size_t>((width + 63) / 64) + 2, 0);
    int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    const GrayComparisonBits comparison;
    const auto limit = vdupq_n_u8(static_cast<std::uint8_t>(threshold));
    for (; x + 64 <= width; x += 64) {
        const auto dark = [&](int offset) {
            return vcltq_u8(vld1q_u8(pixels + x + offset), limit);
        };
        row[x / 64 + 1] = comparison.pack(dark(0), dark(16), dark(32), dark(48));
    }
#elif defined(__SSE2__)
    const auto sign = _mm_set1_epi8(static_cast<char>(0x80));
    const auto limit = _mm_set1_epi8(static_cast<char>(threshold ^ 0x80));
    for (; x + 64 <= width; x += 64) {
        Word bits = 0;
        for (int offset = 0; offset < 64; offset += 16) {
            const auto bytes =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixels + x + offset));
            const auto dark = _mm_cmpgt_epi8(limit, _mm_xor_si128(bytes, sign));
            bits |= static_cast<Word>(static_cast<unsigned>(_mm_movemask_epi8(dark))) << offset;
        }
        row[x / 64 + 1] = bits;
    }
#endif
    for (; x < width; ++x)
        row[x / 64 + 1] |= Word(pixels[x] < threshold) << (x % 64);
}

inline Word leading(const std::vector<Word>& row, int i) {
    return row[i] & ~((row[i] << 2) | (row[i - 1] >> 62));
}
inline Word trailing(const std::vector<Word>& row, int i) {
    return row[i] & ~((row[i] >> 2) | (row[i + 1] << 62));
}
inline Word adjacent(Word edges) {
    return edges | (edges << 1) | (edges >> 1);
}
inline int first_bit(Word bits) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    int i = 0;
    while ((bits & 1U) == 0) {
        bits >>= 1;
        ++i;
    }
    return i;
#endif
}
inline int population(unsigned bits) {
    int count = 0;
    while (bits) {
        bits &= bits - 1;
        ++count;
    }
    return count;
}

// Find opposite outward grayscale transitions above and below the proposed row.
inline bool vertical_bounds(const cv::Mat& image, int center, int y, int width,
                            const CpuDistantPrintOptions& options, int& top, int& bottom) {
    const int nearest = std::max(3, width / 4), furthest = std::min(39, 2 * width + 3);
    int above = 0, below = 0;
    const auto edge = [&](int inner, int outer) {
        const int dark = image.ptr<std::uint8_t>(inner)[center],
                  light = image.ptr<std::uint8_t>(outer)[center];
        return dark < options.dark_threshold_ && light >= options.dark_threshold_ &&
               light - dark >= options.border_edge_contrast_;
    };
    for (int d = nearest; d < furthest && (!above || !below); ++d) {
        if (!above && y - d >= 2 && edge(y - d, y - d - 2))
            above = d;
        if (!below && y + d + 2 < image.rows && edge(y + d, y + d + 2))
            below = d;
    }
    if (!above || !below || above + below > 2 * width + 4 || above + below < width / 2 ||
        std::max(above, below) > 3 * std::min(above, below))
        return false;
    top = y - above;
    bottom = y + below;
    return true;
}

inline bool supports_print(const cv::Mat& image, int left, int right, int top, int bottom,
                           const CpuDistantPrintOptions& options) {
    const int width = right - left, height = bottom - top, gradient = options.border_edge_contrast_;
    int votes = 0;
    for (int k = 1; k <= 3; ++k) {
        const int x = left + width * k / 4, y = top + height * k / 4;
        const auto* row = image.ptr<std::uint8_t>(y);
        votes += row[left - 2] > std::min(row[left], row[left + 1]) + gradient;
        votes += row[right + 2] > std::min(row[right], row[right - 1]) + gradient;
        votes += image.ptr<std::uint8_t>(top - 2)[x] >
                 std::min(image.ptr<std::uint8_t>(top)[x], image.ptr<std::uint8_t>(top + 1)[x]) +
                         gradient;
        votes += image.ptr<std::uint8_t>(bottom + 2)[x] >
                 std::min(image.ptr<std::uint8_t>(bottom)[x],
                          image.ptr<std::uint8_t>(bottom - 1)[x]) +
                         gradient;
    }
    if (votes < options.band_edge_votes_)
        return false;
    // A 4x4 sample of the payload must vary in both directions. Also check that
    // the native border is darker than its immediate surroundings.
    const int threshold = options.dark_threshold_;
    int horizontal = 0, vertical = 0, previous = 0, ink = 0, outer_light = 0, inner_dark = 0;
    for (int j = 0; j < 4; ++j) {
        const int y = top + (2 * j + 3) * height / 12, x = left + (2 * j + 3) * width / 12;
        const auto* row = image.ptr<std::uint8_t>(y);
        int current = 0;
        for (int k = 0; k < 4; ++k)
            current |= int(row[left + (2 * k + 3) * width / 12] < threshold) << k;
        horizontal += population(static_cast<unsigned>((current ^ (current >> 1)) & 7));
        if (j)
            vertical += population(static_cast<unsigned>(current ^ previous));
        ink += population(static_cast<unsigned>(current));
        previous = current;
        outer_light += (row[left - 2] >= threshold) + (row[right + 2] >= threshold) +
                       (image.ptr<std::uint8_t>(top - 2)[x] >= threshold) +
                       (image.ptr<std::uint8_t>(bottom + 2)[x] >= threshold);
        inner_dark += (row[left] < threshold || row[left + 1] < threshold) +
                      (row[right] < threshold || row[right - 1] < threshold) +
                      (image.ptr<std::uint8_t>(top)[x] < threshold ||
                       image.ptr<std::uint8_t>(top + 1)[x] < threshold) +
                      (image.ptr<std::uint8_t>(bottom)[x] < threshold ||
                       image.ptr<std::uint8_t>(bottom - 1)[x] < threshold);
    }
    return std::min(horizontal, vertical) >= 2 && ink >= 2 && ink <= 14 && outer_light >= 4 &&
           inner_dark >= 7;
}

}  // namespace

void DistantPrintBands::find(const cv::Mat& image, const CpuDistantPrintOptions& config,
                             const std::vector<std::pair<int, int>>& bands,
                             std::vector<cv::Rect>& windows) {
    const int words = (image.cols + 63) / 64;
    this->starts_.assign(words + 2, 0);
    this->ends_.assign(words + 2, 0);
    this->covered_.create((image.rows + 3) / 4, (image.cols + 3) / 4, CV_8U);
    this->covered_.setTo(0);
    for (int y = 4; y + 4 < image.rows; y += config.row_stride_px_) {
        if (std::none_of(bands.begin(), bands.end(),
                         [y](const auto& band) { return y >= band.first && y <= band.second; }))
            continue;
        for (int k = 0; k < 3; ++k)
            pack_dark_row(image.ptr<std::uint8_t>(y + (k - 1) * 2), image.cols,
                          config.dark_threshold_, this->rows_[k]);
        for (int i = 1; i <= words; ++i) {
            this->starts_[i] = leading(this->rows_[1], i) & adjacent(leading(this->rows_[0], i)) &
                               adjacent(leading(this->rows_[2], i));
            this->ends_[i] = trailing(this->rows_[1], i) & adjacent(trailing(this->rows_[0], i)) &
                             adjacent(trailing(this->rows_[2], i));
        }
        for (int i = 1; i <= words; ++i)
            for (Word starts = this->starts_[i]; starts; starts &= starts - 1) {
                const int bit = first_bit(starts), left = 64 * (i - 1) + bit;
                if (left < 3 || left + 8 >= image.cols)
                    continue;
                Word ends = this->ends_[i] >> bit;
                if (bit)
                    ends |= this->ends_[i + 1] << (64 - bit);
                ends &= ((Word(1) << config.maximum_border_span_px_) - 1) & ~Word(63);
                for (int tries = 0; ends && tries < 6; ++tries, ends &= ends - 1) {
                    const int width = first_bit(ends), right = left + width,
                              center = (left + right) / 2;
                    if (right + 3 >= image.cols ||
                        this->covered_.ptr<std::uint8_t>(y / 4)[center / 4])
                        continue;
                    const auto* row = image.ptr<std::uint8_t>(y);
                    if (row[left - 2] - row[left] < config.border_edge_contrast_ ||
                        row[right + 2] - row[right] < config.border_edge_contrast_)
                        continue;
                    int top = 0, bottom = 0;
                    if (!vertical_bounds(image, center, y, width, config, top, bottom) ||
                        !supports_print(image, left, right, top, bottom, config))
                        continue;
                    const int halo = config.band_padding_px_;
                    windows.push_back(cv::Rect(left - halo, top - halo, width + 2 * halo + 1,
                                               bottom - top + 2 * halo + 1) &
                                      cv::Rect({}, image.size()));
                    const auto occupied =
                            cv::Rect(left / 4, top / 4, (width + 3) / 4, (bottom - top + 3) / 4) &
                            cv::Rect({}, this->covered_.size());
                    this->covered_(occupied).setTo(1);
                }
            }
    }
}
}  // namespace aruco3cuda::cpu::detail
