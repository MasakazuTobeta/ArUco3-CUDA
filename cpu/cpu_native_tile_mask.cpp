// SPDX-License-Identifier: Apache-2.0
#include "cpu_native_tile_mask.hpp"

#include <algorithm>
#include <array>
#include "cpu_gray_bits.hpp"
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
int threshold_for_range(int low, int high, const CpuNativeTileOptions& options) {
    const int floor = std::clamp(high / 2, options.dim_contrast_floor_, options.contrast_floor_);
    return high - low >= floor ? (low + high) / 2 : -1;
}

int tile_threshold(const cv::Mat& gray, const cv::Rect& tile, const CpuNativeTileOptions& options) {
    int low = 255, high = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    auto lowest = vdupq_n_u8(255), highest = vdupq_n_u8(0);
#endif
    for (int y = tile.y; y < tile.y + tile.height; y += 4) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        int x = tile.x;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        for (; x + 32 <= tile.x + tile.width; x += 32) {
            const auto samples = vld2q_u8(row + x).val[0];
            lowest = vminq_u8(lowest, samples);
            highest = vmaxq_u8(highest, samples);
        }
#endif
        for (; x < tile.x + tile.width; x += 2) {
            low = std::min(low, int(row[x]));
            high = std::max(high, int(row[x]));
        }
    }
#if defined(__aarch64__) && defined(__AARCH64EL__)
    low = std::min(low, int(vminvq_u8(lowest)));
    high = std::max(high, int(vmaxvq_u8(highest)));
#endif
    return threshold_for_range(low, high, options);
}

std::uint64_t retain_axial_neighbors(std::uint64_t value, std::uint64_t left, std::uint64_t right,
                                     std::uint64_t above, std::uint64_t below) {
    return value & ((left & right) | (above & below) | ((left | right) & (above | below)));
}

void pack_row(const std::uint8_t* top, const std::uint8_t* bottom, int width,
              const std::uint8_t* limits, std::uint64_t* output) {
    int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    const GrayComparisonBits comparison;
    for (; x + 64 <= width; x += 64) {
        const auto compare = [&](int offset) {
            const auto darker = vminq_u8(vld1q_u8(top + x + offset), vld1q_u8(bottom + x + offset));
            return vcltq_u8(darker, vdupq_n_u8(limits[(x + offset) / 16]));
        };
        output[x / 64] = comparison.pack(compare(0), compare(16), compare(32), compare(48));
    }
#elif defined(__SSE2__)
    for (; x + 64 <= width; x += 64) {
        std::uint64_t word = 0;
        for (int offset = 0; offset < 64; offset += 16) {
            const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(top + x + offset));
            const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bottom + x + offset));
            const auto darker = _mm_min_epu8(a, b);
            const auto limit = _mm_set1_epi8(static_cast<char>(limits[(x + offset) / 16]));
            const auto below = _mm_cmpeq_epi8(_mm_max_epu8(darker, limit), limit);
            const auto equal = _mm_cmpeq_epi8(darker, limit);
            const auto selected =
                    static_cast<std::uint16_t>(_mm_movemask_epi8(_mm_andnot_si128(equal, below)));
            word |= std::uint64_t(selected) << offset;
        }
        output[x / 64] = word;
    }
#endif
    for (; x < width; x += 64) {
        std::uint64_t word = 0;
        for (int i = x; i < std::min(x + 64, width); ++i)
            word |= std::uint64_t(std::min(top[i], bottom[i]) < limits[i / 16]) << (i - x);
        output[x / 64] = word;
    }
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
// Each word spans two 32-pixel tiles. Process neighboring words on the same
// source row to read a contiguous span before advancing to the next row.
template <int kWords, bool kFullTile>
void pack_tile_words(const cv::Mat& image, int x, int y, int rows,
                     const CpuNativeTileOptions& options, std::uint64_t* output, int row_words) {
    const int tile_rows = kFullTile ? 32 : rows;
    constexpr int kTiles = 2 * kWords;
    uint8x16_t lowest[kTiles], highest[kTiles];
    std::fill_n(lowest, kTiles, vdupq_n_u8(255));
    std::fill_n(highest, kTiles, vdupq_n_u8(0));
    for (int j = 0; j < tile_rows; j += 4) {
        const auto* row = image.ptr<std::uint8_t>(y + j) + x;
        for (int tile = 0; tile < kTiles; ++tile) {
            const auto even = vld2q_u8(row + 32 * tile).val[0];
            lowest[tile] = vminq_u8(lowest[tile], even);
            highest[tile] = vmaxq_u8(highest[tile], even);
        }
    }
    std::uint8_t limits[kTiles];
    uint8x16_t cutoffs[kTiles];
    for (int tile = 0; tile < kTiles; ++tile) {
        const int low = vminvq_u8(lowest[tile]), high = vmaxvq_u8(highest[tile]);
        limits[tile] = static_cast<std::uint8_t>(threshold_for_range(low, high, options) + 1);
        cutoffs[tile] = vdupq_n_u8(limits[tile]);
    }
    const GrayComparisonBits comparison;
    for (int j = 0; j < tile_rows; j += 2) {
        const auto* top = image.ptr<std::uint8_t>(y + j) + x;
        const int next_row = kFullTile ? y + j + 1 : std::min(y + j + 1, image.rows - 1);
        const auto* bottom = image.ptr<std::uint8_t>(next_row) + x;
        auto* target = output + static_cast<std::size_t>(j / 2) * row_words;
        for (int word = 0; word < kWords; ++word) {
            if (limits[2 * word] == 0 && limits[2 * word + 1] == 0) {
                target[word] = 0;
                continue;
            }
            const auto compare = [&](int offset) {
                const int column = 64 * word + offset;
                const auto darker = vminq_u8(vld1q_u8(top + column), vld1q_u8(bottom + column));
                return vcltq_u8(darker, cutoffs[2 * word + offset / 32]);
            };
            target[word] = comparison.pack(compare(0), compare(16), compare(32), compare(48));
        }
    }
}
#elif defined(__AVX2__)
int minimum_lane(__m256i samples) {
    const auto lanes =
            _mm_min_epu16(_mm256_castsi256_si128(samples), _mm256_extracti128_si256(samples, 1));
    return _mm_extract_epi16(_mm_minpos_epu16(lanes), 0);
}

template <int kWords, bool kFullTile>
void pack_tile_words(const cv::Mat& image, int x, int y, int rows,
                     const CpuNativeTileOptions& options, std::uint64_t* output, int row_words) {
    const auto low_byte = _mm256_set1_epi16(255);
    __m256i lowest[2 * kWords], highest[2 * kWords];
    for (int half = 0; half < 2 * kWords; ++half) {
        lowest[half] = low_byte;
        highest[half] = _mm256_setzero_si256();
    }
    const int row_count = kFullTile ? 32 : rows;
    for (int j = 0; j < row_count; j += 4) {
        const auto* row = image.ptr<std::uint8_t>(y + j) + x;
        for (int half = 0; half < 2 * kWords; ++half) {
            const auto pixels =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 32 * half));
            const auto samples = _mm256_and_si256(pixels, low_byte);
            lowest[half] = _mm256_min_epu16(lowest[half], samples);
            highest[half] = _mm256_max_epu16(highest[half], samples);
        }
    }
    bool needed[kWords]{};
    __m256i limit[2 * kWords];
    for (int half = 0; half < 2 * kWords; ++half) {
        const int low = minimum_lane(lowest[half]);
        const int high = 255 - minimum_lane(_mm256_xor_si256(highest[half], low_byte));
        const int level = threshold_for_range(low, high, options) + 1;
        needed[half / 2] |= level != 0;
        limit[half] = _mm256_set1_epi8(static_cast<char>(level ^ 128));
    }
    // Signed byte comparison after flipping the sign bit implements unsigned less-than.
    const auto bias = _mm256_set1_epi8(static_cast<char>(128));
    for (int j = 0; j < row_count; j += 2) {
        const auto* top = image.ptr<std::uint8_t>(y + j) + x;
        const int second_y = kFullTile ? y + j + 1 : std::min(y + j + 1, image.rows - 1);
        const auto* bottom = image.ptr<std::uint8_t>(second_y) + x;
        const auto pack = [&](int half) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(top + 32 * half));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bottom + 32 * half));
            const auto darker = _mm256_xor_si256(_mm256_min_epu8(a, b), bias);
            const auto below = _mm256_cmpgt_epi8(limit[half], darker);
            return static_cast<std::uint32_t>(_mm256_movemask_epi8(below));
        };
        auto* dest = output + static_cast<std::size_t>(j / 2) * row_words;
        for (int word = 0; word < kWords; ++word) {
            dest[word] =
                    needed[word] ? (std::uint64_t(pack(2 * word + 1)) << 32) | pack(2 * word) : 0;
        }
    }
}
#endif
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__AVX2__)
void pack_aligned_rows(const cv::Mat& image, int y, int rows, const CpuNativeTileOptions& options,
                       std::uint64_t* first, int words) {
    int word = 0;
    if (rows == 32) {
        for (; word + 1 < words; word += 2)
            pack_tile_words<2, true>(image, 64 * word, y, rows, options, first + word, words);
    }
    // The partial bottom tile and the final unpaired word share the edge path.
    for (; word < words; ++word)
        pack_tile_words<1, false>(image, 64 * word, y, rows, options, first + word, words);
}
#endif

void filter_tile_mask(int height, int words, const std::vector<std::uint64_t>& unfiltered,
                      std::vector<std::uint64_t>& bits) {
    // Two supporting axial neighbors retain a run through a corner or a straight border.
    bits.resize(unfiltered.size());
    std::copy_n(unfiltered.begin(), words, bits.begin());
    if (height > 1)
        std::copy_n(unfiltered.end() - words, words, bits.end() - words);
    for (int y = 1; y + 1 < height; ++y) {
        const auto offset = static_cast<std::size_t>(y) * words;
        const auto* current = unfiltered.data() + offset;
        const auto* above = current - words;
        const auto* below = current + words;
        auto* output = bits.data() + offset;
        const auto filter = [&](int x, std::uint64_t previous, std::uint64_t next) {
            const auto value = current[x];
            const auto left = (value << 1) | (previous >> 63);
            const auto right = (value >> 1) | (next << 63);
            return retain_axial_neighbors(value, left, right, above[x], below[x]);
        };
        output[0] = filter(0, 0, words > 1 ? current[1] : 0);
        for (int x = 1; x + 1 < words; ++x)
            output[x] = filter(x, current[x - 1], current[x + 1]);
        if (words > 1)
            output[words - 1] = filter(words - 1, current[words - 2], 0);
    }
}
}  // namespace

cv::Size NativeTileMask::build(const cv::Mat& image, const CpuNativeTileOptions& options,
                               std::vector<std::uint64_t>& bits) {
    const cv::Size size(image.cols, (image.rows + 1) / 2);
    const int words = (size.width + 63) / 64;
    if (words == 0 || size.height == 0) {
        bits.clear();
        return size;
    }
    const int side = options.tile_side_px_;
    unfiltered_.resize(static_cast<std::size_t>(words) * size.height);
    limits_.resize((size.width + 15) / 16);
    for (int y = 0; y < image.rows; y += side) {
        const int rows = std::min(side, image.rows - y);
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || defined(__AVX2__)
        if (side == 32 && size.width % 64 == 0) {
            auto* first = this->unfiltered_.data() + static_cast<std::size_t>(y / 2) * words;
            pack_aligned_rows(image, y, rows, options, first, words);
            continue;
        }
#endif
        for (int x = 0; x < image.cols; x += side) {
            const cv::Rect tile(x, y, std::min(side, image.cols - x), rows);
            // Zero rejects a tile. Otherwise the limit is exclusive, including in dim tiles.
            const auto limit = static_cast<std::uint8_t>(tile_threshold(image, tile, options) + 1);
            std::fill_n(limits_.begin() + x / 16, (tile.width + 15) / 16, limit);
        }
        for (int row = y; row < y + rows; row += 2) {
            const auto* top = image.ptr<std::uint8_t>(row);
            const auto* bottom = image.ptr<std::uint8_t>(std::min(row + 1, image.rows - 1));
            pack_row(top, bottom, image.cols, limits_.data(),
                     unfiltered_.data() + static_cast<std::size_t>(row / 2) * words);
        }
    }
    filter_tile_mask(size.height, words, this->unfiltered_, bits);
    return size;
}
void NativeTileMask::build_window(const cv::Mat& image, cv::Rect window,
                                  const CpuNativeTileOptions& options,
                                  std::vector<std::uint64_t>& bits) {
    CV_Assert(window.width > 0 && window.width <= 64 && window.height > 0 && window.height <= 64);
    const int side = options.tile_side_px_;
    const auto end = window.br();
    std::array<std::uint64_t, 64> raw;
    std::array<std::uint8_t, 64> limits;
    for (int y = window.y / side * side; y < end.y; y += side) {
        const int tile_height = std::min(side, image.rows - y);
        for (int x = window.x / side * side; x < end.x; x += side) {
            const cv::Rect tile(x, y, std::min(side, image.cols - x), tile_height);
            const auto limit = static_cast<std::uint8_t>(tile_threshold(image, tile, options) + 1);
            const auto within = tile & window;
            std::fill_n(limits.begin() + (within.x - window.x), within.width, limit);
        }
        for (int row = std::max(y, window.y); row < std::min(y + tile_height, end.y); ++row) {
            const auto* pixels = image.ptr<std::uint8_t>(row) + window.x;
            std::uint64_t word = 0;
            for (int x = 0; x < window.width; ++x)
                word |= static_cast<std::uint64_t>(pixels[x] < limits[x]) << x;
            raw[row - window.y] = word;
        }
    }
    bits.resize(window.height);
    bits.front() = raw.front();
    bits.back() = raw[window.height - 1];
    for (int y = 1; y + 1 < window.height; ++y) {
        const auto word = raw[y];
        bits[y] = retain_axial_neighbors(word, word << 1, word >> 1, raw[y - 1], raw[y + 1]);
    }
}
}  // namespace aruco3cuda::cpu::detail
