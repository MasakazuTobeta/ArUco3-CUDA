// SPDX-License-Identifier: Apache-2.0
#include "code_index.hpp"

#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

static_assert(kCodeIndexEntryCount <= std::numeric_limits<std::uint16_t>::max());

constexpr CodeIndexGroup make_group(int group) {
    // The literals are read only during constant evaluation. The dictionary
    // translation unit owns the runtime copy of the words.
    constexpr std::uint64_t kCodewords[] = {
#include "../../src/dictionary/generated/dict_apriltag_36h11_codes.inc"
    };
    static_assert(sizeof(kCodewords) / sizeof(kCodewords[0]) == kTag36h11RotationCount);

    // Pack the exact-word buckets in index order. A fixed histogram and prefix
    // sum keep construction linear and avoid compile-time allocation or sort.
    std::uint16_t cursor[kCodeIndexBucketCount] = {};
    for (auto code : kCodewords)
        ++cursor[code_index_word(code, group)];

    std::uint16_t start[kCodeIndexBucketCount + 1] = {};
    for (int word = 0; word < kCodeIndexBucketCount; ++word) {
        start[word + 1] = start[word] + cursor[word];
        cursor[word] = start[word];
    }

    std::uint16_t exact[kTag36h11RotationCount] = {};
    for (int i = 0; i < kTag36h11RotationCount; ++i)
        exact[cursor[code_index_word(kCodewords[i], group)]++] = static_cast<std::uint16_t>(i);

    CodeIndexGroup result{};
    std::uint16_t next = 0;
    for (int word = 0; word < kCodeIndexBucketCount; ++word) {
        result.offsets_[word] = next;
        for (int i = start[word]; i < start[word + 1]; ++i)
            result.indices_[next++] = exact[i];
        result.exact_end_[word] = next;
        for (int bit = 0; bit < kCodeIndexWordBits; ++bit) {
            const int neighbor = word ^ (1 << bit);
            for (int i = start[neighbor]; i < start[neighbor + 1]; ++i)
                result.indices_[next++] = exact[i];
        }
    }
    result.offsets_[kCodeIndexBucketCount] = next;
    return result;
}

}  // namespace

extern constexpr CodeIndexGroups kCodeIndexGroups = {{make_group(0), make_group(1), make_group(2)}};
static_assert(kCodeIndexGroups[0].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);
static_assert(kCodeIndexGroups[1].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);
static_assert(kCodeIndexGroups[2].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);

}  // namespace aruco3cuda::apriltag_small_cpu::detail
