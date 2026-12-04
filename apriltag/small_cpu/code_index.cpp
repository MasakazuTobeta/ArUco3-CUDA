// SPDX-License-Identifier: Apache-2.0
#include "code_index.hpp"

#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

static_assert(kCodeIndexEntryCount <= std::numeric_limits<std::uint16_t>::max());

template <int kBucketCount>
struct ExactCodeIndexGroup {
    std::uint16_t offsets_[kBucketCount + 1];
    std::uint16_t indices_[kTag36h11RotationCount];
};

template <int kBucketCount, class Group, class Word>
constexpr Group make_exact_group(int group, Word key) {
    // The literals are read only during constant evaluation. The dictionary
    // translation unit owns the runtime copy of the words.
    constexpr std::uint64_t kCodewords[] = {
#include "../../src/dictionary/generated/dict_apriltag_36h11_codes.inc"
    };
    static_assert(sizeof(kCodewords) / sizeof(kCodewords[0]) == kTag36h11RotationCount);
    static_assert(kTag36h11RotationCount <= std::numeric_limits<std::uint16_t>::max());

    // Pack the exact-word buckets in index order. A fixed histogram and prefix
    // sum keep construction linear and avoid compile-time allocation or sort.
    std::uint16_t cursor[kBucketCount] = {};
    for (auto code : kCodewords)
        ++cursor[key(code, group)];

    Group result{};
    for (int word = 0; word < kBucketCount; ++word) {
        result.offsets_[word + 1] = result.offsets_[word] + cursor[word];
        cursor[word] = result.offsets_[word];
    }
    for (int i = 0; i < kTag36h11RotationCount; ++i)
        result.indices_[cursor[key(kCodewords[i], group)]++] = static_cast<std::uint16_t>(i);
    return result;
}

constexpr CodeIndexGroup make_group(int group) {
    const auto exact =
            make_exact_group<kCodeIndexBucketCount, ExactCodeIndexGroup<kCodeIndexBucketCount>>(
                    group, code_index_word);

    CodeIndexGroup result{};
    std::uint16_t next = 0;
    for (int word = 0; word < kCodeIndexBucketCount; ++word) {
        result.offsets_[word] = next;
        for (int i = exact.offsets_[word]; i < exact.offsets_[word + 1]; ++i)
            result.indices_[next++] = exact.indices_[i];
        result.exact_end_[word] = next;
        for (int bit = 0; bit < kCodeIndexWordBits; ++bit) {
            const int neighbor = word ^ (1 << bit);
            for (int i = exact.offsets_[neighbor]; i < exact.offsets_[neighbor + 1]; ++i)
                result.indices_[next++] = exact.indices_[i];
        }
    }
    result.offsets_[kCodeIndexBucketCount] = next;
    return result;
}

constexpr BorderCodeIndexGroup make_border_group(int group) {
    return make_exact_group<kBorderCodeIndexBucketCount, BorderCodeIndexGroup>(
            group, border_code_index_word);
}

constexpr bool border_groups_complete(const BorderCodeIndexGroups& groups) {
    for (const auto& group : groups)
        if (group.offsets_[kBorderCodeIndexBucketCount] != kTag36h11RotationCount)
            return false;
    return true;
}

}  // namespace

extern constexpr CodeIndexGroups kCodeIndexGroups = {{make_group(0), make_group(1), make_group(2)}};
static_assert(kCodeIndexGroups[0].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);
static_assert(kCodeIndexGroups[1].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);
static_assert(kCodeIndexGroups[2].offsets_[kCodeIndexBucketCount] == kCodeIndexEntryCount);

extern constexpr BorderCodeIndexGroups kBorderCodeIndexGroups = {{
        make_border_group(0),
        make_border_group(1),
        make_border_group(2),
        make_border_group(3),
        make_border_group(4),
        make_border_group(5),
}};
static_assert(border_groups_complete(kBorderCodeIndexGroups));

}  // namespace aruco3cuda::apriltag_small_cpu::detail
