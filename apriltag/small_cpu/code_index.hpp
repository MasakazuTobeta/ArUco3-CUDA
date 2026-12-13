// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>

namespace aruco3cuda::apriltag_small_cpu::detail {

constexpr int kCodeIndexWordBits = 12;
constexpr int kCodeIndexBucketCount = 1 << kCodeIndexWordBits;
constexpr int kCodeIndexGroupCount = 3;
constexpr int kTag36h11RotationCount = 4 * 587;
constexpr int kCodeIndexEntryCount = (1 + kCodeIndexWordBits) * kTag36h11RotationCount;

struct CodeIndexGroup {
    std::uint16_t offsets_[kCodeIndexBucketCount + 1];
    std::uint16_t exact_end_[kCodeIndexBucketCount];
    std::uint16_t indices_[kCodeIndexEntryCount];
};

using CodeIndexGroups = std::array<CodeIndexGroup, kCodeIndexGroupCount>;

extern const CodeIndexGroups kCodeIndexGroups;

constexpr int code_index_word(std::uint64_t code, int group) {
    return (code >> (kCodeIndexWordBits * group)) & (kCodeIndexBucketCount - 1);
}

// Clipped tags probe exact chunks whose bits are all visible. Buckets contain
// ascending dictionary indices so the decoder visits them in original order.
constexpr int kBorderCodeIndexWordBits = 6;
constexpr int kBorderCodeIndexBucketCount = 1 << kBorderCodeIndexWordBits;
constexpr int kBorderCodeIndexGroupCount = 6;

struct BorderCodeIndexGroup {
    std::uint16_t offsets_[kBorderCodeIndexBucketCount + 1];
    std::uint16_t indices_[kTag36h11RotationCount];
};

using BorderCodeIndexGroups = std::array<BorderCodeIndexGroup, kBorderCodeIndexGroupCount>;

extern const BorderCodeIndexGroups kBorderCodeIndexGroups;

constexpr int border_code_index_word(std::uint64_t code, int group) {
    return (code >> (kBorderCodeIndexWordBits * group)) & (kBorderCodeIndexBucketCount - 1);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
