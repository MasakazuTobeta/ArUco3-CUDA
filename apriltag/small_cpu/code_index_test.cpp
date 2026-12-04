// SPDX-License-Identifier: Apache-2.0
#include "tag_codebook.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace aruco3cuda;
using namespace aruco3cuda::apriltag_small_cpu::detail;

bool check_spans(const MarkerCode* codes) {
    for (int group = 0; group < kCodeIndexGroupCount; ++group) {
        std::vector<std::vector<int>> exact(kCodeIndexBucketCount);
        for (int i = 0; i < kTag36h11RotationCount; ++i)
            exact[code_index_word(codes[i], group)].push_back(i);
        const auto& found = kCodeIndexGroups[group];
        int start = 0;
        for (int key = 0; key < kCodeIndexBucketCount; ++key) {
            if (found.offsets_[key] != start)
                return false;
            const auto equal_bucket = [&](int bucket) {
                const auto& expected = exact[bucket];
                if (start + int(expected.size()) > kCodeIndexEntryCount ||
                    !std::equal(expected.begin(), expected.end(), found.indices_ + start))
                    return false;
                start += static_cast<int>(expected.size());
                return true;
            };
            if (!equal_bucket(key) || found.exact_end_[key] != start)
                return false;
            for (int bit = 0; bit < kCodeIndexWordBits; ++bit)
                if (!equal_bucket(key ^ (1 << bit)))
                    return false;
        }
        if (start != kCodeIndexEntryCount || found.offsets_[kCodeIndexBucketCount] != start)
            return false;
    }
    return true;
}

bool check_border_spans(const MarkerCode* codes) {
    static_assert(kBorderCodeIndexWordBits == 6);
    static_assert(kBorderCodeIndexBucketCount == 64);
    static_assert(kBorderCodeIndexGroupCount == 6);
    for (int group = 0; group < 6; ++group) {
        std::array<std::vector<int>, 64> expected;
        for (int index = 0; index < kTag36h11RotationCount; ++index) {
            const int word = static_cast<int>((codes[index] >> (6 * group)) & 63U);
            if (border_code_index_word(codes[index], group) != word)
                return false;
            expected[word].push_back(index);
        }
        const auto& found = kBorderCodeIndexGroups[group];
        std::array<bool, kTag36h11RotationCount> visited{};
        int next = 0;
        for (int word = 0; word < 64; ++word) {
            if (border_code_index_word(MarkerCode{static_cast<unsigned>(word)} << (6 * group),
                                       group) != word ||
                found.offsets_[word] != next)
                return false;
            const int end = found.offsets_[word + 1];
            if (end < next || end > kTag36h11RotationCount ||
                end - next != static_cast<int>(expected[word].size()))
                return false;
            for (int at = next; at < end; ++at) {
                const int index = found.indices_[at];
                if (index >= kTag36h11RotationCount || visited[index] ||
                    index != expected[word][at - next] ||
                    static_cast<int>((codes[index] >> (6 * group)) & 63U) != word)
                    return false;
                visited[index] = true;
            }
            next = end;
        }
        if (next != kTag36h11RotationCount ||
            !std::all_of(visited.begin(), visited.end(), [](bool value) { return value; }))
            return false;
    }
    return true;
}

std::pair<int, int> brute(MarkerCode word, int radius, const MarkerCode* codes) {
    for (int i = 0; i < kTag36h11RotationCount; ++i) {
        const auto distance = bit_count(word ^ codes[i]);
        if (distance <= radius)
            return {i, distance};
    }
    return {-1, kNoMatchDistance};
}

}  // namespace

int main() {
    const auto& dictionary = generated::kDictApriltag36h11Table;
    const auto* codes = dictionary.codes_;
    if (dictionary.code_count_ * 4 != kTag36h11RotationCount || !check_spans(codes)) {
        std::cerr << "Code-index span or traversal order mismatch\n";
        return 1;
    }
    if (!check_border_spans(codes)) {
        std::cerr << "Border-index span, coverage or traversal order mismatch\n";
        return 1;
    }

    MarkerCode state = UINT64_C(0xc2df209a70106c35);
    const auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    const auto check = [&](MarkerCode word) {
        for (int radius = 0; radius <= kRadius; ++radius)
            if (CodeIndex::match(word, radius) != brute(word, radius, codes))
                return false;
        return true;
    };
    for (int i = 0; i < kTag36h11RotationCount; ++i) {
        MarkerCode mask = 0;
        for (int n = 0; n <= 6; ++n) {
            if (!check(codes[i] ^ mask)) {
                std::cerr << "Near-word radius mismatch at rotation " << i << '\n';
                return 1;
            }
            if (n == 6)
                break;
            MarkerCode bit;
            do {
                bit = MarkerCode{1} << (next() % 36);
            } while ((mask & bit) != 0);
            mask |= bit;
        }
    }
    for (int i = 0; i < 4096; ++i)
        if (!check(next() & ((MarkerCode{1} << 36) - 1))) {
            std::cerr << "Random-word radius mismatch\n";
            return 1;
        }
    return 0;
}
