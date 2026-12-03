// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace aruco3cuda::cpu::detail {

/// Within three errors, at least one of four disjoint bytes matches exactly.
/// Its bucket preserves the dictionary search order for IDs and rotations.
/// Ownership: owns byte buckets and their ordered entry indices.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: the four rotations of each dictionary word.
/// Example output: four byte indexes for bounded-distance lookup.
class DictionaryByteIndex {
public:
    using Words = std::vector<std::array<std::uint64_t, 4>>;

    /// Build or replace the ordered byte buckets.
    /// @param words Four rotated codes for each dictionary ID.
    /// Example input: one ID with four orientations.
    /// Example output: four indexed entries per byte position.
    void initialize(const Words& words) {
        for (unsigned group = 0; group < groups_.size(); ++group) {
            auto& table = groups_[group];
            table.ends_.fill(0);
            for (const auto& rotations : words)
                for (const auto word : rotations)
                    ++table.ends_[byte(word, group) + 1];
            for (unsigned i = 1; i < table.ends_.size(); ++i)
                table.ends_[i] += table.ends_[i - 1];
            auto cursor = table.ends_;
            table.entries_.resize(words.size() * 4);
            int entry = 0;
            for (const auto& rotations : words)
                for (const auto word : rotations)
                    table.entries_[cursor[byte(word, group)]++] = entry++;
        }
    }

    template <class Distance>
    bool lookup(std::uint64_t observation, int maximum, Distance distance, int* id,
                int* rotation) const {
        int best_id = -1, best_rotation = 0, best_distance = 0;
        for (unsigned group = 0; group < groups_.size(); ++group) {
            const auto& table = groups_[group];
            const auto key = byte(observation, group);
            for (int i = table.ends_[key]; i < table.ends_[key + 1]; ++i) {
                const int entry = table.entries_[i];
                const int candidate = entry / 4, angle = entry % 4;
                if (best_id >= 0 && candidate > best_id)
                    break;
                const int errors = distance(candidate, angle);
                if (errors > maximum)
                    continue;
                if (candidate != best_id || errors < best_distance ||
                    (errors == best_distance && angle < best_rotation)) {
                    best_id = candidate;
                    best_rotation = angle;
                    best_distance = errors;
                }
            }
        }
        if (best_id < 0)
            return false;
        *id = best_id;
        *rotation = best_rotation;
        return true;
    }

private:
    static unsigned byte(std::uint64_t word, unsigned group) {
        return static_cast<unsigned>((word >> (8 * group)) & 255U);
    }
    struct Group {
        std::array<int, 257> ends_{};
        std::vector<int> entries_;
    };
    std::array<Group, 4> groups_{};
};
}  // namespace aruco3cuda::cpu::detail
