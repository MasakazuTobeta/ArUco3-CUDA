// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Checks grouped CPU option values against their configured ranges.
#pragma once

#include <initializer_list>
#include <limits>

namespace aruco3cuda::cpu::detail {

struct IntBounds {
    std::initializer_list<int> values;
    int minimum;
    int maximum = std::numeric_limits<int>::max();
};

inline bool within_bounds(std::initializer_list<IntBounds> limits) noexcept {
    for (const auto& range : limits)
        for (int value : range.values)
            if (value < range.minimum || value > range.maximum)
                return false;
    return true;
}

}  // namespace aruco3cuda::cpu::detail
