// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO3CUDA_TRIORB_RENDER_HPP
#define ARUCO3CUDA_TRIORB_RENDER_HPP

#include <algorithm>
#include <cstdint>

namespace aruco3cuda::triorb {

/// Sample the center of a pixel in a TriOrb Arc marker.
///
/// @param code Packed square payload, bit zero at the upper left, row-major.
/// @param x Zero-based pixel column from the left edge of the black square.
/// @param y Zero-based pixel row from the top edge of the black square.
/// @param side Width in pixels including the one-cell border, excluding the quiet zone.
/// @param bits Payload width in cells (5, 6 or 7).
/// @return True for white, false for black or coordinates outside the square.
///
/// Ownership: all arguments are values.
/// Synchronization: host computation with no synchronization point.
///
/// Example input: code=1, x=18, y=18, side=96
/// Example output: true
inline bool white_pixel(std::uint64_t code, int x, int y, int side, int bits = 6) {
    if (bits < 5 || bits > 7 || x < 0 || y < 0 || x >= side || y >= side) {
        return false;
    }
    const auto white_cell = [code, bits](int col, int row) {
        return col >= 1 && col <= bits && row >= 1 && row <= bits &&
               ((code >> ((row - 1) * bits + col - 1)) & 1U) != 0U;
    };

    const int cells = bits + 2;
    const double u = cells * (x + 0.5);
    const double v = cells * (y + 0.5);
    const int col = static_cast<int>(u / side);
    const int row = static_cast<int>(v / side);
    const bool white = white_cell(col, row);

    // Scale by 100 to represent the 0.39-cell radius exactly. Only pixels
    // outside the quarter circle in the nearest corner can change color.
    const double rx = u - static_cast<double>(col) * side;
    const double ry = v - static_cast<double>(row) * side;
    const double radius = 39.0 * side;
    const double dx = radius - 100.0 * std::min(rx, side - rx);
    const double dy = radius - 100.0 * std::min(ry, side - ry);
    if (dx <= 0.0 || dy <= 0.0 || dx * dx + dy * dy <= radius * radius) {
        return white;
    }

    // Only a 3:1 color split rounds a corner. A diagonal pair retains the
    // precise checkerboard junction used for position measurements.
    const int other_col = col + (2.0 * rx < side ? -1 : 1);
    const int other_row = row + (2.0 * ry < side ? -1 : 1);
    const bool rounded = white_cell(other_col, row) != white &&
                         white_cell(col, other_row) != white &&
                         white_cell(other_col, other_row) != white;
    return rounded ? !white : white;
}

}  // namespace aruco3cuda::triorb

#endif  // ARUCO3CUDA_TRIORB_RENDER_HPP
