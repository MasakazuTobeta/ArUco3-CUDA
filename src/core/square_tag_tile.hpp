// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__CUDACC__)
#define ARUCO3_SQUARE_TILE_HD __host__ __device__
#else
#define ARUCO3_SQUARE_TILE_HD
#endif

namespace aruco3cuda::square_tag {

// A zero exclusive cutoff rejects every pixel in a low-contrast tile.
ARUCO3_SQUARE_TILE_HD inline int tile_dark_limit(int low, int high, int dim_floor,
                                                 int contrast_floor) {
    const int half = high / 2;
    const int floor =
            half < dim_floor ? dim_floor : (half > contrast_floor ? contrast_floor : half);
    return high - low >= floor ? (low + high) / 2 + 1 : 0;
}

// Apply per pixel or to an entire packed row. Two supporting axial neighbors
// retain a run through a corner or along a straight edge.
template <class Bits>
ARUCO3_SQUARE_TILE_HD inline Bits retain_axial_neighbors(Bits value, Bits left, Bits right,
                                                         Bits above, Bits below) {
    return value & ((left & right) | (above & below) | ((left | right) & (above | below)));
}

}  // namespace aruco3cuda::square_tag

#undef ARUCO3_SQUARE_TILE_HD
