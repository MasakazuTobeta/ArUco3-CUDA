// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace aruco3cuda::square_tag {

/// Integer displacement from reference to current image coordinates.
/// Ownership: stores displacement and confidence by value.
/// Synchronization: host readers wait for the probe that fills it.
/// Example input: scene moves five pixels to the right.
/// Example output: x = 5, y = 0, reliable = true.
struct FrameTranslation {
    int x = 0;
    int y = 0;
    // Use a full word so the device writes every byte copied back to the host.
    int reliable = 0;
};

/// Scales the entering-tag context with resolution in the motion path.
/// @param padding Ordinary source-pixel margin.
/// @param width Source image width in pixels.
/// @param height Source image height in pixels.
/// @param shift Estimated reference-to-current translation.
/// @return Crop margin in source pixels.
/// Ownership: copies the arguments by value.
/// Synchronization: host arithmetic only.
/// Example input: margin 32 and a translated 3840 by 2160 frame.
/// Example output: margin 192.
inline int video_region_padding(int padding, int width, int height, FrameTranslation shift) {
    constexpr int kReferenceShortSide = 720;
    constexpr int kMinimumMotionMarginPx = 64;
    const int short_side = std::max(kReferenceShortSide, std::min(width, height));
    const int reference_margin = std::max(padding, kMinimumMotionMarginPx);
    return shift.reliable ? static_cast<int>((std::int64_t{reference_margin} * short_side +
                                              kReferenceShortSide - 1) /
                                             kReferenceShortSide)
                          : padding;
}

/// A half-open rectangle in source-image coordinates.
/// Ownership (applies to all public member functions): stores its four bounds by value.
/// Synchronization (applies to all public member functions): host arithmetic only.
/// Example input: bounds {16, 32, 48, 64}.
/// Example output: a 32 by 32 pixel rectangle.
struct ChangedRegion {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;

    /// Returns the horizontal extent in pixels.
    /// @return Right edge minus left edge.
    /// Example input: left 16 and right 48.
    /// Example output: 32.
    int width() const { return this->right - this->left; }
    /// Returns the vertical extent in pixels.
    /// @return Bottom edge minus top edge.
    /// Example input: top 32 and bottom 64.
    /// Example output: 32.
    int height() const { return this->bottom - this->top; }
    /// Checks if the rectangle has a positive area.
    /// @return True when either extent is zero or negative.
    /// Example input: bounds {0, 0, 0, 0}.
    /// Example output: true.
    bool empty() const { return this->width() <= 0 || this->height() <= 0; }
};

inline ChangedRegion bounded_region(ChangedRegion change, int width, int height, int padding,
                                    double max_area_fraction, int alignment = 1) {
    if (change.empty())
        return {};
    const auto lower = [&](int v) { return std::max(0, v - padding) / alignment * alignment; };
    const auto upper = [&](int v, int limit) {
        return std::min(limit, (v + padding + alignment - 1) / alignment * alignment);
    };
    const ChangedRegion crop{lower(change.left), lower(change.top), upper(change.right, width),
                             upper(change.bottom, height)};
    const auto crop_area = std::int64_t{crop.width()} * crop.height();
    const auto frame_area = std::int64_t{width} * height;
    return crop_area < frame_area && crop_area <= max_area_fraction * frame_area ? crop
                                                                                 : ChangedRegion{};
}

/// Computes the smallest rectangle containing both regions.
/// @param a Initial rectangle, which may be empty.
/// @param b Additional nonempty rectangle.
/// @return The enclosing rectangle.
/// Ownership: copies the arguments by value.
/// Synchronization: host-only arithmetic.
/// Example input: {0, 0, 4, 4} and {8, 8, 12, 12}.
/// Example output: {0, 0, 12, 12}.
inline ChangedRegion enclosing_region(ChangedRegion a, ChangedRegion b) {
    if (a.empty())
        return b;
    return {std::min(a.left, b.left), std::min(a.top, b.top), std::max(a.right, b.right),
            std::max(a.bottom, b.bottom)};
}

/// Checks for an intersection or a touching boundary.
/// @param a First rectangle.
/// @param b Second rectangle.
/// @return True if both coordinate ranges overlap or touch.
/// Ownership: copies the arguments by value.
/// Synchronization: host-only arithmetic.
/// Example input: {0, 0, 4, 4} and {4, 0, 8, 4}.
/// Example output: true.
inline bool overlapping_regions(ChangedRegion a, ChangedRegion b) {
    return a.left <= b.right && b.left <= a.right && a.top <= b.bottom && b.top <= a.bottom;
}

// Merge padded neighbors. The budget is applied to the final source footprint,
// and a fragmented frame can immediately yield to full discovery.
inline std::vector<ChangedRegion> changed_tile_regions(const std::uint8_t* tiles, int tile_side,
                                                       int width, int height, int padding,
                                                       double max_area_fraction, int alignment,
                                                       std::vector<ChangedRegion>* changed_bounds,
                                                       std::size_t maximum_regions) {
    const int columns = (width + tile_side - 1) / tile_side;
    const int rows = (height + tile_side - 1) / tile_side;
    std::vector<ChangedRegion> crops;
    std::vector<ChangedRegion> changes;
    if (changed_bounds)
        changed_bounds->clear();
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < columns; ++x) {
            if (!tiles[static_cast<std::size_t>(y) * columns + x])
                continue;
            ChangedRegion change{x * tile_side, y * tile_side, std::min(width, (x + 1) * tile_side),
                                 std::min(height, (y + 1) * tile_side)};
            auto crop =
                    bounded_region(change, width, height, padding, max_area_fraction, alignment);
            for (std::size_t i = 0; i < crops.size() && !crop.empty();) {
                if (!overlapping_regions(crop, crops[i])) {
                    ++i;
                    continue;
                }
                change = enclosing_region(change, changes[i]);
                crop = bounded_region(change, width, height, padding, max_area_fraction, alignment);
                crops.erase(crops.begin() + i);
                changes.erase(changes.begin() + i);
                i = 0;
            }
            if (crop.empty() || crops.size() == maximum_regions)
                return {};
            crops.push_back(crop);
            changes.push_back(change);
        }
    }

    std::int64_t area = 0;
    for (const auto crop : crops)
        area += std::int64_t{crop.width()} * crop.height();
    const auto frame_area = std::int64_t{width} * height;
    if (area >= frame_area || area > max_area_fraction * frame_area)
        return {};
    if (changed_bounds)
        *changed_bounds = std::move(changes);
    return crops;
}

}  // namespace aruco3cuda::square_tag
