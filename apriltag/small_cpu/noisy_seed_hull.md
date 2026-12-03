# Convex hulls for noisy guide contours

## Purpose

Reduce sorting and allocation in the shape search that precedes a noisy
AprilTag guide-word read. Preserve the ordered hull points passed to
polygon simplification and the four-corner reduction.

## Scope

This helper accepts integer contour points and their bounding rectangle.
It changes neither the threshold mask nor the checks of the printed rim,
payload, or current native crop. The bounded fast path uses the pinned
OpenCV 4.14.0 hull order for extents up to 320 guide columns.

## Current state

Each occupied x column contributes its minimum and maximum y positions.
Every other point in the column belongs to their segment. Walking the
two sets of extrema in opposite directions constructs the hull chains in
linear time for the bounded guide extent. Duplicate extrema and hulls
without a single ascending or descending run of original contour indices
use the OpenCV hull. This preserves the starting vertex because polygon
simplification and the four-corner reduction depend on vertex order.
The noise-aware search reuses the hull and polygon capacity across
contours in one frame. [Pinned OpenCV hull](https://github.com/opencv/opencv/blob/4.14.0/modules/imgproc/src/convhull.cpp)

On DGX Spark, hull construction on the camera-cut video took 6.10 µs per
frame with this helper and 16.31 µs on the previous path. The two paths
returned identical results on 99 inputs.

## Goals

Preserve the same ordered hull, accepted positions, orientation, and
corner coordinates when the optimized search selects the helper.

## Open questions

The exact helper has been timed on Spark. Its contribution to throughput
on other hosts and on guides wider than the bounded path is unmeasured.
