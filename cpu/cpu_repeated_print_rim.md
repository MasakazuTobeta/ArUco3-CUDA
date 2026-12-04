# Repeated-print rim fitting

## Purpose

Recover the four outer corners of small, sometimes foreshortened tag36h11 prints
from current-frame Gray8 pixels.

## Scope

The CPU video detector searches a row or column containing at least two decoded
copies of an ID. After six or more copies, the next frame starts with a full-frame
dictionary search. For compact seeds the native rim fit supplies the final
corners. A different ID, a missing seed rim, or insufficient support resumes
ordinary acquisition. The repeated-print options control these limits.

## Current state

The fitter thresholds 4 × 4 source tiles using the extrema of their neighbouring
tiles. It traces the black side of the visible rim, weights boundary samples by
their image gradients, and fits four intersecting lines. Smoothed curvature near
each decoded corner limits the search. A two-row proposal gets a wider search
radius because a small normal error can displace an oblique intersection along
the rim. Newly recovered outlines must decode the current word and rotation.

The fitted coordinates use native pixel centers. The upstream field fixture uses
pixel corners. Its evaluation applies the documented half-pixel conversion.
[Coordinate calibration](../apriltag/evaluation/README.md) ·
[Algorithm provenance](../docs/code-provenance.md#current-frame-repeated-print-corners)

## Goals

Preserve detections elsewhere in the frame, including newly visible IDs, and
retain the existing corner order after refinement.

## Open questions

The three field photographs have incomplete annotations. The independent rendered
tests verify current-frame IDs and known raster geometry.
