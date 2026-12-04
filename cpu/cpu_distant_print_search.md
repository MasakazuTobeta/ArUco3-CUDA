# Distant prints in textured camera frames

## Purpose

Recover small tag36h11 prints missed by the normal full-frame ArUco video search. On the FRC sequences, distant markers can share a horizontal band with a detected marker or produce a compact component that narrowly misses the native exposure pass.

## Scope

The CPU ordered tag36h11 route enables this search through `CpuTag36h11VideoOptions::distant_prints_` when native exposure tiles are available. Reset that optional setting to disable the search. Single-image detection uses the ordinary detector API. The settings and their defaults are listed in [cpu_distant_print_options.hpp](cpu_distant_print_options.hpp).

## Current state

The detector clears collected regions at the start of each frame. The native full-frame pass supplies the bounding rectangles of compact exposure components. The supplemental search inspects these rectangles on sufficiently textured full-frame acquisitions with small existing detections. For each confirmed marker it also samples rows in a band centered at the marker's current vertical position. Overlapping bands share the same row scan.

Before fitting edges on native or shadow candidates, a 4×4 grid checks variation inside the proposed print. A weak response triggers a second check of the 36 projected payload centers. This check uses the local range and the number of dark-to-light transitions on both axes, with a lower transition count for smaller prints. Reset `CpuDistantPrintOptions::payload_` to disable this preliminary check.

The verifier follows the exterior of a dark component near the center of each candidate window, fits a four-corner polygon, refines the corners in the current image, and decodes the tag36h11 border and payload. A spatial check suppresses duplicate positions while allowing repeated marker IDs at different locations. The options control the source-pixel search bounds, row stride, edge contrast, candidate votes and decode tolerance.

During a dim camera acquisition, a single low-luminance mask checks for oblique prints on dark backing. A known marker restricts the retry to a horizontal band. On an isolated marker, a wide gradient fit that shifts a corner can trigger a fit to the shared ink–paper boundary. The detector accepts new corners only after verifying the original ID and orientation on the current image. Reset `CpuDistantPrintOptions::oblique_` to disable these checks.

For an established native camera route, a fresh alignment check and current texture evidence send consecutive confirmed cuts or continued small-marker tracking straight to camera acquisition. The first cut after aligned tracking uses the regular full acquisition. The native shadow retry uses the configured sample stride. The optional camera reacquisition pass then receives the combined detections.

## Goals

Preserve all existing localized detections and avoid new unmatched results while recovering distant prints at video rates. [FRC detection quality and throughput](../docs/measurements/2026-12-02-aruco-napa/streamed-guide-hosts.md)

## Open questions

Can the horizontal row checks and contour verification cost less on FRC events and on the independent holdout? How does this search perform on other camera geometries and on Jetson Orin NX?
