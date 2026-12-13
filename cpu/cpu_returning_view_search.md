# Returning camera view acquisition

## Purpose

Find tag36h11 markers when a video stream switches back to a familiar camera view.
Earlier observations localize the search. The current source pixels determine each
marker’s ID, orientation and corners.

## Scope

The optional reader accepts pitched Gray8 images when both dimensions
are divisible by four and the source area falls within the configured
range of 600,000–1,200,000 pixels by default. Its quarter-scale guide
must have a short side of 32–1024 pixels. The video detector runs ordinary acquisition on
unsupported frames and whenever the reader declines. The reader has its own
contrast thresholds and work limits. [Options](cpu_returning_view_search.hpp) ·
[View admission and invalidation](cpu_returning_view_guard.md)

## Current state

- **New view.** A 4×4 area-average guide proposes quads. The reader checks
  contrast outside the oriented prints it has decoded. A compact unexplained
  region gets a native read and a 3× enlarged read. An unresolved or oversized
  region requires ordinary acquisition.
- **Returning view.** Four slots store a guide, prior detection bounds and
  per-tile contrast floors. The slot generation and guide dimensions must match.
  The reader searches regions containing prior detections, changed guide pixels
  or growing tile contrast. On a small region with gradual contrast growth, a
  2× read can recover an arriving print. A changed ID must decode from the
  current frame. Over-budget or incomplete regional reads trigger a full search.
- **Verification.** A word decoded exactly in the guide can use a 16-sample
  native fit on each side. The native payload must match without corrections,
  the fitted corners must stay within the configured displacement, and every
  side must show a focused dark-to-light edge. Other candidates retain their
  crop and refinement paths. Matte views also receive a bounded low-contrast
  search. An incomplete read returns control to ordinary acquisition.
- **State and memory.** Reset releases the four reference guides. At 1280×720
  they occupy 230,400 bytes in total, in addition to crop and contour scratch.
  A speculative early read never becomes the complete reference for a later
  visit.

For single-threaded guides, NEON and AVX2 compute the exact 4×4 average
when their runtime checks pass, with nearest-even rounding for complete
blocks. NEON and AVX2 also pack four adjacent 16-pixel tiles into
one 64-bit threshold mask per row. Each tile keeps its own cutoff, and a
negative cutoff selects no pixels. A partial word uses the existing tile
loop. The separate change mask preserves the 3×3 median’s replicated edges.
The guide, threshold and crop filters retain scalar rounding at image and
crop boundaries. [Camera-cut throughput and latency](../docs/measurements/2026-12-04-aruco-accuracy/README.md#one-core-throughput)

## Goals

Preserve first arrivals and replacements, clear removed tags and limit work per
visit. End-to-end detector-call measurements include admission, retries and
ordinary acquisition.

## Open questions

Accuracy across the supported source sizes still needs field measurements.
Frame-varying noise can still obscure low-contrast 24–28 px markers.
