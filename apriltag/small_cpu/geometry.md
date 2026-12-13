# Robust quad edge refinement

## Purpose

Fit four edge lines to current Gray8 pixels and return their intersections in source-image coordinates. The CPU video detectors use this fitter for native candidates.

## Scope

The CPU ArUco library enables SIMD sampling with `ARUCO3CPU_NEON_EDGE_SAMPLES` on little-endian AArch64 and `ARUCO3CPU_X86_EDGE_SAMPLES` on x86. Disable the option for the target architecture to select the scalar sampler. On x86, the compiler target determines whether the binary uses SSE2 or AVX2. The standalone AprilTag library enables the same robust sampler with `ARUCO3APRILTAG_PACKED_EDGE_SAMPLES` and uses `ARUCO3APRILTAG_NEON_NARROW_EDGE_SAMPLES` to control its narrow AArch64 sampler.

## Current state

For a robust edge fit, several tangential locations on one side share a normal and search radius. AArch64 and SSE2 process four locations at a time, and AVX2 processes eight. Each bilinear lookup reads two neighboring bytes on each of two visible rows. The search keeps the strongest integer displacement for each lane, then reuses the sampled intensities at overlapping offsets to evaluate nine weighted gradient votes in scalar order.

Both edge endpoints must leave at least the search radius plus four pixels around the segment. AVX2 needs five pixels because its unaligned 32-bit loads include one extra byte on each side of the interpolation pair. The x86 sampler accepts a radius of up to two pixels for the eight-sample fit and six for the 24-sample fit. Broader profiles retain scalar interpolation to preserve the continuous corner estimate before subsequent grid rounding. The entire row-stride range must also fit signed 32-bit gather offsets. Near borders, on wider strides, on other architectures, or with the build option disabled, the scalar code handles the fit.

The narrow fit for uniform surrounds batches interpolation and gradient voting across four tangential positions on little-endian AArch64. It preserves bin tie order and accumulates the line fit in scalar sample order. The two edge endpoints must keep each interpolation tap in the image, and byte offsets must fit signed 32-bit integers. Border and unsupported inputs use the scalar sampler.

Large printed boards fit straight outer rails from the current image with native scan lines. The spacing defaults to six pixels and is set by `LargeTagRefinementConfig::board_scanline_spacing_px_`. A zero spacing selects bilinear profiles. The detector verifies the payload before accepting the fitted quadrilateral.

Different floating-point contraction can change a fitted corner by a fraction of a pixel. Across the 101-workload qualification, the largest component difference was below 0.00074 px. A separate scalar-oracle test covers translating and rotating quads, pitched Gray8 storage, border intersections, uniform images and all supported camera strides. [Edge-sampling tests](../../test/cpu/test_cpu_edge_samples.cpp)

## Goals

Preserve every detected physical position, ID and orientation while reducing the time spent fitting lines on camera footage.

## Open questions

How do the speed gains vary across CPU cores and across scenes with many edge-adjacent candidates that use the scalar fallback?
