# Experimental CPU detector

## Purpose

Evaluate whether the GPU implementation's representation and work scheduling insights can
improve host detection beyond the pinned OpenCV CPU baseline. This is an experimental route,
not an installed replacement for the CUDA public API.

## Scope

`CpuDetector` accepts host `CV_8UC1` matrices, including pitched images and ROIs, and returns
host IDs and corners. It performs no CUDA operations and its library has no CUDA dependency.
Pose estimation, temporal tracking and altered detection thresholds are outside this module.
OpenCV's global thread setting is respected, not changed by the detector.

## Current state

The compatibility control uses the same contour extraction, candidate grouping,
containment traversal, representative retry and refinement rules as `hybrid/`. Host
`buildPyramid`, `resize` and `adaptiveThreshold` replace the CUDA preprocessing route.
The reference version is OpenCV 4.14.0, commit
`0654a42e19215ef25b1d367d822f3c630447e7c7`.

Use `DICT_TRIORB_512` for TriOrb Arc in `CpuDetector`, `CpuVideoDetector` or
`aruco3cuda_cpu_benchmark --dictionary DICT_TRIORB_512`. The [shared codewords](../src/dictionary/triorb.hpp)
form a custom OpenCV Dictionary with 512 IDs and a 6×6 payload. Both detectors use the
ordinary square-marker pipeline. The default correction rate of 0.6 permits zero bit
errors in this Dictionary. Set `error_correction_rate_` to 1.0 to allow one.

Independent `CpuOptions` switches expose these experiments:

| Switch | Implementation | Compatibility requirement |
| --- | --- | --- |
| `reuse_pyramid_` | Retain buffers and generate pyramid levels only when decoding or refinement needs their pixels. Compute all level dimensions before decoding. | Every generated level uses the same `pyrDown` operation, size and default border as `buildPyramid`. No previous-frame pixels are reused. |
| `exact_dictionary_lookup_` | Precompute the complete first-acceptable-ID/rotation result for each known exact dictionary word, then binary-search definite input words. | For 36- and 49-bit payloads permitting at most three errors, four disjoint byte indices locate every possible match. A wildcard in the indexed bytes uses the ordinary scan. Both searches retain the first qualifying ID and its best rotation, including ties. |
| `packed_dictionary_` | Cache the four rotations per ID as 64-bit words. Compute the error with two masks and a CPU population count. | Preserve ambiguous cells, the first acceptable ID, rotation tie breaking and early exact-match termination. |
| `sampled_square_stride_px_` | Set 2, 3 or 4 to share [local contour extraction](../apriltag/small_cpu/quad_search.hpp) with AprilTag. Zero keeps the default search. | Sample a local threshold mask, check the black border and fit edges at source resolution before dictionary decoding. The minimum side is `local_component_min_side_` in mask samples. This bypasses ArUco3 pyramid scaling. Disable exposure bracketing, source-resolution decode mode, component candidates and component prefiltering. |
| `sampled_square_minimum_ring_matches_`, `sampled_square_minimum_contrast_` | Require 1–32 matching border pairs (default 25) and fitted contrast in (0, 255] Gray8 levels (default 15). A pair matches when the exterior is brighter by at least 65% of the contrast threshold. | Applied before decoding when sampled search is enabled. Lowering `min_otsu_std_dev_` alone cannot relax this check. |
| `shared_square_payload_` | Use the shared native candidate reader on the original Gray8 image with the loaded Dictionary and grid. Sampled TriOrb Arc searches always include this retry because rounding preserves cell centers. Otherwise off by default. | Require contrast across the black frame and an exact oriented Dictionary word. Give canonical decoding priority across related contours and try native sampling after all canonical checks reject the group. Evaluate acceptance and localization against ground truth. |
| `fused_cells_` | Reuse canonical-image and ratio buffers. A variance lower bound can establish sufficient contrast from a subset of pixels. Small patches with a clear Otsu optimum use an integer histogram. | Preserve warp interpolation, inner crop, Otsu, cell margins and floating-point ratio division. |
| `multiwindow_threshold_` | Use the separately tested shared-integral threshold workspace. | See [threshold design](cpu_threshold.md). |
| `dryrun_otsu_` | When fused decoding calls OpenCV for a large patch or an ambiguous Otsu optimum, request only the threshold and compare the original samples directly. | OpenCV `THRESH_DRYRUN` must return exactly the same threshold. No canonical-image threshold write pass is performed. |
| `component_candidates_` | Estimate one quad per eight-connected foreground region with centroid/opposite/line extrema, inlier ratio and edge support. | Explicitly changes candidate generation. It has no separate inner-boundary candidates or equivalent alternate contour retry; evaluate ground truth separately. |
| `component_prefilter_` | Label eight-connected components and remove only those with `area * 8 < min_perimeter` before contour tracing. | A contour cannot exceed eight directed neighbor states per foreground pixel; disconnected components have independent boundaries. |
| `simple_contours_` | Extract compact contours, recover their exact unit-chain length, discard those outside the perimeter limits and expand survivors before polygon approximation. | Preserve start point, traversal order, all unit-chain pixels and the original approximation epsilon. |
| `parallel_windows_` | With multiple OpenCV threads, threshold and extract contours per window in parallel, then merge in serial window order. | CCL/prefilter experiments use their serial path because their scratch is shared. One-thread mode avoids parallel setup. |
| `parallel_decode_` | Identify candidates within each containment depth and refine accepted markers in parallel, using reusable per-thread sampling buffers. | Prepare shared full levels before dispatch; sparse workers generate only private current-frame tiles. Join before ancestor suppression and preserve result order with indexed writes. |
| `spatial_grouping_` | Reject impossible candidate pairs using conservative spatial bounds before the original grouping/containment metric. | Preserve candidate order, tie behavior and every pair that can affect the original rules. |
| `packed_contour_transition_fraction_` | Use packed transitions on sufficiently busy threshold masks (default 1/16 of sampled pairs, zero disables). | Both scans retain the same eligible contours and order. |
| `prepared_threshold_masks_` | Opt-in producer-owned padded 0/255 threshold centers; default false, ordinary non-ArUco3 filtered multiwindow route only. | Complete successful threshold production publishes one-shot owner/generation capabilities; guarded detect/config exits invalidate and detach aliases. Generic borrowed-mask append always normalizes. |
| `filtered_contours_` | Trace and size-screen contours in reusable per-window workspaces before allocating retained paths. | Preserve exact `RETR_LIST` path order and all quad filtering decisions; see [contour design](cpu_contours.md). |
| `cached_refinement_` | Reuse Gaussian masks and patch storage while refining existing full pyramid levels. | Execute the same monitored arithmetic as the sparse helper without generating regional pyramid pixels. |
| `sparse_pyramid_` | Generate only demanded current-frame pyramid tiles, with monitored sampling and refinement footprints. | Keep global phase and coordinates, invalidate tile validity every frame, and preserve exact numerical behavior; see [sparse design](cpu_sparse_pyramid.md). |
| `profile_stages_` | Record host wall-clock boundaries. | Disabled for latency measurements; pyramid generation performed lazily is attributed to decode/refinement rather than preprocessing. |

In the ordered tag36h11 reader, matching IDs along a row or column can trigger a
search for additional copies. The smallest verified seed sets the minimum
candidate box area through `minimum_relative_box_area_`. Zero disables this
size filter. Locations verified on the current frame can skip duplicate decoding.

For `DICT_APRILTAG_36h11`, the following opt-in settings provide a host
contour search with full-resolution tag sampling. They can be used together.

| Setting | Effect |
| --- | --- |
| `decode_at_source_resolution_` | Search at the configured ArUco3 scale, then decode from the input pixels. When possible, skip identical leading and trailing rows of the segmentation image, retaining the threshold window's halo. |
| `exposure_bracket_` | Acquire source-image quads at three luminance thresholds. The shadow and highlight passes trace connected components. The midtone pass traces contours. Sampled border contrast and source-image edges qualify the proposals for ordinary ArUco dictionary decoding. |
| `candidate_box_stride_px_` | Zero uses the configured resize. Values 2–8 sample a centered 2×2 patch on a fixed grid. Both row averages and the final average round up at a half integer. A sparse grid can miss small or oblique tags. |
| `decoded_grid_radius_px_` | Zero disables this refinement. Values 2–32 bound the local displacement search in pixels. Fit the outer edges first, then fit a projective correction from visible black-to-white transitions of the oriented payload. Accept updated corners when the original image decodes to the same ID and rotation. The grid follows the loaded Dictionary and configured border width. |
| `search_frame_edges_` | Keep the full-frame results and retry bounded regions around dark runs on the physical frame perimeter. Only the candidate image gets a bright exterior. Accept an additional near-edge observation after checking its cells on the unpadded source. Requires source-resolution decoding, grid refinement and zero minimum border distance. `frame_edge_max_pixels_` limits the total input area of these regions (720,000 pixels by default). |

The projective fit uses the tag's printed grid, signed luminance differences and a
weighted least-squares homography update. The wide outer-edge initializer is based
on this project's [CUDA edge fit](../apriltag/gpu/README.md). The robust line fit and
projective corner solver are shared with the standalone AprilTag CPU detector. The codewords and
canonical orientation come from the pinned OpenCV dictionary. The [standalone AprilTag 3 CPU library](../apriltag/cpu/README.md)
has its own candidate search and build.

The retained defaults enable pyramid reuse, packed and exact-code dictionary matching,
fused cells, shared thresholding, filtered contour tracing, sparse pyramids, cached refinement,
per-window parallelism and per-depth decode/refinement parallelism. Compact contours,
component prefiltering, component candidates, Otsu dry run and spatial grouping remain opt-in.
On little-endian Arm64, filtered contour tracing finds the next run with bounded
64-bit loads. An isolated foreground pixel gets the usual visited mark and skips
tracing when its one-point contour cannot pass the configured minimum perimeter.
The experimental switches preserve the earlier implementation for paired comparison. All switches may be disabled to obtain
the compatibility control. Current results and retained/rejected experiments are recorded
in the [steady-state evaluation report](../docs/cpu-steady-state-report.md).
The [earlier evaluation](../docs/cpu-benchmark-report.md) remains a historical record.

The exact dictionary table depends only on the selected Dictionary and correction settings.
It is rebuilt on initialization and contains no frame-dependent detections. Its initialization
cost is quadratic in dictionary size; the logical table contains at most four entries
per ID (a codeword, ID and rotation). Vector capacity may retain the previous high-water
mark after a smaller dictionary is selected or lookup is disabled. The lookup guard
requires `not_black XOR not_white` to equal the complete valid-bit
mask, which rejects both overlapping ambiguous bits and uncovered threshold-gap bits. A hit
returns the result of the full baseline scan, including any earlier acceptable ID and the
first best rotation. Enabling lookup uses the packed representation even when its separate
switch is off.

When stage profiling is enabled, `trace_ms_` covers tracing, approximation and orientation
preparation; `group_ms_` covers grouping and containment. `candidates_ms_` retains the total,
including the optional geometry-based sparse/full cost decision between stages.

`min_parallel_candidates_` (default two, required positive) controls the minimum candidate
batch or accepted-marker count used by decode/refinement parallelism. Singleton batches always
use the serial workspace. Each worker's scaled corner vector, canonical image and cell ratios
live in detector-owned OpenCV TLS storage and are reused across frames. A containment depth
is a synchronization boundary. Workers do not change the shared full pyramid or
suppression state; sparse workers mutate only their private current-frame caches,
and shared suppression decisions occur after the join.

`threshold_parallel_min_pixels_` (default 32768) controls the minimum stripe size for
parallel shared-threshold row groups. Zero permits parallelism for every stripe; a large
value keeps that stage serial. It must be nonnegative.

`threshold_max_prefix_bytes_` defaults to 2 MiB and bounds the requested prefix-sum cache
used by shared thresholding. This is a prefix-storage budget, not a limit on the detector's
total workspace: padded stripe storage, output threshold images, pyramid levels, contours
and decode buffers are separate. The helper includes the halo and zero prefix row in that
budget and also enforces accumulator safety limits. A budget too small for one stripe
selects the OpenCV threshold fallback. Zero explicitly selects the legacy sizing that uses
only accumulator safety limits and pads the entire input image.

`sparse_tile_side_px_` (default 8, valid 1..65536) aligns regional pyramid requests.
`sparse_full_level_ratio_` (default 0.5, valid `(0,1]`) promotes a level to complete computation
when accumulated tile demand reaches that fraction. `sparse_max_work_ratio_` (default 0.3,
finite and nonnegative) compares the current candidate geometry's estimated regional pixel
work with complete levels before decoding. Above the configured ratio the ordinary full
route is selected for this frame; zero disables this cost decision. It never skips a
candidate or changes a detection threshold. Sparse pixel validity lasts only for
one detector call and is reset independently of image pointer identity. Input ROIs use the
ordinary full-level route; the non-ArUco3 strategy is also unchanged.

`component_edge_band_px_` exposes the component-candidate edge support band (default two
pixels); the minimum inlier and edge support ratios come from `DetectorConfig`. Component
candidate extraction is experimental and cannot be presented as a compatible OpenCV speedup.
Its inlier and edge-support gates can reject otherwise rectangular strokes whose rasterized
corners are rounded or beveled (observed with a four-pixel-thick OpenCV rectangle fixture).
Rendered marker frames passing the synthetic tests do not establish robustness to those
shapes or to real-image blur and occlusion.
Its estimated perimeter is stored as the length of an internal placeholder contour because
existing grouping and level selection consume only the contour length.

The detector validates configuration, image type, dimensions (each side at most 65536 and
`image.total()` at most `INT_MAX` for OpenCV integer statistics), result pointers and dictionary
names before processing. It does not apply CUDA candidate/detection caps. Output changes only
on successful detection. As in OpenCV, ArUco3 forces subpixel refinement even when the shared
refinement setting is `kNone`. Multiple markers with the same ID remain distinct. A moved-from detector reports
`kNotInitialized` from detection and can be reinitialized; unsuccessful reinitialization
invalidates the previous configuration.

### Exposure-bracket acquisition

Call `configure_exposure_bracket(config, options)` to acquire candidates independently on each
image. The detector samples the center of each cell in the original grayscale image. Each detection
uses the configured ArUco dictionary and returns its canonical corner order. The default
luminance thresholds are 64, 128 and 192 at sampling strides of 2, 4 and 4 pixels.
The ring check samples eight positions per edge with the offset derived from the configured
dictionary size and border width. A candidate must have sufficient measured contrast before
the detector fits the edges at source resolution. The thresholds, strides, minimum number
of supported samples and minimum contrast can be changed through `CpuExposureBracketOptions`.
[Profile options](cpu_exposure_bracket.hpp)

Registered-region video retries and the AprilTag local mask use the same
[neighborhood extrema](square_tag_midrange.hpp). Extrema are isolated to each crop.
The registered retry normalizes the local gray range before candidate acquisition.

`configure_native_tiles` selects the same dictionary decoder with a local illumination
estimate for small prints. The default 32-pixel tiles sample every second column on every
fourth row to estimate a midpoint. The minimum contrast ranges from 8 gray levels in dim
tiles to 64 in bright tiles. Each candidate-mask pixel records a dark observation in either
of two consecutive source rows. At least two axial neighbors support interior mask pixels.
Components spanning at least six sampled rows and columns are measured in this rectangular grid and verified against the original image.
The ROI stride, the final partial tile and odd final rows are respected by all CPU backends.
For 32-pixel tiles and widths divisible by 64, little-endian AArch64 and AVX2 builds
pack two adjacent tiles into one output word. AArch64 packs neighboring words together
for complete 32-row tiles, then handles an unpaired word or a partial bottom tile one
word at a time. A pair below both contrast floors emits zero without rereading its rows.
Other dimensions use the ordinary tile traversal.
For tag36h11 with one border cell, a rejected native candidate with both diagonals at
most 45 pixels can retry once. The retry reads the 64 projective cell centers
with bilinear interpolation, estimates dark and light means, checks the outer
ring, then uses the configured dictionary. It allows up to one corrected payload
bit and four bright border cells, bounded by the detector's ordinary correction
limits. Zero maximum diagonal disables the retry. Emitted corners retain the
source-supported fit from candidate acquisition.
The tile size, contrast floors, component limits and changeover between edge fits are
configurable through `CpuNativeTileOptions`.

For an unaligned medium-resolution view, the ordered tag36h11 detector starts with the
exposure bracket. Broad central luminance variation with textured samples, or a dim
scene with measurable variation, enables native tile acquisition. If the largest tag has
a mean side below 48 pixels, the detector adds the tile search on the current image.
Two small-print observations within three bracket searches also enable it on a view
containing both large and small prints. Subsequent cuts start with tiles until a print
reaches 128 pixels or the detector sees at least 16 markers. A sequence of at least two
cuts with small detections can continue the tile search on aligned frames. After a
single cut establishes a small print, an empty aligned search on a still-textured
camera view retries native tiles. Each retry requires a prior verified detection.
When exposure drops after a verified small print, the detector supplements the
usual full bracket once if the current image retains edges and a luminance span
of at least half its bright decile, bounded by the configured contrast floors.

When a previously multi-marker tile view loses observations and retains only small
results, a stride-three shadow-mask pass fits native edges before verifying the border.
The finest image profile can supplement an empty ordinary result on an unaligned
textured view. Each pass decodes current pixels. Duplicate merging uses both ID and
location. Stream reset clears the mode history. The side, density and texture settings
are editable through `CpuTag36h11VideoOptions`. Clearing `cut_native_tiles_`
selects the exposure-only behavior.


## Goals

- Verify IDs, implied rotation, rejected counts and corners against actual OpenCV before
  accepting speed measurements.
- Compare every option independently and in combinations on the same host images, same
  detection configuration and same CPU/core budget.
- Preserve unfavorable cases, p50/p95/p99, startup cost and memory measurements.
- Test dimensions/stride changes to expose stale-buffer errors.

The CMake option `ARUCO3CPU_NATIVE` defaults to `OFF`. Enabling it passes `-mcpu=native`
on aarch64 or `-march=native` on x86 to the experimental library only. This is a separate
machine-specific option and does not enable fast math. The benchmark records the C++ build
flags via `ARUCO3CPU_BUILD_FLAGS`. Such binaries must not be assumed portable to a different
CPU architecture.

## Code provenance

This module adapts the repository's Apache-2.0 `hybrid/hybrid_detector.cpp` host stages and
compiles `hybrid/cpu_candidates.cpp` directly. Those stages independently reproduce the
observable behavior of the pinned Apache-2.0 OpenCV ArUco detector and dictionary; see the
[existing provenance record](../docs/code-provenance.md). The dimension planning and refinement
traversal reproduce the equations already documented in
[the detector pipeline](../docs/design/detector-pipeline.md). `packed_dictionary_` uses the
existing two-mask representation from `src/core/dictionary_match.cu`, mapped onto the byte
ordering of OpenCV's Dictionary tables at initialization. The [TriOrb adapter](../reference/triorb_dictionary.hpp)
packs the project's canonical payloads using OpenCV's public API.

`cpu_component_candidates.cpp` adapts this repository's `src/core/quad_extract.cu` extreme
point search and `src/core/candidate_filter.cu` inlier/edge support tests to host memory,
using public OpenCV `connectedComponentsWithStats` for eight-connected labels. It retains
row-major points for eligible components and uses double-precision squared-distance tests
for edge support; it is an algorithmic experiment, not a promise of bit equality with the
CUDA extractor. The centroid is taken from OpenCV's component statistics and cast to float.

No external implementation was copied for lazy scheduling, reusable buffers or compact
contour expansion. OpenCV image operations are called through their public APIs. The module
has not used official ArUco GPLv3 sources. Existing third-party notices remain in
[NOTICE](../NOTICE). Future copies of OpenCV source must record their exact files and licenses
before incorporation; imgproc's per-file BSD notices must not be inferred from the project's
Apache-2.0 license.

## Open questions

- Which switches improve end-to-end latency across noisy and clean scenes on the measured CPU?
- How much improvement carries from DGX Spark to Jetson Orin and x86 hosts?
- Do real images expose compatibility gaps absent from the synthetic corpus?
- What remaining stage dominates after thresholding and lazy-pyramid scheduling?
