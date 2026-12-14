# Square-tag detection on CUDA

## Purpose

Use the CPU square-tag reader for source-resolution payload sampling in the
ArUco and AprilTag CUDA detectors, and recover candidates missed by their
primary searches.

## Scope

The reader covers signed border pairs, luminance plane fits, payload cells
and optional strict checks of black border cell centers. Each
detector extracts its own candidates. Both detectors can also use the
preceding frame to locate a search region in the current image.

## Current state

The [shared reader](../../src/core/square_tag_payload.cuh) accepts a
projected Gray8 sampler. CPU callers use their existing projection. CUDA
callers use a [pitched device image projection](../../src/core/square_tag_projection.cuh).
The sampler uses the caller's input image on the caller's CUDA stream.

- ArUco enables source-resolution recovery with
  `DetectorConfig::shared_square_payload_`. The GPU first attempts
  canonical decoding for each representative and its alternatives.
  Unmatched groups then get a source-resolution read with a strict black
  border check and an exact dictionary match. A CUDA block reads one
  candidate and searches dictionary entries across its threads. The
  setting uses the existing match and retry buffers.
- AprilTag enables the reader with `Config::shared_square_payload_` or
  the `--shared-square-payload` CLI option. One lane reads the projected
  payload from the device image and broadcasts the word to the candidate's
  warp. The same reader verifies the oriented word after edge refinement.

Both settings default to false. The ring vote and contrast limits are
configurable through the corresponding C++ detector settings.

### Candidate generation

- ArUco's `DetectorConfig::native_tile_candidates_` appends candidates from
  a source-size tile mask to the adaptive-threshold candidates. The CPU and
  CUDA paths share the tile contrast limit and the axial-neighbor rule. CUDA
  expands each retained two-row pool sample back to its source rows and uses
  its existing candidate extractor and grouping. It reuses the last threshold
  plane and row scratch after the adaptive sweeps have consumed them.
  Set `use_aruco3_detection_` to false for this source-size path.
- AprilTag's `Config::supplemental_candidates_` (CLI
  `--supplemental-candidates`) adds a step-2 sampling pass after a step-3
  adaptive search. Primary detections take precedence at the same location.
  The search reuses the fine-pass workspace.

Both candidate settings default to false.

### Ordered video reacquisition

Both detectors perform full-frame discovery on every frame by default.
Set `video_reacquisition_` in either detector's C++ configuration or use
`--video-reacquisition` in the AprilTag CLI to opt in. Supply frames in
capture order and call `reset_history()` before starting a different recording.

The [shared quad search](../../src/core/square_tag_reacquisition.cuh) uses
the previous frame's four corners to place normal searches for signed
dark-to-light edges. It reuses the project's
[weighted edge estimator](../../cpu/square_tag_line_fit.hpp). An estimate
must have current support on every side and stay within the configured
distance of the guide. The shared square-tag reader verifies the black
border and the exact oriented word of the previous ID in the current
image. The default search is 20% of the short side, capped at 12 pixels,
with a signed edge contrast threshold of 8 gray levels.

With the default search interval, both detectors perform full-frame discovery
and give its detections priority at the same location. The last valid output
seeds the next frame. A blank frame leaves the history empty. ArUco queues
recovery and history updates on the existing detector stream. AprilTag
schedules recovery before its ordinary completion wait.

### Skipping full discovery on stationary frames

Enable video reacquisition and set `video_full_search_interval_` above
one to allow consecutive full searches to be spaced by that many frames.
ArUco exposes the comparison in `Detector::detect_ordered()`. AprilTag
uses the setting in `Detector::detect()`; its CLI accepts
`--video-full-search-interval N` and `--video-max-pixel-delta N`.

The [shared comparison](../../src/core/square_tag_frame_change.cuh) reads
every visible Gray8 pixel against a device-owned copy of the last full-search
reference image. With the default pixel delta of zero, exact agreement permits reuse of
the complete detection result, including its corners and ID metadata. A larger
delta allows small pixel changes only when all guides are revalidated for
their geometry, exact word and distinct locations. A known-empty result can
only be reused on exact agreement. Changed scenes, incomplete results, reset,
and the refresh deadline trigger full discovery. With regional discovery
disabled, the reference changes only on a full search, so gradual changes
accumulate against a stable image.

A positive delta can defer a newly visible low-contrast tag until the scheduled
full search. An exact comparison finds changes in any visible pixel. The
comparison requires an extra aligned Gray8 plane
(0.88 MiB at 720p and 7.91 MiB at 4K), a device flag and small host readback
storage. ArUco's `detect_async()` continues to submit full discovery without
waiting for a stationary decision.

### Discovery in changed regions

Set `video_region_max_area_fraction_` in the ordered video configuration
to enable local discovery with exact comparison. The default is zero.
Each block compares a 32×32 source tile and records whether any visible
pixel changed. Adjacent padded regions merge. By default each region gets
an extra 64 source pixels of context, configured by `video_region_padding_px_`.
Reject regions whose combined area exceeds the configured frame fraction.

AprilTag searches up to eight disjoint crops, aligned to its sampling lattice.
ArUco accepts one padded crop, using the full-frame segmentation
factor and absolute perimeter limits. Output corners map back to source
coordinates. The detectors retain unaffected poses and recheck affected
previous detections against the current source image when a crop misses them.
A failed recheck without a matching crop detection triggers full discovery.
Other fallback guards include incomplete output, a crop that can cut a
detection, and a changed region without supporting tag geometry. The periodic
full-search deadline still applies.

A successful regional search commits the new output and updates the
reference pixels only inside the searched regions. Restoring those pixels
later produces another change. A full-frame search replaces the reference.
Local discovery can yield different corner estimates because some candidate
and refinement stages use crop boundaries or scale rounding. Distributed
pixel differences, including sensor noise, can exceed the crop budget.

### Translation compensation prototype

Set `video_motion_search_radius_px_` to a positive value (up to 32) with
ordered exact regional discovery enabled. Its default is zero. The AprilTag
CLI accepts `--video-motion-search-radius N`. The ordered ArUco API reports
an accepted compensation through its optional `out_motion` pointer.

When ordinary changes exceed the crop budget, the
[CUDA estimator](../../src/core/square_tag_translation.cuh) scores integer
translations on a sparse reference grid. Both C++ configurations expose
`video_motion_confidence_`. By default the aligned mean absolute error must
improve by at least 2 Gray8 levels and 25% relative to zero motion, remain at
or below 12 Gray8 levels, and beat the best competitor outside the adjacent
offsets by at least 0.5 Gray8 levels. Level thresholds accept values in
[0, 255], and the relative improvement accepts a fraction in [0, 1]. A zero
displacement or a tied zero-motion score requires full discovery.
The tile kernel compares aligned pixels and marks pixels newly exposed at the image
edges. The motion route uses at least a 64-pixel margin at 720p and
scales it with source short side above 720 px. The ordinary region margin
keeps its configured source-pixel value. A motion trial must fit the area
budget after padding. Diagonal motion can expose
two connected edge strips whose enclosing crop exceeds that budget.

Both detectors shift their prior guides into the current frame and verify
their geometry and exact payload from current source pixels. They search
the exposed and changed areas on the current image. The current detection
result and full reference image are committed together only after a
successful trial. Failed confidence, verification, or crop admission leads
to ordinary full search. A new tag should fit within the exposed-area
search band at entry. The periodic full-search deadline bounds how long
the trial can defer larger arrivals.

### Translation compensation verification

DGX Spark ran CUDA 13.0 with driver 580.95.05 on host core 6. Three
alternating process blocks used one warm-up and two timed traversals.
All routes enabled reacquisition. Full discovery ran on each frame.
Regional and motion routes used a full interval of eight, area fraction
0.15, and a base margin of 32 pixels. Motion searched an integer radius
of 12 pixels. Both timing scopes include result retrieval, and host input
also includes upload.

The fixed-seed horizontal fixtures have 24 frames. Images shift by six
pixels per frame at 720p and eight at 4K. The views add an entering tag at
the right edge. ArUco uses the ArUco3 strategy with an explicit 0.006
minimum marker length ratio to include the projected fixture tags.
The three routes matched all labels in these fixtures, including the first
fully visible frame of the entering tag (frame 8 at 720p and frame 11 at
4K, zero-indexed), with no extra detections.

| Horizontal input | Device FPS, full / regional / motion | Host FPS, full / regional / motion | Device p95 ms, full → motion | Motion frames |
| --- | ---: | ---: | ---: | ---: |
| AprilTag 720p | 946 / 811 / 724 | 842 / 870 / 893 | 1.643 → 2.374 | 12/24 |
| AprilTag 4K | 720 / 624 / 769 | 550 / 512 / 1,041 | 1.675 → 1.842 | 21/24 |
| ArUco 720p | 539 / 534 / 465 | 504 / 491 / 448 | 2.108 → 3.342 | 12/24 |
| ArUco 4K | 160 / 153 / 324 | 154 / 144 / 283 | 6.597 → 7.913 | 19/24 |

Both detectors also found tags on their first fully visible frame in the
vertical controls. The two-depth-layer controls used full discovery on every
frame and retained all labels.

The recorded AprilTag inputs are consecutive frames from the published
[Tinker-Twins video](https://github.com/Tinker-Twins/AprilTag/blob/fa2ea15d15e2065cf86013dc2fd78aecb1540df5/media/input/multiple_tags.mp4)
and [TagSLAM example](https://github.com/berndpfrommer/tagslam/blob/a8afd5d2bb85e8d783831af7cedc0838e0ed53d1/example/example.bag).
Camera platform and ground-truth motion are unverified. All three modes ran
full discovery throughout these inputs and matched the same reference tags.
The supplied annotations do not exhaustively label every visible tag.

| AprilTag recording | Device FPS, full / regional / motion | Device p95 ms, full → motion | Reference matches |
| --- | ---: | ---: | ---: |
| Tinker-Twins holdout | 1,074 / 1,034 / 949 | 1.336 → 1.620 | 600/600 |
| Tinker-Twins transition | 1,823 / 1,738 / 1,530 | 0.741 → 0.942 | 120/120 |
| TagSLAM holdout | 2,111 / 1,700 / 1,468 | 0.720 → 1.097 | 15/82 |

Jetson AGX Orin ran the same cases and settings with CUDA 11.4.315,
OpenCV 4.14.0, host core 6, the `schedutil` governor, and the reported MAXN
power mode. Full discovery and translation compensation yielded:

| Horizontal input | Device FPS, full → motion | Host FPS, full → motion | Device p95 ms, full → motion |
| --- | ---: | ---: | ---: |
| AprilTag 720p | 387 → 421 | 330 → 358 | 3.602 → 4.074 |
| AprilTag 4K | 293 → 574 | 198 → 331 | 3.588 → 3.521 |
| ArUco 720p | 227 → 244 | 201 → 217 | 4.508 → 6.438 |
| ArUco 4K | 54 → 141 | 49 → 113 | 19.035 → 21.658 |

All three routes matched the same reference tags and first arrivals as on
Spark. In the three recordings, regional discovery and translation
compensation both used full discovery on every frame. Compensation reduced
device-input throughput by 6–15% versus full discovery. An AMR recording
with known camera motion remains to be evaluated.

A separate adjacent-frame diagnostic found four distinctive integer
shifts across 254 recorded frame transitions. No such shift produced a
crop within budget even when the comparison tolerated up to 16 gray levels
in this diagnostic. The detector trial itself used exact comparisons.

Separate CUDA traces on the 4K horizontal sequences show mean kernel
time per frame of 1.039 → 0.491 ms for AprilTag and 5.813 → 2.168 ms
for ArUco. Translation scoring and selection accounted for about 0.02 ms
per frame in both traces. The end-to-end comparisons also include stream
waits, reference copies, fallback searches and result retrieval. The
shared Spark host had intermittent CUDA allocation failures during process
startup. Failed attempts were retried and excluded from timing.

Input manifests, generation code, process timing rows, and quality summaries
are stored locally under `build/square-video-motion/`, with the Orin
results in its `orin/` subdirectory.

### Changed-region verification

The benchmark enables reacquisition throughout. The three routes are full
discovery each frame, exact stationary comparison with an interval of eight,
and the same interval with regional discovery limited to 15% of the frame
and 64-pixel padding. DGX Spark uses CUDA 13.0, driver 580.95.05, and host
core 6. Each of three process blocks uses one warm-up traversal followed by
two timed traversals. Both scopes include result retrieval, and host input
includes upload.

The AprilTag 4K sequence used regional discovery on eight of 28 frames.
Both modes matched 115 of 120 labels, with one unmatched observation each
and no wrong IDs, orientations, or stale results. Corner RMSE was
0.1436 px with full discovery and 0.1445 px with regional discovery. All
200 camera-cut frames ran full discovery with identical results.

The ArUco motion-texture sequences used regional discovery on 21 of 24
frames at each resolution and matched all 24 labels. Full-search and
regional corner RMSE were 0.613 and 0.582 px at 720p, and 0.622 and 0.583 px
at 4K. Neither route produced extra detections.

| Detector and sequence | Device FPS, full / stationary / region | Host FPS, full / stationary / region | Device p95 ms, full → region |
| --- | ---: | ---: | ---: |
| AprilTag 720p camera cuts | 1,551 / 1,423 / 1,410 | 1,240 / 1,156 / 1,167 | 2.222 → 2.278 |
| AprilTag fixed 4K | 144 / 139 / 168 | 138 / 134 / 161 | 8.900 → 10.186 |
| ArUco 720p motion texture | 871 / 858 / 968 | 757 / 761 / 865 | 1.496 → 1.316 |
| ArUco 4K motion texture | 721 / 619 / 770 | 553 / 500 / 634 | 1.584 → 1.813 |

4K throughput improved on both sequences. The device-input p95 increased
on both, with fallback frames paying for comparison and any attempted crops.
Separate 4K CUDA traces showed mean kernel time per frame of 5.85 → 4.32 ms
for AprilTag and 1.01 → 0.61 ms for ArUco. The comparison kernels accounted
for 0.065 and 0.029 ms per frame, respectively. The tile map uses one byte
per tile in device and pinned host storage, about 8 KiB each at 4K. ArUco
also retains a reusable workspace sized for the largest crop it has used.

Timing rows, kernel traces, and p50, p95 and p99 summaries are under
`build/square-video-regions/`.

### Stationary video verification

The table compares median process FPS for full discovery on every frame and a
stationary interval of eight with exact comparison. Video reacquisition was
enabled in both modes. DGX Spark ran CUDA 13.0, driver 580.95.05, and host core 6.
Each of three paired, alternating process blocks used one warm-up traversal
and two timed traversals. Both scopes include result retrieval, and host
input includes upload.

The changing inputs are the same AprilTag camera-cuts and fixed 4K sequences
and the ArUco motion-texture fixtures used for reacquisition verification.
To make the repeated input, take frames at the quarter, midpoint and
three-quarter indices of each sequence, and send each frame eight times.
The paired results contain identical IDs and corners on every measured frame.

| Detector | Input | Repeated, device | Repeated, host | Changing, device | Changing, host |
| --- | --- | ---: | ---: | ---: | ---: |
| AprilTag | 720p | 1,763 → 9,762 | 1,409 → 6,514 | 1,489 → 1,421 | 1,214 → 1,196 |
| AprilTag | 4K | 172 → 1,082 | 164 → 826 | 146 → 139 | 139 → 133 |
| ArUco | 720p | 916 → 4,057 | 885 → 3,220 | 942 → 880 | 813 → 760 |
| ArUco | 4K | 681 → 2,174 | 574 → 1,392 | 688 → 624 | 560 → 526 |

In a separate 16-frame CUDA trace with identical input, each backend ran
14 comparison kernels and two full searches. The comparison kernel averaged
0.004–0.005 ms per call at 720p and 0.039–0.041 ms at 4K. These times exclude
host synchronization, result retrieval and reference copies.

Full discovery still runs at the refresh deadline. A sequence where almost
every frame changes pays for the comparison before each full search.
Local timing rows, traces, and p50, p95 and p99 summaries are under
`build/square-video-stationary/`.

### Ordered video verification

On the labeled AprilTag sequences, history recovered one tag on the 720p
camera cuts (252 to 253 of 292) and two on fixed 4K (113 to 115 of 120).
Existing detections kept their IDs and corners. There were no new unmatched
observations, wrong IDs, orientation errors or stale results. These comparisons
use adaptive CUDA with the shared reader and the step-2 candidate pass disabled.

The CUDA regression tests cover a moved tag missed by ordinary discovery,
a distinct instance of the same ID, a replacement ID, an empty frame, and
an explicit history reset. The ArUco test also switches input buffers, checks
oriented corners, and checks the history reset on a dimension change.
Both DGX Spark and Jetson AGX Orin passed these tests. Spark Compute Sanitizer
memcheck and synccheck reported zero errors in both reacquisition paths.

On the ArUco motion-texture fixture, both modes found the same IDs and
corners on all 24 frames at each resolution. This test uses the ArUco3
detection strategy with subpixel refinement.

DGX Spark timings use CUDA 13.0 and driver 580.95.05. Each process used host
core 6, one warm-up traversal, and three timed traversals. The reported
values are medians of three alternating process pairs. Both input scopes
include result retrieval. Device input starts after the upload completes.

| Detector | Input | Device FPS, off → on | Host FPS, off → on | Device p95 ms, off → on | Host p95 ms, off → on |
| --- | --- | ---: | ---: | ---: | ---: |
| AprilTag | 720p | 1,553 → 1,535 | 1,287 → 1,242 | 2.214 → 2.216 | 2.384 → 2.528 |
| AprilTag | Fixed 4K | 148 → 145 | 141 → 139 | 8.458 → 8.465 | 8.899 → 8.891 |
| ArUco | 720p | 923 → 932 | 824 → 814 | 1.346 → 1.354 | 1.578 → 1.534 |
| ArUco | 4K | 726 → 701 | 606 → 570 | 1.704 → 1.722 | 2.080 → 2.088 |

One 4K AprilTag host-input block varied substantially. The comparisons
characterize the overhead of keeping full discovery enabled at this scale.
Separate 16-frame device-input traces measured 0.020 ms/frame and
0.098 ms/frame in the AprilTag history kernel. The three ArUco history
kernels averaged 0.005 ms/frame combined at each resolution on frames
where ordinary discovery already found the tag. Local test results, timing
rows and traces are under `build/square-video-reacquisition/`.

### Payload verification

On DGX Spark, the two AprilTag CUDA payload readers matched the same 252 of
292 labels on 720p camera cuts and 113 of 120 on fixed 4K. Ordered CPU video
matched 286 and 120 on those inputs. The 4K CUDA routes each returned one
additional detection. The frames and labels follow the
[CPU benchmark manifests](../measurements/2026-12-14-apriltag-cpu/README.md).

In the Spark CUDA 13.0 run, one host core issued each synchronous detector
call. Four alternating process blocks each used two warm-up traversals and
five measured traversals. Measurements include result retrieval. The device
input scope starts after upload completes, and the host input scope includes
upload. Values shown are median process p95 in milliseconds.

| Input | CUDA input | Existing reader | Shared reader |
| --- | --- | ---: | ---: |
| 720p | Device | 2.215 | 2.162 |
| 720p | Host | 2.287 | 2.322 |
| Fixed 4K | Device | 8.516 | 8.419 |
| Fixed 4K | Host | 10.301 | 10.218 |

The 4K timing varied across blocks. The measured CUDA reader remains opt-in.
Local quality and timing evidence is under `build/cuda-square-april-eval/`.

For ArUco, 24 frames per resolution from the moving-marker texture fixture
produced identical IDs and corner coordinates with recovery enabled and
disabled. These inputs exercised the canonical success path. On Spark core
5 with four alternating blocks, device-input p95 went from 1.048 to 1.061 ms
at 720p and from 1.435 to 1.337 ms at 4K. With upload included it went from
1.454 to 1.543 ms and from 2.036 to 2.012 ms, respectively. Local timing
and label evidence is under `build/square-tag-aruco-qa/`.

The ArUco recovery test forces canonical rejection, checks the recovered
ID, rotation and oriented corners, then reuses the same device address for
a blank frame. DGX Spark and Jetson AGX Orin passed this test and the
AprilTag CUDA tests. Compute Sanitizer memcheck and synccheck found zero
errors in the Spark ArUco recovery and AprilTag synthetic tests.

### Candidate verification

The following AprilTag results compare adaptive CUDA with the additional
step-2 pass. The ID and corner coordinates of all 716 prior outputs across
10 evaluated input groups were identical. The additional pass produced one
more label-unmatched detection in FRC and one in the independent real-image
set. Those two observations have no ground-truth ID.

| Input | Adaptive matches | With step-2 pass |
| --- | ---: | ---: |
| 720p camera cuts | 252/292 | 264/292 |
| Fixed 4K | 113/120 | 117/120 |
| FRC | 173/217 | 194/217 |
| Independent real images | 121/140 | 130/140 |

On DGX Spark, one host core issued synchronous calls to the same CUDA 13.0
binary. Each of four alternating process blocks used two warm-up and five
measured traversals. FPS and p95 are medians across blocks. Device input
excludes upload, while host input includes upload.

| Input | CUDA input | FPS, adaptive → step 2 added | p95 ms, adaptive → step 2 added |
| --- | --- | ---: | ---: |
| 720p | Device | 1,608 → 806 | 2.210 → 2.893 |
| 720p | Host | 1,302 → 738 | 2.348 → 2.939 |
| Fixed 4K | Device | 147 → 110 | 8.369 → 10.720 |
| Fixed 4K | Host | 141 → 106 | 8.656 → 11.198 |

DGX Spark and Jetson AGX Orin passed the AprilTag CUDA tests, including
step-2 recovery on a sweep of small-tag sampling phases and a blank
frame after recovery. Spark Compute Sanitizer memcheck and synccheck
reported zero errors. Local quality and timing evidence is under
`build/cuda-square-april-supplement/`.

The ArUco CUDA mask matches an independent scalar oracle for pitched,
odd-sized images. A detector test recovers a tag with adaptive candidates
disabled by configuration and checks a blank frame at the same device
address before detecting the tag again.

On DGX Spark, the source-size component-extrema detector matched all 24
moving-marker texture frames per resolution with either setting. The two
settings returned identical IDs and corners and no extra detections on
these inputs. Four alternating process blocks per input kind used two
warm-up and five measured traversals. The times include result retrieval.

| Input | CUDA input | FPS, adaptive → tile added | p95 ms, adaptive → tile added |
| --- | --- | ---: | ---: |
| 720p | Device | 302 → 195 | 3.459 → 5.269 |
| 720p | Host | 231 → 169 | 5.286 → 6.794 |
| 4K | Device | 48.5 → 36.2 | 21.068 → 28.149 |
| 4K | Host | 47.3 → 33.4 | 22.047 → 30.927 |

In a separate eight-frame CUDA trace per setting, the two tile mask kernels
summed to 0.014 ms/frame at 720p and 0.177 ms/frame at 4K. Most of the added
GPU time came from running candidate extraction on the extra mask. Spark
Compute Sanitizer memcheck and synccheck reported zero errors on both new
ArUco tests. Local results and traces are under
`build/square-tag-aruco-native-bench/`.

## Goals

Compare full discovery and the optional video modes on labeled AMR footage.
Measure recall, pose error, and latency with device input and with upload
included before reconsidering the default.

## Open questions

How much recall can a wider bounded search recover on strong motion and
perspective changes? Which tile-level noise criteria preserve first-frame
arrivals on recorded fixed-camera video?
