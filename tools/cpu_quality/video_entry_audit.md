# Ordered ArUco entry audit

## Purpose

Check whether the video detector finds a new marker in its first visible frame. Each output is scored against the rendered ID and four ordered corners. The full-image CPU detector and OpenCV provide independent, frame-by-frame comparisons at the same settings.

## Scope

The audit uses single-threaded host Gray8 input, OpenCV 4.14.0, `DICT_ARUCO_MIP_36h12` by default, default ArUco3 settings and a fresh video history for each first-appearance case. Each case starts with either an empty frame or a known bright neighbor. Rotation uses an OpenCV bilinear affine warp on a padded marker. More than one instance can have the same ID.

| Sweep | Cases | Rendering conditions |
| --- | ---: | --- |
| Contrast | 72 | 720p and 4K, three IDs, twelve contrasts from 7 to 120 gray levels |
| Rotation and placement | 576 | Both resolutions, three sides (96, 128, 160 px at 720p, tripled at 4K), three angles (0°, 15°, 38°), 32 sample-grid offsets, contrast 15 |
| Neighbor | 60 | Both resolutions, five gaps from 12 to 160 px at 720p, contrasts 12, 14, 15, and matching or different IDs |

A separate 192-case sweep disables ArUco3 scaling and fixes the marker side at 64 actual pixels at both 720p and 4K. It tests the same three angles and 32 placement offsets at contrast 15. The default MIP audit requires both routes to detect all 192.

## Current state

Each output marker must match one rendered instance with the correct ID, finite coordinates, canonical corner order and worst corner error at most half a marker cell (side / 16 for MIP). The initial bright neighbor must survive entry of the second marker. The audit fails if an entry found by full-frame detection is absent from the ordered result. It also verifies case totals and recall floors from the accepted measurement. For the 576-case placement sweep, the full-image floor is 457 and ordered video must match all 576 entries. On Core i9-12900KS, the original full detector at `7ea950d`, the candidate full detector and OpenCV 4.14.0 each detected 457 entries. Spark and Orin detected 458 with the full detector. Every full-visible entry is checked individually on the host running the audit. Separate counts report missed rendered entries for each route and correctly decoded entries unique to video. Synthetic low-contrast markers can be missed by both routes.

Each sweep must retain every OpenCV-detected entry and have shared-corner RMSE no higher than OpenCV. RMSE uses the four ordered corners of each newly entering marker detected by both routes. The existing bright neighbor is checked separately. The table shows DGX Spark results.

| Entry sweep | OpenCV / ordered entries | Shared corner RMSE (px), OpenCV / previous ordered / current ordered |
| --- | ---: | ---: |
| Contrast | 48 / 56 | 0.616 / 0.895 / 0.267 |
| Rotation and placement | 458 / 576 | 0.680 / 0.682 / 0.576 |
| Neighbor | 24 / 30 | 0.615 / 0.602 / 0.417 |
| Fixed 64 px | 192 / 192 | 0.554 / 0.554 / 0.100 |

Across seven hosts, full-image results matched OpenCV IDs and ordered corners in all 900 cases per host. On Spark the current ordered detector missed 16 contrast entries and 30 neighboring entries. It recovered all 86 rotation entries missed by the previous release. The three x86 hosts shared 457 rotation entries with OpenCV and had an ordered RMSE of 0.569 px on those entries.

A second sequence uses 24 marker-free frames per resolution with deterministic independent Gray8 noise around intensity 220, integer amplitudes of 5, 7 and 10, and an 8 × 8 block-noise case at amplitude 7. The amplitude-7 pixel and block cases also run with noise restricted to a 128 × 128 patch on a stable background. Each sequence resets OpenCV's random seed to 20261202 and uses a 12-frame refresh interval. Each sequence runs with the default weak proposals and with weak proposals disabled. The audit checks for false detections and reports full searches and regional searches for each setting. At amplitudes 5 and 7 the seeded fixtures should perform only the two scheduled full searches with zero regional searches. At amplitude 10 strong sample changes trigger full searches on all 24 frames. The film-grain model represents generated intensity variation. Camera compression, lighting and optics require footage.

Build and run from the repository root against the pinned OpenCV package.

```sh
cmake -S cpu/standalone -B build/video-entry-audit -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4 -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/video-entry-audit --target aruco3cuda_cpu_video_entry_audit
build/video-entry-audit/cpu/aruco3cuda_cpu_video_entry_audit
```

Pass `--observations` and redirect standard output to an ignored file to retain each first-visible frame’s parameters, rendered labels and ordered corners from all three routes. A missing marker has no row for its route. A successful run prints per-sweep summaries and exits with status zero. The [paired evaluation](../../docs/measurements/2026-12-02-aruco-video-quality/README.md) records the measured results. The [focused video tests](../../test/cpu/test_cpu_video_detector.cpp) also check entry at each age of a four-frame refresh cycle, two weak tiles versus three in one neighborhood, small-track recovery, invalid inputs and reset. To execute these in the same build, configure with `-DARUCO3CUDA_BUILD_TESTS=ON`, build `aruco3cuda_cpu_tests`, then run `ctest --test-dir build/video-entry-audit -R CpuVideoDetectorTest --output-on-failure`.

### Conventional ArUco dictionaries

Pass `--dictionary DICT_4X4_50` to run the same cases for another dictionary.
The renderer wraps each ID into the selected codebook and scores corners using
its cell size. Each sweep checks that video retains every full-frame and OpenCV
entry and has no higher shared-corner RMSE than OpenCV. The MIP-specific
recall floors apply to MIP. Unmatched outputs are counted separately for each
route. A shared outlier must have the identical ID and four ordered corners.

On DGX Spark the sixteen 4×4 through 7×7 dictionaries and `DICT_ARUCO_ORIGINAL`
covered 15,300 entry cases with 16,320 labeled positions, including bright
neighbors. The candidate matched **15,531** positions, the previous release
(`896db98`) matched **13,552**, and OpenCV matched **12,878**. The candidate
retained every match from both controls. On the 12,848 positions common to all
three, ordered-corner RMSE was 0.589 px for the candidate, 0.747 px for the
previous release and 0.873 px for OpenCV. Two video quads exceeded the corner
tolerance on the same adjacent-marker scene in `DICT_7X7_100` and
`DICT_7X7_250`. Both were identical to OpenCV and the previous release.
OpenCV had seven out-of-tolerance outputs across the 17 dictionaries.

For a cross-version comparison, compile the same audit and dictionary-name table
against each release’s detector headers and library. An older detector that
misses entries can exit unsuccessfully after printing the full comparison.
With a conventional dictionary and `--observations`, each `confirmed` row
identifies the matched label index and ID of its preceding `entry` row.
The following reports every previously matched position that disappeared.

```sh
for version in previous candidate; do
  awk '/^entry / { scene=$0 } /^confirmed / { print scene, $0 }' "$version.txt" |
    LC_ALL=C sort > "$version.matches"
done
LC_ALL=C comm -23 previous.matches candidate.matches
```

The [photographic entry audit](photo_entry_audit.md) covers all 18 ArUco
dictionaries on the locked industrial background corpus.

## Goals

Preserve first-appearance recall through changes to temporal proposals and contour extraction. Measure the cost of unnecessary region proposals on generated marker-free inputs.

## Open questions

How does first-appearance recall vary with sensor gain and subpixel camera motion on recorded video?
