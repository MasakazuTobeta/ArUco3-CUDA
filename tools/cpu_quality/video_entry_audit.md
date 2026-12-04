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

A match requires the rendered ID and four finite corners in canonical order, each within half a marker cell (side / 16 for MIP). The video detector must retain the bright neighbor and every entry found by the full-image detector or OpenCV. In each sweep, its corner RMSE on entries shared with OpenCV must be at or below OpenCV’s. The MIP placement sweep requires at least 457 full-image matches and all 576 ordered matches.

Results on DGX Spark use the four corners of each shared entry.

| Entry sweep | OpenCV / ordered entries | Shared corner RMSE (px), OpenCV / previous ordered / current ordered |
| --- | ---: | ---: |
| Contrast | 48 / 56 | 0.616 / 0.895 / 0.267 |
| Rotation and placement | 458 / 576 | 0.680 / 0.682 / 0.576 |
| Neighbor | 24 / 30 | 0.615 / 0.602 / 0.417 |
| Fixed 64 px | 192 / 192 | 0.554 / 0.554 / 0.100 |

On all seven hosts, the full-image detector matched OpenCV’s IDs and ordered corners in all 900 cases. The three x86 hosts shared 457 placement entries with OpenCV, with ordered RMSE of 0.569 px.

The marker-free test runs 24 frames per resolution with seeded Gray8 noise around intensity 220 (OpenCV seed 20261202). It compares weak proposals enabled and disabled at a 12-frame refresh interval. Pixel noise at amplitudes 5 and 7 and 8 × 8 block noise at amplitude 7 must trigger only the two scheduled full searches and zero regional searches. Both amplitude-7 patterns also run inside a 128 × 128 patch. At amplitude 10, strong changes trigger full searches on all 24 frames. The audit checks for false detections throughout.

Build and run from the repository root against the pinned OpenCV package.

```sh
cmake -S cpu/standalone -B build/video-entry-audit -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4 -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/video-entry-audit --target aruco3cuda_cpu_video_entry_audit
build/video-entry-audit/cpu/aruco3cuda_cpu_video_entry_audit
```

Use `--observations` to emit frame parameters, rendered labels and detected IDs and corners. For the focused video tests, configure with `-DARUCO3CUDA_BUILD_TESTS=ON`, build `aruco3cuda_cpu_tests`, then run `ctest --test-dir build/video-entry-audit -R CpuVideoDetectorTest --output-on-failure`. [Seven-host measurements](../../docs/measurements/2026-12-04-aruco-accuracy/README.md)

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
