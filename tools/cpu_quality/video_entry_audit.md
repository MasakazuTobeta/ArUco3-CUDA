# Ordered ArUco entry audit

## Purpose

Check whether the video detector finds a new marker in its first visible frame. Each output is scored against the rendered ID and four ordered corners. The full-image CPU detector supplies a second reference at the same settings.

## Scope

The audit uses single-threaded host Gray8 input, OpenCV 4.14.0, `DICT_ARUCO_MIP_36h12`, default ArUco3 settings and a fresh video history for each first-appearance case. Each case starts with either an empty frame or a known bright neighbor. Rotation uses an OpenCV bilinear affine warp on a padded marker. More than one instance can have the same ID.

| Sweep | Cases | Rendering conditions |
| --- | ---: | --- |
| Contrast | 72 | 720p and 4K, three IDs, twelve contrasts from 7 to 120 gray levels |
| Rotation and placement | 576 | Both resolutions, three sides (96, 128, 160 px at 720p, tripled at 4K), three angles (0°, 15°, 38°), 32 sample-grid offsets, contrast 15 |
| Neighbor | 60 | Both resolutions, five gaps from 12 to 160 px at 720p, contrasts 12, 14, 15, and matching or different IDs |

A separate 192-case sweep disables ArUco3 scaling and fixes the marker side at 64 actual pixels at both 720p and 4K. It tests the same three angles and 32 placement offsets at contrast 15. All 192 rendered markers must be detected on entry by both routes.

## Current state

Each output marker must match one rendered instance with the correct ID, finite coordinates, canonical corner order and worst corner error at most half a marker cell (side / 16). The initial bright neighbor must survive entry of the second marker. The audit fails if an entry found by full-frame detection is absent from the ordered result. It also verifies case totals and recall floors from the accepted measurement. For the 576-case placement sweep, the full-image floor is 457 and the video floor is 490. On Core i9-12900KS, the original full detector at `7ea950d`, the candidate full detector and OpenCV 4.14.0 each detected 457 entries. Spark and Orin detected 458 with the full detector. Every full-visible entry is checked individually on the host running the audit. Separate counts report missed rendered entries for each route and correctly decoded entries unique to video. Synthetic low-contrast markers can be missed by both routes.

A second sequence uses 24 marker-free frames per resolution with deterministic independent Gray8 noise around intensity 220, integer amplitudes of 5, 7 and 10, and an 8 × 8 block-noise case at amplitude 7. The amplitude-7 pixel and block cases also run with noise restricted to a 128 × 128 patch on a stable background. Each sequence resets OpenCV's random seed to 20261202 and uses a 12-frame refresh interval. Each sequence runs with the default weak proposals and with weak proposals disabled. The audit checks for false detections and reports full searches and regional searches for each setting. At amplitudes 5 and 7 the seeded fixtures should perform only the two scheduled full searches with zero regional searches. At amplitude 10 strong sample changes trigger full searches on all 24 frames. The film-grain model represents generated intensity variation. Camera compression, lighting and optics require footage.

Build and run from the repository root against the pinned OpenCV package.

```sh
cmake -S cpu/standalone -B build/video-entry-audit -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4 -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/video-entry-audit --target aruco3cuda_cpu_video_entry_audit
build/video-entry-audit/cpu/aruco3cuda_cpu_video_entry_audit
```

A successful run prints per-sweep summaries and exits with status zero. The [paired evaluation](../../docs/measurements/2026-12-02-aruco-video-quality/README.md) records the measured results. The [focused video tests](../../test/cpu/test_cpu_video_detector.cpp) also check entry at each age of a four-frame refresh cycle, two weak tiles versus three in one neighborhood, small-track recovery, invalid inputs and reset. To execute these in the same build, configure with `-DARUCO3CUDA_BUILD_TESTS=ON`, build `aruco3cuda_cpu_tests`, then run `ctest --test-dir build/video-entry-audit -R CpuVideoDetectorTest --output-on-failure`.

## Goals

Preserve first-appearance recall through changes to temporal proposals and contour extraction. Measure the cost of unnecessary region proposals on generated marker-free inputs.

## Open questions

How does first-appearance recall vary with sensor gain and subpixel camera motion on recorded video?
