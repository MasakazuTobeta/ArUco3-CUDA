# Compact component prefilter experiment

## Purpose

Measure whether the compact union-find representation used by the
[AprilTag CPU quad extractor](../../../apriltag/cpu/quad_union_find.h) makes
ArUco's component prefilter worthwhile before contour tracing.

## Scope

Compare three CPU paths with one thread: the current optimized detector, the
same detector with the existing OpenCV GRANA prefilter, and with the compact
prefilter. All paths use the same contour extractor and decoding options.
The two prefilters use the same eight-neighbor connectivity and preserve
components at the perimeter cutoff. The compact prefilter reuses a
signed 32-bit entry per pixel, using the root size for the area test.
The OpenCV label image also uses 32-bit entries. The compact path avoids
component statistics and centroids and uses its own traversal.

## Current state

The compact prefilter is opt-in via `compact_component_prefilter_`. The
existing options and their benchmark variants are listed in the
[CPU detector guide](../../../cpu/cpu_detector.md).

### Conditions

These measurements used the experimental changes on top of `830d9a1`.

DGX Spark and Jetson AGX Orin ran on CPU 6 with OpenCV 4.14.0, one OpenCV
thread, and Release `-O3 -DNDEBUG`. Spark used GCC 13.3 and the
`performance` governor. Orin used GCC 9.4 and `schedutil`; its power
query reported MAXN and could not read the EMC cap. No clocks were fixed.

Each case uses the existing four-marker clean and noisy inputs at 720p and
4K with `DICT_ARUCO_MIP_36h12`. Run both ArUco3 modes with 15 warm-up and
80 timed calls per route per process. Three independent processes ran per
case except for the supplemental full-resolution Orin cases, which use
one complete process because of their longer runtime. The runner
rotates detector order per call, and process launch rotates the initial
route. Timing starts with decoded host pixels and ends with host detections.
Image decoding, initialization, and the OpenCV compatibility check are
outside the timed interval.

### Results

Each cell lists p50 / p95 / p99 in milliseconds, using the median of the
available process-level percentiles.

| Host | ArUco3 | Input | Optimized | GRANA prefilter | Compact prefilter |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | On | 720p clean | 0.299 / 0.317 / 0.331 | 0.741 / 0.761 / 0.783 | 0.648 / 0.665 / 0.672 |
| DGX Spark | On | 720p noisy | 2.105 / 2.173 / 2.216 | 2.909 / 2.994 / 3.028 | 3.551 / 3.642 / 3.742 |
| DGX Spark | On | 4K clean | 0.694 / 0.745 / 0.781 | 1.596 / 1.648 / 1.736 | 1.163 / 1.216 / 1.266 |
| DGX Spark | On | 4K noisy | 3.390 / 3.516 / 3.583 | 4.235 / 4.373 / 4.445 | 4.965 / 5.111 / 5.241 |
| DGX Spark | Off | 720p clean | 1.650 / 1.760 / 1.810 | 4.123 / 4.225 / 4.395 | 4.431 / 4.583 / 4.762 |
| DGX Spark | Off | 720p noisy | 32.228 / 32.604 / 32.792 | 45.591 / 46.030 / 46.473 | 52.382 / 52.791 / 53.159 |
| DGX Spark | Off | 4K clean | 11.256 / 11.472 / 11.628 | 33.174 / 33.486 / 34.930 | 30.423 / 31.864 / 32.260 |
| DGX Spark | Off | 4K noisy | 224.196 / 226.105 / 226.618 | 320.456 / 322.403 / 323.520 | 385.398 / 387.991 / 389.496 |
| Jetson AGX Orin | On | 720p clean | 1.171 / 1.221 / 1.258 | 2.040 / 2.115 / 2.157 | 1.951 / 2.002 / 2.023 |
| Jetson AGX Orin | On | 720p noisy | 4.716 / 4.799 / 4.956 | 6.858 / 6.959 / 7.169 | 7.924 / 8.029 / 8.166 |
| Jetson AGX Orin | On | 4K clean | 3.322 / 3.387 / 3.510 | 5.453 / 5.536 / 5.648 | 4.406 / 4.484 / 4.601 |
| Jetson AGX Orin | On | 4K noisy | 8.409 / 8.519 / 8.754 | 11.002 / 11.140 / 11.251 | 11.977 / 12.119 / 12.237 |
| Jetson AGX Orin | Off | 720p clean | 4.854 / 4.915 / 4.961 | 10.980 / 11.128 / 11.323 | 11.341 / 11.519 / 11.665 |
| Jetson AGX Orin | Off | 720p noisy | 62.903 / 63.215 / 63.360 | 92.157 / 92.435 / 92.771 | 103.032 / 103.454 / 104.369 |
| Jetson AGX Orin | Off | 4K clean | 32.023 / 32.433 / 32.766 | 84.013 / 84.350 / 85.026 | 78.382 / 79.360 / 80.005 |
| Jetson AGX Orin | Off | 4K noisy | 456.777 / 457.803 / 458.942 | 670.727 / 671.431 / 671.734 | 794.477 / 795.690 / 796.352 |

The optimized detector had the lowest p50 in every measured case. With
ArUco3 enabled, the compact path improved on GRANA for clean images on
both hosts and took longer on noisy images. The opt-in retains the
experiment for comparison.

A separate Spark diagnostic used one process per route and 10 warm-up plus
40 timed calls on the two 4K ArUco3-enabled images. The noisy-image candidate
phase took 2.607 ms with the default, 3.493 ms with GRANA and 4.256 ms with
the compact filter. This stage includes the prefilter and contour extraction.
Peak process RSS, including the decoded input and OpenCV reference check, was
29,932 / 30,880 / 30,756 KiB for the three routes in the same order. The
process peaks cannot isolate allocator or workspace costs.

### Detection compatibility

The measured routes agreed with OpenCV on four detected IDs, ordered corner
coordinates and rejected counts. The full-corpus test also compares the
compact route with OpenCV on 91 images with ArUco3 on and off at 1, 2 and 4
threads. A direct mask test compares all 3×3 masks against GRANA at six
perimeter cutoffs. Independent QA checked 2,102,402 masks against an
eight-neighbor flood-fill oracle, including all 4×4 masks with strided input
and cutoff boundaries. An additional 144 detection comparisons exercised
both prefilters and the default on reused, strided inputs with clean and
noisy backgrounds, joined borders and small markers.

### Reproduction

Use the four `cpu_{1280x720,3840x2160}_n4_{clean,noise}.png` images in the
prepared steady-state corpus. Their file SHA-256 values are:

| Input | SHA-256 |
| --- | --- |
| 720p clean | `162afdaceaaaab93a85c743ad1b11fb9271c0c3890b4d50bfa97b7e55f8040ba` |
| 720p noisy | `21d508839e297e1e58e638ace2a03ae40e8cae159019cfbd4f4cffdfb253a889` |
| 4K clean | `ac7a4feefab82800ccbcef233fe07988afd6849367057e2214aff5b15ee0649c` |
| 4K noisy | `a76861c04d180878a7666e0df938efff88cc530fce845e72b23d42d953be7195` |

Build the [standalone CPU benchmark](../../../README.md#choose-a-detector).
Run the following for both resolutions and both ArUco3 modes. Start each
repeat in a fresh process and rotate the variant list.

```sh
taskset -c 6 build/cpu/cpu/aruco3cuda_cpu_benchmark \
  --input-dir /path/to/prepared-input --filter cpu_3840x2160_n4 \
  --threads 1 --warmup 15 --iterations 80 --aruco3 1 --save-samples \
  --variants optimized,optimized_prefilter,optimized_prefilter_compact
```

The original inputs and timing output remain local. The retained runs are
under `build/aruco-prefilter-transfer/` and
`build/aruco-prefilter-trial-orin/`.

## Goals

Find a contour prefilter that reduces total call latency while preserving
OpenCV-compatible detection. Require evidence on both clean and noisy inputs
before changing the default.

## Open questions

Can an eight-connected prefilter operating on runs or packed words amortize
the connected-component scan on noisy inputs? Its output and cutoff must
match the same mask oracle before timing.
