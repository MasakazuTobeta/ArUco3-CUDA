# AprilTag CPU checkpoint on December 13, 2026

## Purpose

Measure tag36h11 detector throughput, recall and corner localization after the
experimental CPU refactoring.

## Scope

The candidate was a frozen, unpublished experimental working tree based on
`055c4e3`. Its source-manifest SHA-256 is
`e75de777597957292193c8fa7ccd7201161f6fa9063864f0d164a395b982c5a1`.
A clean checkout of `055c4e3` supplied the live control. The results describe
the experimental candidate and its same-run control. The measured source
snapshot is retained with the local benchmark evidence.

## Current state

### Throughput

Detector-call FPS on one pinned CPU core per host. Single image uses the
default `Detector`. No history resets the default `VideoDetector` before
each frame. Ordered video resets it before each traversal. NAPA uses version
0.6.1, a 22 px minimum side and capacities of 64 for 720p and 512 for 4K.

| CPU host | 720p single | 720p no history | 720p ordered | 720p NAPA | 4K single | 4K no history | 4K ordered | 4K NAPA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1,167.6 | 1,365.7 | 3,650.6 | 5,816.2 | 78.3 | 66.1 | 283.5 | 399.0 |
| Jetson Orin NX | 401.5 | 449.0 | 1,207.0 | 1,731.4 | 27.5 | 22.7 | 94.8 | 128.9 |
| Jetson AGX Orin | 443.3 | 493.1 | 1,318.5 | 1,868.1 | 30.3 | 24.8 | 103.1 | 139.7 |
| Jetson AGX Thor | 692.4 | 746.2 | 1,963.7 | 3,129.9 | 46.3 | 40.9 | 174.7 | 236.4 |
| Xeon w7-3565X | 903.8 | 758.3 | 1,521.6 | 4,260.9 | 75.7 | 62.0 | 248.9 | 287.9 |
| Core i9-12900KS | 1,003.2 | 924.7 | 2,134.3 | 5,202.3 | 81.1 | 65.4 | 279.7 | 339.3 |
| Core Ultra 7 265 | 1,078.3 | 971.9 | 2,297.6 | 5,720.2 | 85.7 | 67.4 | 293.1 | 377.8 |

NAPA led ordered throughput in all 14 host and input comparisons. DGX Spark
core 6 detector-call latency is in milliseconds. OpenCV 4.14.0 uses native
resolution and `CORNER_REFINE_APRILTAG`.

| Detector | 720p p50 / p95 / p99 | 4K p50 / p95 / p99 |
| --- | ---: | ---: |
| Single image | 0.297 / 3.693 / 4.047 | 10.218 / 15.969 / 16.195 |
| Video, no history | 0.702 / 1.223 / 1.458 | 19.183 / 21.249 / 22.786 |
| Video, ordered | 0.199 / 0.746 / 1.403 | 0.909 / 12.205 / 21.615 |
| NAPA | 0.142 / 0.378 / 0.439 | 2.427 / 2.904 / 2.973 |
| OpenCV | 185.441 / 206.322 / 210.677 | 409.512 / 560.975 / 562.490 |

OpenCV median throughput was 5.6 FPS at 720p and 2.1 FPS at 4K. In alternating runs on DGX Spark core 7,
ordered video throughput fell from 6,618.1 to 3,652.8 FPS on 720p camera cuts
and from 829.9 to 282.3 FPS on locked 4K relative to the live `055c4e3`
control. The 4K p95 grew from 1.672 to 12.172 ms.

### Accuracy

Counts require a matching labeled position, ID and orientation. The
throughput inputs have complete labels.

| Input | Single | No history | Ordered | Control ordered | NAPA | OpenCV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 720p camera cuts | 201/292 | 286/292 | 286/292 | 286/292 | 245/292 | 250/292 |
| Locked 4K | 107/120 | 119/120 | 120/120 | 120/120 | 98/120 | 108/120 |

Ordered video retained every labeled control match on these inputs. On the
common matches, its corner RMSE went from 0.7165 to 0.7172 px on camera cuts
and from 0.0724 to 0.3117 px on locked 4K. All routes in the table had zero
unmatched detections, wrong IDs, wrong orientations and stale detections.

On four FRC sets and the photographed field, across 115 frames, ordered
video fell from 260 to 167 of 264 reference labels. NAPA recovered 223 and
OpenCV recovered 160. The single-image outputs were identical to the
control and covered 195 labels. Ordered corner RMSE on the 167 matches both
project builds found rose from 0.183 to 0.521 px. The incomplete FRC and
field labels leave some returned detections unverified.

Kallwies uses 800 synthetic images at 2448 × 2048. Construction of a fresh
detector for each image makes this a single-image and fresh-video test.
The table reports the RMSE of each route over its own correct full matches.

| Detector | Full matches / 76,600 | Corner RMSE (px) |
| --- | ---: | ---: |
| Single image, both project builds | 63,393 | 1.7680 |
| Fresh video, `055c4e3` | 45,191 | 0.2423 |
| Fresh video, candidate | 46,363 | 0.2399 |
| NAPA 0.6.1, minimum side 16 px | 71,546 | 0.0225 |
| AprilTag 3 | 56,739 | 0.1234 |
| OpenCV 4.14.0, subpixel refinement | 76,532 | 0.7434 |

Fresh video gained 1,172 full matches and 62 partial matches. On the 45,191
full matches shared by the two fresh-video builds, RMSE was 0.242316 px on
the control and 0.242302 px on the candidate. No outputs remained unmatched
after scoring both full and partial labels. Kallwies uses canonical corner
order `[1, 0, 3, 2]` and a −0.5 px offset on each axis.

### Measurement and reproduction

Camera cuts uses 200 predecoded 1280 × 720 Gray8 frames. Locked 4K uses
28 predecoded 3840 × 2160 Gray8 frames. Frame hashes were verified and all
routes used the same frame order. Manifest SHA-256 values are recorded below.

```text
camera-cuts  a9db55f8441a4b3ee44b2fabbd23ba79f949ebd8d9cea1a1f2270a3e034fbdff
locked-4k    fd41816c1eaab4572c1447ab2b7332637a0973a552dd4d08f9dc7f18f64af378
frc          766ce4984aec7ec3d86bd885f3ff321a5e4de88e8252605024865e4d20ae384e
frc-events   a8d426f56ca6b4addb56b998e90ee76d514c83cb3b0332c6d6bc75cdf8e83da4
frc-small    b2cd4e3a2e1d03acea3d3e6dacae74ade7f192ba4efe43765f6ef17a323b2613
frc-holdout  b568193acf3571f174a13da6de53fef08cf2ffe3699f7aedb4a390c075197fe6
field        26e92a776ff6ff92a3743ddef2b14a8dba2d2d2aba842420f3c841ff9c0e60d8
kallwies     0c815ef006daff672bffbbe4b78f4c6c4e57321cd09548d24726b8acf1e5360b
```

The project and NAPA used four process blocks with balanced launch order,
two warm-up and five measured traversals per process. Spark OpenCV used two
blocks with one warm-up and two measured traversals. Timing covers the
synchronous detector call through returned detections. Image decoding,
detector construction, resets and logging happen outside timing. FPS is the
median of per-process frame counts divided by their summed call time.
Latency percentiles are medians of per-process nearest-rank percentiles.

Release builds use OpenCV 4.14.0 and GCC 13.3 except for the Xeon, which uses
Clang 18.1.3. Hosts used their existing clock and power settings.

| Host | CPU and governor | Compiler target |
| --- | --- | --- |
| DGX Spark | 6, performance | `-mcpu=native` |
| Jetson Orin NX | 6, schedutil | `-march=armv8.2-a -mtune=cortex-a78ae` |
| Jetson AGX Orin and Thor | 6, schedutil | `-march=armv8.2-a` |
| Xeon w7-3565X | 2, powersave | `-march=sapphirerapids -ffp-contract=fast` |
| Core i9-12900KS | 12, powersave | `-march=x86-64-v3` |
| Core Ultra 7 265 | 2, powersave | `-march=x86-64-v3` |

With the measured source snapshot available, build with
`ARUCO3_APRILTAG_SMALL_BENCHMARK=ON` and `CMAKE_BUILD_TYPE=Release`. Set
`core` and `capacity` for the host and workload and supply the same frame
paths in manifest order as the positional arguments.

```sh
taskset -c "$core" aruco3cuda_apriltag_small_sequence 0 2 5 "$@"
taskset -c "$core" aruco3cuda_apriltag_small_sequence --search video --reset-each-frame 2 2 5 "$@"
taskset -c "$core" aruco3cuda_apriltag_small_sequence --search video 2 2 5 "$@"
taskset -c "$core" python3 apriltag/benchmark/compare_napa_cpu.py --napa-worker --min-tag-px 22 --max-detections "$capacity" 2 5 "$@"
taskset -c "$core" aruco3cuda_apriltag_opencv_sequence 1 1 2 "$@"
```

The source snapshot, input manifests, raw timings, score details and
environment logs are retained locally under
`build/2026-12-13-apriltag-checkpoint/`. Repeating this checkpoint requires
that snapshot and those data files. [Sequence runner](../../../apriltag/benchmark/small_sequence.cpp) · [Scoring](../../../apriltag/benchmark/compare_video_quality.py) · [Storage policy](../README.md)

## Goals

Preserve labeled matches and corner accuracy across workloads while
improving detector-call throughput.

## Open questions

Which implementation changes account for the ordered throughput, recall and
localization regressions against the live control?
