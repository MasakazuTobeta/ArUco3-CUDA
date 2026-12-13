# AprilTag CPU evaluation

## Purpose

Measure throughput, recall and corner localization for the shared CPU
square-tag implementation on seven hosts.

## Scope

The December 14 run measured source commit `20d214d`.
The frozen source-manifest SHA-256 is
`844b6661388f46e93732266b7a138aa919984044dced6f4f44b12e9fffe7beeb`.
This run covers the experimental tag36h11 CPU detector and NAPA 0.6.1.

## Current state

[Seven-host FPS](../../../README.md#cpu-benchmark) · [Ordered FPS and p95](../../../Benchmark.md#results)

| DGX Spark detector | 720p p50 / p95 / p99 (ms) | 4K p50 / p95 / p99 (ms) |
| --- | ---: | ---: |
| NAPA | 0.139 / 0.375 / 0.433 | 2.334 / 2.872 / 2.910 |
| Single image | 0.207 / 1.692 / 2.049 | 3.551 / 6.140 / 6.181 |
| Video without history | 0.481 / 1.038 / 1.295 | 11.012 / 13.095 / 13.233 |
| Ordered video | 0.106 / 0.471 / 0.989 | 0.966 / 1.803 / 1.949 |

A match requires the labeled location, ID and orientation.

| Input | Single image | No history | Ordered | NAPA |
| --- | ---: | ---: | ---: | ---: |
| 720p camera cuts | 201/292 | 286/292 | 286/292 | 245/292 |
| Fixed 4K | 107/120 | 119/120 | 120/120 | 98/120 |

Ordered corner RMSE was 0.717 px at 720p and 0.071 px at 4K. The ordered
project runs had zero unmatched detections, wrong IDs, wrong orientations
and detections of removed tags on these fully labeled inputs. Ordered
detection matched 213/217 FRC labels and 132/140 independent real labels.
The latter data have incomplete labels, so unmatched detections may be real tags.

### Reproduction

Use the two ordered Gray8 input manifests below. The 720p input contains
200 frames and the 4K input contains 28 frames.

```text
camera-cuts  a9db55f8441a4b3ee44b2fabbd23ba79f949ebd8d9cea1a1f2270a3e034fbdff
fixed-4k    fd41816c1eaab4572c1447ab2b7332637a0973a552dd4d08f9dc7f18f64af378
```

Release builds used OpenCV 4.14.0 and GCC 13.3, except Xeon with Clang 18.1.3.
Hosts used their existing clock and power settings. Each of four process
blocks rotated the route order, with two warm-up and five measured traversals
per process. Time covers the synchronous detector call through returned
detections. Decode, construction, reset and logging are outside timing.

| Host | Pinned CPU and governor | Compiler target |
| --- | --- | --- |
| DGX Spark | 6, performance | `-mcpu=native` |
| Jetson Orin NX | 6, schedutil | `-march=armv8.2-a -mtune=cortex-a78ae` |
| Jetson AGX Orin and Thor | 6, schedutil | `-march=armv8.2-a` |
| Xeon w7-3565X | 2, powersave | `-march=sapphirerapids -ffp-contract=fast` |
| Core i9-12900KS | 12, powersave | `-march=x86-64-v3` |
| Core Ultra 7 265 | 2, powersave | `-march=x86-64-v3` |

Build `apriltag/small_cpu` with `ARUCO3_APRILTAG_SMALL_BENCHMARK=ON` and
`CMAKE_BUILD_TYPE=Release`. Pass frame paths in manifest order, set the
pinned `core` and use NAPA `capacity` 64 for 720p or 512 for 4K.

```sh
taskset -c "$core" aruco3cuda_apriltag_small_sequence 0 2 5 "$@"
taskset -c "$core" aruco3cuda_apriltag_small_sequence --search video --reset-each-frame 2 2 5 "$@"
taskset -c "$core" aruco3cuda_apriltag_small_sequence --search video 2 2 5 "$@"
taskset -c "$core" python3 apriltag/benchmark/compare_napa_cpu.py --napa-worker --min-tag-px 22 --max-detections "$capacity" 2 5 "$@"
```

The frozen source, raw timings and scores are local under
`build/unified-square-tag/host-matrix/runs/shared-square-tag-pr/`.
[Sequence runner](../../../apriltag/benchmark/small_sequence.cpp) · [Scoring](../../../apriltag/benchmark/compare_napa_cpu.py) · [Storage policy](../README.md)

## Goals

Retain correct detections and corner accuracy while reducing detector-call latency.

## Open questions

How much of the 720p camera-cut p95 gap can be closed without losing recall
on independent video?
