# Optimized ordered tag36h11 detection on seven CPU hosts

## Purpose

Measure ordered tag36h11 throughput, detection quality and camera-cut latency against NAPA 0.6.1 on one CPU core. The [earlier GCC comparison](seven-hosts.md) covered the same workloads.

## Scope

All seven hosts built the same detector source in Release against OpenCV 4.14.0. Each fresh process used the same predecoded Gray8 images in presentation order and one OpenCV thread. Input SHA-256 checks covered every manifest and frame. The host governors controlled CPU frequency.

| Host | Logical CPU | Project compiler | CPU target |
| --- | ---: | ---: | ---: |
| DGX Spark | 7 | GCC 13.3 | native |
| Jetson Orin NX | 6 | GCC 13.3 | Armv8.2-A / Cortex-A78AE |
| Jetson AGX Orin | 6 | GCC 13.3 | Armv8.2-A |
| Jetson AGX Thor | 6 | GCC 13.3 | `-march=armv8.2-a` |
| Xeon w7-3565X | 2 | Clang 18.1.3 | `-march=sapphirerapids -ffp-contract=fast` |
| Core i9-12900KS | 12 | GCC 13.3 | x86-64-v3 |
| Core Ultra 7 265 | 2 | GCC 13.3 | x86-64-v3 |

NAPA used a minimum tag size of 22 pixels and a capacity of 64 detections. The harness alternated process order across nine pairs per workload on Spark and five elsewhere, with ten additional camera-cut pairs per host. Each process warmed up for two traversals and timed five. Its FPS is the timed frame count divided by total synchronous detection-call time through return of IDs and corners. The tables use the median across processes. [Reproduction](README.md#reproduction)

## Current state

### Median throughput

Each cell gives project / NAPA FPS. The project exceeded NAPA’s median FPS on all 49 combinations. The project passed the NAPA quality criteria in 49/49 combinations and was faster in 339/343 individual pairs.

| CPU host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradients | Camera cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1,741 / 1,543 | 1,571 / 1,389 | 1,692 / 1,398 | 1,828 / 1,676 | 2,190 / 1,644 | 18,093 / 16,800 | 6,106 / 5,868 |
| Jetson Orin NX | 531 / 484 | 483 / 435 | 513 / 433 | 554 / 515 | 654 / 499 | 3,766 / 3,334 | 1,814 / 1,750 |
| Jetson AGX Orin | 577 / 524 | 528 / 472 | 561 / 472 | 592 / 555 | 777 / 553 | 4,045 / 3,634 | 1,954 / 1,864 |
| Jetson AGX Thor | 1,012 / 897 | 918 / 797 | 995 / 793 | 1,001 / 969 | 880 / 772 | 8,916 / 8,023 | 3,200 / 3,123 |
| Xeon w7-3565X | 1,356 / 1,202 | 1,230 / 1,057 | 1,352 / 1,055 | 1,682 / 1,333 | 1,441 / 1,094 | 16,045 / 16,015 | 4,512 / 4,293 |
| Core i9-12900KS | 1,523 / 1,336 | 1,372 / 1,206 | 1,514 / 1,211 | 1,660 / 1,459 | 1,594 / 1,293 | 18,693 / 16,927 | 5,415 / 5,207 |
| Core Ultra 7 265 | 1,681 / 1,477 | 1,522 / 1,344 | 1,659 / 1,342 | 1,830 / 1,615 | 1,800 / 1,495 | 20,893 / 17,221 | 6,108 / 5,683 |

### Earlier performance gaps

The earlier all-GCC build trailed NAPA on these four combinations. The margin uses the unrounded final median FPS.

| Host | Workload | Earlier FPS | Final FPS | Final project margin | Faster project runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jetson AGX Thor | field | 660 / 772 | 880 / 772 | +13.97% | 3/5 |
| Jetson AGX Thor | camera-cuts | 3,114 / 3,123 | 3,200 / 3,123 | +2.46% | 15/15 |
| Xeon w7-3565X | weak-gradient-sensor-720 | 14,063 / 15,786 | 16,045 / 16,015 | +0.19% | 3/5 |
| Xeon w7-3565X | camera-cuts | 4,093 / 4,279 | 4,512 / 4,293 | +5.10% | 15/15 |

A separate same-source GCC 13.3 control on Xeon used `-march=x86-64-v3` and the same alternating pairs and inputs.

| Xeon workload | GCC project / NAPA FPS | Clang project / NAPA FPS |
| --- | ---: | ---: |
| weak-gradient-sensor-720 | 14,673 / 15,919 | 16,045 / 16,015 |
| camera-cuts | 4,165 / 4,284 | 4,512 / 4,293 |

### Camera-cut latency

Each cell gives project / NAPA milliseconds. Percentiles use nearest rank within each process and the median across processes. The project had lower p50 latency on all seven hosts and higher throughput in 109/109 pairs. NAPA had lower p95 and p99 call latency on every host.

| CPU host | p50 (ms) | p95 (ms) | p99 (ms) | Faster project runs |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 0.106 / 0.140 | 0.440 / 0.376 | 1.053 / 0.435 | 19/19 |
| Jetson Orin NX | 0.367 / 0.463 | 1.651 / 1.338 | 3.262 / 1.493 | 15/15 |
| Jetson AGX Orin | 0.341 / 0.436 | 1.518 / 1.243 | 2.998 / 1.385 | 15/15 |
| Jetson AGX Thor | 0.208 / 0.250 | 0.837 / 0.804 | 1.869 / 0.906 | 15/15 |
| Xeon w7-3565X | 0.148 / 0.195 | 0.602 / 0.519 | 1.234 / 0.605 | 15/15 |
| Core i9-12900KS | 0.114 / 0.158 | 0.533 / 0.434 | 1.090 / 0.505 | 15/15 |
| Core Ultra 7 265 | 0.102 / 0.149 | 0.486 / 0.380 | 0.995 / 0.445 | 15/15 |

### Detection quality

The project retained every labeled position the earlier build found in 49/49 host/workload combinations. A confirmed position has the correct location, ID and orientation. The archived OpenCV and cuAprilTags quality checks passed in 28/49 and 42/49 combinations, respectively. On the fully labeled camera cuts, neither detector reported unmatched positions, incorrect IDs or orientations, or stale detections.

| Workload | Frames | Labeled positions | Confirmed project / NAPA |
| --- | ---: | ---: | ---: |
| frc | 32 | 65 | 63 / 57 |
| frc-events | 24 | 37 | 35 / 31 |
| frc-small | 24 | 64 | 58 / 53 |
| frc-holdout | 32 | 51 | 51 / 48 |
| field | 3 | 47 | 43 / 34 |
| weak-gradient-sensor-720 | 36 | 48 | 48 / 12 |
| camera-cuts | 200 | 292 | 286 / 245 |

The final Spark and Xeon binaries also replayed 11,308 frames across the 96-workload corpus. The comparison checks retention, shared corner RMSE and annotation-dependent error counts against frozen reference observations. Counts of retained earlier project positions use the original Spark detections. [Original timed matrix](streamed-guide-hosts.md#all-96-spark-workloads) · [Quality evaluator](../../../apriltag/benchmark/compare_video_quality.py)

| Quality-only replay | NAPA criteria | OpenCV criteria | cuAprilTags criteria | All earlier positions retained | Identical ordered IDs and corners |
| --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 96/96 | 92/96 | 95/96 | 96/96 | 96/96 |
| Xeon w7-3565X | 96/96 | 92/96 | 95/96 | 94/96 | 11/96 |

Compared with the original Spark detections, Xeon confirmed zero of the one earlier position on `cam1-512`, 13 of 15 on `imu1-512`, and four positions on `cam1-1024` where Spark had found three. NAPA confirmed zero positions on these three workloads. A replay of the original Xeon GCC executable (SHA-256 `a61049205d1100f2b7af1b598e1a2f3891aff72361466a63f6a8efe26d34c377`) and both final Xeon builds (GCC and Clang) produced identical frame-by-frame tag IDs on all three clips. These four differences from Spark were already present on Xeon before optimization. In the seven shared workloads, the final Xeon build retained all earlier Xeon-confirmed positions.

## Goals

Measure throughput and tails alongside detection retention, corner accuracy and first appearances where annotations support them.

## Open questions

The FRC and field recordings have incomplete annotations. The field workload has three frames. Additional fully labeled camera footage would broaden the false-positive and latency comparison.
