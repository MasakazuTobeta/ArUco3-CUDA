# Ordered tag36h11 video on seven CPU hosts

## Purpose

This earlier comparison used GCC 13.3 on every host. [Final optimized results](seven-hosts-optimized.md)

Compare the ArUco CPU detector with returning-view search enabled against NAPA 0.6.1, using the same seven ordered workloads on each host. The [original Spark benchmark](streamed-guide-hosts.md#all-96-spark-workloads) covers 96 workloads.

## Scope

All project builds used the same source, GCC 13.3, Release and OpenCV 4.14.0. Each fresh detector process ran on one logical CPU with one OpenCV thread. Spark used core 7 and native instructions. The Orin NX used core 6 and `armv8.2-a` with Cortex-A78AE tuning. AGX Orin and AGX Thor used core 6 and `armv8.2-a`. All three Intel hosts targeted `x86-64-v3`, using core 12 on Core i9 and core 2 on Xeon and Core Ultra. Clocks followed the host governors.

SHA-256 checks verified the ordered Gray8 inputs on every host. Each process warmed up for two traversals and timed five. FPS is the timed frame count divided by total synchronous detection-call time, including output retrieval. The tables use medians across fresh processes. Detector order alternated across nine pairs per workload on Spark and five elsewhere, with ten additional camera-cut pairs per host. [Reproduction](README.md#reproduction) · [Timing harness](../../../apriltag/benchmark/compare_napa_cpu.py)

## Current state

### Median throughput

Each cell gives project / NAPA FPS. NAPA was faster on Thor for field and camera cuts, and on Xeon for weak gradients and camera cuts. The project was faster in the other 45 host/workload combinations.

| CPU host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradients | Camera cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1,690 / 1,547 | 1,492 / 1,391 | 1,621 / 1,399 | 1,796 / 1,676 | 1,795 / 1,644 | 18,281 / 17,031 | 5,954 / 5,890 |
| Jetson Orin NX | 515 / 483 | 463 / 435 | 492 / 433 | 541 / 513 | 553 / 498 | 3,765 / 3,326 | 1,776 / 1,751 |
| Jetson AGX Orin | 558 / 523 | 505 / 471 | 537 / 471 | 579 / 554 | 645 / 551 | 4,048 / 3,614 | 1,917 / 1,848 |
| Jetson AGX Thor | 969 / 894 | 869 / 799 | 949 / 794 | 979 / 966 | 660 / 772 | 8,497 / 7,999 | 3,114 / 3,123 |
| Xeon w7-3565X | 1,271 / 1,203 | 1,140 / 1,052 | 1,245 / 1,056 | 1,559 / 1,320 | 1,181 / 1,073 | 14,063 / 15,786 | 4,093 / 4,279 |
| Core i9-12900KS | 1,460 / 1,340 | 1,316 / 1,210 | 1,438 / 1,210 | 1,615 / 1,460 | 1,347 / 1,284 | 18,045 / 16,688 | 5,302 / 5,192 |
| Core Ultra 7 265 | 1,591 / 1,483 | 1,441 / 1,343 | 1,568 / 1,343 | 1,759 / 1,618 | 1,505 / 1,494 | 20,215 / 17,162 | 5,981 / 5,687 |

### Camera-cut latency

Each cell gives project / NAPA milliseconds. Percentiles use the nearest rank within each process and the median across processes. The project had lower p50 latency and NAPA had lower p95 and p99 latency on every host. The final column counts paired runs with higher project FPS.

| CPU host | p50 (ms) | p95 (ms) | p99 (ms) | Faster project runs |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 0.108 / 0.139 | 0.434 / 0.373 | 1.066 / 0.433 | 17/19 |
| Jetson Orin NX | 0.376 / 0.463 | 1.667 / 1.341 | 3.309 / 1.496 | 15/15 |
| Jetson AGX Orin | 0.348 / 0.438 | 1.538 / 1.241 | 3.040 / 1.395 | 15/15 |
| Jetson AGX Thor | 0.214 / 0.250 | 0.856 / 0.803 | 1.870 / 0.905 | 3/15 |
| Xeon w7-3565X | 0.162 / 0.195 | 0.659 / 0.520 | 1.395 / 0.616 | 0/15 |
| Core i9-12900KS | 0.117 / 0.159 | 0.539 / 0.436 | 1.119 / 0.502 | 14/15 |
| Core Ultra 7 265 | 0.104 / 0.149 | 0.488 / 0.379 | 1.013 / 0.444 | 15/15 |

### Detection quality

All seven hosts retained every NAPA-confirmed position with the correct ID and orientation and passed the quality criteria on every workload. The four FRC workloads use pixel-corner labels. Field, weak gradients and camera cuts use the published coordinate convention.

| Workload | Frames | Labeled positions | Confirmed project / NAPA |
| --- | ---: | ---: | ---: |
| frc | 32 | 65 | 63 / 57 |
| frc-events | 24 | 37 | 35 / 31 |
| frc-small | 24 | 64 | 58 / 53 |
| frc-holdout | 32 | 51 | 51 / 48 |
| field | 3 | 47 | 43 / 34 |
| weak-gradient-sensor-720 | 36 | 48 | 48 / 12 |
| camera-cuts | 200 | 292 | 286 / 245 |

On the fully labeled camera cuts, neither detector reported unmatched positions, wrong IDs, wrong rotations or stale detections. On each host, the project also met the archived OpenCV reference quality criteria on four of seven workloads (exceptions: FRC, FRC holdout, field) and the cuAprilTags criteria on six (exception: FRC). [Quality scorer](../../../apriltag/benchmark/compare_video_quality.py)

## Goals

Evaluate median throughput together with retention of reference-confirmed positions, shared corner accuracy and first appearances where annotations permit.

## Open questions

The FRC and field recordings have incomplete annotations, and field contains only three frames. False-positive rates on additional fully labeled camera footage remain unmeasured.
