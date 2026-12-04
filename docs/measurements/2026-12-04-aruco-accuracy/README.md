# Ordered CPU detector accuracy

## Purpose

Measure whether the video detector recovers labeled markers missed by the previous CPU release, how accurately it places their corners, and what it costs to process the same frames.

## Scope

The tag36h11 comparison uses predecoded Gray8 frames on one pinned CPU core. The previous release is `896db98`. All seven hosts used candidate source archive `91026726529c91a1fcfaba4355510bb2e1ad96fa6f0cb5cd0eb35d558d62ecc9` (SHA-256). Each timing process warms up for two traversals and measures five. Candidate and control run in alternating processes, with 21 pairs per host and workload and 31 for camera cuts, separately against NAPA and the release. FPS is the median of per-process throughput over all timed calls. [Workloads, hardware and compiler profiles](../2026-12-02-aruco-napa/seven-hosts-optimized.md)

## Current state

### Labeled positions and corner accuracy

Counts require the expected location, ID and orientation. The first two FRC rows use separate images. RMSE in pixels uses only labels shared with OpenCV; the previous and candidate sets can differ.

| Workload | Labels | Previous → candidate | NAPA | OpenCV | cuAprilTags | Previous RMSE | Candidate / OpenCV RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRC | 65 | 63 → 65 | 57 | 39 | 23 | 0.346 | 0.254 / 0.278 |
| FRC holdout | 51 | 51 → 51 | 48 | 47 | 39 | 0.656 | 0.254 / 0.292 |
| Swarmathon field | 47 | 43 → 45 | 34 | 25 | 15 | 0.378 | 0.03876 / 0.03876 |
| Board insert | 105 | 105 → 105 | 57 | 36 | 30 | 0.282 | 0.274 / 0.297 |

Field RMSE uses the published label origin. Direct comparison of the unshifted API coordinates gives 0.71139 / 0.03876 px. After calibration, the two detectors are effectively tied on these 25 labels. The board row uses the pixel-center convention. Under the alternative pixel-corner convention the candidate and OpenCV score 0.777 / 0.780 px. Field and FRC annotations are incomplete, so unlabeled detections cannot establish a false-positive rate. [Coordinate calibration](../../../apriltag/evaluation/README.md#field-corner-coordinates)

The quality replay also covered all 96 workloads (11,308 frames per host). Across 672 host/workload combinations the candidate retained every labeled position found by each external reference and by the same-host release. On each host, 281 library/workload/origin comparisons had at least one shared label. All 281 had lower measured project RMSE, including the effective field tie above. On the 81 completely labeled workloads, each host recovered 28,040/30,733 positions with zero unmatched, wrong-ID, wrong-rotation or stale outputs. NAPA recovered 23,395, OpenCV 19,301 and cuAprilTags 15,272. The table counts workloads with additional confirmed positions. The remaining workloads tied on position coverage.

| Hosts | More than NAPA | More than OpenCV | More than cuAprilTags |
| --- | ---: | ---: | ---: |
| Spark and three Jetsons, each | 79/96 | 82/96 | 92/96 |
| Xeon, Core i9 and Core Ultra, each | 78/96 | 81/96 | 91/96 |

### One-core throughput

The project exceeded NAPA’s median throughput in 56/56 host/workload combinations and 1,241/1,246 individual process pairs. The smallest lead was Xeon w7-3565X weak gradient (16,440 / 16,072 FPS, 16/21 pairs). Against the previous release, 56/56 conditions improved. Each cell compares the candidate’s median process FPS with the previous release’s median from the same alternating runs.

| CPU host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradient | Camera cuts | Board insert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | +0.98% | +2.48% | +2.83% | +2.44% | +4.96% | +0.77% | +1.43% | +2.83% |
| Jetson Orin NX | +4.19% | +5.21% | +6.47% | +3.91% | +5.39% | +0.87% | +0.68% | +2.74% |
| Jetson AGX Orin | +3.82% | +4.58% | +6.01% | +3.68% | +5.53% | +0.71% | +0.79% | +2.55% |
| Jetson AGX Thor | +1.10% | +2.33% | +3.42% | +3.96% | +3.26% | +0.85% | +0.99% | +3.04% |
| Xeon w7-3565X | +1.52% | +2.39% | +2.91% | +3.16% | +4.07% | +1.81% | +0.39% | +1.56% |
| Core i9-12900KS | +0.32% | +1.23% | +2.13% | +0.47% | +6.61% | +1.75% | +0.61% | +1.32% |
| Core Ultra 7 265 | +0.43% | +1.22% | +1.97% | +1.72% | +7.90% | +1.82% | +1.24% | +0.77% |

<details>
<summary>Absolute throughput and camera-cut latency</summary>

Each cell gives project / NAPA median FPS.

| CPU host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradient | Camera cuts | Board insert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1,748 / 1,537 | 1,594 / 1,382 | 1,737 / 1,391 | 1,864 / 1,669 | 2,282 / 1,637 | 18,344 / 17,052 | 6,158 / 5,797 | 1,907 / 1,225 |
| Jetson Orin NX | 552 / 483 | 507 / 436 | 546 / 433 | 577 / 514 | 709 / 500 | 3,795 / 3,338 | 1,827 / 1,750 | 555 / 332 |
| Jetson AGX Orin | 590 / 521 | 547 / 471 | 585 / 470 | 611 / 553 | 820 / 551 | 4,070 / 3,607 | 1,969 / 1,841 | 595 / 356 |
| Jetson AGX Thor | 1,019 / 894 | 939 / 798 | 1,031 / 793 | 1,039 / 965 | 828 / 772 | 8,815 / 8,026 | 3,230 / 3,126 | 1,050 / 652 |
| Xeon w7-3565X | 1,368 / 1,202 | 1,254 / 1,056 | 1,390 / 1,052 | 1,758 / 1,325 | 1,470 / 1,077 | 16,440 / 16,072 | 4,517 / 4,282 | 1,893 / 1,001 |
| Core i9-12900KS | 1,529 / 1,334 | 1,387 / 1,206 | 1,545 / 1,211 | 1,667 / 1,458 | 1,700 / 1,295 | 19,033 / 16,935 | 5,454 / 5,199 | 1,733 / 1,038 |
| Core Ultra 7 265 | 1,685 / 1,474 | 1,535 / 1,336 | 1,694 / 1,340 | 1,857 / 1,615 | 1,938 / 1,494 | 21,298 / 17,152 | 6,168 / 5,673 | 1,905 / 1,203 |

Camera-cut percentiles use per-call latency. The project was faster in 217/217 camera-cut pairs. NAPA had lower p95 and p99 call latency on every host.

| CPU host | FPS | p50 (ms) | p95 (ms) | p99 (ms) | Paired FPS wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 6,158 / 5,797 | 0.105 / 0.144 | 0.431 / 0.376 | 1.051 / 0.435 | 31/31 |
| Jetson Orin NX | 1,827 / 1,750 | 0.364 / 0.463 | 1.652 / 1.339 | 3.264 / 1.493 | 31/31 |
| Jetson AGX Orin | 1,969 / 1,841 | 0.337 / 0.438 | 1.524 / 1.247 | 3.008 / 1.397 | 31/31 |
| Jetson AGX Thor | 3,230 / 3,126 | 0.205 / 0.251 | 0.833 / 0.803 | 1.844 / 0.905 | 31/31 |
| Xeon w7-3565X | 4,517 / 4,282 | 0.148 / 0.196 | 0.594 / 0.520 | 1.236 / 0.615 | 31/31 |
| Core i9-12900KS | 5,454 / 5,199 | 0.113 / 0.158 | 0.532 / 0.434 | 1.095 / 0.512 | 31/31 |
| Core Ultra 7 265 | 6,168 / 5,673 | 0.100 / 0.149 | 0.483 / 0.381 | 0.984 / 0.445 | 31/31 |

</details>

### Conventional ArUco video

The independent DICT_ARUCO_MIP_36h12 audit passed all four entry groups on every host, with 900 cases per host. In a separate video trial, each new process received the same 24 source frames per scene. After refinement the maximum corner error on 720p textured entries fell from 1.550 to 0.614 px. On 4K camera cuts it fell from 3.001 to 0.644 px. The full-frame detector and the ordered detector have separate timing results. [Entry cases and comparison rules](../../../tools/cpu_quality/video_entry_audit.md)

Ordered detection exceeded the previous release in **56/56** conditions (+5.7% to +97.1%) and ran 3.37–10.79× as fast as OpenCV. Single-image detection exceeded the previous release in **56/56** conditions, with a median change of +8.8%. Median first-frame latency fell in all 56 conditions for both detectors.

Each cell gives the median FPS across the steady, motion, entry/exit and cut scenes. Each host ran 16 alternating process pairs, with three measured traversals per process. The full-frame detector processes each image independently. No history resets the video detector before every frame. Ordered retains state across the sequence. [Benchmark and reproducible scene generator](../../../cpu/video_tracking_trial.cpp)

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 431 | 1,416 | 1,367 | 4,397 | 241 | 771 | 727 | 1,670 |
| Jetson Orin NX | 170 | 452 | 439 | 1,322 | 84 | 226 | 211 | 444 |
| Jetson AGX Orin | 188 | 496 | 482 | 1,436 | 92 | 246 | 229 | 477 |
| Jetson AGX Thor | 255 | 786 | 766 | 2,369 | 123 | 377 | 358 | 812 |
| Xeon w7-3565X | 399 | 677 | 677 | 2,245 | 186 | 402 | 385 | 907 |
| Core i9-12900KS | 441 | 822 | 819 | 2,773 | 227 | 476 | 464 | 1,078 |
| Core Ultra 7 265 | 462 | 880 | 869 | 2,979 | 234 | 511 | 498 | 1,172 |

All seven hosts used the same eight frame-sequence hashes and the same source archive as the specialist timings. Across 17 additional conventional dictionaries on Spark, the candidate matched 15,531 of 16,320 labeled positions, including all 13,552 release and 12,878 OpenCV matches. [Dictionary-level entry audit](../../../tools/cpu_quality/video_entry_audit.md#conventional-aruco-dictionaries)

### Photographic entry accuracy

On DGX Spark, two sets of 1,728 four-frame sequences each placed markers from 18 dictionaries on 16 photographs. Each set contains 3,456 labeled positions. Ordered video retained every position found by OpenCV or the previous release and produced zero unmatched detections over 13,824 frames.

| Translation | Matched, OpenCV | Previous ordered | Current ordered | Shared positions | Corner RMSE, OpenCV / previous / current (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Horizontal | 1,117 | 3,253 | **3,397** | 1,086 | 1.038 / 0.837 / **0.158** |
| Diagonal | 2,059 | 3,177 | **3,442** | 2,058 | 1.154 / 0.932 / **0.101** |

OpenCV and the current single-image detector returned identical scores in both sets. Corner RMSE uses only positions common to OpenCV and both ordered versions. Across the flat and photographic audits, ordered detection improved four-corner error at 9,914 individual positions found by OpenCV and tied it at the other 6,140. [Photographic audit and reproduction](../../../tools/cpu_quality/photo_entry_audit.md)

### Verification

All 186 standalone CPU tests and all three tag family tests passed on DGX Spark in both Release and ASan/UBSan builds. On each of the seven hosts, the 900-case MIP audit matched OpenCV’s full-frame output exactly and all nine contour tests passed.

## Goals

Retain confirmed positions from each reference and the same-host release, improve localization where the release trails the reference, and maintain release throughput across the measured workloads.

## Open questions

Independent subpixel annotations and additional outdoor recordings would extend the evidence for tag36h11 field localization.
