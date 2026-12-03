# Original 96-workload Spark benchmark and three-host comparison

## Purpose

Compare the optional returning-view detector for tag36h11 against NAPA 0.6.1 on ordered, predecoded Gray8 frames.

## Scope

DGX Spark ran 96 workloads on core 7. Core i9-12900KS (core 12) and Jetson Orin NX (core 6) ran seven of the same workloads. All builds used OpenCV 4.14.0 in Release. The Spark build used GCC 13.3 with native optimization, Core i9 targeted `x86-64-v3`, and Orin NX targeted `armv8.2-a` with Cortex-A78AE tuning. The benchmark set CPU affinity and one OpenCV thread. It did not fix clock rates.

Each fresh process warmed up for two traversals and timed five in presentation order. FPS is the median across processes of frames divided by total detection-call time. Nine project/NAPA pairs ran per workload on Spark and five on each remote host. On camera cuts, ten additional pairs per host continued the alternating execution order with the same inputs, binary and affinity. The seven-workload table below pools all camera-cut pairs. [Benchmark procedure](README.md) · [CPU timing harness](../../../apriltag/benchmark/compare_napa_cpu.py)

## Current state

### Seven shared workloads

Each FPS cell gives project / NAPA. Confirmed positions require the correct location, ID and orientation. All three hosts passed the NAPA quality checks and exceeded NAPA's throughput on each workload.

| Workload | DGX Spark FPS | Core i9 FPS | Orin NX FPS | Confirmed project / NAPA | Required |
| --- | ---: | ---: | ---: | ---: | ---: |
| frc | 1,680 / 1,534 | 1,462 / 1,338 | 513 / 484 | 63 / 57 | 65 |
| frc-events | 1,487 / 1,381 | 1,317 / 1,210 | 463 / 436 | 35 / 31 | 37 |
| frc-small | 1,611 / 1,391 | 1,442 / 1,210 | 493 / 435 | 58 / 53 | 64 |
| frc-holdout | 1,784 / 1,669 | 1,617 / 1,456 | 540 / 512 | 51 / 48 | 51 |
| field | 1,764 / 1,630 | 1,342 / 1,294 | 565 / 500 | 43 / 34 | 47 |
| weak-gradient-sensor-720 | 17,822 / 16,799 | 18,115 / 16,889 | 3,762 / 3,306 | 48 / 12 | 48 |
| camera-cuts | 5,861 / 5,756 | 5,283 / 5,203 | 1,777 / 1,729 | 286 / 245 | 292 |

### Camera cuts

The project detected 286 of 292 labeled positions, including all 245 found by NAPA. Neither detector reported unmatched positions, wrong IDs, wrong rotations or stale detections. Rows show median aggregate FPS and the number of paired runs in which the project was faster.

| Host | Initial project / NAPA | Additional project / NAPA | All pairs project / NAPA | Project wins |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 5,864 / 5,801 | 5,853 / 5,733 | 5,861 / 5,756 | 19/19 |
| Core i9-12900KS | 5,283 / 5,189 | 5,289 / 5,204 | 5,283 / 5,203 | 15/15 |
| Jetson Orin NX | 1,779 / 1,751 | 1,777 / 1,728 | 1,777 / 1,729 | 15/15 |

Each process timed 1,000 calls. The following medians of per-process latency percentiles show that NAPA had lower p95 and p99 latency on every host.

| Host | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| DGX Spark | 0.109 / 0.145 | 0.441 / 0.381 | 1.071 / 0.444 |
| Core i9-12900KS | 0.117 / 0.159 | 0.536 / 0.434 | 1.127 / 0.510 |
| Jetson Orin NX | 0.375 / 0.467 | 1.644 / 1.339 | 3.320 / 1.498 |

### All 96 Spark workloads

The project exceeded NAPA's median throughput and met its detection-quality criteria on all 92 primary workloads and four optical holdouts. Against OpenCV it passed on 92/96, with exceptions on `frc`, `frc-holdout`, `board-insert` and `field`. Against cuAprilTags it passed on 95/96, with an exception on `frc`. The evaluators check retention of reference detections, shared corner RMSE, wrong IDs and rotations, stale detections, and unmatched observations or first appearances where annotations support those checks. [Quality evaluator](../../../apriltag/benchmark/compare_video_quality.py)

<details>
<summary>Median detector FPS and confirmed positions for each workload (nine pairs)</summary>

| Workload | Project FPS | NAPA FPS | Confirmed project / NAPA |
| --- | ---: | ---: | ---: |
| frc-holdout | 1,784 | 1,669 | 51 / 48 |
| frc | 1,680 | 1,534 | 63 / 57 |
| frc-small | 1,611 | 1,391 | 58 / 53 |
| frc-events | 1,487 | 1,381 | 35 / 31 |
| tagslam | 1,839 | 1,296 | 120 / 58 |
| tinker | 7,978 | 5,876 | 6425 / 6424 |
| cam1-512 | 12,668 | 8,991 | 1 / 0 |
| cam1-1024 | 3,627 | 3,336 | 3 / 0 |
| imu1-512 | 14,647 | 13,770 | 15 / 0 |
| board-insert | 1,841 | 1,216 | 105 / 57 |
| board-turn | 2,035 | 1,219 | 380 / 220 |
| board-exposure | 1,870 | 1,246 | 210 / 93 |
| motion-720 | 5,784 | 2,950 | 79 / 79 |
| motion-1080 | 2,485 | 1,590 | 79 / 79 |
| mixed-720 | 4,849 | 4,459 | 130 / 120 |
| mixed-1080 | 2,581 | 2,264 | 130 / 125 |
| mixed-4k | 948 | 493 | 46 / 44 |
| photos | 1,074 | 946 | 0 / 0 |
| projection-held-720 | 7,557 | 6,188 | 90 / 90 |
| projection-held-2160 | 2,274 | 1,345 | 90 / 86 |
| dense-fisheye-held | 991 | 351 | 1509 / 1477 |
| dense-fisheye-tum | 1,282 | 413 | 1351 / 1210 |
| validation-720 | 2,878 | 2,742 | 95 / 84 |
| validation-1080 | 2,322 | 1,512 | 94 / 86 |
| validation-2160 | 1,565 | 534 | 96 / 85 |
| dense-720 | 618 | 268 | 4586 / 3736 |
| dense-1080 | 437 | 189 | 5698 / 4847 |
| pan-dev | 18,486 | 7,927 | 190 / 190 |
| pan-held | 18,012 | 7,311 | 266 / 266 |
| pan-large | 15,119 | 7,188 | 248 / 248 |
| pan-photometric | 14,962 | 8,353 | 465 / 63 |
| more4k | 870 | 744 | 84 / 84 |
| clean720 | 3,815 | 2,196 | 96 / 79 |
| clean1080 | 2,645 | 1,116 | 96 / 78 |
| field | 1,764 | 1,630 | 43 / 34 |
| damage | 18,542 | 16,973 | 48 / 36 |
| edge-texture | 4,077 | 3,871 | 57 / 32 |
| dense-other | 733 | 257 | 1691 / 1464 |
| dense-train | 623 | 275 | 4567 / 3699 |
| lens-dev-720 | 7,676 | 6,704 | 90 / 90 |
| lens-dev-2160 | 2,314 | 1,366 | 90 / 90 |
| lens-held-720 | 7,629 | 6,961 | 90 / 90 |
| lens-held-2160 | 2,302 | 1,365 | 90 / 88 |
| edge-more | 4,099 | 3,922 | 54 / 28 |
| tiny-more | 6,833 | 5,844 | 165 / 133 |
| tiny | 7,077 | 5,867 | 167 / 137 |
| assembly-720 | 2,836 | 2,536 | 96 / 90 |
| assembly-1080 | 2,191 | 1,459 | 96 / 90 |
| assembly-2160 | 1,366 | 512 | 96 / 90 |
| factory-720 | 2,460 | 2,253 | 95 / 88 |
| factory-1080 | 2,166 | 1,140 | 96 / 89 |
| empty-720 | 4,621 | 2,594 | 0 / 0 |
| empty-1080 | 2,117 | 1,375 | 0 / 0 |
| pulse | 34,588 | 30,283 | 83 / 79 |
| clipped-640 | 10,803 | 9,051 | 318 / 232 |
| clipped-4k | 1,927 | 1,265 | 77 / 55 |
| icra-forward | 565 | 302 | 6624 / 5032 |
| icra-oblique | 482 | 299 | 4853 / 4647 |
| fresh-720 | 7,708 | 6,526 | 90 / 90 |
| fresh-2160 | 2,291 | 1,354 | 90 / 85 |
| dense-fisheye-dev | 989 | 349 | 1525 / 1474 |
| weak-gradient-720 | 22,333 | 15,766 | 48 / 19 |
| weak-gradient-2160 | 3,288 | 1,823 | 48 / 19 |
| weak-gradient-new-720 | 21,797 | 15,890 | 48 / 19 |
| weak-gradient-sensor-720 | 17,822 | 16,799 | 48 / 12 |
| weak-gradient-sensor-held-1080 | 9,691 | 7,372 | 48 / 12 |
| structure-native | 9,393 | 7,941 | 72 / 48 |
| structure-noise065 | 7,860 | 7,344 | 72 / 48 |
| structure-noise140 | 8,339 | 7,028 | 72 / 48 |
| structure-lit-grooves-native | 18,063 | 12,506 | 72 / 52 |
| structure-lit-grooves-noise065 | 17,360 | 12,233 | 72 / 53 |
| structure-lit-grooves-noise140 | 15,881 | 11,999 | 72 / 52 |
| structure-held-native | 12,454 | 11,004 | 72 / 46 |
| structure-held-noise065 | 12,451 | 10,480 | 72 / 45 |
| structure-held-noise140 | 10,555 | 9,921 | 72 / 46 |
| scale-ph0 | 11,494 | 8,255 | 72 / 36 |
| scale-ph1 | 9,712 | 7,789 | 72 / 36 |
| scale-gr0 | 15,996 | 10,730 | 72 / 42 |
| scale-gr1 | 14,564 | 9,322 | 72 / 36 |
| noise-5.5 | 7,863 | 5,399 | 72 / 45 |
| noise-10.0 | 7,067 | 5,461 | 72 / 43 |
| mixed | 5,791 | 4,376 | 148 / 148 |
| mixed-alternate | 5,972 | 4,265 | 148 / 148 |
| held-noise-8.0 | 7,916 | 6,606 | 72 / 44 |
| held-noise-10.0 | 6,801 | 5,975 | 72 / 45 |
| held-noise-12.0 | 10,969 | 7,523 | 72 / 42 |
| noise-edge-entry | 5,953 | 4,736 | 105 / 75 |
| camera-cuts | 5,864 | 5,801 | 286 / 245 |
| defocus-a-low | 12,387 | 9,217 | 72 / 42 |
| defocus-a-moderate | 10,696 | 9,220 | 72 / 42 |
| defocus-b-low | 10,663 | 9,221 | 72 / 43 |
| defocus-b-moderate | 10,898 | 8,918 | 72 / 43 |
| optical-holdout | 791 | 193 | 60 / 43 |
| physical-holdout | 938 | 455 | 60 / 54 |
| curvature-holdout | 917 | 502 | 60 / 59 |
| oblique-holdout | 992 | 472 | 60 / 60 |

</details>

The frozen Spark Release build passed all 171 tests. Core i9 also ran the x86 isolated-ink test, which checks pitched input, image boundaries and output padding against OpenCV. The final and immediately preceding builds returned identical IDs and corners by frame on all 96 Spark workloads and all seven remote workloads.

## Goals

Retain every NAPA-confirmed position with equivalent or lower shared corner error while increasing ordered-video throughput.

## Open questions

The FRC and field recordings have incomplete annotations, which limit false-positive estimates. The field recording contains three frames. The 16 unannotated frames in `photos` yielded no detections for either method and provide no recall estimate. The long-tail latency on camera cuts remains higher than NAPA's.

Historical raw observations, hashes, ranges and repeat logs are stored locally under `build/aruco-napa-study/resume-streamed-guide/`. [Measurement storage policy](../README.md)
