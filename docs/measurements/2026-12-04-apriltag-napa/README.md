# AprilTag ordered-video comparison with NAPA

## Purpose

Measure native CPU `tag36h11` video throughput and accuracy after bringing
the ArUco detector’s regional search and current-frame verification to AprilTag.

## Scope

The December 4, 2026 run covers nine representative inputs on seven hosts
and a separate 96-workload replay on DGX Spark. The seven-host run uses the
native `VideoDetector` with default configuration. NAPA 0.6.1 is timed on
each host. Accuracy also uses hash-matched OpenCV 4.14.0, NVIDIA cuAprilTags
and the same-host released detector.

## Current state

### Throughput

Each cell is median project FPS divided by median NAPA FPS.

| CPU host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradient | Camera cuts | Board insert | Locked 4K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1.069 | 1.016 | 1.193 | 1.156 | 1.156 | 1.159 | 1.069 | 1.398 | 2.065 |
| Jetson Orin NX | 1.099 | 1.081 | 1.223 | 1.138 | 1.289 | 1.192 | 1.050 | 1.539 | 1.933 |
| Jetson AGX Orin | 1.090 | 1.081 | 1.222 | 1.133 | 1.329 | 1.189 | 1.063 | 1.530 | 1.896 |
| Jetson AGX Thor | 1.078 | 1.063 | 1.254 | 1.134 | 1.180 | 1.251 | 1.052 | 1.495 | 1.947 |
| Xeon w7-3565X | 1.102 | 1.117 | 1.278 | 1.352 | 1.222 | 1.039 | 1.089 | 1.879 | 1.893 |
| Core i9-12900KS | 1.088 | 1.044 | 1.231 | 1.122 | 1.117 | 1.148 | 1.070 | 1.638 | 2.142 |
| Core Ultra 7 265 | 1.081 | 1.003 | 1.203 | 1.142 | 1.070 | 1.271 | 1.107 | 1.555 | 2.100 |

The project won all four pairs in 62 conditions and three of four on Core
Ultra FRC events. A separate 12-pair run on that host gave a median FPS
ratio of 1.0029, with 9/12 wins and a launch-order-stratified 95% bootstrap
interval of 0.99993–1.00544. The interval crosses parity.

The 96-workload Spark replay covered 11,308 frames. The project had higher
median throughput in 75/96 workloads, winning all four pairs on those 75.
Throughput gaps included edge-texture at 1,273 versus 3,889 FPS and
edge-more at 1,302 versus 3,956 FPS.

### Accuracy

Counts require the labeled position, ID and orientation to match. Counts
for the nine inputs agree across all seven hosts.

| Workload | Frames | Project / labels | NAPA | OpenCV | cuAprilTags |
| --- | ---: | ---: | ---: | ---: | ---: |
| FRC | 32 | 65/65 | 57 | 39 | 23 |
| FRC events | 24 | 35/37 | 31 | 16 | 15 |
| FRC small | 24 | 62/64 | 53 | 33 | 18 |
| FRC holdout | 32 | 51/51 | 48 | 47 | 39 |
| Field | 3 | 47/47 | 34 | 25 | 15 |
| Weak gradient | 36 | 48/48 | 12 | 43 | 12 |
| Camera cuts | 200 | 286/292 | 245 | 250 | 157 |
| Board insert | 21 | 105/105 | 57 | 36 | 30 |
| Locked 4K | 28 | 120/120 | 98 | 108 | 66 |

The nine-workload comparison retained every labeled detection from the
previous release and passed the aggregate comparison with each external
detector on all hosts. The broader Spark replay passed the external
comparison on all 96 workloads under the selected label conventions and
retained every release match. On 81 fully labeled workloads, it recovered
28,054/30,733 positions with zero unmatched detections. Shared corner RMSE
increased relative to the release on 28 workloads in published coordinates
and on the curvature holdout in pixel-center coordinates. Camera cuts
scored 0.7165 px versus 0.6762 px for the release. On locked 4K, aggregate
release-relative RMSE improved, while the largest per-position increase
in worst-corner error was 0.1653 px. The NAPA zero-degree bin had 0.01587 px
RMSE versus 0.04139 px for the project across 20 shared labels.

Scoring uses calibrated pixel-corner coordinates on the FRC variants and
field, pixel-center on locked 4K, and the published coordinates on weak
gradient and camera cuts. Board insert checks both calibrated origins.
As-published field RMSE against OpenCV fails the comparison because the
API coordinates use different origins. With pixel-corner calibration the
field result is effectively tied with OpenCV.
The photographic field, FRC and board labels are incomplete, so unmatched
detections have a different interpretation from those on fully labeled inputs.
[Coordinate conventions](../../../apriltag/evaluation/README.md#field-corner-coordinates)

On NX and Ultra, a nearby-print control retained 13/13 released positions.
An erased-marker control retained all 120 original positions and produced
zero detections on 28 erased frames. Its corner RMSE was approximately
0.07628 px versus 0.07546 px for the release.

### Measurement and reproduction

Each configuration rebuilt the same frozen source with OpenCV 4.14.0 in
Release mode. The archived source SHA256 is
`13efcc808ee79c9904c170735bd168f55270714ef9ce88780da0d3ba9b9d9871`.
Every process used one pinned CPU core and processed the same predecoded
host Gray8 frames in presentation order. The timed interval covers the
synchronous detector call through returned detections. Image loading,
initialization, explicit traversal resets and output logging are outside it.

Four fresh pairs alternated NAPA-first and project-first. Each process ran
two warm-up and five timed traversals. Per-process FPS is the timed frame
count divided by total timed detector-call duration. Table entries compare
the route medians. Individual-call p50, p95 and p99 are recorded separately.
On the nine workloads, NAPA used a 22 px minimum side and capacity 64,
with capacity 512 on locked 4K.

| CPU host | Core | Compiler and Release flags |
| --- | ---: | --- |
| DGX Spark | 7 | GCC 13.3, `-mcpu=native` |
| Jetson Orin NX | 6 | GCC 13.3, `-march=armv8.2-a -mtune=cortex-a78ae` |
| Jetson AGX Orin | 6 | GCC 13.3, `-march=armv8.2-a` |
| Jetson AGX Thor | 6 | GCC 13.3, `-march=armv8.2-a` |
| Xeon w7-3565X | 2 | Clang 18.1, `-march=sapphirerapids -ffp-contract=fast` |
| Core i9-12900KS | 12 | GCC 13.3, `-march=x86-64-v3` |
| Core Ultra 7 265 | 2 | GCC 13.3, `-march=x86-64-v3` |

The broader Spark run used core 6. The runs used the existing host clock
and governor settings. Build the [native CPU runner](../../../apriltag/small_cpu/CMakeLists.txt)
with `ARUCO3_APRILTAG_SMALL_BENCHMARK=ON`. Run the project and NAPA commands
below with the same ordered image arguments. Set `core` and `capacity`
for the host and workload and repeat in the launch order above.

```sh
taskset -c "$core" ./aruco3cuda_apriltag_small_sequence --search video 2 2 5 "$@"
taskset -c "$core" python apriltag/benchmark/compare_napa_cpu.py --napa-worker   --min-tag-px 22 --max-detections "$capacity" 2 5 "$@"
```

The local-only QA checkpoint `build/qa/checkpoint/wide-production-r2/`
contains the input manifests and image hashes, exact commands, executable
hashes, compiler and environment snapshots, raw timings and scoring.
The reporting procedure uses the [video quality helper](../../../apriltag/benchmark/compare_video_quality.py)
and the pinned external `tag_score` executable listed in the local
`evaluation-dependencies.json`. The generated inputs and evidence are
kept under the [measurement storage policy](../README.md).

## Goals

Improve ordered-video throughput while retaining labeled tags, orientations
and first appearances, and measure the remaining precision gaps per workload.

## Open questions

The 96-workload replay leaves 21 workloads without a median throughput
win. Camera-cut corners and some individual locked 4K positions have
higher error than the release. An injected incorrect empty-reference
state demonstrates suppression through the 32-call age limit, with a
full search restoring the baseline detection on call 33. Cold detection
found one of two labeled prints in that control, while ordered detection
from the confirmed empty frame retained both across refresh.
