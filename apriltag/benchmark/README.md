# AprilTag GPU comparison

## Purpose

Compare the project detector with NVIDIA cuAprilTags on the same 36h11 images,
with a persistent detector and host-accessible IDs and corners after each call.

## Scope

NVIDIA publishes the Isaac ROS node under Apache-2.0. Its CUDA path calls a
precompiled SDK for 36h11. The public header carries Apache-2.0. The vendor
package declares the NVIDIA Isaac ROS Software License for the SDK. The
benchmark accepts an external header and platform archive and requires no ROS
installation. [Node implementation](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_apriltag/blob/a32cf16997c5405edde1b4e00bfba043e3ed2e5b/isaac_ros_apriltag/src/apriltag_node.cpp#L391-L499) ·
[Vendor package](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/blob/94ada8a17231ec3d333664fc1320faa5e4bd1b7b/cuapriltags_vendor/package.xml) ·
[SDK terms](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/blob/94ada8a17231ec3d333664fc1320faa5e4bd1b7b/LICENSE)

## Current state

The shared C++ harness uses one stream, one device input allocation, a fixed
image size and one detector per process. It cycles through the manifest in
order for every warm-up and timed loop. Each detected frame is synchronized.
Both routes return host results. File I/O, trace writing and initialization
are outside timing. Pose estimation is disabled for the NVIDIA route.

| Scope | Start | End |
| --- | --- | --- |
| `device` | Native input already uploaded and synchronized (gray8 for project, replicated RGB8 for NVIDIA) | Host results and stream completion |
| `host` | Original decoded host gray8 frame, before RGB expansion or upload | Host results and stream completion |

These are serial changing-frame call latencies. Camera capture, decoding,
queueing and pipelined throughput need a separate application-level study.
The NVIDIA runner retains the Isaac ROS tile size of 4. With a response at
capacity the harness fails the run so a truncated output cannot score as a pass.

### Ordered CPU video accuracy

The [four-detector replay](compare_video_quality.py) scores the experimental CPU video detector against the NAPA binary, NVIDIA cuAprilTags and official OpenCV 4.14.0. It reads the paired CPU observations, verifies the manifest and image hashes, and runs the two other detectors on the same native Gray8 pixels. Official OpenCV uses the 36h11 dictionary, AprilTag corner refinement and decimation 1. The NVIDIA corner order is rotated into the manifest convention before scoring.

Each comparison reports the exact reference-only locations, ID and rotation errors, stale outputs, first-appearance delays for labelled tracks, and corner RMSE on shared matches. For calibrated synthetic cameras it also groups results by incidence angle. An incompletely labelled recording has no assigned false-positive rate. The CPU throughput ratio comes from the original ordered NAPA/project pair. When an independent print control and the annotation source establish the pixel origin, pass `--label-origin pixel-center` or `pixel-corner` to obtain an additional normalized score alongside the raw score. [Conditions and scores](../../Benchmark.md)

For CPU timing without annotations, omit `markers` and `partial_markers` from every frame.
Use `markers: []` for a reviewed frame with no fully visible markers and record any visible
partial markers in `partial_markers`. The scoring tools reject explicit null annotations.

For the ArUco CPU detector, build `aruco3cuda_aruco_video_sequence` from
`cpu/standalone`. Pass it to `compare_napa_cpu.py --native` with `--stride 0`.
Select `--search aruco-video` for the general wrapper, `aruco-video-budgeted`
for the adaptive tag36h11 detector, or `aruco-video-returning-views` to enable
current-frame verification when the stream returns to a camera view.
[Measurement and reproduction](../../docs/measurements/2026-12-02-aruco-napa/README.md)

For the dedicated AprilTag fixed-camera detector, use its sequence executable with
`--search stationary-video --stride 2`. [Stationary print evaluation](../../docs/measurements/2026-12-02-stationary-apriltag/README.md)

### Quality on the common tag36h11 family

Both hosts produced identical observations for each route on the 96 annotated
640×480 images, the payload-damage sweep and the NVIDIA proof-of-life fixture.
The normalized corner order is compared to the tag's printed orientation.
[Inputs and scoring procedure](../evaluation/README.md)

| Corpus | True markers | NVIDIA detected | Project detected | NVIDIA / project corner RMSE on common detections |
| --- | ---: | ---: | ---: | ---: |
| 640×480 pose, projective, blur, lighting, occlusion, borders, background clutter and groups | 136 | 65 | 95 | 1.515 / 0.183 px |
| 1280×720 second-resolution holdout with the same scene generator | 136 | 57 | 104 | 1.164 / 0.190 px |
| Four rotations, three sizes, zero to four flipped payload cells | 60 | 36 | 36 | 0.707 / 0.001 px |

The project recovered every NVIDIA-detected ground-truth marker at both
resolutions. Both detectors produced zero false positives, wrong IDs or
orientation errors across these runs. Each decoded all 12 examples at each damage count up to two bits and
rejected the three- and four-bit variants. At 1920×1080 both returned ID 0 once
on NVIDIA's integration fixture. NVIDIA matched its nominal corners exactly.
The project corners satisfied the upstream 2 px per-coordinate tolerance.

Over all project detections, corner RMSE was 0.218 px at 640×480 and
0.228 px at 1280×720. The largest single errors were 1.26 and 1.31 px.
An earlier edge fit displaced one corner by 26.78 px in a dense 720p scene.
The reported build uses robust edge fitting after payload decoding and checks
the decoded result again. Every common marker had an equal or smaller maximum
corner error than NVIDIA on the two synthetic corpora.

The outdoor field check uses three 799×533 NASA Swarmathon photographs with
12, 25 and 10 reference positions, all ID 0. Their reference quads have edge
lengths from 10 to 46 px. The accompanying AprilRobotics regression files
record detector outputs. NVIDIA matched 15 of 47 positions. The project
matched 45 including all 15, with common-position RMSE of 0.685 px versus
1.681 px for NVIDIA. Its two other detections overlapped visible oblique
printed tags on the third image. The references do not verify their IDs or
corner order. The fixed-spacing 3 build matched only 23 positions and missed
three NVIDIA positions. Fixed-spacing 1 alone lost one NVIDIA-detected
marker in the synthetic 640×480 dense scene.
[Field corpus preparation and credits](../evaluation/README.md)

A supplemental partial-view test centered a 128×128 crop on each of the 47
reference quads. For each axis, subtract 64 from the rounded mean of the four
corner coordinates and clamp the origin to the image boundary. Preserve native
pixels and score only the central reference. Neighboring detections may appear
inside the crop and have no label in this test. The earlier adaptive build
lost one of NVIDIA's 15 central targets, in the first image at crop origin
(278,296). In the measured detector, automatic mode scans images of up to
36,864 pixels at full resolution. Both machines matched 45 of 47 central targets,
including all 15 NVIDIA targets.

### Changing-frame latency

Each of three fresh processes ran two warm-up passes over the same ordered
96-frame corpus and ten timed passes (960 calls per process). Project ran first
in rounds one and three, NVIDIA first in round two. Both used a tag capacity of
1,024. The maximum observed counts were 5 for NVIDIA and 8 for the project.
The project used its default adaptive segmentation and Hamming distance 2.
These full frames begin at spacing 3, with a full-resolution second pass on
small near-matches. Small regions of interest begin at spacing 1. Times below are
medians of the three process-level nearest-rank percentiles over all timed calls.

| Machine | Input | NVIDIA p50 / p95 / p99 (ms) | Project p50 / p95 / p99 (ms) | NVIDIA / project p50 |
| --- | --- | ---: | ---: | ---: |
| Jetson AGX Orin | Device | 1.152 / 3.047 / 3.441 | 0.437 / 0.629 / 0.963 | 2.64× |
| Jetson AGX Orin | Host | 1.670 / 3.559 / 3.872 | 0.589 / 0.877 / 1.040 | 2.83× |
| GeForce RTX 4090 | Device | 2.109 / 2.352 / 2.429 | 0.272 / 2.374 / 2.399 | 7.76× |
| GeForce RTX 4090 | Host | 2.231 / 2.531 / 2.636 | 0.302 / 2.418 / 2.436 | 7.38× |

Across processes, device p50 ranged from 1.145–1.158 ms for NVIDIA and
0.432–0.437 ms for the project on Orin. On RTX the ranges were 2.041–2.110
and 0.268–0.276 ms. Across the 2,880 calls per route, NVIDIA and the project
served 577 and 2,148 calls/s on Orin, and 635 and 1,418 calls/s on RTX.
The rate is the call count divided by total synchronized detector time.
This measures serial detector service rate with native device input ready each time.
Preparing the next frame, camera capture and JSON reporting are outside this scope.

At 1280×720, each process ran the 96 new frames in manifest order for two
warm-up and ten measured passes. The three NASA field photographs used eight
warm-up and 60 measured passes, one process per route and input path in both tests.

**1280×720 changing frames**

| Machine | Input | NVIDIA p50 / p95 / p99 (ms) | Project p50 / p95 / p99 (ms) | NVIDIA / project p50 |
| --- | --- | ---: | ---: | ---: |
| Jetson AGX Orin | Device | 3.298 / 6.306 / 7.304 | 0.688 / 1.231 / 2.575 | 4.80× |
| Jetson AGX Orin | Host | 4.449 / 8.036 / 8.613 | 1.183 / 1.688 / 3.116 | 3.76× |
| GeForce RTX 4090 | Device | 1.901 / 2.281 / 2.547 | 0.368 / 2.399 / 2.440 | 5.16× |
| GeForce RTX 4090 | Host | 2.422 / 2.838 / 3.144 | 0.488 / 2.529 / 2.594 | 4.96× |

**799×533 outdoor photographs with tags**

| Machine | Input | NVIDIA p50 / p95 / p99 (ms) | Project p50 / p95 / p99 (ms) | NVIDIA / project p50 |
| --- | --- | ---: | ---: | ---: |
| Jetson AGX Orin | Device | 2.563 / 2.965 / 3.101 | 1.972 / 2.313 / 2.515 | 1.30× |
| Jetson AGX Orin | Host | 3.049 / 3.522 / 4.229 | 2.355 / 2.690 / 2.728 | 1.29× |
| GeForce RTX 4090 | Device | 2.074 / 2.479 / 2.521 | 0.664 / 4.832 / 4.857 | 3.12× |
| GeForce RTX 4090 | Host | 2.277 / 2.495 / 2.599 | 0.642 / 4.862 / 4.896 | 3.55× |

For the same three outdoor photographs, forcing full-resolution sampling
(`--decimate 1`) retained all 15 NVIDIA reference positions, matched 45 of 47
and returned the same two detections outside the reference. On the shared
RTX with device input, the automatic mode had a lower median than NVIDIA
and processed fewer calls per second. Fixed full resolution had the highest
call rate on these three photographs.

| Machine | Input | Fixed full-resolution p50 / p95 / p99 (ms) | NVIDIA / automatic / fixed calls per second |
| --- | --- | ---: | ---: |
| Jetson AGX Orin | Device | 1.991 / 2.591 / 2.815 | 385 / 483 / 504 |
| Jetson AGX Orin | Host | 1.930 / 2.259 / 2.348 | 313 / 425 / 522 |
| GeForce RTX 4090 | Device | 0.368 / 2.441 / 2.481 | 565 / 521 / 953 |
| GeForce RTX 4090 | Host | 0.382 / 2.494 / 2.503 | 502 / 620 / 1,051 |

The RTX GPU had a concurrent external workload (98% utilization in a separate
snapshot). On this machine, NVIDIA had the lower device-input p95 at both
640×480 and 1280×720.

The earlier serial edge-fitting build used the same 96-frame inputs with
fixed decimation 3. Its Orin device p50 was 1.283 ms compared with NVIDIA's 1.155 ms.
The reported detector uses cooperative warp edge fitting, row-run seeding,
non-atomic root compression and robust post-decode corner fitting. Its frozen
`apriltag/gpu/detector.cu` SHA-256 was
`2ee07de9dcd5f686c079a29c56609bc23667d7b90062147d19e83c6dffcfc54b`.
The earlier source was
`df504e1b686228861269c702ae1f41c84919b0aeabe4db7e591e52a4855ecca9`.

### Industrial photographs

All 16 warehouse, manufacturing and equipment-room photographs were used at
their prepared full dimensions (longest edge up to 1920). The RGB PNGs were
verified against the [input manifest](../../tools/gpu_quality/steady-inputs.json).
OpenCV 4.14.0 decoded each with `IMREAD_GRAYSCALE`. The same gray8 PGM bytes
went to both hosts. [Photo sources and preprocessing](../../cpu/experiments/real_background.md)

Each process processed one still image five times for warm-up and 30 times
for measurement. The second of three rounds reversed route order. For each
image, take the median of the three per-process percentiles, then the median
across images. The ratio column is the median of the 16 per-image p50 ratios.
With 30 timed calls in a process its nearest-rank p99 is the sample maximum.

| Machine | Input | NVIDIA p50 / p95 / p99 (ms) | Project p50 / p95 / p99 (ms) | Median p50 ratio |
| --- | --- | ---: | ---: | ---: |
| Jetson AGX Orin | Device | 12.280 / 13.131 / 15.707 | 1.339 / 1.520 / 1.693 | 8.99× |
| Jetson AGX Orin | Host | 14.505 / 15.516 / 22.848 | 1.899 / 1.975 / 2.045 | 7.53× |
| GeForce RTX 4090 | Device | 1.813 / 2.786 / 3.093 | 0.303 / 2.212 / 2.228 | 6.50× |
| GeForce RTX 4090 | Host | 3.295 / 4.432 / 4.489 | 0.551 / 2.468 / 2.482 | 6.03× |

Both routes returned zero markers in every timed call. The project had lower
p50 for every image on both machines and input paths. Device p50 ratios ranged
from 6.66–10.66× on Jetson AGX Orin and 4.74–8.92× on GeForce RTX 4090. The input is
static within each process. The 96-frame sequence above exercises changing
images without restarting the detector.

### Kernel timing

Nsight Systems 2025.3.2 traced a separate RTX 4090 process per route and input
with `--trace=cuda --sample=none --cpuctxsw=none`. Each ran five warm-ups and
one timed detection. In the SQLite export, sum the CUDA kernel durations after
the final input upload completes (`CUPTI_ACTIVITY_KIND_MEMCPY`, host to device,
with byte count equal to the native input size). Six equal input uploads were
verified in each trace. The sums omit CPU work, transfers and synchronization.

| Input | NVIDIA kernels / duration | Project kernels / duration |
| --- | ---: | ---: |
| Clean 640×480, one marker | 17 / 0.0920 ms | 9 / 0.1701 ms |
| Warehouse racks, 1920×1496, zero detections | 17 / 0.8013 ms | 9 / 0.2120 ms |

### Five-host repeat

Five CUDA hosts ran the same detector revision (`9669eb7`), pinned NVIDIA SDK
and SHA-256-verified tag36h11 inputs. Rates below are synchronized calls per
second, calculated as total timed calls divided by their summed duration.
Each cell shows cuAprilTags → project with adaptive sampling. The 96-frame
sequence ran in three fresh processes per route at 640×480 (2 warm-up passes
and 10 timed passes, 2,880 timed calls). At 1280×720 each route ran once
with the same pass counts. Route order alternated across the three rounds.

| GPU | 640×480 device, calls/s | Gain | 640×480 host, calls/s | 1280×720 device, calls/s |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark GB10 | 458 → 533 | 1.16× | 427 → 508 | 377 → 497 |
| Jetson AGX Orin | 562 → 2,015 | 3.58× | 447 → 1,620 | 243 → 1,205 |
| Jetson AGX Thor | 445 → 1,277 | 2.87× | 339 → 809 | 287 → 1,142 |
| RTX PRO 6000 Blackwell Max-Q | 1,095 → 2,249 | 2.05× | 826 → 2,107 | 1,031 → 1,740 |
| GeForce RTX 4090 | 591 → 1,421 | 2.41× | 547 → 1,346 | 568 → 898 |

All five machines reproduced the same matches. At 640×480 cuAprilTags detected
65 of 136 markers and the project found 95. At 1280×720 the counts were 57 and
104. The project retained every cuAprilTags match, with zero false positives,
wrong IDs or rotation errors on both synthetic sequences. Common-marker corner
RMSE fell from 1.515 to 0.183 px and from 1.164 to 0.190 px, respectively.
On Spark the 640×480 device rate improved while p50 rose from 2.326 to 2.368 ms.
On RTX 4090 device p95 rose from 2.355 to 2.375 ms.

The outdoor columns use device input and three independently started runs per
route, each with 8 warm-up and 60 timed passes over the three field photos.
The industrial columns give the median of 16 per-image p50 speedups using
the [industrial photograph procedure](#industrial-photographs). Each GPU
returned zero detections on all 16 photos and the project had lower p50 on
every photo in both input scopes.

| GPU | Outdoor cuAprilTags | Outdoor adaptive | Outdoor fixed full resolution | Industrial device / host gain |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark GB10 | 433 | 243 | 469 | 2.74× / 2.72× |
| Jetson AGX Orin | 297 | 500 | 596 | 9.26× / 7.50× |
| Jetson AGX Thor | 292 | 480 | 776 | 13.97× / 12.10× |
| RTX PRO 6000 Blackwell Max-Q | 1,010 | 1,009 | 1,887 | 3.97× / 6.30× |
| GeForce RTX 4090 | 533 | 518 | 949 | 6.58× / 6.10× |

On the outdoor photos the adaptive route was slower on Spark and RTX 4090.
On RTX PRO 6000 the winner changed between runs. Full-resolution sampling
(`--decimate 1`) retained the same 45 of 47 reference positions, including
all 15 cuAprilTags matches, and had higher pooled throughput than cuAprilTags
on all five hosts. Both project settings also detected two visible tags outside
the upstream reference list.

The JetPack 6.1 archive ran on Spark (SM 121, driver 580.95.05, CUDA 13.0,
CPU cores 5–8) and Thor (SM 110, L4T R38.4, CUDA 13.0, MAXN, cores 4–7).
Its SHA-256 was `e67298e8ee52d6253cd702f4c55b3727bea177f57236aa23797bde50d74dfc24`.
RTX PRO 6000 used SM 120, driver 595.99.02, CUDA 12.8, cores 2–5 and the
same x86 CUDA 12.6 SDK archive as RTX 4090. Orin and RTX 4090 used the
[toolchains below](#reproduction-environment). Existing workloads stayed active.
Utilization snapshots on Spark, Thor and the two RTX machines were around
90–99%. The spread was material on the outdoor Orin run, where cuAprilTags
ranged from 214 to 372 calls/s. Raw samples, binary hashes and per-frame
observations are local under `build/tag-multihost/`. The sixth listed host,
the Intel N97, was unreachable over SSH during this run.

### Reproduction environment

The original two-host measurements used the same Release source export on both machines. Orin used JetPack
5.1.2 (L4T R35.4.1), CUDA 11.4.315, GCC 9.4, Ubuntu 20.04, SM 87, MAXN and
CPU affinity 8–11. RTX 4090 used driver 575.64.03, CUDA 12.6.68, GCC 13.3,
Ubuntu 24.04, SM 89 and CPU affinity 2–5. The pinned vendor snapshot ships
JetPack 5.1, JetPack 6.1 and x86-64 CUDA 12.6 archives. The five-host repeat also exercised the JetPack 6.1 archive on Spark and Thor.
[Published platform archives](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/tree/94ada8a17231ec3d333664fc1320faa5e4bd1b7b/cuapriltags_vendor)

Clocks and pre-existing system loads were retained. The frozen source manifest SHA-256 was
`91968641f3c47d59fdce82c5659096178001c835a349557d7721866b83ea6cd1`.
The generated binary hashes, timings, observations and profiler output remain
local under `build/april-nvidia/`. The common 96-frame manifest SHA-256 was
`a3b05a54dfbda10f7c2781e6a2971975589e60706f8f929cdc109807a8a4c9e2`.

### Build and run

In an environment with the SDK available, build the external baseline with the
matching CUDA toolkit. The tested vendor snapshot is
`94ada8a17231ec3d333664fc1320faa5e4bd1b7b`.

```bash
cmake -S apriltag/benchmark -B build/nvidia -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUAPRILTAGS_INCLUDE_DIR="$SDK/cuapriltags" \
  -DCUAPRILTAGS_LIBRARY="$SDK/lib/libcuapriltags.a"
cmake --build build/nvidia --target apriltag_nvidia_benchmark
python3 apriltag/benchmark/run_sequence.py build/nvidia/apriltag_nvidia_benchmark \
  build/corpus-36h11/manifest.json build/comparison/nvidia-device \
  --backend nvidia --scope device --warmup 2 --samples 10
```

Set `SDK` to the vendor installation prefix or supply the two paths directly.
The SHA-256 hashes of the tested upstream Git LFS objects were
`6b5d37afc13c72913bd96d576ae876ba2d4fe16bb1d0807fe4087f2995e69956`
for JetPack 5.1 and
`a7f32f58782de61dd23e507fe6ce5a907379498deec505669fe339ecd4facba7`
for x86 CUDA 12.6.

Enable `ARUCO3CUDA_BUILD_APRILTAG_GPU=ON` and `ARUCO3CUDA_BUILD_APRILTAG_BENCHMARK=ON`
in the top-level CMake build. Run `apriltag_project_benchmark` with the same script using `--backend project`
and `--decimate 0` for automatic sampling. Repeat with `--scope host`.
Use fresh processes and alternate route order between runs. The script verifies
the SHA-256 of each input, passes private copies of those bytes to the native
loader, and writes raw wall times and canonical observations. The saved command
uses the original image paths for reproduction.
Each timed row identifies its compiled backend. Rebuild both benchmark executables
when using the updated sequence runner. It checks that the backend matches the
requested route and verifies exact replay after sorting detections. Output directories must be new.

## Goals

Check IDs and corner order against annotated scenes before making a speed claim.
The NVIDIA runner maps SDK corners 2, 3, 0, 1 to canonical top left, top right,
bottom right, bottom left **in tag coordinates**. The mapping is fixed across
rotations. The project runner preserves the detector's canonical order.

## Open questions

Which scenes and deployment resolutions move the speed crossover? What is the
difference between synchronized call latency and application throughput under
real camera load?
