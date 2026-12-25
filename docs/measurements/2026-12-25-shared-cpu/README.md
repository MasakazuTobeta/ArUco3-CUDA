# Shared CPU search for square markers

## Purpose

Compare TriOrb 512 Arc, ArUco MIP 36h12 and AprilTag 36h11 with the same CPU search.

## Scope

Revision `534b106`, GCC 13.3 Release, OpenCV 4.14.0, one pinned core
(Arm core 6, x86 core 2). DGX Spark used the steady build. The other six
hosts used the standalone build with `-march=armv8.2-a` on Jetson.
The Orin NX trial ran on a shared Jetson with a portable build prepared on DGX Spark.
All project runs used `sampled_square_stride_px_ = 3`.
OpenCV used ArUco3 with subpixel refinement and the corresponding dictionary,
including the custom Arc dictionary. AprilTag results here use the shared CPU
detector with the 36h11 dictionary.

## Current state

### Small markers

Correct IDs with maximum ordered corner error below 10% of the nominal side,
out of 512 independent images per cell. All hosts returned the same counts
and no extra detections. Each column uses the same poses across dictionaries.

| Dictionary | 56 px | 64 px | 72 px | 100 px |
| --- | ---: | ---: | ---: | ---: |
| TriOrb 512 Arc | 486 | 507 | 510 | 512 |
| ArUco MIP 36h12 | 483 | 507 | 510 | 512 |
| AprilTag 36h11 | 477 | 505 | 510 | 512 |

The 720p composites use [16 industrial backgrounds](../../cpu-real-background-report.md),
IDs 0–511 modulo dictionary size, full in-plane rotation, tilt up to 60° and
Gaussian blur (σ 0.35–2 px). Nominal side precedes foreshortening.
OpenCV RNG seed 7824221 fixes the poses. The background files and rendered
regions were checked by SHA-256 across hosts.

### Moving marker throughput

Median FPS across seven warm runs of 24 Gray8 frames. The marker moves over
a fixed texture and spans 160 px at 720p or 480 px at 4K. Input generation
and initialization are excluded. Single image scans each frame independently.
No history includes the video reset before each frame. Ordered includes the
initial scan and uses a 12-frame refresh interval. Input hashes matched across
all hosts and modes for each dictionary, scene and resolution.

[TriOrb 512 Arc results for the seven hosts](../../../README.md#triorb-512-arc)

#### ArUco MIP 36h12

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 434 | 1,629 | 1,511 | 8,348 | 245 | 382 | 371 | 2,368 |
| Jetson Orin NX | 171 | 510 | 498 | 2,437 | 87 | 126 | 121 | 775 |
| Jetson AGX Orin | 195 | 535 | 519 | 2,484 | 94 | 127 | 122 | 730 |
| Jetson AGX Thor | 243 | 854 | 769 | 4,019 | 126 | 155 | 212 | 832 |
| Xeon w7-3565X | 373 | 932 | 919 | 4,936 | 185 | 212 | 206 | 1,453 |
| Core i9-12900KS | 439 | 1,028 | 1,016 | 5,610 | 227 | 257 | 254 | 1,665 |
| Core Ultra 7 265 | 465 | 1,087 | 1,065 | 6,028 | 234 | 275 | 271 | 1,716 |

#### AprilTag 36h11

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 433 | 1,608 | 1,514 | 8,339 | 244 | 383 | 370 | 2,392 |
| Jetson Orin NX | 170 | 511 | 499 | 2,442 | 87 | 126 | 122 | 776 |
| Jetson AGX Orin | 194 | 534 | 523 | 2,508 | 94 | 127 | 122 | 738 |
| Jetson AGX Thor | 241 | 858 | 754 | 4,126 | 100 | 155 | 148 | 840 |
| Xeon w7-3565X | 373 | 925 | 930 | 4,893 | 183 | 212 | 206 | 1,438 |
| Core i9-12900KS | 437 | 1,027 | 1,007 | 5,612 | 226 | 257 | 254 | 1,674 |
| Core Ultra 7 265 | 462 | 1,085 | 1,063 | 6,094 | 233 | 275 | 271 | 1,719 |

### Detection coverage

Across motion, stationary, entry/exit and camera-cut sequences, all three
project modes matched 105/105 labels per dictionary and resolution, with zero
extra detections and maximum ordered corner error below 0.631 px. OpenCV
matched 104/105 Arc labels at 720p and 100/105 at 4K. It matched all ArUco
and AprilTag labels and returned no extras.

### Reproduction

Build the [CPU video trial](../../../cpu/cpu_video_detector.md) and run
the following for each dictionary and resolution (720 or 2160).

```sh
trial=build/cpu-video/cpu/aruco3cuda_cpu_video_tracking_trial
for mode in "" --table-baselines; do
  taskset -c "$core" "$trial" --dictionary "$dictionary" --resolution "$height" \
    --sampled-square-stride 3 --repeats 7 $mode
done
```

Use `DICT_TRIORB_512`, `DICT_ARUCO_MIP_36h12` and `DICT_APRILTAG_36h11`.
Group `motion_texture` rows by route and take the median of `fps`.

For small markers, use the [16 PNGs in manifest order](../../../cpu/experiments/real_background_manifest.json)
and the same standalone build. The [renderer](small_markers.cpp) prints
per-size counts to stdout and per-dictionary region digests to stderr.

```sh
b=build/cpu-video
g++ -std=c++17 -O3 -DNDEBUG -Icpu -Iinclude -I/opt/opencv/include/opencv4 \
  docs/measurements/2026-12-25-shared-cpu/small_markers.cpp \
  "$b/cpu/libaruco3cuda_cpu.a" "$b/util/libaruco3cuda_util.a" \
  -L/opt/opencv/lib -Wl,-rpath,/opt/opencv/lib -lopencv_objdetect \
  -lopencv_calib3d -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o "$b/small_markers"
taskset -c "$core" "$b/small_markers" data/cpu-real-background/[01][0-9]_*.png
```

## Goals

Measure throughput alongside ID and corner accuracy under matched conditions.

## Open questions

How well do the small-marker results transfer to camera footage of printed Arc tags?
