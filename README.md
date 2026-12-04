# ArUco3-CUDA

[![CI](https://github.com/MasakazuTobeta/ArUco3-CUDA/actions/workflows/ci.yml/badge.svg)](https://github.com/MasakazuTobeta/ArUco3-CUDA/actions/workflows/ci.yml)

Detect ArUco markers on the GPU using the ArUco3 detection strategy from OpenCV.
Give the detector an 8-bit grayscale image in device or managed memory. It returns marker IDs,
rotations and four corners in the original image coordinates. Results can stay on the GPU
for the next stage or be downloaded to the host.

The CUDA library has C++, C and Python interfaces and supports 17 predefined dictionaries.
An experimental host-only detector is available for applications with CPU input.
For AprilTag families, see the separate [AprilTag 3 CPU and GPU detectors](apriltag/README.md).

## Detect your first marker

On a machine with an NVIDIA GPU, a compatible CUDA toolkit and C++ compiler, CMake 3.25+
and Ninja, run these commands from the repository root. They build the samples without
OpenCV, generate a marker and detect it. A [Docker environment](docs/design/docker-environment.md)
is available for DGX Spark, Jetson AGX Orin, Jetson AGX Thor and RTX 5070 Ti.

```bash
cmake --preset native -DARUCO3CUDA_BUILD_REFERENCE=OFF -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build --preset native --parallel 4
build/native/examples/generate_marker --id 42 --size 200 --margin 40 --output build/marker.pgm
build/native/examples/detect_image --input build/marker.pgm
```

Expect one detection with ID `42`. For Python examples, installation with CMake
`find_package`, or help with a missed marker, see the [sample guide](examples/README.md).

## Choose a detector

| Build | When to use it |
| --- | --- |
| `dgx-spark-steady` or `jetson-orin-steady` | GPU input on Spark or Orin. Ordered contours recover markers whose borders connect to dark background lines. The expanded quality evaluation uses these presets. |
| `native` and ordinary GPU presets | Run the original connected-component detector. It uses less workspace but can miss markers in those connected contours. |
| `cpu/standalone` | CPU input and host results. The standalone detector uses OpenCV 4.14 for independent images and ordered video. It builds without CUDA. |

To build the evaluated GPU configuration in the pinned development environment, select
the preset for your machine. The reported runs used limits of 16,384 candidates and
1,024 markers, set at runtime. [Configuration and measurement conditions](docs/gpu-steady-state-report.md#measurement-conditions)

```bash
cmake --preset dgx-spark-steady -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4
cmake --build --preset dgx-spark-steady
ctest --preset dgx-spark-steady --output-on-failure
```

To try the optimized CPU detector alongside official OpenCV, build the standalone benchmark.
The last command generates sample images and runs both detectors. [CPU detector and tuning options](cpu/cpu_detector.md)

```bash
cmake -S cpu/standalone -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/cpu --target aruco3cuda_cpu_benchmark --parallel 4
build/cpu/cpu/aruco3cuda_cpu_benchmark --input-dir build/cpu-scenes --generate \
  --variants opencv,optimized --iterations 2 --warmup 1
```

## Performance and detection quality

### ArUco

November 19 steady detector-call latency in **milliseconds** on 16 industrial photographs
with ArUco3 enabled. The table gives the median across images of their
three-process median p50. All routes returned zero markers.

| Machine | OpenCV CPU (1T) | Optimized CPU (1T) | OpenCV CPU (4T) | Optimized CPU (4T) | Steady GPU (device) | Steady GPU (host) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark GB10 | 2.934 | 1.843 | 1.368 | **0.790** | 1.340 | 1.553 |
| Jetson AGX Orin | 6.853 | 4.469 | 2.936 | **2.076** | 3.034 | 3.956 |
| Jetson AGX Thor | 5.086 | 3.110 | 2.211 | **1.333** | 1.956 | 2.098 |
| Xeon w7-3565X / RTX PRO 6000 | 3.573 | 2.318 | 1.415 | **1.060** | 1.207 | 1.404 |
| Core i9-12900KS / RTX 4090 | 2.974 | 1.944 | 1.143 | **0.807** | 0.828 | 1.106 |
| Core Ultra 7 265 / RTX 5070 Ti | 2.724 | 1.861 | 1.110 | **0.761** | 1.046 | 1.209 |

Host GPU times include upload and download. On 32 changing 4K frames,
host GPU p50 ranged from 1.31 to 4.23 ms across these machines.
[ArUco benchmark details](docs/measurements/2026-11-19-performance-refresh/README.md#aruco-changing-frames)

#### CPU video

Median call latency (p50, ms) on one CPU core, using the same 24 frames of a moving `DICT_ARUCO_MIP_36h12` marker over fixed texture. Single image runs the full-frame detector. No history resets video state before each frame. Ordered retains it.

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 2.307 | 0.678 | 0.701 | 0.160 | 4.128 | 1.152 | 1.240 | 0.485 |
| Jetson Orin NX | 5.868 | 2.180 | 2.241 | 0.560 | 11.833 | 3.834 | 4.161 | 1.862 |
| Jetson AGX Orin | 5.309 | 1.982 | 2.040 | 0.518 | 10.860 | 3.505 | 3.830 | 1.732 |
| Jetson AGX Thor | 3.904 | 1.246 | 1.270 | 0.307 | 8.136 | 2.246 | 2.366 | 0.992 |
| Xeon w7-3565X | 2.494 | 1.468 | 1.471 | 0.322 | 5.356 | 2.313 | 2.418 | 0.901 |
| Core i9-12900KS | 2.273 | 1.219 | 1.222 | 0.259 | 4.417 | 1.935 | 1.991 | 0.745 |
| Core Ultra 7 265 | 2.166 | 1.138 | 1.148 | 0.238 | 4.154 | 1.806 | 1.856 | 0.684 |

Across four scenes, two resolutions and seven hosts, single-image and ordered throughput exceeded the previous release in all 56 conditions. Every rendered marker was detected on entry. On photographic backgrounds, ordered detection recovered 6,839/6,912 labeled positions, including every match from the previous release (6,430) and OpenCV (3,176). [Median FPS and accuracy](docs/measurements/2026-12-04-aruco-accuracy/README.md#conventional-aruco-video)

#### Ordered tag36h11 video against NAPA

The ordered detector recovered 65/65 FRC labels and 45/47 field labels, two more on each dataset than the previous release. One-core median throughput exceeded both NAPA and the previous release in all 56 conditions. Camera-cut FPS uses 200 predecoded 720p frames.

| CPU host | Camera cuts, project FPS | Camera cuts, NAPA FPS | Workloads faster than NAPA |
| --- | ---: | ---: | ---: |
| DGX Spark | 6,158 | 5,797 | 8/8 |
| Jetson Orin NX | 1,827 | 1,750 | 8/8 |
| Jetson AGX Orin | 1,969 | 1,841 | 8/8 |
| Jetson AGX Thor | 3,230 | 3,126 | 8/8 |
| Xeon w7-3565X | 4,517 | 4,282 | 8/8 |
| Core i9-12900KS | 5,454 | 5,199 | 8/8 |
| Core Ultra 7 265 | 6,168 | 5,673 | 8/8 |

On camera cuts the project was faster in 217/217 pairs and recovered 286/292 labels, including all 245 found by NAPA. NAPA had lower p95 and p99 call latency on every host. [Eight-workload timings, accuracy and previous-release comparison](docs/measurements/2026-12-04-aruco-accuracy/README.md)

### AprilTag

#### CPU

Four-thread results on a 16-frame 3840×2160 `tag36h11` sequence with
0, 1, 4, or 12 tags per frame. The reference is OpenCV 4.14.0 with
`CORNER_REFINE_APRILTAG`. Both detectors process host grayscale images and
return host detections.

| CPU host | OpenCV p50 (ms) | Project CPU p50 (ms) | Throughput, OpenCV → project (FPS) |
| --- | ---: | ---: | ---: |
| DGX Spark | 95.214 | 37.735 | 10.49 → 26.44 |
| Jetson AGX Orin | 154.667 | 39.367 | 6.47 → 25.31 |
| Jetson AGX Thor | 107.938 | 22.105 | 9.22 → 43.40 |
| Xeon w7-3565X | 106.559 | 44.614 | 9.37 → 22.35 |
| Core i9-12900KS | 86.658 | 34.550 | 11.53 → 28.98 |
| Core Ultra 7 265 | 189.049 | 42.561 | 5.31 → 23.48 |

[CPU benchmark details, including one-thread results](docs/measurements/2026-11-19-performance-refresh/README.md#apriltag-cpu-at-4k)

**Single images vs. ordered video, one CPU core per host.** All routes
process the same predecoded `tag36h11` frames. “Single image” uses the
project's experimental `Detector`. “No history” resets `VideoDetector` before
every frame. Ordered mode retains history within each traversal. OpenCV 4.14.0
uses native-resolution AprilTag detection. Values are median per-frame
detector-call latencies (p50) in milliseconds. Lower is better.

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 42.185 | 0.842 | 0.165 | 0.123 | 35.511 | 1.197 | 0.769 | 0.781 |
| Jetson AGX Orin | 107.260 | 2.094 | 0.606 | 0.448 | 67.484 | 4.293 | 2.660 | 2.666 |
| Jetson AGX Thor | 71.947 | 1.384 | 0.331 | 0.220 | 51.782 | 1.887 | 1.334 | 1.358 |
| Xeon w7-3565X | 48.807 | 1.018 | 0.225 | 0.153 | 52.589 | 1.995 | 1.101 | 1.091 |
| Core i9-12900KS | 44.914 | 0.906 | 0.220 | 0.145 | 37.730 | 1.371 | 0.689 | 0.682 |
| Core Ultra 7 265 | 41.746 | 0.846 | 0.218 | 0.140 | 140.663 | 1.360 | 0.667 | 0.668 |

On all six hosts, the video detector lowered median latency versus the
single-image detector even without history. Using history lowered p50
further on the 72-frame 720p motion input, but not consistently on the 32
independently rendered 4K frames. The p50 does not capture the long
OpenCV calls on the 4K checkerboard.
[Throughput, tail latency, detection quality and conditions](Benchmark.md#single-images-vs-ordered-video)

On 360 synthetic images on DGX Spark, median time from detector construction to
first output was 0.781 ms for the project and 1.625 ms for NAPA-16. Detection
alone took 0.696 ms and 0.453 ms, with 842/885 and 885/885 correct oriented
detections, respectively.
[First-call measurements and warm controls](docs/measurements/2026-12-05-apriltag-first-call/README.md)

#### Ordered tag36h11 video against NAPA

On nine workloads across seven CPU hosts, the native AprilTag detector had
higher one-core median throughput than NAPA 0.6.1 in all 63 comparisons. It
recovered all 120 labeled positions on the fixed-camera 4K input and 47/47
on the photographic field.

| CPU host | Locked 4K, project FPS | Locked 4K, NAPA FPS | Workloads faster than NAPA |
| --- | ---: | ---: | ---: |
| DGX Spark | 832 | 404 | 9/9 |
| Jetson Orin NX | 251 | 130 | 9/9 |
| Jetson AGX Orin | 265 | 140 | 9/9 |
| Jetson AGX Thor | 464 | 238 | 9/9 |
| Xeon w7-3565X | 543 | 289 | 9/9 |
| Core i9-12900KS | 738 | 342 | 9/9 |
| Core Ultra 7 265 | 803 | 379 | 9/9 |

The December 4 replay of 96 workloads on DGX Spark showed a higher median FPS in 75
workloads. Core Ultra FRC events was close to parity in the nine-workload rerun
(1.0026×). The detector retained the previous release’s labeled detections.
Shared corner RMSE increased relative to the release on 29 workloads in
the broader Spark replay, including camera cuts.
[Ordered rerun](docs/measurements/2026-12-05-apriltag-first-call/README.md#ordered-video) · [December 4 accuracy and reproduction](docs/measurements/2026-12-04-apriltag-napa/README.md)

#### CUDA

Median detector-call latency (p50) on 32 changing 3840×2160 `tag36h11`
frames, from host grayscale input to host detections. Both GPU timings
include input preparation, upload, and result retrieval. FPS is the median
across runs of frames processed divided by total timed detector-call duration.

| GPU | NVIDIA cuAprilTags p50 (ms) | Project CUDA p50 (ms) | Throughput, cuAprilTags → project (FPS) |
| --- | ---: | ---: | ---: |
| DGX Spark GB10 | 10.304 | 1.280 | 94.30 → 581.92 |
| Jetson AGX Orin | 35.428 | 3.108 | 27.30 → 180.79 |
| Jetson AGX Thor | 19.427 | 1.016 | 49.39 → 462.63 |
| RTX PRO 6000 | 7.436 | 1.215 | 133.68 → 662.60 |
| RTX 4090 | 8.903 | 1.130 | 111.66 → 711.50 |
| RTX 5070 Ti | 8.208 | 0.860 | 117.30 → 852.23 |

On these 4K frames, the project detected 35 of 48 annotated tags, including
all 18 cuAprilTags detections.
[CUDA latency and detection quality](docs/measurements/2026-11-19-performance-refresh/README.md#apriltag-cuda-latency)

## Documentation

- [Integrate the C++ API](docs/design/public-api.md) · [C ABI and Python](docs/design/c-abi-and-python.md) · [Stream and buffer lifetimes](src/core/detector.md)
- [Project guide and report index](docs/project-overview.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

## License and trademarks

[Apache License 2.0](LICENSE) · [Third-party notices](NOTICE) · [Licensing and provenance policy](docs/ip-and-licensing.md)

ArUco names the marker scheme published by researchers at the Universidad de Córdoba.
This independent project has no affiliation with or endorsement from the university,
the official ArUco library or OpenCV.
