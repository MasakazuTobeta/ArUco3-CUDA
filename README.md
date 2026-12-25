# ArUco3-CUDA

[![CI](https://github.com/MasakazuTobeta/ArUco3-CUDA/actions/workflows/ci.yml/badge.svg)](https://github.com/MasakazuTobeta/ArUco3-CUDA/actions/workflows/ci.yml)

Detect ArUco markers on the GPU using the ArUco3 detection strategy from OpenCV.
Give the detector an 8-bit grayscale image in device or managed memory. It returns marker IDs,
rotations and four corners in the original image coordinates. Results can stay on the GPU
for the next stage or be downloaded to the host.

The CUDA library has C++, C and Python interfaces and supports 17 OpenCV dictionaries plus three TriOrb Arc families.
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

For [TriOrb Arc](examples/README.md#triorb-arc), add `--dictionary DICT_TRIORB_ARC_6X6`
to both commands. CPU and CUDA share the 5×5 (256 IDs), 6×6 (512 IDs) and 7×7
(2,048 IDs) dictionaries. The [mobile app](https://masakazutobeta.github.io/Instanttagmonitor/)
and [TagNC](https://masakazutobeta.github.io/TagNC/) use the same family and ID pairs.

## Choose a detector

| Build | When to use it |
| --- | --- |
| `dgx-spark-steady` or `jetson-orin-steady` | GPU input on Spark or Orin. Ordered contours recover markers whose borders connect to dark background lines. The expanded quality evaluation uses these presets. |
| `native` and ordinary GPU presets | Run the original connected-component detector. It uses less workspace but can miss markers in those connected contours. |
| `cpu/standalone` | CPU input and host results. The standalone detector uses OpenCV 4.14 for independent images and ordered video. It builds without CUDA. |

For small ArUco, AprilTag or TriOrb Arc markers, try the [shared CPU search](cpu/cpu_detector.md)
with `CpuOptions::sampled_square_stride_px_` set to 3. Check full-frame latency
at your target resolution, especially at 4K.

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

### TriOrb Arc 6×6

Median FPS on one pinned CPU core for a moving Arc marker over fixed texture.
The project uses the shared search with a 3 px stride. Single image processes
each frame independently. No history resets the video detector every frame.
Ordered retains history across all 24 frames.

| CPU host | 720p OpenCV | 720p single image | 720p no history | 720p ordered | 4K OpenCV | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 433 | 1,606 | 1,511 | 8,093 | 245 | 376 | 365 | 2,355 |
| Jetson Orin NX | 171 | 512 | 499 | 2,431 | 88 | 124 | 120 | 761 |
| Jetson AGX Orin | 195 | 533 | 524 | 2,476 | 93 | 124 | 120 | 722 |
| Jetson AGX Thor | 241 | 825 | 769 | 4,003 | 100 | 153 | 145 | 826 |
| Xeon w7-3565X | 372 | 926 | 906 | 4,897 | 184 | 210 | 203 | 1,420 |
| Core i9-12900KS | 437 | 1,028 | 1,009 | 5,542 | 226 | 254 | 250 | 1,638 |
| Core Ultra 7 265 | 462 | 1,083 | 1,064 | 5,938 | 232 | 271 | 268 | 1,689 |

Across four scenes, each project mode found all 105 Arc markers at both
resolutions. OpenCV found 104 at 720p and 100 at 4K. On separate 720p
composites, the project read 510/512 Arc markers at 72 px and 512/512 at 100 px.
[Small markers and matched ArUco and AprilTag benchmarks](docs/measurements/2026-12-25-shared-cpu/README.md)

### AprilTag

#### CPU benchmark

Median detector-call FPS on one pinned CPU core per host. The inputs are 720p
camera cuts and fixed 4K video. Single image uses the full-frame detector.
No history resets video state before each frame. Ordered resets it before
each traversal. NAPA 0.6.1 uses a 22 px minimum tag side.

| CPU host | 720p NAPA | 720p single image | 720p no history | 720p ordered | 4K NAPA | 4K single image | 4K no history | 4K ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 5,897.2 | 2,136.9 | 1,899.3 | 6,016.9 | 406.1 | 210.0 | 110.3 | 1,044.6 |
| Jetson Orin NX | 1,732.8 | 704.2 | 577.9 | 1,667.0 | 128.4 | 70.5 | 37.6 | 305.5 |
| Jetson AGX Orin | 1,860.5 | 778.3 | 631.4 | 1,766.2 | 139.6 | 77.0 | 40.8 | 328.8 |
| Jetson AGX Thor | 3,154.7 | 1,243.7 | 1,015.2 | 3,203.0 | 237.6 | 116.5 | 68.0 | 602.0 |
| Xeon w7-3565X | 4,293.3 | 1,333.4 | 1,463.9 | 4,291.8 | 287.3 | 136.4 | 89.9 | 709.3 |
| Core i9-12900KS | 5,231.8 | 1,475.6 | 1,705.7 | 5,205.7 | 340.7 | 145.2 | 99.0 | 935.9 |
| Core Ultra 7 265 | 5,744.6 | 1,596.3 | 1,877.8 | 5,565.8 | 378.4 | 152.5 | 103.5 | 978.5 |

Ordered detection recovered 286/292 labels at 720p and 120/120 at 4K.
Ordered FPS exceeded NAPA on 2/7 hosts at 720p and 7/7 at 4K.
[Latency and accuracy](Benchmark.md#results)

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
