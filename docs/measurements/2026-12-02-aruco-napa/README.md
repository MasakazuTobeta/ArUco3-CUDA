# Ordered CPU ArUco and NAPA on tag36h11

## Purpose

Compare the ArUco CPU video detector with NAPA 0.6.1 on ordered tag36h11
frames. The dedicated AprilTag detector has a separate [benchmark](../../../Benchmark.md).

## Scope

Each detector receives the same predecoded Gray8 frames, in presentation
order, on one pinned CPU core. Timing covers the synchronous detection call
through return of IDs and corners. Each fresh process warms up for two
traversals and times five. Its FPS is the number of timed frames divided
by total call time. Reported FPS is the median across processes.

The seven-host comparison uses seven shared workloads. Spark ran nine alternating
process pairs per workload and the other hosts ran five. The 200-frame 720p
camera-cut workload includes ten additional pairs per host.

## Current state

[Final seven-host results](seven-hosts-optimized.md) report median throughput, camera-cut
latency and detection quality with the current source. The [original Spark
matrix](streamed-guide-hosts.md#all-96-spark-workloads) covers 92 primary
workloads and four optical holdouts. In that run, the project exceeded NAPA’s
throughput and met its quality criteria on all 96 workloads. It met the
OpenCV and cuAprilTags quality criteria on 92 and 95 workloads, respectively.

### Reproduction

Use Python 3.10 or later with NumPy, Pillow and `napa-vision==0.6.1`, and a
Release build with OpenCV 4.14.0. The published Spark run used native CPU
instructions on core 7. [CPU targets and affinity for all seven hosts](seven-hosts-optimized.md#scope)

Build the Spark configuration and scorer from the repository root.

```sh
cmake -S cpu/standalone -B build/cpu -DCMAKE_BUILD_TYPE=Release \
  -DARUCO3CPU_NATIVE=ON -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/cpu --target aruco3cuda_aruco_video_sequence
c++ -O2 -std=c++17 -Itools/evaluate -Itools/report apriltag/evaluation/score.cpp \
  tools/evaluate/accuracy.cpp -o build/tag-score
```

For the official Xeon build, replace `-DARUCO3CPU_NATIVE=ON` with
`-DARUCO3CPU_NATIVE=OFF -DCMAKE_CXX_COMPILER=clang++-18` and
`-DCMAKE_CXX_FLAGS="-march=sapphirerapids -ffp-contract=fast"`.
Use core 2 and 15 process pairs for Xeon camera cuts, or five pairs for each other workload.

The benchmark host retains the original images, manifests and process output
locally. To reconstruct the camera cuts, supply the original blur, read-noise
and groove manifests in that order. The generator checks the source image
hashes. The published combined manifest has SHA-256
`a9db55f8441a4b3ee44b2fabbd23ba79f949ebd8d9cea1a1f2270a3e034fbdff`.
Use a new output directory for each comparison.

```sh
python3 apriltag/evaluation/camera_cut_corpus.py build/camera-cuts \
  "$blur_manifest" "$read_noise_manifest" "$grooves_manifest"
taskset -c 7 python3 apriltag/benchmark/compare_napa_cpu.py \
  build/camera-cuts/manifest.json --native build/cpu/cpu/aruco3cuda_aruco_video_sequence \
  --scorer build/tag-score --search aruco-video-returning-views --stride 0 \
  --napa-min-tag-px 22 --napa-max-detections 64 --warmup 2 --passes 5 \
  --repeats 19 --out build/camera-cuts-comparison
```

## Goals

Retain each reference-confirmed position and orientation, shared corner
accuracy and first appearances where annotations support them. Compare speed
and detection quality on the same inputs. [Quality scorer](../../../apriltag/benchmark/compare_video_quality.py)

## Open questions

The FRC and field recordings have incomplete annotations. Additional fully
labeled recordings would allow false-positive rates to be estimated on a
wider range of camera scenes.
