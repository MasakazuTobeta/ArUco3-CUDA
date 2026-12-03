# Single-image AprilTag acquisition under varying illumination

## Purpose

Compare the opt-in exposure bracket with the public NAPA 0.6.1 CPU detector on real photographs containing tag36h11.

## Scope

The FRC holdout contains 32 independent Gray8 images with 51 labelled tag positions. The annotations are partial and use pixel-corner coordinates. This set was examined during development of the exposure bracket. Four additional FRC sets below show how the result varies with the inputs.

## Current state

| FRC holdout, Spark CPU 8 | Correct labels | Unmatched outputs | Shared corner RMSE (px) | Median aggregate FPS | Frame p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exposure bracket | 51/51 | 3 | 0.706 | 1,679.6 | 0.610 / 0.786 / 0.884 |
| NAPA 0.6.1 | 48/51 | 3 | 0.854 | 1,584.0 | 0.642 / 0.811 / 0.838 |

Both detectors returned the correct ID and rotation on their labelled matches. RMSE uses the 48 positions both detected. The project found three additional labelled positions and processed 6.0% more frames per second. Its p99 was 0.046 ms higher. An unmatched output can be an unlabelled tag. The measurement host retains the paired result in `summary.json`.

Each detector received the same predecoded pixels on one pinned DGX Spark CPU core (8) with the performance governor. The project used a Release build, GCC and `-mcpu=native` with pinned OpenCV 4.14.0. NAPA used the published Python API with a minimum tag side of 22 pixels and capacity 64. The benchmark alternated process order across three independent launches per detector. Each process warmed up for two full passes and timed five passes. The reported FPS is the median across processes of timed frame count divided by total detection time. The three latency percentiles are also medians across processes.

For a separate check, the same scorer and two launches per detector produced the following counts on four additional real-camera sets. The existing video detector used presentation order and the exposure bracket evaluated each frame independently.

| Set | Project video | Exposure bracket | NAPA |
| --- | ---: | ---: | ---: |
| FRC | 33 | 31 | 57 |
| FRC unseen | 39 | 29 | 41 |
| FRC small | 32 | 26 | 53 |
| FRC events | 23 | 18 | 31 |

### Reproduction

Build the standalone `aruco3cuda_apriltag_small_sequence` benchmark and provide the label scorer, the `frc-holdout` manifest and its referenced images. Run Python with NAPA 0.6.1 and Pillow installed. The replay verifies each input digest. The expected manifest SHA-256 is `b568193acf3571f174a13da6de53fef08cf2ffe3699f7aedb4a390c075197fe6`. The Spark container image SHA-256 was `f745a5ae147bb949ea52f7526fba92ab9e5b25e5579cafe95bd2f19d6f87a721`.

```sh
taskset -c 8 python3 apriltag/benchmark/compare_napa_cpu.py "$manifest" \
  --native "$sequence" --scorer "$scorer" --search exposure-bracket --stride 0 \
  --label-origin pixel-corner --napa-min-tag-px 22 --napa-max-detections 64 \
  --warmup 2 --passes 5 --repeats 3 --out "$empty_output_directory"
```

## Goals

Use the measured results to select an acquisition mode for the expected illumination and marker size distribution.

## Open questions

An automatic selection policy would need to retain detections on the other FRC sets. This measurement covers a single DGX Spark CPU core. Jetson and x86 results for this mode are unverified.
