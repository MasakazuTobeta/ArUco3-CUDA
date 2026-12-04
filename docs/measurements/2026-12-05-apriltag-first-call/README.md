# AprilTag CPU first-call latency

## Purpose

Measure the first detection after process startup with the immutable tag36h11 index.

## Scope

Compare against `760af3d` using the same predecoded Gray8 images, OpenCV 4.14.0, Release builds and a single pinned core per host. The first-call comparison measures `a4ff07e` against `760af3d` after construction. The startup comparison below times construction separately. The warm run resets frame history for each image.

## Current state

Each host measured the same six tag-bearing images and five empty images. [Input manifest](first-call-inputs.tsv) Each image had 12 pairs of fresh processes with alternating order. The first two columns show the range of per-image speedups (baseline median time divided by the new median). The warm column is the geometric mean over all 11 images after two warmups and 20 timed calls per process.

| CPU host | First call, tag present | First call, empty | Warm | First call vs NAPA-16 |
|---|---:|---:|---:|---:|
| DGX Spark | 2.06–4.04× | 0.91–1.01× | 1.00× | 0.72× |
| Jetson Orin NX | 2.03–4.32× | 0.84–1.21× | 0.99× | 0.50× |
| Jetson AGX Orin | 1.92–3.61× | 0.98–1.04× | 0.98× | 0.47× |
| Jetson AGX Thor | 2.37–5.33× | 0.98–1.15× | 0.99× | 0.53× |
| Xeon w7-3565X | 2.14–4.63× | 0.98–1.01× | 1.00× | 0.69× |
| Core i9-12900KS | 2.19–4.87× | 0.97–1.01× | 1.00× | 0.62× |
| Core Ultra 7 265 | 2.12–4.19× | 0.98–1.01× | 1.00× | 0.58× |

The last column uses 12 separate pairs against live NAPA 0.6.1 at minimum tag width 16. It is the geometric mean of the NAPA-to-project latency ratios on the six tag-bearing images. NAPA was faster on average on each host. Across the 11 images, the project found 10/10 labelled positions and NAPA found 9/10 on every host. Spark had shared background load.

On these 11 images every host returned identical detection rows before and after the change. The first call on tag-bearing images was faster in all 504 pairs. The index occupies 232,302 bytes of read-only storage.

DGX Spark processed 360 previously evaluated synthetic images in three traversals, with a fresh process for each image and detector on every traversal. The table reports the median of the 360 per-image medians. The selection contains four images per scenario/resolution or nominal-size stratum, with 885 labelled tag positions. NAPA 0.6.1 used a minimum tag width of 16 pixels and one thread. [NAPA benchmark v1.1.0](https://huggingface.co/datasets/zwatx/napa-apriltag-benchmark/tree/8a35504586f8138ea2fcc50999c99edceeb93c86)

| Detector | Median first call (ms) | Correct ID, location and orientation |
|---|---:|---:|
| Project at `760af3d` | 1.699 | 842/885 |
| Project with immutable index | 0.682 | 842/885 |
| NAPA | 0.444 | 885/885 |

To repeat a first call, launch a new `aruco3cuda_apriltag_small_sequence --search video --reset-each-frame 2 0 1 image.pgm` process for each sample. For the warm control use `2 2 20 image.pgm`. The external subset ranks frame IDs by SHA-256 of `aruco3-release-760af3d/napa-external-v1/<revision>/<group>/<frame_id>` and takes the lowest four hashes in each stratum.

### Detector startup

The border reader shares a read-only index. Each of the same 11 images was measured in six fresh processes per implementation, using each launch order once. Values are medians of the 11 per-image medians. Project totals include construction, reset and first detection. NAPA totals include construction of the Python API detector and first detection. Image loading, imports and thread setup precede timing.

| CPU host | Project construction, before → after (ms) | Project total (ms) | NAPA-16 total (ms) |
|---|---:|---:|---:|
| DGX Spark | 0.438 → 0.082 | 0.600 | 1.497 |
| Jetson Orin NX | 1.949 → 0.291 | 1.854 | 4.332 |
| Jetson AGX Orin | 2.022 → 0.260 | 1.734 | 3.613 |
| Jetson AGX Thor | 0.737 → 0.147 | 0.801 | 2.091 |
| Xeon w7-3565X | 0.446 → 0.052 | 0.437 | 1.807 |
| Core i9-12900KS | 0.440 → 0.062 | 0.459 | 1.684 |
| Core Ultra 7 265 | 0.414 → 0.067 | 0.494 | 1.597 |

The construction baseline is `a4ff07e`. IDs, corner coordinates and corrected-bit counts matched on all seven hosts. On the six positive images the first detection call alone remained faster in NAPA on average on every host.

On the 360-image Spark selection the current project took 0.781 ms from construction through first output and 0.696 ms for detection alone, with 842/885 correct oriented detections. NAPA took 1.625 ms and 0.453 ms respectively, with 885/885 correct. Each median uses three fresh processes per image.

### Ordered video

The nine published video workloads used four alternating pairs of project and live NAPA runs per host, two warmup traversals and five timed traversals. Each cell is median project FPS divided by median NAPA FPS. Spark shared the host with a separate CPU-bound job pinned to another core. [Inputs, detector settings and scoring](../2026-12-04-apriltag-napa/README.md)

| Host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradient | Camera cuts | Board insert | Locked 4K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1.0646 | 1.0165 | 1.1928 | 1.1518 | 1.1522 | 1.1539 | 1.0509 | 1.3938 | 2.0583 |
| Jetson Orin NX | 1.0864 | 1.0699 | 1.2191 | 1.1435 | 1.2982 | 1.2060 | 1.0526 | 1.5464 | 1.9258 |
| Jetson AGX Orin | 1.0877 | 1.0788 | 1.2162 | 1.1257 | 1.3195 | 1.1722 | 1.0666 | 1.5407 | 1.8904 |
| Jetson AGX Thor | 1.0811 | 1.0646 | 1.2567 | 1.1374 | 1.1769 | 1.2456 | 1.0518 | 1.5079 | 1.9541 |
| Xeon w7-3565X | 1.1038 | 1.1249 | 1.2809 | 1.3542 | 1.2420 | 1.0287 | 1.0804 | 1.9132 | 1.8772 |
| Core i9-12900KS | 1.0832 | 1.0457 | 1.2243 | 1.1315 | 1.1077 | 1.0710 | 1.0502 | 1.6454 | 2.1583 |
| Core Ultra 7 265 | 1.0842 | 1.0026 | 1.2080 | 1.1441 | 1.0637 | 1.2610 | 1.0857 | 1.5607 | 2.1183 |

All 63 medians favored the project (250 of 252 pairs). Project and NAPA detection rows were identical to the respective archived outputs from the `a4ff07e` comparison in all 63 conditions. Core Ultra FRC events had the smallest margin at 1.0026×.

## Goals

Keep dictionary construction out of first detection and preserve every match through Hamming radius five.

## Open questions

Empty inputs can finish before a dictionary lookup. Their first-call latency and steady throughput depend on the image and host.
