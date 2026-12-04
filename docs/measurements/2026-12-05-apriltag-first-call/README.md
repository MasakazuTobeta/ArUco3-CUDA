# AprilTag CPU first-call latency

## Purpose

Measure the first detection after process startup with the immutable tag36h11 index.

## Scope

Compare against `760af3d` using the same predecoded Gray8 images, OpenCV 4.14.0, Release builds and a single pinned core per host. Timing starts at the detector call after construction. The warm run resets frame history for each image.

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

### Ordered video

The nine published video workloads used four alternating pairs of project and live NAPA runs per host, two warmup traversals and five timed traversals. Each cell is median project FPS divided by median NAPA FPS. Spark shared the host with a separate CPU-bound job pinned to another core. [Inputs, detector settings and scoring](../2026-12-04-apriltag-napa/README.md)

| Host | FRC | FRC events | FRC small | FRC holdout | Field | Weak gradient | Camera cuts | Board insert | Locked 4K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 1.0637 | 1.0175 | 1.1932 | 1.1544 | 1.1565 | 1.1541 | 1.0722 | 1.3514 | 2.0709 |
| Jetson Orin NX | 1.0920 | 1.0807 | 1.2164 | 1.1355 | 1.2756 | 1.1854 | 1.0645 | 1.5468 | 1.9319 |
| Jetson AGX Orin | 1.0807 | 1.0775 | 1.2085 | 1.1242 | 1.3156 | 1.1943 | 1.0617 | 1.5070 | 1.8954 |
| Jetson AGX Thor | 1.0813 | 1.0711 | 1.2570 | 1.1367 | 1.1888 | 1.2519 | 1.0612 | 1.4699 | 1.9527 |
| Xeon w7-3565X | 1.1155 | 1.0920 | 1.2942 | 1.3460 | 1.1966 | 1.0367 | 1.0981 | 1.8529 | 1.9017 |
| Core i9-12900KS | 1.0831 | 1.0507 | 1.2248 | 1.1234 | 1.1120 | 1.1595 | 1.0611 | 1.6444 | 2.1427 |
| Core Ultra 7 265 | 1.0768 | 1.0018 | 1.2080 | 1.1428 | 1.0686 | 1.2764 | 1.0935 | 1.5752 | 2.1137 |

All 63 medians favored the project (251 of 252 pairs). Every previously matched label was retained. Tag rows matched the archived project output in 61 conditions. In the board-insert sequence on Core i9 and Core Ultra, 33 of 108 detections had corner coordinates that differed by at most 0.000123 px. A same-host release rebuild on Core Ultra reproduced the archived coordinates.

A separate 16-pair check repeated all three conditions whose initial speed ratio was at most 1.05. The Core Ultra FRC events ratio was 1.0026 (12/16 pairs, 95% interval 1.0002–1.0076). Spark FRC events reached 1.0150 (16/16, 1.0122–1.0186) on a shared core at 75% idle before measurement. No quiet Spark interval was available. Xeon weak gradient reached 1.0440 (15/16, 1.0302–1.0673). Intervals use a paired bootstrap stratified by launch order.

## Goals

Keep dictionary construction out of first detection and preserve every match through Hamming radius five.

## Open questions

Empty inputs can finish before a dictionary lookup. Their first-call latency and steady throughput depend on the image and host.
