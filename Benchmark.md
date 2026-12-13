# AprilTag CPU benchmark

## Conditions

The `tag36h11` runs used the same predecoded 720p camera-cut and fixed 4K
frames and one pinned core per host. NAPA 0.6.1 used a 22 px minimum tag side.
Each value is the median across four process blocks.

## Results

Each cell shows ordered project / NAPA.

| CPU host | 720p FPS | 720p p95 (ms) | 4K FPS | 4K p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 6,016.9 / 5,897.2 | 0.471 / 0.375 | 1,044.6 / 406.1 | 1.803 / 2.872 |
| Jetson Orin NX | 1,667.0 / 1,732.8 | 1.560 / 1.358 | 305.5 / 128.4 | 5.715 / 8.948 |
| Jetson AGX Orin | 1,766.2 / 1,860.5 | 1.447 / 1.245 | 328.8 / 139.6 | 5.395 / 8.234 |
| Jetson AGX Thor | 3,203.0 / 3,154.7 | 0.832 / 0.799 | 602.0 / 237.6 | 2.983 / 4.844 |
| Xeon w7-3565X | 4,291.8 / 4,293.3 | 0.584 / 0.519 | 709.3 / 287.3 | 1.895 / 4.214 |
| Core i9-12900KS | 5,205.7 / 5,231.8 | 0.515 / 0.432 | 935.9 / 340.7 | 1.903 / 3.394 |
| Core Ultra 7 265 | 5,565.8 / 5,744.6 | 0.484 / 0.378 | 978.5 / 378.4 | 1.906 / 3.048 |

At 720p the project led on 2/7 hosts by FPS and 0/7 by p95.
At 4K the project ran at 2.36–2.75 times NAPA's FPS. Ordered detection
matched 286/292 labels at 720p and 120/120 at 4K, where corner RMSE was 0.071 px.
It also matched 213/217 FRC labels and 132/140 labels in independent real captures.

[All-mode FPS](README.md#cpu-benchmark) · [Accuracy and reproduction](docs/measurements/2026-12-14-apriltag-cpu/README.md)
