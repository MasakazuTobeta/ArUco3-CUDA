# AprilTag CPU benchmark

## Conditions

The December 13 checkpoint measures experimental `tag36h11` source
`9b0e4dc` against control `055c4e3`. The same predecoded 720p camera-cut and locked 4K
frames run on one pinned core per host. No-history mode resets the video
detector before each frame. Ordered mode resets it before each traversal.

## Results

Throughput is the median per-process FPS. NAPA 0.6.1 is the live comparison
for ordered video on every host.

| CPU host | 720p ordered FPS | 720p NAPA FPS | Locked 4K ordered FPS | Locked 4K NAPA FPS |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 3,650.6 | 5,816.2 | 283.5 | 399.0 |
| Jetson Orin NX | 1,207.0 | 1,731.4 | 94.8 | 128.9 |
| Jetson AGX Orin | 1,318.5 | 1,868.1 | 103.1 | 139.7 |
| Jetson AGX Thor | 1,963.7 | 3,129.9 | 174.7 | 236.4 |
| Xeon w7-3565X | 1,521.6 | 4,260.9 | 248.9 | 287.9 |
| Core i9-12900KS | 2,134.3 | 5,202.3 | 279.7 | 339.3 |
| Core Ultra 7 265 | 2,297.6 | 5,720.2 | 293.1 | 377.8 |

In the paired DGX Spark run against a clean `055c4e3` build, ordered FPS fell
from 6,618.1 to 3,652.8 on camera cuts and from 829.9 to 282.3 on locked 4K.
Correct detections held at 286/292 and 120/120, respectively. Locked 4K
corner RMSE rose from 0.072 to 0.312 px.

Across the partially labeled FRC and photographic field sets, ordered correct
detections fell from 260/264 to 167/264 in the same comparison. On 800 labeled
Kallwies images, correct first-frame video detections rose from 45,191/76,600
to 46,363/76,600.

[All detector modes, latency percentiles, accuracy and reproduction conditions](docs/measurements/2026-12-13-apriltag-checkpoint/README.md)
