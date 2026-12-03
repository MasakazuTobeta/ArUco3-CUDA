# AprilTag CPU detector for small markers

Use this experimental tag36h11 detector with nonempty Gray8 images. Each dimension
must be below 32,768 pixels. The detector accepts row padding and regions of
interest. Results contain the ID, corrected bit count and four canonically ordered
corners in input image coordinates. Use a separate instance for each concurrent
caller.

## Build and use

Build with OpenCV 4.14.0. Supply its CMake package path via `OpenCV_DIR` if needed.

```sh
cmake -S apriltag/small_cpu -B build/apriltag-small-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/apriltag-small-cpu --parallel
ctest --test-dir build/apriltag-small-cpu --output-on-failure
```

Consumers can use `add_subdirectory` and link
`aruco3cuda::apriltag_small_cpu`. Use `Detector` for individual images and
`VideoDetector` for presentation-order frames.
[Detector API](include/aruco3cuda/apriltag/small_cpu/detector.hpp) ·
[Video API](include/aruco3cuda/apriltag/small_cpu/video_detector.hpp)

### Single-image exposure bracket

`ExposureBracketDetector` searches independent Gray8 images at three thresholds.
By default the shadow, midtone and highlight passes use 64, 128 and 192 at strides
of 2, 4 and 4 pixels. The earliest matching pass supplies the corners. Prints
with the same ID at distinct locations remain separate. Configure the passes
with `ExposureBracketConfig`, or select `--search exposure-bracket --stride 0`
in the NAPA comparison. [API](include/aruco3cuda/apriltag/small_cpu/exposure_bracket.hpp) ·
[FRC image measurements](../../docs/measurements/2026-12-02-apriltag-exposure-bracket/README.md)

### Ordered video search

For a fixed camera over a textured background, enable
`VideoConfig::stationary_print_` with `emplace()`. A searched empty frame
supplies a quarter-resolution reference. A localized change triggers a
native-image payload read. Ambiguous changes, scene cuts and scheduled
refreshes request ordinary discovery. The stationary route needs dimensions
divisible by four and can miss small low-contrast arrivals between refreshes.
[Stationary print evaluation](../../docs/measurements/2026-12-02-stationary-apriltag/README.md)

Keep one `VideoDetector` per stream. Call `reset()` before processing an
unrelated stream. A change in image size resets the history automatically.

```cpp
#include <aruco3cuda/apriltag/small_cpu/video_detector.hpp>

aruco3cuda::apriltag_small_cpu::VideoDetector detector;
const auto detections = detector.detect(frame);
```

Enable `ARUCO3_APRILTAG_SMALL_BENCHMARK` to build the replay executable.
The benchmark also requires OpenCV imgcodecs and objdetect.

```sh
aruco3cuda_apriltag_small_sequence --search video 2 2 5 frame-001.pgm frame-002.pgm
```

[Current benchmark conditions and scores](../../Benchmark.md)
