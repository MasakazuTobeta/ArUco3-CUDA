# AprilTag CPU detector for small markers

Use this experimental tag36h11 detector with nonempty Gray8 images. Each dimension
must be below 32,768 pixels. The detector accepts row padding and regions of
interest. Results contain the ID, corrected bit count and four canonically ordered
corners in input image coordinates. Use a separate instance for each concurrent
caller.

The [general CPU detector](../../cpu/cpu_detector.md) can use the same local
thresholding and quadrilateral extraction with ArUco, AprilTag and TriOrb Arc
dictionaries. Each detector retains its own decoding and refinement steps.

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

The single-image detector samples brightness before searching. When dark pixels
and midtones each exceed 10% of the samples, it goes directly to local contours.
Dark pixels are at or below `dark_threshold_`. Midtones lie between that
threshold and `bright_sample_floor_`. In other scenes the detector tries native
thresholding first and retries locally on an empty result. Set `native_maximum_mixed_percent_` to 100 to keep native
search first, or `native_local_window_samples_` to zero to disable local search.
With `trim_uniform_surround_` enabled, a proved uniform image skips the local
retry because its midpoint mask contains no foreground.

Local contours use a 3 × 3 midpoint threshold on a stride-2 grid with a five-level
offset. On sufficiently wide rows, the fused mask preserves the OpenCV
nearest-even midpoint and isolated-image border semantics.
Failed proposals with at most two samples per cell can retry a
source-resolution edge fit from three nearby scales. Configure
`native_edge_retry_radius_samples_` and
`native_edge_retry_maximum_cell_samples_`, or set either to zero to disable
this retry. Source pixels determine the final edges and payload. Set
`refine_native_grid_` to false to skip the final verified grid fit. Explicit
search, border and recovery modes retain their own policies.

If ordinary grid fitting fails on a corrected word, the detector can try
eight nearby corner seeds and retain a fit with stronger source transition
support. The fitted word must still satisfy the configured correction limit.
`native_grid_retry_radius_cells_` sets the one-cell seed displacement.
Set it to zero to disable this recovery.

### Single-image exposure bracket

`ExposureBracketDetector` searches independent Gray8 images at three thresholds.
By default the shadow, midtone and highlight passes use 64, 128 and 192 at strides
of 2, 4 and 4 pixels. The earliest matching pass supplies the corners. Prints
with the same ID at distinct locations remain separate. Configure the passes
with `ExposureBracketConfig`, or select `--search exposure-bracket --stride 0`
in the NAPA comparison. [API](include/aruco3cuda/apriltag/small_cpu/exposure_bracket.hpp) ·
[FRC image measurements](../../docs/measurements/2026-12-02-apriltag-exposure-bracket/README.md)

### Ordered video search

Small detections use the shared native edge fit within the configured image
and tag size limits. The fit must pass the border residual and oriented
payload checks before the detector publishes the new corners.

Near the image boundary, small prints can use visible payload transitions to
recover clipped corners. The output fit must pass current-frame verification
without increasing the corrected bit count. The tracker retains its original
geometry. Set `clipped_grid_maximum_side_px_` to adjust the 128-pixel side limit
or to zero to keep only the sharp fit.

Recurring camera views can use a shared guide and native payload decoder. [Returning camera views](returning_views.md)

Search selection uses current image measurements such as contrast, candidate
size and frame-to-frame change. The shared decoder verifies each candidate
from native pixels, including copies of the same ID at different locations.
Sparse, textured views share the sample grid, component acquisition and
source-corner mapping of the ArUco CPU exposure search. A small outline with an unreadable payload
can trigger a shifted tile search in its immediate neighborhood. Compact components with
native contrast can also be retraced without pooling image rows. That search uses the full
image's tile thresholds, and the component must clear every artificial crop edge.
When shared tags agree on
the motion between consecutive eligible frames, their displacement also guides a local
check of previously seen tags. Each recovered tag must match the exact oriented payload
in the current frame.
Dense-board discovery compares native pixels with their quarter-scale thresholds
and writes the selections directly into packed mask rows.
Reset `VideoConfig::camera_prints_` to disable this search. The legacy
`repeated_field_` setting accepts existing configurations.

On a wide fixed-camera view, a fully searched empty frame can bound later
discovery to exact changed regions. Clear `VideoConfig::locked_wide_` to
disable it. [Locked wide-frame search](locked_wide_search.md)

For clipped prints, boundary searches propose contours from current pixels
and verify the visible payload. The rest of the frame remains eligible for
ordinary discovery.

By default, the detector can acquire a background reference for noisy stationary
views when both dimensions are divisible by eight and the configured frame-area
limits are met. It verifies each change against current pixels and resumes
ordinary discovery on ambiguous changes or at the full-search interval.
In single-threaded mode, the default crop filter can pipeline 2× area
downsampling and Gaussian blur through three rows. It preserves the rounding
and border behavior of the two OpenCV 4.14.0 calls. The noisy and faint
guide searches can also classify the rounded local mean directly into
packed rows before contour tracing.
Reset `VideoConfig::noisy_reference_` to disable this path.

For weak gradients, a native contrast check and a sparse payload search can
certify an empty smooth view. Ordinary empty-frame acquisition can also seed
a textured view. Both routes decode changes in the current image. Reset
`VideoConfig::gradient_reference_` to disable them.

Motion-aligned searches use the same regional decoder for changed areas,
tracked tags and interior searches after a boundary candidate is found.
Sparse dark areas use a shared proposal route. If an isolated contour cannot
be verified on the current image, ordinary discovery searches the frame.
Returning views and locked frames map verified crop detections back to the
current image. The legacy `compact_prints_` setting still accepts and validates
existing configurations.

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

[Experimental checkpoint results and conditions](../../Benchmark.md)
