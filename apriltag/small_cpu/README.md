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

Single-threaded native thresholding on little-endian AArch64 uses packed contours.

The single-image detector samples brightness before searching. When dark pixels
and midtones each exceed 10% of the samples, it goes directly to local contours.
Dark pixels are at or below `dark_threshold_`. Midtones lie between that
threshold and `bright_sample_floor_`. In other scenes the detector tries native
thresholding first and retries locally on an empty result. Set `native_maximum_mixed_percent_` to 100 to keep native
search first, or `native_local_window_samples_` to zero to disable local search.
With `trim_uniform_surround_` enabled, a proved uniform image skips the local
retry because its midpoint mask contains no foreground.

Local contours use a 3 × 3 midpoint threshold on a stride-2 grid with a five-level
offset. Failed proposals with at most two samples per cell can retry a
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

Near the image boundary, small prints can use visible payload transitions to
recover clipped corners. The output fit must pass current-frame verification
without increasing the corrected bit count. The tracker retains its original
geometry. Set `clipped_grid_maximum_side_px_` to adjust the 128-pixel side limit
or to zero to keep only the sharp fit.

Recurring camera views can use a shared guide and native payload decoder. [Returning camera views](returning_views.md)

For changing camera views, the ordered detector can acquire distant and
shadowed prints with native thresholds and narrow row bands. Clear
`VideoConfig::camera_prints_` to use ordinary discovery on those frames.
[Camera print acquisition](camera_print_search.md)

Small repeated fields can search native crops beyond their dominant band and
inside registered change regions. Clear `VideoConfig::repeated_field_->native_crops_`
to disable only those crops. [Repeated print detection](repeated_field_search.md)

On a wide fixed-camera view, a fully searched empty frame can bound later
discovery to exact changed regions. Clear `VideoConfig::locked_wide_` to
disable it. [Locked wide-frame search](locked_wide_search.md)

For clipped prints, the bright and midtone boundary searches trace packed
contours by default. They still decode the observed payload and refine the
visible edges. The rest of the frame remains eligible for ordinary discovery.

By default, the detector can acquire a background reference for noisy stationary
views when both dimensions are divisible by eight and the configured frame-area
limits are met. It verifies each change against current pixels and resumes
ordinary discovery on ambiguous changes or at the full-search interval.
Reset `VideoConfig::noisy_reference_` to disable this path.

For weak gradients, a native contrast check and a sparse payload search can
certify an empty smooth view. Ordinary empty-frame acquisition can also seed
a textured view. Both routes decode changes in the current image. Reset
`VideoConfig::gradient_reference_` to disable them.

Motion-aligned searches can retry a compact, otherwise empty region using
the visible paper outline as a seed for a native payload read. The same
search can refit a distinct, already decoded print from its current edges.
Reset `VideoConfig::compact_prints_` to retain ordinary regional alignment.

On textured frames, the video detector can search a row or column of repeated
tag36h11 words. It decodes each copy from current pixels and fits its corners at
source resolution. Clear `VideoConfig::repeated_field_` to disable this search.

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
