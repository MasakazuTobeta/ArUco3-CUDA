# AprilTag uniform-frame shortcut

## Purpose

Avoid a provably empty local search while preserving native detections.

## Scope

Compare `0d2aa43` with the by-value native-region implementation. OpenCV 4.14.0,
GCC 13.3, Release, one OpenCV thread. Spark uses CPU 6 and `-mcpu=native`;
Jetson AGX Orin uses CPU 6 and `-march=armv8.2-a` in its existing container.
This is CPU detection latency, with construction, image I/O and output excluded.
No CUDA measurement or seven-host NAPA claim is made.

## Current state

With uniform-surround trimming enabled, an empty native crop proves every visible
pixel equal. A nonnegative local midpoint offset cannot make any foreground in
that image. The detector therefore skips the local retry. Other native inputs
use the original mask and decoder with the already computed region. The original
fixed-threshold entry point and public API remain unchanged.

Seventeen development cohorts, 2,042 images and all 7,322 ordered detection rows
match the baseline exactly. Nine standalone tests pass on Spark and actual AGX
Orin, including all grayscale levels, isolated strided ROIs, local-window/offset
limits, thread counts and changing images. Changed functions have cyclomatic
complexity at most ten. Reserved evaluation data were not used.

### Uniform-frame measurements

Inputs are 32 × 32, 720p and 4K Gray8 images at levels 0, 100, 180 and 255, plus a
720p one-pixel perturbation control. Images are preloaded. Each call uses a fresh
detector; twenty calls per image include the first call without warmup. Six
process-order permutations balance the baseline and implementation variants.
The table shows ranges across the four intensities of the median of six process
p50 values, in milliseconds, with trimming enabled and the control last.
Per-call samples and p50/p95/p99 are retained locally.

| CPU host | Resolution | Before p50 ms | After p50 ms |
|---|---|---:|---:|
| DGX Spark | 720p | 0.131–0.142 | 0.0116–0.0120 |
| DGX Spark | 4K | 1.996–2.007 | 0.151–0.179 |
| Jetson AGX Orin | 720p | 0.403–0.407 | 0.0485–0.0537 |
| Jetson AGX Orin | 4K | 4.996–5.044 | 0.854–0.860 |

### Nonuniform controls and limits

The shortcut is a uniform-specific tradeoff. In the same fresh-detector process,
placing the one-pixel control after all uniform frames increases its median
latency from 85 to 154 microseconds on Spark and from 341 to 411 microseconds on
Orin. With the control first, Orin measures 419 to 438 microseconds. Isolated
controls have overlapping process variation and do not establish a speedup.
Trimming-disabled 720p/4K Orin controls are near baseline; all controls remain in
the records. No general nonuniform performance improvement is claimed.

A child-process-only fixed-allocation diagnostic removes the Spark history gap.
This supports allocation-history sensitivity without establishing a precise
compiler, cache or allocator cause. It is not a production allocator setting.
The Orin governor remained `schedutil`; recorded frequency snapshots are not
controlled clocks. Task-owned remote resources were removed after verification.

## Reproduction

Use separate baseline and candidate source directories. Configure this benchmark
twice with `ARUCO3_SOURCE_DIR` pointing to each directory:

```sh
cmake -S docs/measurements/2026-12-07-apriltag-uniform -B build/uniform-before \
  -DARUCO3_SOURCE_DIR=/path/to/0d2aa43 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/uniform-before --target apriltag_uniform_bench
```

Repeat with the candidate source and `build/uniform-after`. Supply the recorded
host compiler flags and `OpenCV_DIR` as needed.

Run the maintained script with the two built executables and an available CPU:

```sh
python3 docs/measurements/2026-12-07-apriltag-uniform/run.py \
  --before build/uniform-before/apriltag_uniform_bench \
  --after build/uniform-after/apriltag_uniform_bench \
  --cpu 6 --output build/uniform-run
```

Use fresh output directories for `--order control-first` and `--order control-only`.
The script refuses overwrites and retains input/executable hashes, raw output,
errors and per-input p50/p95/p99. It compares two executables in six alternating
process pairs; historical runs also included an intermediate implementation in
six three-arm permutations. Reproduction creates new measurements. Auditing the
historical figures requires the local records under
`build/uniform-region-api`, `build/uniform-region-target` and
`build/qa/uniform-fastpath-review`. They are not included in a fresh checkout.
Final source formatting changes only leading whitespace from the target-tested
implementation; its equivalence receipt is retained with those records.

## Goals

Reduce uniform-frame work without changing detection results. Broader AprilTag
recognition, corner accuracy and NAPA throughput objectives remain open.

## Open questions

The cause of the nonuniform history effect, including any compiler-layout
contribution, remains unproven.
This change has not been benchmarked on the other five target hosts or validated
on the reserved datasets.
