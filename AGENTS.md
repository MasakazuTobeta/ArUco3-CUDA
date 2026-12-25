# AGENTS Guide

Agents working in this repository should read `CONTRIBUTING.md` first. `CONTRIBUTING.md` is the authoritative source for the shared rules.

## Precedence

When rules conflict, apply them in this order.

1. Explicit instructions from the user
2. `CONTRIBUTING.md`
3. The `AGENTS.md` in the repo root or in the target directory
4. The `README.md` of the area concerned and `docs/**`

## First Read Checklist

- Read `CONTRIBUTING.md`.
- When changing documents, read `docs/AGENTS.md` and `docs/terminology.md`.
- Read the design document, ADR, and evaluation plan that correspond to what you are changing.
- For a non-trivial change, work out the purpose, dependencies, risks, verification method, and the documents that need updating.

## Working Principles

- Do not mix the current implementation with the goals.
- Do not assume that CUDA is always faster; compare CPU, CUDA, and hybrid approaches using measurement results.
- Record kernel-only time separately from time that includes input preparation, synchronization, and result retrieval.
- Use the same algorithm on DGX Spark and Jetson Orin, and keep machine-specific optimizations separate as explicit options.
- Do not leave thresholds and limits as fixed values in the source alone; structure them so they can be overridden from configuration.
- Do not copy code from external implementations without authorization. When a paper, a public specification, or a compatibly licensed implementation is used as a reference, record the source and its influence.
- Record important design decisions in an ADR or a related document.

## Documentation Rules

- Specification, design, and evaluation documents must have at least `Purpose`, `Scope`, `Current state`, `Goals`, and `Open questions`.
- When behavior, configuration, the public API, or evaluation conditions change, update the related documents in the same change.
- Keep maintained documentation focused on current information. Replace superseded descriptions and benchmark results when updating a document. Use Git history to retrieve earlier versions and release tags for benchmark milestones that need a stable reference.
- Place a sidecar `*.md` next to a module whose design decisions are not conveyed by Doxygen alone. See Documentation in `CONTRIBUTING.md` for where each area's records belong.
- Prefer Mermaid for overview diagrams, since diffs are easier to review.

## Completion Checklist

- Was compatibility with the relevant CPU baseline implementation confirmed?
- Were tests added for normal cases, error cases, and boundary values?
- Can CUDA errors and failures in asynchronous execution be detected?
- Are kernel-only and end-to-end measurements kept distinct?
- Was verification done on at least the target side of DGX Spark and Jetson Orin, or was the reason it was not verified recorded?
- Are the README, design, evaluation conditions, and ADRs free of contradictions?
- Are secrets, build outputs, and large datasets kept out of the commit?

## Operational Know-How

When a failure that could recur or an environment-specific caveat comes to light during work, add the cause and the correct procedure to this section.

### GCC 9 quality-renderer bounding box

- GCC 9.4 at `-O3` diagnosed potential null dereferences when `boundingRect` received a temporary vector copied from four stored corners. Passing the existing `std::array` directly removes the allocation and diagnostics while retaining identical pixels across 288 rendered frames. Keep warnings as errors; do not globally suppress null-pointer diagnostics to build the quality audit.

### Initializing an empty repository through a GitHub App

- In a completely empty repository, blob creation through the Git Data API fails with `409 Git Repository is empty`.
- First create a single file such as `README.md` through the Contents API to initialize the default branch.
- After initialization, multiple files can be combined into one commit in the order blob, tree, commit, ref update.

### Coverage of parallel CPU work

- Gcov's non-atomic counters can produce negative branch counts when OpenCV workers execute instrumented code concurrently. Build coverage targets with `-fprofile-update=atomic`; do not ignore negative-count parser errors as if they were valid coverage.
- After changing an instrumented source or its flags, remove the old `*.gcda` files in that coverage build directory before running the tests. Mixing checksums from different builds makes the report unreliable.

### Interpreting DGX Spark frequency snapshots

- During the CPU experiment, `scaling_cur_freq` sometimes exceeded `scaling_max_freq`. The cause is unverified. Preserve the raw values and governor in the results, but do not describe the snapshot as a controlled or confirmed physical clock. Use the recorded topology to identify performance cores.

### Pinned OpenCV contour oracle and ROIs

- OpenCV 4.14.0's `RETR_LIST` fast finder pads without `BORDER_ISOLATED`. A direct ROI with nonzero parent pixels can expose an invalid contour border. Clone an ROI before using this finder as an isolated-image oracle; keep the candidate helper's original strided ROI input. The detector's threshold planes already own their storage.
- The pinned TRU stripe tracer can write visited flags beyond its own stripe. Repeated four-thread scratch calls showed varying contours even with size filtering disabled. The CPU optimized helper uses one sequential scan per independently owned threshold window. Do not reintroduce overlapping stripe writes as a performance shortcut.

### Exact sparse-pyramid sampling

- Calling `warpPerspectiveBlocklineNN` directly did not reproduce every public `warpPerspective` result at fractional image-edge quads, although the ordinary detector corpus passed. The precise compiler/HAL cause was not established. The maintained sparse route prepares the required pixels and executes the actual global-coordinate public warp.
- Compare canonical bytes at half-integer borders and nondefault canonical sizes, and poison unrequested cached storage differently in repeated tests. Detection-ID agreement alone cannot establish that a sparse image sampler reads only initialized current-frame pixels.

- For a source or destination dimension at or above 32,767, the pinned OpenCV warp can succeed on one backend and reach a signed-short dimension assertion in remap on another. Keep successful native bytes and use full-width global sampling only for that specific failure. Check both 65,536-column and 65,536-row inputs.

### Container scripts supplied on standard input

- Use `docker exec -i` or `docker run -i` when passing a Python or shell script through a heredoc. Without `-i`, the interpreter can receive empty input and exit successfully without executing the checks. Verify expected output files or record counts as well as the exit status.
- When overlaying source files in an incremental container build, refresh their modification times or use a fresh build directory. `docker cp` and archive extraction can preserve timestamps older than the object files. Confirm that the changed sources were recompiled before benchmarking.

### CUDA benchmark input ordering

- Pageable host-to-device copies via `cudaMemcpy2D` can return before default-stream DMA finishes. A nonblocking detector stream can then read the previous frame. Queue the copy on the detector stream or complete the default-stream transfer explicitly before submitting the detector. Keep recurring upload in the timed interval for host input.
- Build `aruco3cuda_bench_cli` to produce `bench/aruco3cuda_bench`. The `aruco3cuda_bench` build target produces the harness library.

### Instrumented CPU test timeouts

- The full-corpus and changing-frame cases can exceed the inherited 600 s CTest limit under ASan/UBSan on GB10 efficiency cores. Preserve the timeout logs, check for sanitizer diagnostics, and rerun only the affected cases with a recorded generated-build timeout override. Do not reduce inputs or assertions to obtain a pass. The [steady-state validation record](docs/measurements/2026-11-17-cpu-steady-validation/README.md) retains the 1800 s override and successful unchanged-case reruns.

### Refreshing an incremental build from an earlier snapshot

- When switching snapshots, use a clean build or refresh header timestamps and rebuild dependent objects. Preserved timestamps once left the video wrapper using an older options layout and caused a spurious configuration error.

### Build-dependent getters and static archive order

- The optimized CPU library also compiles `src/core/config.cpp` without CUDA-private definitions. Putting resize/build-profile getters in that shared source let CPU-first static linking silently select the generic descriptor for the GPU audit; this changed runtime resize arithmetic as well as metadata. Keep build-dependent getters in core-only sources. Test CPU-first and core-first link orders against CMake's explicit expected values, and assert the actual executable's profile metadata before accepting quality or timing logs.

### CUDA runtime and driver checks on optional benchmark hosts

- An installed toolkit does not establish runtime compatibility. On the RTX 4090 host, the mounted CUDA 13 build compiled but GPU tests skipped because device discovery failed with the existing 575.64.03 driver (reported CUDA 12.9 capability). Rebuilding in a separate CUDA 12.6 container executed the same tests and all four sanitizer tools successfully. Keep failed/skipped logs, never count skipped device tests as a pass, and use a toolkit compatible with the existing driver rather than changing a shared host's driver for a benchmark.
- The Spark toolkit's `nsys` launcher can report a missing Nsight Systems install even when the profiler is installed separately on the host. Mount the actual profiler into the container and invoke its executable. Verify the CUDA trace and the expected input-copy events before reporting kernel duration.

### Affinity tests in restricted containers

- A container or job scheduler may exclude CPU 0 from the process affinity mask. A successful-affinity test must select a CPU returned by `sched_getaffinity`, then restore the original mask so later cases are not constrained. Preserve an `affinity-failed` result for unavailable CPUs; do not relax the production error check or widen the container CPU allocation merely to pass the test.

### AprilTag benchmark builds on Jetson AGX Thor

- GCC 13.3 can reject a `std::vector` allocation inside an explicit `arch=armv8.2-a+sve` helper when the translation unit uses `-mcpu=native`. Allocate the samples in the caller's target context and pass their storage to the SVE helper. Thor GCC 13.3 native builds passed all eight standalone tests with this structure.
- Older revisions require `-DCMAKE_CXX_FLAGS=-march=armv8.2-a`. Keep the failure log and report the actual build target. The native-build correction alone did not establish a throughput improvement.


### Native-resolution OpenCV AprilTag timing on the 4K checkerboard

- The `mixed-4k` sequence includes a marker-free checkerboard that can take tens of seconds per call in one-core OpenCV `CORNER_REFINE_APRILTAG` detection at decimation 1. A slow process that is still making progress is not a hang. Retain the timed frame and label any reduction in independent process count. Report aggregate FPS and per-call percentiles separately so the checkerboard's time is not hidden by the median.

### Allocation history in fresh-detector benchmarks

- Creating a fresh detector per image does not reset process allocation history. The uniform shortcut changes later nonuniform-control latency with identical input bytes and detections. Retain chronological, control-first and isolated measurements rather than explaining away a regression from a favorable order. A fixed child allocator diagnostic supports history sensitivity, but does not prove the precise cause or justify changing production allocator settings.

### Replaying frozen NAPA inputs on another host

- Some historical manifests contain absolute paths or images symlinked into another worktree. Keep the manifest unchanged, make its resolved targets readable inside the benchmark container, and verify the ordered image digests there.
- Stage `apriltag/evaluation/score.py` with the NAPA worker. The harness imports it before dispatching worker mode.
- Check free space before building on a shared host. Both the Core i9 root filesystem and its per-user runtime directory have filled during past runs. Preserve evidence on durable storage before releasing temporary space.

### Portable byte shifts in OpenCV SIMD

- OpenCV 4.14 exposes a byte-lane `v_shr<1>` on NEON but not on SSE. For the local midpoint mask, shift 16-bit lanes and mask each byte with `0x7f` on other SIMD backends. Run `aruco3_apriltag_local_midrange` on both architectures to check rounding and cross-byte isolation.

### OpenCV image codecs on Jetson AGX Orin

- When staging the Jetson Orin OpenCV build in a GCC 13 container, check `ldd libopencv_imgcodecs.so` before linking photographic trials. The video trial can pass while image loading still needs `libtiff.so.5`. Stage that library and its matching WebP and JBIG dependencies from the same image in the trial library directory.
