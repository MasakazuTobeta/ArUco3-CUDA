# ArUco CPU video change detection

## Purpose

Measure the effect of processing four adjacent change tiles together in the ordered video detector.

## Scope

The baseline is merge commit `8e24e24`. The candidate uses OpenCV's 128-bit universal intrinsics to compute absolute Gray8 sample differences, reduce each column across up to four rows, and test the configured inclusive threshold. Tiles enter the region budget in the original row-major order. The scalar loop handles the remaining samples and builds without 128-bit SIMD. Both versions resample the same input locations and decode the current frame.

## Current state

Six physical hosts ran the [ordered video benchmark](../../../cpu/cpu_video_detector.md#reproduction) using the pinned OpenCV 4.14.0 Release build, one OpenCV thread, and the logical CPUs and governors recorded in the [host table](../../../cpu/cpu_video_detector.md#measurement). Both Jetsons reported MAXN. Builds used GCC 9.4 on Orin and 13.3 elsewhere. CPU frequencies followed the host policy during each run.

For each binary and resolution, three fresh processes ran one warm-up and three timed traversals of each 24-frame sequence. The process-pair order was baseline/candidate, candidate/baseline, baseline/candidate. Each cell gives the baseline → candidate median of the three process medians. FPS includes all calls, including first frames, periodic refreshes and full-frame retries. Per-call p50, p95 and p99 are in milliseconds. All timings are host wall time.

| CPU host | Size | Sequence | FPS | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | 720p | steady_clean | 5810 → 6118 | 0.169 → 0.161 | 0.208 → 0.211 | 0.222 → 0.219 |
| DGX Spark | 720p | motion_texture | 2485 → 2563 | 0.307 → 0.294 | 1.496 → 1.472 | 1.567 → 1.527 |
| DGX Spark | 720p | entry_exit_texture | 1756 → 1809 | 0.317 → 0.303 | 1.614 → 1.587 | 2.241 → 2.180 |
| DGX Spark | 720p | cut_texture | 2303 → 2341 | 0.289 → 0.280 | 1.522 → 1.507 | 1.562 → 1.547 |
| DGX Spark | 4K | steady_clean | 1714 → 1912 | 0.562 → 0.495 | 0.792 → 0.795 | 0.815 → 0.830 |
| DGX Spark | 4K | motion_texture | 1071 → 1148 | 0.757 → 0.690 | 2.557 → 2.551 | 3.256 → 3.133 |
| DGX Spark | 4K | entry_exit_texture | 774 → 817 | 0.803 → 0.732 | 3.230 → 3.185 | 3.977 → 3.861 |
| DGX Spark | 4K | cut_texture | 1009 → 1080 | 0.725 → 0.656 | 2.968 → 2.909 | 3.208 → 3.181 |
| Jetson AGX Orin | 720p | steady_clean | 1721 → 1767 | 0.550 → 0.537 | 0.824 → 0.825 | 0.860 → 0.875 |
| Jetson AGX Orin | 720p | motion_texture | 928 → 951 | 0.846 → 0.825 | 3.644 → 3.584 | 3.653 → 3.603 |
| Jetson AGX Orin | 720p | entry_exit_texture | 661 → 673 | 0.892 → 0.863 | 3.898 → 3.868 | 5.416 → 5.361 |
| Jetson AGX Orin | 720p | cut_texture | 873 → 900 | 0.821 → 0.786 | 3.586 → 3.527 | 3.641 → 3.566 |
| Jetson AGX Orin | 4K | steady_clean | 482 → 522 | 1.952 → 1.775 | 3.397 → 3.424 | 3.436 → 3.447 |
| Jetson AGX Orin | 4K | motion_texture | 339 → 360 | 2.487 → 2.321 | 6.678 → 6.573 | 9.185 → 9.078 |
| Jetson AGX Orin | 4K | entry_exit_texture | 246 → 256 | 2.613 → 2.446 | 9.198 → 9.094 | 11.235 → 10.963 |
| Jetson AGX Orin | 4K | cut_texture | 322 → 343 | 2.421 → 2.244 | 7.934 → 7.668 | 9.191 → 9.057 |
| Jetson AGX Thor | 720p | steady_clean | 3006 → 3112 | 0.321 → 0.309 | 0.458 → 0.451 | 0.505 → 0.505 |
| Jetson AGX Thor | 720p | motion_texture | 1435 → 1470 | 0.543 → 0.525 | 2.473 → 2.441 | 2.545 → 2.518 |
| Jetson AGX Thor | 720p | entry_exit_texture | 1011 → 1033 | 0.560 → 0.543 | 2.707 → 2.674 | 3.763 → 3.702 |
| Jetson AGX Thor | 720p | cut_texture | 1341 → 1372 | 0.509 → 0.497 | 2.490 → 2.466 | 2.570 → 2.525 |
| Jetson AGX Thor | 4K | steady_clean | 873 → 959 | 1.067 → 0.951 | 1.956 → 1.939 | 1.999 → 1.992 |
| Jetson AGX Thor | 4K | motion_texture | 566 → 603 | 1.439 → 1.319 | 4.508 → 4.471 | 6.343 → 6.307 |
| Jetson AGX Thor | 4K | entry_exit_texture | 403 → 421 | 1.493 → 1.383 | 6.487 → 6.502 | 7.310 → 7.156 |
| Jetson AGX Thor | 4K | cut_texture | 536 → 568 | 1.386 → 1.276 | 5.200 → 5.083 | 6.387 → 6.344 |
| Xeon w7-3565X | 720p | steady_clean | 3448 → 3528 | 0.272 → 0.266 | 0.460 → 0.461 | 0.479 → 0.475 |
| Xeon w7-3565X | 720p | motion_texture | 1809 → 1871 | 0.426 → 0.408 | 2.021 → 1.969 | 2.066 → 2.004 |
| Xeon w7-3565X | 720p | entry_exit_texture | 1280 → 1315 | 0.432 → 0.418 | 2.172 → 2.181 | 3.027 → 2.970 |
| Xeon w7-3565X | 720p | cut_texture | 1694 → 1738 | 0.397 → 0.384 | 2.017 → 1.979 | 2.059 → 2.015 |
| Xeon w7-3565X | 4K | steady_clean | 1148 → 1286 | 0.841 → 0.744 | 1.098 → 1.098 | 1.145 → 1.110 |
| Xeon w7-3565X | 4K | motion_texture | 744 → 788 | 1.113 → 1.033 | 3.247 → 3.231 | 4.518 → 4.504 |
| Xeon w7-3565X | 4K | entry_exit_texture | 510 → 539 | 1.232 → 1.133 | 4.820 → 4.703 | 5.447 → 5.241 |
| Xeon w7-3565X | 4K | cut_texture | 711 → 752 | 1.072 → 0.991 | 3.935 → 3.815 | 4.497 → 4.488 |
| Core i9-12900KS | 720p | steady_clean | 4191 → 4346 | 0.228 → 0.217 | 0.370 → 0.376 | 0.374 → 0.381 |
| Core i9-12900KS | 720p | motion_texture | 1998 → 2056 | 0.384 → 0.371 | 1.853 → 1.806 | 1.870 → 1.835 |
| Core i9-12900KS | 720p | entry_exit_texture | 1397 → 1442 | 0.395 → 0.377 | 2.018 → 1.965 | 2.808 → 2.729 |
| Core i9-12900KS | 720p | cut_texture | 1860 → 1912 | 0.363 → 0.351 | 1.843 → 1.802 | 1.850 → 1.811 |
| Core i9-12900KS | 4K | steady_clean | 1298 → 1438 | 0.748 → 0.667 | 0.985 → 0.979 | 0.991 → 0.990 |
| Core i9-12900KS | 4K | motion_texture | 820 → 874 | 1.002 → 0.925 | 2.994 → 2.949 | 4.181 → 4.139 |
| Core i9-12900KS | 4K | entry_exit_texture | 579 → 616 | 1.069 → 0.974 | 4.244 → 4.138 | 4.916 → 4.698 |
| Core i9-12900KS | 4K | cut_texture | 782 → 832 | 0.977 → 0.897 | 3.633 → 3.511 | 4.165 → 4.116 |
| Core Ultra 7 265 | 720p | steady_clean | 4644 → 4736 | 0.203 → 0.198 | 0.343 → 0.343 | 0.347 → 0.360 |
| Core Ultra 7 265 | 720p | motion_texture | 2118 → 2158 | 0.357 → 0.348 | 1.776 → 1.765 | 1.784 → 1.774 |
| Core Ultra 7 265 | 720p | entry_exit_texture | 1484 → 1524 | 0.380 → 0.361 | 1.900 → 1.875 | 2.620 → 2.588 |
| Core Ultra 7 265 | 720p | cut_texture | 1972 → 1990 | 0.337 → 0.330 | 1.758 → 1.755 | 1.783 → 1.781 |
| Core Ultra 7 265 | 4K | steady_clean | 1406 → 1535 | 0.685 → 0.619 | 0.943 → 0.945 | 0.960 → 0.957 |
| Core Ultra 7 265 | 4K | motion_texture | 875 → 923 | 0.938 → 0.875 | 2.853 → 2.850 | 3.926 → 3.905 |
| Core Ultra 7 265 | 4K | entry_exit_texture | 633 → 657 | 0.994 → 0.925 | 3.892 → 3.875 | 4.524 → 4.454 |
| Core Ultra 7 265 | 4K | cut_texture | 827 → 874 | 0.915 → 0.855 | 3.448 → 3.367 | 3.908 → 3.901 |

All 48 conditions improved in median FPS (0.9–12.0%) and per-call p50 (2.2–12.0%). Nine p95 values and five p99 values increased. On Orin, the unchanged full-frame throughput control varied by up to 1.84%, comparable to some of the smaller gains.

All 864 matched timing rows across both routes had identical input hashes, full-search counts, ID and corner-error scores, and entry delays across versions. The benchmark reported zero missed tags, extras and delayed entries. On Spark an independent replay also found identical frame-level IDs, float corner coordinates, candidate and rejection counts, search mode and region count on all 192 frames. A direct scanner differential on 23,205 input/threshold/budget combinations matched the ordered rectangles and budget decisions.

Five focused video tests passed on Spark with ASan and UBSan applied to the video implementation and test translation unit, on both the NEON and scalar paths. The underlying detector and OpenCV used Release binaries.

On a separate Spark core, an isolated scan of a 3 × 7 sample change took 8.07 → 0.51 µs at 720p and 72.35 → 4.43 µs at 4K (median of three batches of 1,000 scans). The end-to-end timings above include the rest of the detection pipeline. Process peak RSS including rendered frames on Spark was 37,376 → 37,380 KiB at 720p and 232,144 → 232,152 KiB at 4K (three-launch medians). One extra Orin launch per binary with one timed traversal gave 37,460 → 37,536 KiB and 236,472 → 236,684 KiB, respectively.

## Goals

Keep detection and fallback decisions reproducible while reducing the cost of finding sparse changes. To reproduce the end-to-end comparison, build the standalone runner at the baseline and candidate revisions and run the linked commands with the process order above. Local raw logs are under `build/video-tile-iteration/` (Spark and Thor), `build/video-scan-orin/`, and `build/video-simd/x86/` across the measurement worktrees.

## Open questions

How much of a real camera frame's latency is spent in full refreshes and crop retries? The existing small-marker and low-contrast entry cases still require separate accuracy work.
