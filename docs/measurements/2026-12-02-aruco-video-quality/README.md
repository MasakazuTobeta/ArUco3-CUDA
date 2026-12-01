# ArUco video entries, refreshes and contour cost

## Purpose

Find markers when they enter at low contrast, retain small markers across full searches, and reduce the cost of tracing texture during those searches.

## Scope

The baseline is `7ea950d`, which includes the vectorized change-tile scan. The candidate detector is `e24a03e`. It includes [adaptive contour scanning](../../../cpu/cpu_contours.md) on the single-image and video paths and [current-frame revalidation](../../../cpu/cpu_video_detector.md) on the video path. All comparisons use host Gray8 input, a single CPU core and OpenCV 4.14.0. No CUDA kernels run.

## Current state

Stage profiling on DGX Spark placed 1.25 ms of a 720p motion-sequence full search and 1.88 ms at 4K in contour tracing (frame 12). An unconditional packed scan accelerated textured frames but lowered 720p single-image throughput on the plain fixture from about 5,331 to 4,794 FPS in an exploratory pair. The selected route estimates run density on the current threshold mask before choosing the scanner.

On the [16 industrial photographs](../../../cpu/experiments/real_background.md), Spark single-image p50 improved on all 16. The median across images fell from 1.572 to 1.376 ms, and p95 from 1.604 to 1.414 ms. Both revisions and OpenCV found zero markers. Each revision ran in three fresh processes on CPU 7 with three warm-up calls and 15 timed calls per image. In a separate native-resolution run with the ArUco3 downscale disabled, median p50 fell from 16.297 to 15.078 ms and 14/16 images improved (two warm-ups and five timed calls, three processes). These prepared still photographs are independent of the rendered video fixtures.

### Entry and refresh accuracy

The [reproducible accuracy audit](../../../tools/cpu_quality/video_entry_audit.md) varies absolute contrast, marker size, rotation, position relative to the change tiles, and distance to another marker. The full-image detector provides a coverage baseline, and the rendered IDs and ordered corners provide labels. At the hardest rotated 4K placement the corner error reached 12.510 px in both full and ordered mode. These fixtures exercise first appearance and tracking on prepared frames.

| First visible frame | Rendered cases | Full image on Spark | Ordered on Spark |
| --- | ---: | ---: | ---: |
| Contrast sweep | 72 | 48 | 48 |
| Rotation and offset | 576 | 458 | 490 |
| New tag near an existing tag | 60 | 24 | 30 |
| 64 actual pixels at both resolutions, ArUco3 disabled | 192 | 192 | 192 |

Every entry seen by full search was also seen by ordered search. The 38 additional entries on Spark matched the rendered ID, location and corner order. Jetson AGX Orin reproduced those counts. On Core i9 the ordered route also found 490 rotation/offset entries. The original full detector, revised full detector and OpenCV each found 457 in that sweep, with identical ordered corners for all 457. The extra full-image detection on Arm occurred at a 4K rotation boundary. Both routes missed some of the lowest-contrast labels. On the original below-threshold entry regression, the default search now finds the tag on the first visible frame. With weak proposals disabled it waits three frames for the scheduled refresh.

A separate 720p test overlays a 64 px ID 17 on eight seeded textured backgrounds, with static and moving trajectories. The tag is present for 16 of 24 frames, and the background changes abruptly on frame 9. The preceding implementation found it on 112/256 visible frames. The revised detector found it on 256/256 with zero extras on 128 absent frames and at most 1.018 px ordered-corner error. Current-frame regional rechecks also cover the variant in which the old background and a 160 px tag change together to a new background and a 64 px version of the same ID. Skipping recovery whenever the old tag was visible at full scale would lose it on all 16 such cuts.

### Cost on marker-free noise

In ten 24-frame sequences per noise setting, the weak and strict policies both returned zero IDs across 3,840 measured frames on Spark. Independent ±7 Gray8 grain and 8 × 8 block grain each needed only the two scheduled full searches per traversal. Grain of ±10 can exceed the strong inter-frame cutoff of 16 and triggered full search in all 24 frames under both policies. Checking for weak changes still costs time. At 4K, full-frame ±7 pixel grain ran at 7,711 FPS with weak proposals disabled and 6,162 FPS with the default enabled (p50 0.097 → 0.135 ms). Restricting the grain to a 128 × 128 patch gave 7,954 → 7,776 FPS (p50 0.097 → 0.098 ms). Timing used three processes and three traversals on Spark CPU 7.

### End-to-end timing

The six-host campaign uses the [original four sequences and host configurations](../../../cpu/cpu_video_detector.md#measurement). Each revision runs in three independent processes per resolution. One full traversal warms each route, followed by three timed 24-frame traversals per process. The paired process order is baseline/candidate, candidate/baseline, baseline/candidate. Each cell gives the baseline → candidate median of the three process medians. FPS includes initial search, periodic refresh, all crop work and returned detections. Full searches can contribute disproportionately to p95 and p99 on these short sequences. The README also gives measurements from the two companion routes, OpenCV and reset-before-each-frame video, run on the same six hosts and input hashes.

| CPU host | Size | Scene | FPS | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | 720p | steady_clean | 6013 → 5904 | 0.162 → 0.163 | 0.209 → 0.229 | 0.227 → 0.249 |
| DGX Spark | 720p | motion_texture | 2542 → 2694 | 0.296 → 0.285 | 1.489 → 1.387 | 1.546 → 1.416 |
| DGX Spark | 720p | entry_exit_texture | 1782 → 1896 | 0.308 → 0.306 | 1.624 → 1.483 | 2.233 → 2.054 |
| DGX Spark | 720p | cut_texture | 2345 → 2410 | 0.279 → 0.267 | 1.518 → 1.434 | 1.542 → 1.620 |
| DGX Spark | 4K | steady_clean | 1887 → 1869 | 0.500 → 0.505 | 0.805 → 0.840 | 0.841 → 0.851 |
| DGX Spark | 4K | motion_texture | 1119 → 1154 | 0.710 → 0.695 | 2.637 → 2.375 | 3.236 → 3.015 |
| DGX Spark | 4K | entry_exit_texture | 806 → 818 | 0.752 → 0.749 | 3.283 → 3.101 | 3.908 → 3.701 |
| DGX Spark | 4K | cut_texture | 1066 → 1059 | 0.665 → 0.667 | 2.934 → 3.028 | 3.182 → 3.187 |
| Jetson AGX Orin | 720p | steady_clean | 1767 → 1778 | 0.535 → 0.533 | 0.827 → 0.842 | 0.869 → 0.867 |
| Jetson AGX Orin | 720p | motion_texture | 956 → 1005 | 0.821 → 0.788 | 3.570 → 3.315 | 3.578 → 3.340 |
| Jetson AGX Orin | 720p | entry_exit_texture | 673 → 713 | 0.859 → 0.832 | 3.837 → 3.591 | 5.325 → 5.002 |
| Jetson AGX Orin | 720p | cut_texture | 902 → 925 | 0.784 → 0.754 | 3.523 → 3.315 | 3.564 → 3.849 |
| Jetson AGX Orin | 4K | steady_clean | 522 → 519 | 1.767 → 1.769 | 3.403 → 3.425 | 3.457 → 3.453 |
| Jetson AGX Orin | 4K | motion_texture | 360 → 368 | 2.319 → 2.283 | 6.582 → 6.187 | 9.057 → 8.719 |
| Jetson AGX Orin | 4K | entry_exit_texture | 256 → 262 | 2.434 → 2.398 | 9.066 → 8.812 | 10.955 → 10.376 |
| Jetson AGX Orin | 4K | cut_texture | 343 → 344 | 2.243 → 2.225 | 7.622 → 8.633 | 9.052 → 8.725 |
| Jetson AGX Thor | 720p | steady_clean | 3106 → 3108 | 0.308 → 0.310 | 0.452 → 0.453 | 0.495 → 0.501 |
| Jetson AGX Thor | 720p | motion_texture | 1470 → 1560 | 0.526 → 0.499 | 2.434 → 2.224 | 2.511 → 2.288 |
| Jetson AGX Thor | 720p | entry_exit_texture | 1032 → 1098 | 0.541 → 0.535 | 2.683 → 2.464 | 3.703 → 3.441 |
| Jetson AGX Thor | 720p | cut_texture | 1372 → 1422 | 0.498 → 0.472 | 2.465 → 2.310 | 2.523 → 2.628 |
| Jetson AGX Thor | 4K | steady_clean | 954 → 958 | 0.959 → 0.959 | 1.977 → 1.953 | 2.022 → 2.063 |
| Jetson AGX Thor | 4K | motion_texture | 602 → 615 | 1.326 → 1.319 | 4.479 → 4.143 | 6.314 → 5.969 |
| Jetson AGX Thor | 4K | entry_exit_texture | 420 → 429 | 1.389 → 1.381 | 6.480 → 6.147 | 7.167 → 6.786 |
| Jetson AGX Thor | 4K | cut_texture | 567 → 572 | 1.280 → 1.266 | 5.079 → 5.697 | 6.324 → 5.852 |
| Xeon w7-3565X | 720p | steady_clean | 3710 → 3685 | 0.255 → 0.256 | 0.457 → 0.454 | 0.458 → 0.461 |
| Xeon w7-3565X | 720p | motion_texture | 1877 → 1921 | 0.408 → 0.406 | 1.984 → 1.912 | 2.022 → 1.954 |
| Xeon w7-3565X | 720p | entry_exit_texture | 1233 → 1356 | 0.446 → 0.419 | 2.353 → 2.059 | 2.972 → 2.852 |
| Xeon w7-3565X | 720p | cut_texture | 1748 → 1726 | 0.384 → 0.370 | 1.980 → 1.946 | 2.001 → 2.242 |
| Xeon w7-3565X | 4K | steady_clean | 1248 → 1274 | 0.757 → 0.754 | 1.083 → 1.063 | 1.202 → 1.111 |
| Xeon w7-3565X | 4K | motion_texture | 780 → 797 | 1.040 → 1.035 | 3.273 → 3.090 | 4.498 → 4.369 |
| Xeon w7-3565X | 4K | entry_exit_texture | 538 → 541 | 1.138 → 1.146 | 4.790 → 4.602 | 5.288 → 5.107 |
| Xeon w7-3565X | 4K | cut_texture | 752 → 735 | 0.999 → 1.002 | 3.826 → 4.160 | 4.501 → 4.316 |
| Core i9-12900KS | 720p | steady_clean | 4347 → 4335 | 0.219 → 0.219 | 0.369 → 0.369 | 0.375 → 0.374 |
| Core i9-12900KS | 720p | motion_texture | 2056 → 2113 | 0.372 → 0.372 | 1.807 → 1.746 | 1.846 → 1.773 |
| Core i9-12900KS | 720p | entry_exit_texture | 1435 → 1467 | 0.382 → 0.384 | 1.969 → 1.898 | 2.742 → 2.637 |
| Core i9-12900KS | 720p | cut_texture | 1913 → 1903 | 0.350 → 0.337 | 1.806 → 1.755 | 1.820 → 2.050 |
| Core i9-12900KS | 4K | steady_clean | 1437 → 1417 | 0.667 → 0.677 | 0.978 → 0.984 | 0.988 → 0.994 |
| Core i9-12900KS | 4K | motion_texture | 873 → 883 | 0.926 → 0.925 | 2.944 → 2.848 | 4.142 → 4.013 |
| Core i9-12900KS | 4K | entry_exit_texture | 615 → 621 | 0.978 → 0.973 | 4.143 → 4.051 | 4.719 → 4.569 |
| Core i9-12900KS | 4K | cut_texture | 833 → 818 | 0.900 → 0.893 | 3.517 → 3.738 | 4.115 → 4.041 |
| Core Ultra 7 265 | 720p | steady_clean | 4725 → 4792 | 0.197 → 0.196 | 0.343 → 0.345 | 0.344 → 0.356 |
| Core Ultra 7 265 | 720p | motion_texture | 2142 → 2230 | 0.353 → 0.346 | 1.780 → 1.697 | 1.783 → 1.714 |
| Core Ultra 7 265 | 720p | entry_exit_texture | 1509 → 1545 | 0.361 → 0.366 | 1.907 → 1.838 | 2.603 → 2.501 |
| Core Ultra 7 265 | 720p | cut_texture | 1994 → 1993 | 0.331 → 0.319 | 1.749 → 1.717 | 1.774 → 1.992 |
| Core Ultra 7 265 | 4K | steady_clean | 1532 → 1516 | 0.622 → 0.628 | 0.945 → 0.944 | 0.957 → 0.957 |
| Core Ultra 7 265 | 4K | motion_texture | 924 → 935 | 0.873 → 0.869 | 2.840 → 2.733 | 3.914 → 3.798 |
| Core Ultra 7 265 | 4K | entry_exit_texture | 658 → 665 | 0.926 → 0.919 | 3.879 → 3.781 | 4.450 → 4.317 |
| Core Ultra 7 265 | 4K | cut_texture | 877 → 861 | 0.847 → 0.843 | 3.366 → 3.588 | 3.886 → 3.804 |

Median ordered FPS improved in 34/48 conditions. Changes ranged from -2.2% to +9.9%. Per-call p95 increased in 13/48 and p99 increased in 14/48. Full-frame throughput improved 2.3–11.1% across the 36 textured cases. The input hashes, full-search counts and detection scores matched in all 864 baseline/candidate row pairs. Counts cover both timed routes.

A camera cut can trigger a full search and a second decode at the old track position. That decode recovered a marker that shrank at the cut in the focused accuracy test. An independent Orin event trace during development measured the 4K cut frame at 7.24 → 8.65 ms, while the 4K exit-confirmation frame took 10.76 → 10.47 ms. The table above includes all calls of the final implementation.

Process peak RSS includes frame rendering and both detector routes. On Spark it was 37,388 → 37,508 KiB at 720p and 235,412 → 236,440 KiB at 4K. On Orin it was 37,676 → 37,588 KiB and 236,476 → 236,040 KiB. Each measurement is the Linux child-process high-water mark of one separate launch with one timed traversal per sequence.

## Goals

Keep detection quality and latency independently reproducible. To repeat the timing, build `aruco3cuda_cpu_video_tracking_trial` at the baseline and candidate detector revisions and use the [standalone build and run commands](../../../cpu/cpu_video_detector.md#reproduction). Run the candidate with `--table-baselines` as well for OpenCV and no history. To reproduce accuracy, run the [entry audit](../../../tools/cpu_quality/video_entry_audit.md). Local timing rows, host snapshots and QA outputs are retained under ignored `build/video-release/`, `build/track-quality/`, `build/track-phase-adaptation/`, `build/weak-entry/` and `build/sampling-study/` in the measurement worktree.

## Open questions

The video fixtures use rendered inputs and simulated noise. The behavior under motion blur, auto-exposure and camera compression on recorded video has yet to be quantified. Very low contrast still limits both full and regional decoding, and the shared corner error under rotation remains visible in the accuracy sweep.
