# AprilTag new-pose validation

## Purpose

Check recognition and corner localization beyond the development poses.

## Scope

Frozen source 25b28d6, with 4181591 as the before comparison. DGX Spark, GCC 13.3,
Release native build, OpenCV 4.14.0 and one thread. This is one quality pass.
Concurrent preparation and scoring prevent treating the recorded call times as
a formal throughput result.

The [Kallwies et al. ICRA 2020 dataset](https://www.mucar3.de/icra2020-apriltags/)
random series supplies 400 poses and two variants per pose, 800 images. Every
image is 2448 × 2048 pixels. There are 76,600 fully visible tag appearances and
2,870 partial appearances. The paired variants share the pose and labels.

The random archive is pinned by SHA-256
2d7d73b43a6d5fc868d27cd518c64a6948162525450040d46294a0542dd20dc7,
from the acquisition mirror revision 6c7653385d480351fe8235d010dedc18fbc0b992.

No documented random-series use was found in 34 worktrees and prior build
directory names. Forward and circle were previously evaluated. All scenarios
share the same publisher board, camera and renderer. This is new-pose validation
within an existing source. It does not establish source-independent generalization.

## Current state

The goal is unmet. Counts use the frozen same-ID centroid gate and canonical
corner order. A match can still have inaccurate corners, so localization error
is reported separately. All fully visible labels have shortest side at least
16 px. The common column uses the same 37,079 appearances for every method.

| Method | Matched / 76,600 full appearances | RMSE over its matches, px | Common-match RMSE, px |
|---|---:|---:|---:|
| Project single image | 63,393 | 1.7680 | 0.3480 |
| Project fresh VideoDetector | 45,191 | 0.2423 | 0.2041 |
| NAPA, minimum 8 or 16 px | 71,546 | 0.0225 | 0.0226 |
| AprilTag 3 | 56,739 | 0.1234 | 0.0458 |
| OpenCV, no corner refinement | 76,532 | 1.6376 | 0.8105 |
| OpenCV, subpixel refinement | 76,532 | 0.7434 | 0.2224 |
| OpenCV, AprilTag refinement | 47,033 | 0.2782 | 0.2783 |

The checkerboard variant accounts for most missed detections. Project single
image matches 38,291 / 38,300 pure-tag appearances and 25,102 / 38,300 checkerboard
appearances. NAPA matches 38,300 and 33,246. OpenCV subpixel matches 38,293 and
38,239.

The grid recovery changes 39 output rows. All 39 have lower corner error; none
have higher error. Counts and IDs remain unchanged. Aggregate single-image RMSE
changes from 1.8062 to 1.7680 px. This improves the earlier implementation while
leaving a substantial gap to the comparison methods. No settings were tuned on
this validation series.

NAPA uses version 0.6.1, one thread, three-bit correction, contrast 20, border
support 22, sharpening 0.25 and capacity 256 to accommodate the publisher’s 154-tag board. The
8 px and 16 px minimum-size arms returned identical tag rows. Maximum observed
outputs per frame was 154. Project single-image and fresh-video instances are
constructed independently for each image. An additional 800 fresh NAPA16
instances reproduced all 72,341 normalized output rows from the batch-instance
arm exactly.

Primary coordinates follow the repository’s prior canonical permutation
[1,0,3,2] and −0.5 px pixel-center convention. Raw published coordinates are
retained as a secondary metric. The publisher README does not specify the raster
origin. The convention was frozen before detection and was not selected from
these errors.

All extra outputs have compatible IDs, centers and canonical order with partial
annotations under the same correspondence gate. This does not prove exhaustive
false-positive coverage. Full and partial localization residuals remain separate.

An independent audit reconstructed every CSV reference, checked 11 source/Gray8
samples against actual OpenCV input, verified separate source/header hashes for
both native revisions, and independently reproduced sample scoring across all
nine arms. Rotation and BlobBoards reserves remain unopened.

Local evidence is retained under build/kallwies-validation and
build/qa/kallwies-audit. The frozen protocol, archive/image checksums, manifests,
all observations, source fingerprints and scoring receipts are retained there.
Source data and images are not redistributed.

## Goals

Exceed NAPA throughput across target hosts and match or exceed comparison-library
recognition and localization accuracy on sufficiently varied input.

## Open questions

Improve connected-board proposal coverage and corner localization without
selecting parameters on this series. Source-independent captured-data accuracy
and target-host behavior on these poses remain unverified.
