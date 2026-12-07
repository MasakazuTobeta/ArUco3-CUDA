# AprilTag local acquisition

## Purpose

Improve native tag36h11 acquisition under uneven exposure and retain reproducible
development measurements.

## Scope

Revision `192caac`, compared with `4e426a4` and NAPA 0.6.1. OpenCV 4.14.0.
Single-core Release builds. Six alternating fresh processes per clip.
Detection timing includes the first call and excludes construction and image I/O.
The development inputs were disclosed in earlier experiments. Derived images
use [fixed-seed augmentation](../../../tools/apriltag_augment.md). All variants
stay with their source recording. Independent reserve data remain unopened.

## Current state

The native detector chooses local contours when dark and midtone samples each
exceed the configured percentage. The default local window is 3 × 3 at stride 2.
The fused mask matches OpenCV morphology and midpoint rounding byte for byte,
including every byte-extrema pair and offsets 0 through 127. Other rounding modes
use the OpenCV path. Source-resolution edge and oriented-payload verification
decide which detections to publish.

Every remote host passed the local mask test. Spark and Jetson AGX Orin passed all seven standalone
tests. The six remote containers and staging directories were removed after
measurement. The ARM compiler is GCC, with the Thor compatibility target recorded
by the harness. The Xeon uses Clang 18. The other x86 builds use GCC.

| Host | Capture project / NAPA FPS | Wins | Parallax project / NAPA FPS | Wins |
|---|---:|---:|---:|---:|
| spark | 3,095 / 2,193 | 6/6 | 2,997 / 1,426 | 6/6 |
| i9 | 2,708 / 1,821 | 6/6 | 2,399 / 1,152 | 6/6 |
| ultra | 2,942 / 2,067 | 6/6 | 2,588 / 1,282 | 6/6 |
| xeon | 2,655 / 1,629 | 6/6 | 2,217 / 1,058 | 6/6 |
| thor | 1,020 / 1,078 | 3/6 | 870 / 798 | 3/6 |
| agx-orin | 881 / 703 | 6/6 | 816 / 534 | 6/6 |
| orin-nx | 720 / 652 | 5/6 | 554 / 490 | 4/6 |

Every host matched 114 of 114 positioned capture labels and 262 of 288 parallax
labels. NAPA matched 92 and 261. Capture annotations are partial. The 13 additional
project outputs and ten NAPA outputs cannot be classified as false positives from
these annotations.

Fresh `Detector` calls on Spark produced the following results.

| Input | Labels | Previous matches | Current matches | NAPA matches | Current / NAPA FPS |
|---|---:|---:|---:|---:|---:|
| Geometry A, 96 images | 92 | 79 | 80 | 70 | 9,455 / 8,283 |
| Geometry B, 96 images | 92 | 79 | 79 | 75 | 10,436 / 8,327 |
| Print degradation A, 192 images | 96 | 81 | 93 | 94 | 4,771 / 4,263 |
| Print degradation B, 192 images | 96 | 74 | 93 | 94 | 4,666 / 4,278 |
| Geometry A exposure and noise, seed 42 | 92 | 74 | 76 | 71 | 8,794 / 6,255 |
| Geometry B exposure and noise, seed 17 | 92 | 77 | 77 | 75 | 8,887 / 6,194 |

The seed-17 replication found 79 matches with OpenCV subpixel refinement.
Its corner RMSE was 0.391 px versus 0.180 px for the project over their respective
matches. Different matched sets prevent interpreting these aggregate errors as
a paired accuracy comparison.

The shutter development roster remains weaker than NAPA, at 65 versus 75 of 90
labels. One prior detection was lost and two were gained. The foil roster returned
zero outputs in 96 images for both methods. Edited near-codeword patterns are
reported separately from blank-frame false alarms.

Local evidence is retained under
`build/exposure/` and the study directories
`native-joint-192caac-arm`, `native-joint-192caac-x86`, and
`native-joint-192caac-seven`. Each contains source/input hashes, compiler and
linkage records, raw timing rows and cleanup receipts. The source archives are
frozen at `192caac`. The same harness and inputs as the `bed0342` evaluation
were used.

### Bounded edge retry

A later native acquisition change retries a failed local contour from its
original proposal and two nearby scales. Only under-sampled cells qualify.
The radius defaults to two proposal samples and the maximum cell pitch to two
samples. Either control can disable the retry. Positive scaling, source edges,
ring contrast and the ordinary three-bit payload limit remain required.

On Spark CPU 5, six alternating fresh processes over the complete 192-image
print rosters measured 4,558 / 4,259 FPS project / NAPA on A and
4,428 / 4,279 FPS on B. The retry changed B from 93 to 95 matches, with NAPA
at 94. A stayed at 93 versus 94. The shutter roster increased from 65 to 66
of 90 labels, versus 75 for NAPA. Counterfactual matches increased from 187 to
189. No extra or incorrectly oriented outputs were introduced in the eight
development rosters. Three fixed-seed derived rosters retained all detection
rows and geometry.

The retry incurs additional work on rejected proposals. Against the same
implementation with retry disabled, the six-process medians decreased from
9,436 to 8,505 FPS on foil negatives and from 4,371 to 4,112 FPS on the
counterfactual roster. This acquisition tradeoff is exposed in configuration.
All eight standalone tests pass on Spark and Jetson AGX Orin. Independent
review reproduced the frozen pilot's outputs and confirmed the gains against
`192caac`. The new retry's target throughput remains unmeasured. Evidence is in
`build/accuracy-next/`, `build/qa/EDGE-REVIEW.md`, and
`native-joint-4181591-tests-arm`. The latter retains the target test log and
successful container/staging cleanup receipts.

### Seven-host single-image verification

The frozen `4181591` retry was compared with `192caac` and NAPA on all
seven hosts. Each host processed the same 672 images in six counterbalanced
traversals. Each arm used its own frozen source and configuration headers.

| CPU host | Ink A project / NAPA FPS | Ink B project / NAPA FPS | Geometry A/B speed ratio | Foil speed ratio |
|---|---:|---:|---:|---:|
| DGX Spark | 4,560 / 4,241 | 4,418 / 4,256 | 1.083 / 1.185 | 0.799 |
| Core i9 | 3,803 / 3,416 | 3,670 / 3,375 | 1.124 / 1.241 | 0.960 |
| Core Ultra | 4,078 / 3,790 | 3,947 / 3,775 | 1.111 / 1.203 | 0.962 |
| Xeon | 3,609 / 2,784 | 3,492 / 2,774 | 1.345 / 1.480 | 1.079 |
| Jetson AGX Thor | 2,287 / 2,214 | 2,206 / 2,208 | 0.708 / 0.774 | 0.419 |
| Jetson AGX Orin | 1,457 / 1,418 | 1,417 / 1,407 | 1.056 / 1.163 | 0.725 |
| Jetson Orin NX | 1,344 / 1,311 | 1,300 / 1,310 | 0.962 / 1.044 | 0.596 |

The project led in 24 of 35 host/roster medians. Every host gained the same
two ink-B sites with no lost matches. Full results, compiler flags and cleanup
receipts are retained in `native-retry-hosts-4181591`.

### Failed-grid precision recovery

After ordinary grid fitting fails on a corrected word, eight one-corner seeds
can recover a fit with stronger current-image transition support. Each seed
must verify the same canonical ID within the configured correction budget.
Zero `native_grid_retry_radius_cells_` disables this recovery.

Independent Spark QA over 11 disclosed cohorts, 1,686 frames per traversal,
six paired processes changed exactly one output row. Ink B frame 182, ID 226,
improved from 18.7798 to 0.0614 px corner RMSE, with the actual correction count
changing from one to two. Detection counts and all other output rows were
unchanged. Eight standalone tests pass. Unit fixtures cover configuration and
correction limits, while this recovery branch is exercised by the disclosed
outlier evaluation. The same single-site precision change was reproduced on all seven hosts with
no other output changes in the 672-image rosters. The later 25b28d6 audit led
NAPA in 23 of 35 median throughput comparisons, including 11 of 14 print-roster
comparisons. Independent recovery fixtures remain open.

The [new-pose validation](../2026-12-07-apriltag-new-poses/README.md) exposes
larger recognition and localization gaps. The development results alone do not
establish the stated accuracy goal.

The augmentation tool now validates and refreshes optional decoded Gray8 hashes.
Historical derived manifests retained their source Gray8 hash. The QA audit
verified their encoded-file hashes and recorded actual decoded hashes without
modifying those inputs. Regenerating 96 development images with the repaired
tool preserved every image byte and corrected the metadata.

## Goals

Exceed NAPA throughput across the target hosts and match or exceed the accuracy
of the comparison libraries on independent input.

## Open questions

Thor capture throughput remains below NAPA. Small-print, shutter and augmented
recall gaps remain. Independent reserve accuracy, full target sanitizer coverage,
and GPU behavior are unverified for this change.
