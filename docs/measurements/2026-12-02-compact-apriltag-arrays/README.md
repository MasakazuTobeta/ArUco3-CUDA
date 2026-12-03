# Compact tag36h11 arrays on large frames

## Purpose

Measure the ordered ArUco CPU wrapper against public NAPA 0.6.1 when a dense array of small tags occupies part of a large image. Verify that newly recovered detections have the labelled ID, orientation and position.

## Scope

The published ICRA 2020 forward and circle sequences contain 2448 × 2048 images. The evaluation uses all 50 forward frames and the standard every-fifth-frame circle split. A separate 18-frame split uses previously unselected circle frames 2, 12, …, 172. It shares the original camera trajectory. The [corpus preparation tool](../../../apriltag/evaluation/external_corpus.py) checks the source archives and writes predecoded Gray8 images. Its `prepare_icra` function accepts `indices=range(2, 181, 10)` to reproduce the additional split. The same image bytes, ordering, one-core affinity and dictionary applied to both detectors. NAPA used `min_tag_px=22` and `max_detections=256`.

Detector-call timing starts with decoded host Gray8 input. Each process runs two warm-up traversals and five timed traversals. Each table reports the median of five independently launched processes, with aggregate FPS within each process. Image decoding, disk I/O and rendering are outside detector-call time.

## Current state

| DGX Spark core 9 | Frames | Project FPS | NAPA FPS | Correct labels, project / NAPA | Shared-corner RMSE, project / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 50 | 517 | 298 | 6,624 / 5,032 | 0.0712 / 0.1495 |
| Oblique, standard circle split | 37 | 440 | 291 | 4,853 / 4,647 | 0.0659 / 0.0761 |
| Oblique, additional circle frames | 18 | 435 | 284 | 2,416 / 2,321 | 0.0711 / 0.0775 |

Each output retained every NAPA-matched position. Both detectors reported zero unmatched detections, wrong IDs and wrong rotations. The images have 7,700, 5,390 and 2,772 labelled appearances respectively. The audit treats the source labels as incomplete. The standard splits also retained all matched positions from OpenCV and cuAprilTags. A direct image check on 3,670 vertical and 3,664 horizontal rails measured native pixel-center positions 0.5023 and 0.4966 px below the published x and y coordinates on average. Scoring therefore uses the calibrated pixel-corner origin. [Raster-origin audit](../../../apriltag/evaluation/check_icra_raster_origin.py)

| CPU host, standard oblique frames | Project FPS (range) | NAPA FPS (range) | Ratio |
| --- | ---: | ---: | ---: |
| DGX Spark, core 9 | 440 (420–445) | 291 (277–294) | 1.51× |
| Core i9-12900KS, core 12 | 343 (341–344) | 278 (267–279) | 1.23× |
| Jetson Orin NX, core 6 | 151 (150–151) | 97 (96–97) | 1.56× |

All three hosts reproduced the 4,853 / 4,647 matched appearances and the shared-corner result to four decimal places. The executable SHA-256 values were `40efd72acabafa83b0d4af04339248d20351a61b7c4f23ea3d16c0944dab8390` on Spark, `81b3441e2a3ef7e81b849561881db299f862b8267a1beebedcbbc7e2c4541f6f` on the i9 and `6e8ff5258f051fee4a4cbc028815c790475bf7aa92b72b41e43dfa7c44f0c146` on Orin NX.

### Generated arrays and unrelated large-frame inputs

An additional nine-frame synthetic sequence alternates sparse and dense projective grids with marker-free checker patches. Marker IDs and quarter-turns vary. The six positive frames use `generate_pair(2448, 1536, side, 'matte', grids, rng)` for sides 18, 27 and 39 and NumPy seed 29849371. Each pair is followed by a marker-free checker frame. These layouts informed the search settings. NAPA capacity was 512 to accommodate 330 tags in a single frame. Both detectors returned all 1,227 labels, zero unmatched positions, zero wrong IDs or rotations, and zero stale tags. Spark measured 672 / 201 FPS and shared pixel-center corner RMSE of 0.0094 / 0.0534 px for project / NAPA. [Array generator](../../../apriltag/evaluation/dense_corpus.py)

Enabling the search recovered the forward and oblique boards from zero matched tags in the same library's disabled configuration. The inspection has a cost on unrelated workloads. In separate same-library five-process trials, enabled / disabled medians on Spark were 1,862 / 1,990 FPS for clipped 4K, 1,043 / 1,087 for industrial assembly 4K, and 994 / 1,028 for industrial validation 4K. The other 94 of 96 quality reports, including the 4K comparisons, were identical with the option enabled and disabled.

The Spark Release build passed all eleven tag36h11 wrapper tests. A dedicated pitched-image test verifies 20 grid tags plus a large isolated tag elsewhere, the checker scene cut, and rejection of invalid settings. This test also passed under ASan and UBSan.

## Goals

Supplement the large-frame result with native component detections on a verified compact grid while retaining ordinary detections elsewhere in the same image. The search uses currently visible intensity transitions and payloads. No board dimensions, tag IDs or prior-frame geometry are supplied to it.

## Open questions

Low-contrast arrays, widely separated prints and boards occupying most of a frame may fail the guide. More independent camera trajectories would quantify that coverage. Applications dominated by single large tags can disable `compact_board_` to avoid the inspection cost.
