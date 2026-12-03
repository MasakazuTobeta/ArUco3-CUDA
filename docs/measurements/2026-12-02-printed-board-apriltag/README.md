# Mixed-size printed boards in ordered tag36h11 video

## Purpose

Compare the ArUco CPU tag36h11 video wrapper with public NAPA 0.6.1 on camera images containing neighboring large printed tags and smaller tags in other parts of the frame.

## Scope

The four 1920 × 1200 sequences share the same TagSLAM camera source. The mixed-scale, mixed-angle and mixed-exposure sequences add known small tags to selected camera images. The mixed-angle sequence uses eight camera images with ten insertions each. The detector receives only the ordered Gray8 pixels. It sees no label, board layout or marker ID list. The labelled insertions and their varying illumination and geometry are defined in the [corpus generator](../../../apriltag/evaluation/mixed_board_corpus.py).

The timing covers complete detector calls on predecoded host Gray8 images. Each launch uses one CPU core, two warm-up traversals and five timed traversals. The reported FPS is the median of five independent process rates, with each rate calculated from the sum of the individual detector-call times. NAPA uses `min_tag_px=22` and `max_detections=64`.

## Current state

| Ordered DGX Spark workload | Frames | Project FPS | NAPA FPS | Correct labels, project / NAPA |
| --- | ---: | ---: | ---: | ---: |
| TagSLAM camera images | 35 | 1,568 | 1,246 | 120 / 58 |
| Mixed-scale insertions | 21 | 1,576 | 1,188 | 105 / 57 |
| Mixed-angle insertions | 80 | 1,679 | 1,189 | 380 / 220 |
| Mixed-exposure insertions | 42 | 1,576 | 1,218 | 210 / 93 |

All four retained each NAPA-matched position and improved shared-corner RMSE under both recorded coordinate origins. The project and NAPA reported zero wrong IDs, wrong rotations or stale tags. These camera labels are incomplete. In table order, unmatched detections were 4 / 1, 3 / 0, 0 / 9 and 6 / 0 for project / NAPA, so the camera data cannot establish false-positive rates. On the mixed-scale sequence OpenCV scored marginally better than the project under the pixel-corner origin (0.7802 / 0.7810 px). Under the pixel-center origin the project scored better (0.2816 / 0.2971 px for project / OpenCV).

| CPU host, mixed-angle insertions | Project FPS (range) | NAPA FPS (range) | Ratio |
| --- | ---: | ---: | ---: |
| DGX Spark, core 9 | 1,679 (1,673–1,694) | 1,189 (1,163–1,199) | 1.41× |
| Core i9-12900KS, core 12 | 1,647 (1,641–1,649) | 1,008 (1,007–1,010) | 1.63× |
| Jetson Orin NX, core 6 | 505 (495–506) | 331 (330–331) | 1.53× |

The three hosts reproduced the same 380 / 220 correct labels and shared-corner pixel-center RMSE of 0.2223 / 1.5503 px. Ten of the 390 labelled appearances on this sequence were missed by both detectors. The project executable SHA-256 values were `5b60774c936e3e52e97c249fd21d11200525c1a0f59708303aacc52a2af56770` on Spark, `edd5f613af025a05d07d4e539041ae0705c1639d2198de629c4ace9746f72552` on the i9 and `fe5ebde41a0e80b2a5965c9f240b2e74c611af3ccb022d52aeb1ec7d11aebcd8` on Orin NX.

Enabling only `printed_board_` in the same compiled library raised labelled detections from 1 to 120 on TagSLAM, 46 to 105 on mixed scale, 66 to 380 on mixed angle, and 53 to 210 on mixed exposure. The other 92 of the 96 replayed workloads had identical quality reports with the option enabled or disabled. The Release wrapper tests passed (7/7). The printed-board scene-change case also passed under ASan and UBSan. All three standalone native AprilTag CTest targets passed.

### Changed layouts

Two generated 1600 × 1080 sequences cover a newly placed sheet, a lone tag, five neighboring tags, independent small-tag appearance and disappearance, and a cut back to an unmarked photograph. Each sequence uses three photo backgrounds, 24 frames and 87 labelled appearances. The first seed informed the global-threshold retry. The second seed changed the backgrounds, marker IDs, camera motions, tag sizes and grid spacing after the implementation was fixed. Timing uses the median of three independent Spark process rates under the same one-core traversal protocol.

| Layout | Project FPS | NAPA FPS | Correct labels, project / NAPA | Shared-corner RMSE, project / NAPA (px) |
| --- | ---: | ---: | ---: | ---: |
| Development, seed 63410309 | 1,584 | 2,215 | 87 / 87 | 0.0367 / 0.0449 |
| Held out, seed 98263317 | 1,844 | 2,844 | 87 / 87 | 0.0427 / 0.0452 |

The [sequence generator](../../../apriltag/evaluation/printed_board_sequence.py) accepts the photo-background manifest and `--split development` or `--split holdout`. Both regenerated manifests, including all per-frame image digests, were byte-identical to the scored inputs. Their SHA-256 prefixes are `93127adfdf23` and `3bd2adb94926`, respectively.

Both detectors returned zero unmatched detections, wrong IDs, wrong rotations and stale tags on the generated sequences. NAPA was faster on both.

## Goals

Use current native-image evidence to resolve large-print spacing and geometry, retain isolated exact tags through scene changes, and detect small markers beyond the large printed grid. Compare quality at the same physical tag position across detectors.

## Open questions

The camera sequences share physical scenes. Independent camera captures with complete labels would quantify false positives and broaden the cross-host result. The generated sequences expose remaining acquisition cost on sharply printed boards.
