# Fixed-camera AprilTag video on structured backgrounds

## Purpose

Measure the optional stationary-camera search against the ordinary ordered AprilTag CPU detector and public NAPA 0.6.1 on identical Gray8 sequences.

## Scope

The fixed-camera search acquires a sampled reference after ordinary detection returns no tags and the background contains spatially distributed texture. It proposes localized changes, requires signed intensity transitions on all four native-image rails, and decodes the current payload. It returns to ordinary acquisition on a large change, unexplained connected changes, a failed fit or expiration of the background. The ordinary route remains the default. Small or low-contrast changes can fall between guide samples.

## Current state

Each fresh-seed tape has 60 ordered 1280 × 720 frames and 72 labelled marker appearances. The two tapes use the same six background photographs, layouts and appearances, with different image degradation settings. Their random seed was fixed after the initial algorithm trials and retained when checking the final history-reset change. The NASA backgrounds and renderer are shared with the development family. Timing uses three interleaved launches per route on one CPU core, two warm-up and five timed traversals per process. FPS is the median of the three aggregate rates over predecoded host Gray8 inputs. NAPA used `min_tag_px=22` and `max_detections=64`.

| CPU host and tape | Ordinary video FPS | Stationary video FPS | NAPA FPS |
| --- | ---: | ---: | ---: |
| DGX Spark core 9, low | 3,819 | 11,975 | 9,214 |
| Jetson Orin NX core 6, low | 739 | 1,935 | 1,430 |
| Core i9-12900KS core 12, low | 3,287 | 9,077 | 8,482 |
| DGX Spark core 9, moderate | 3,120 | 11,614 | 8,606 |

The Core i9 process ranges overlapped. Spark and Orin had disjoint project and NAPA ranges. The Orin and i9 low-tape runs reproduced the Spark detection counts and shared-corner RMSE to four decimal places. The Release build passed all three standalone CTest targets on each host. Spark additionally passed all three under ASan and UBSan.

On Spark the ordinary detector found 66/72 and 71/72 labels on the low and moderate tapes. The fixed-camera route found 71/72 on each, and NAPA found 42 on each. Both returned zero extra tags, wrong IDs, wrong rotations and stale results. On the 42 shared positions, fixed-camera / NAPA corner RMSE was 0.0293 / 0.0611 px for low degradation and 0.0391 / 0.0645 px for moderate degradation.

### Development tapes

Five interleaved launches per route used the inherited DGX Spark inputs and the archived ordinary detector. The fixed-camera route passed the per-reference quality checks on these eleven tapes. The fixed-camera median exceeded NAPA on six of the eleven development tapes. The five-launch ranges for moderate defocus A and low and moderate defocus B overlapped NAPA. The fixed-camera and NAPA ranges were disjoint on the other eight tapes.

| Ordered condition | Ordinary video FPS | Stationary video FPS | NAPA FPS |
| --- | ---: | ---: | ---: |
| defocus-a-low | 4,171 | 8,630 | 9,301 |
| defocus-a-moderate | 3,551 | 9,375 | 9,259 |
| defocus-b-low | 3,757 | 9,190 | 9,179 |
| defocus-b-moderate | 3,075 | 8,835 | 8,723 |
| scale-gr0 | 5,509 | 11,116 | 10,662 |
| scale-ph1 | 2,650 | 4,723 | 7,765 |
| structure-held-native | 4,392 | 7,661 | 10,945 |
| structure-lit-grooves-noise140 | 3,156 | 10,633 | 12,143 |
| structure-native | 3,345 | 7,468 | 7,730 |
| structure-noise065 | 3,094 | 7,401 | 7,197 |
| structure-noise140 | 2,806 | 7,168 | 6,967 |

A separate untimed-quality comparison against the frozen references covered 11,228 frames in all 92 inherited workloads and 80 frames in four additional optical holdouts. On the inherited set the project passed 84/92 workloads against all three references on quality. All four optical holdouts passed. The complete and incomplete label rules, corner coordinate origin, and scoring tolerances matched the frozen evaluation. Moderate defocus A and B gained one and two correct labels respectively. All other labelled counts were unchanged. These quality counts do not measure throughput across all 92 conditions.

### ArUco tag36h11 wrapper

The opt-in ArUco tag36h11 wrapper uses the same native verifier on stable low-contrast scenes. The wrapper also accounts for bright paper surrounding a verified black border. Newly dark pixels in that outer margin still trigger discovery. The Spark executable SHA-256 was `7412423d187c55e5b6328f8c0c1b12f2d9ca7658b3859b724cc1d303048dc5d0`.

| DGX Spark core 9, ordered tape | ArUco tag36h11 FPS | NAPA FPS |
| --- | ---: | ---: |
| structure-native | 8,837 | 7,672 |
| structure-noise065 | 8,259 | 7,101 |
| structure-noise140 | 8,366 | 6,853 |
| structure-lit-grooves-noise140 | 9,103 | 11,549 |
| defocus-a-moderate | 8,487 | 8,399 |
| defocus-b-low | 8,038 | 8,953 |
| defocus-b-moderate | 7,929 | 8,756 |
| fresh low | 10,522 | 9,090 |
| fresh moderate | 10,475 | 8,703 |

All seven inherited tapes passed the quality gates for NAPA, OpenCV and cuAprilTags. The table gives medians over five interleaved processes for inherited tapes and three for the fresh tapes. Process ranges overlap on defocus-a-moderate. The other six inherited comparisons have disjoint ranges. Both fresh tapes reproduced the standalone route’s 71/72 correct labels, zero unmatched outputs and shared-corner errors.

For the 60-frame 1280 × 720 `structure-native` tape, independent builds used the same source and matched five-process timing protocol on the two additional hosts. The project and NAPA process ranges were disjoint on all three hosts. Each project build found all 72 labels, compared with NAPA’s 48/72. Neither produced an unmatched output, wrong ID, wrong rotation or stale result. Shared-corner RMSE rounded to 0.0163 px for the project and 0.0343 px for NAPA on every host.

| CPU host, one pinned core | ArUco tag36h11 FPS | NAPA FPS | Ratio |
| --- | ---: | ---: | ---: |
| DGX Spark, core 9 | 8,837 | 7,672 | 1.15× |
| Jetson Orin NX, core 6 | 2,325 | 1,887 | 1.23× |
| Core i9-12900KS, core 12 | 7,525 | 7,080 | 1.06× |

The Orin binary SHA-256 was `f214246e6c1f088e2f11dbd58650140063e913cf78b4ea9e3ece5ce542092c4d`. The i9 binary SHA-256 was `12c3adaacb7d2e5faa2cab6846efbc46ce86cd50456177a021d18337ff2ee73f`. Both use OpenCV 4.14.0 and the same compiler architecture targets as the corresponding standalone runs.

An earlier wrapper build (`efe7447d546b0baef0e19eb487ad6f07317644594ec96c8077c731f7ed997e22`) increased the inherited workloads passing NAPA quality from 10/92 with the stationary companion disabled to 38/92 enabled. The corresponding all-reference counts were 9/92 and 37/92. The isolated bright-paper change retained every archived per-workload quality pass and labelled count across all 92 workloads and four optical holdouts. The Tinker recording has incomplete labels. Enabling the companion increased correct detections from 4,250 to 6,332 and unmatched outputs from 2 to 13. NAPA recorded 16 unmatched outputs, nine of which agreed with the wrapper on frame, ID and corners within 3 px RMS. The remaining four unmatched project outputs lacked a corresponding NAPA output.

### Smooth fields under uneven illumination

The wrapper can also establish a stationary reference on a smoothly shaded surface. Native one- and four-pixel contrast checks and the ordinary sparse faint-marker search must both accept an empty frame. The quarter-resolution guide must retain the ordinary faint guide’s minimum side length. The wrapper probes newly dark regions at an eight-native-pixel pitch, inspects the surrounding quarter-resolution patch, fits four signed rails in the current image, and refines the verified payload corners. Bright changes, conflicting shapes, contrast outside the faint-search range and expiration trigger ordinary acquisition. Set `stationary_field_->smooth_background_ = false` to disable this shortcut. An entering mark smaller than the probe spacing can go undetected between ordinary searches.

| DGX Spark core 9, ordered tape | ArUco tag36h11 FPS | NAPA FPS | Correct labels, ArUco / NAPA |
| --- | ---: | ---: | ---: |
| weak-gradient-720 | 17,109 | 14,779 | 48 / 19 |
| weak-gradient-new-720 | 17,808 | 15,906 | 48 / 19 |
| weak-gradient-sensor-720 | 14,748 | 16,477 | 48 / 12 |
| Fresh smooth lighting, seed 71380148 | 16,722 | 14,172 | 48 / 19 |
| Fresh lighting and sensor noise, seed 60297631 | 8,356 | 14,724 | 48 / 12 |
| Fresh lighting with photograph cuts and print changes | 3,841 | 6,407 | 28 / 16 |

Timing used the same predecoded 720p protocol with five interleaved processes on each inherited tape and three on each fresh tape. The three inherited process ranges were disjoint. All three inherited tapes passed every quality reference. The fresh lighting tape’s shared-corner error was 0.0152 px for the project and 0.0235 px for NAPA. With fresh sensor noise it was 0.0688 and 0.0674 px respectively. The 40-frame transition sequence included four marker-free photographs, insertion and motion of new IDs, complete removal and return to the prior lighting scene. Both detectors returned zero wrong IDs, wrong rotations, unmatched and stale outputs on the three fresh tapes. The isolated smooth-field change retained the per-workload labelled counts and quality gates on the 92 inherited workloads and four additional optical holdouts. Spark binary SHA-256 was `86809737e77b924e628c0a4259c94075f4a419a574efb3a2b23d7086fa9fc9ea`.

The inherited clean `weak-gradient-720` tape also ran on Orin NX and Core i9. All three hosts found 48/48 labelled prints versus NAPA’s 19/48, with zero unmatched, wrong-ID, wrong-rotation or stale outputs. Shared-corner RMSE was 0.0157 px for the project and 0.0184 px for NAPA. The five-process ranges overlap on i9 and are disjoint on Spark and Orin.

| CPU host, one pinned core | ArUco tag36h11 FPS | NAPA FPS | Ratio |
| --- | ---: | ---: | ---: |
| DGX Spark, core 9 | 17,109 | 14,779 | 1.16× |
| Jetson Orin NX, core 6 | 4,135 | 3,160 | 1.31× |
| Core i9-12900KS, core 12 | 17,054 | 16,080 | 1.06× |

The Orin executable SHA-256 was `bd4a0ddef9115fc31293c0890eeaaf7ba1242ef7b10eeab65c831c5492fff5e1` and the i9 executable SHA-256 was `2774c335f2efff3c0be7f9e18e5547f1cf66750d8fb88b80a617f1fb9ddfd9b8`. The two fresh gradient tapes were generated with `apriltag/evaluation/weak_gradient_corpus.py` and OpenCV Python 5.1.0. The sensor tape used `--sensor`.

### Unified detector on textured fields and read noise

This run compared both stationary improvements enabled with the same unified tag36h11 detector built from the same static library and both switches disabled. DGX Spark used core 9, GCC 13.3 and OpenCV 4.14.0. Each entry is the median aggregate FPS from three interleaved processes with two warmups and five measured passes through the predecoded 720p frames. The public NAPA 0.6.1 detector used a 22 px minimum and a 64-detection cap. The independent four-tape set used the held photographic renderer with seed `61527833` and independent Gaussian sensor noise.

| Input | Both disabled FPS | Both enabled FPS | NAPA FPS | Labelled matches, enabled / NAPA |
| --- | ---: | ---: | ---: | ---: |
| Photographic scale scene | 3,744 | 5,614 | 7,516 | 72 / 36 |
| Development defocus A, moderate | 7,010 | 8,316 | 8,652 | 72 / 42 |
| Development sensor noise, σ10 | 1,593 | 5,274 | 5,174 | 72 / 43 |
| Held sensor noise, σ8 | 1,690 | 5,106 | 5,979 | 71 / 44 |
| Held sensor noise, σ10 | 1,576 | 4,136 | 5,731 | 68 / 45 |
| Held sensor noise, σ12 | 1,460 | 1,501 | 6,903 | 69 / 42 |
| Independent photographic, σ0.7 | 7,025 | 8,177 | 9,753 | 72 / 48 |
| Independent photographic, σ8 | 1,675 | 3,914 | 5,988 | 66 / 48 |
| Independent photographic, σ10 | 1,656 | 3,954 | 5,572 | 67 / 46 |
| Independent photographic, σ12 | 1,375 | 2,993 | 5,118 | 66 / 42 |

In the initial count audit across the identical 92 workloads and four optical holdouts, the enabled detector matched two additional labels on held σ10 and three on held σ8. All other per-workload counts and every NAPA, OpenCV and cuAprilTags pass/fail decision were unchanged. Held σ12 still missed two NAPA positions. On independent σ12, enabling the paths increased recall from 65 to 66 and reduced shared-corner RMSE from 0.746 to 0.154 px compared with NAPA’s 0.279 px. The four independent tapes had zero wrong IDs, wrong rotations and unmatched outputs for either detector. The enabled Spark executable SHA-256 was `302efe4a52e6f3500df2c74abea5871fa8c704f5beaf256535cb14c199151bd3`.

A subsequent audit matched individual frame and label indices across all 96 inputs. It found an equal-count swap on the noisy edge-entry tape: the enabled path gained a detection and lost a 30 px marker on frame `s1-8`. Supplementing ordinary acquisition with a physically verified, padded edge proposal restored that marker. The corrected binary retained **every** disabled-path position. It gained four labels on noisy edge entry, three on held σ8 and two on held σ10, with no changes to reference pass/fail outcomes. The corrected binary SHA-256 was `e0fcb9c16f0b8a2cdd3bfec53a450769db2082f8bba2f3348fa039a85fea2b03`. All 22 Release and ASan/UBSan tests passed, including a second, independently constructed near-edge entry during two adjacent print changes.

The development σ10 input was also replayed in five interleaved one-core processes on Core i9-12900KS and Jetson Orin NX. Every host reported the same 72 project and 43 NAPA positions, retained every NAPA position, and produced zero unmatched observations, wrong IDs or wrong rotations. Shared-corner RMSE was 0.1482 px for the enabled detector and 0.3360 px for NAPA.

| CPU host | Disabled FPS | Enabled FPS | NAPA FPS | Enabled / NAPA |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark core 9 | 1,593 | 5,274 | 5,174 | 1.02× |
| Core i9-12900KS core 12 | 1,308 | 3,710 | 4,805 | 0.77× |
| Jetson Orin NX core 6 | 519 | 1,640 | 1,816 | 0.90× |

The Spark process ranges overlap (5,218–5,281 vs 5,118–5,250 FPS). NAPA was faster on all five i9 and Orin process repetitions. The 22 related Release and ASan/UBSan tests passed on Spark, including first exposure of fifteen 24 px markers after empty frames and two adjacent noisy prints with ID replacement and removal.

### Reproduction

Build the standalone CPU benchmark with OpenCV 4.14.0, `-DCMAKE_BUILD_TYPE=Release`, and `-DARUCO3_APRILTAG_SMALL_BENCHMARK=ON`. Use a Python environment with NAPA 0.6.1, NumPy and Pillow. The fresh inputs were rendered with OpenCV Python 4.13.0 and NumPy 2.5.5. The source cache contains the photographs and expected SHA-256 values listed in the [renderer](../../../apriltag/evaluation/structured_weak_corpus.py).

```sh
PYTHONPATH=apriltag/evaluation python3 - "$source_cache" "$new_output" <<'PY'
from pathlib import Path
import sys
import structured_weak_corpus as render

render.SEEDS["defocus-b"] = 2026120209
render.generate(Path(sys.argv[1]), Path(sys.argv[2]), "defocus-b", offline=True)
PY

taskset -c "$core" python3 apriltag/benchmark/compare_napa_cpu.py "$new_output/low/manifest.json" \
  --native "$sequence" --scorer "$scorer" --search stationary-video --stride 2 \
  --warmup 2 --passes 5 --repeats 3 --napa-min-tag-px 22 --napa-max-detections 64 \
  --out "$new_results"
```

The Spark build used GCC 13.3 with `-mcpu=native`. Orin used `-march=armv8.2-a -mtune=cortex-a78ae` and i9 used `-march=x86-64-v3`. The fresh low manifest SHA-256 is `18ff4d075ff102072fe62cb0398f20b0ecfabffe6b71dfc2f0853ada2510a4c6` and moderate is `76100dd2c98eacdd0f538e6b31c3965620afc0c1c9778cc743aedac31ed7904f`. The DGX Spark executable SHA-256 was `b7e7d881e522edd5f38bb41cc06d2c080fd7d37e35a8f099815e4be8e345feea`.

### Medium-plane ArUco video on smooth 1080p fields

The budgeted tag36h11 ArUco video detector selected the stationary search on three 36-frame, 1920 × 1080 sequences. Each contains four independently rendered lighting and optical-noise conditions, including marker insertion, motion and removal. The two additional sequences use the same renderer with different seeds. Seed 19350917 exposed a corner-localization regression in the initial medium-plane implementation. Seed 78154023 was reserved before the optical fit was developed and scored after the method was selected. The DGX Spark Release build used GCC 13.3, `-mcpu=native` and OpenCV 4.14.0. Each route ran on core 9 in five interleaved processes, with two warm-up and five measured traversals per process. FPS is the median of the five aggregate rates.

| Sequence | ArUco video FPS | NAPA 0.6.1 FPS | Located labels, ArUco / NAPA | Shared corner RMSE, ArUco / NAPA (px) |
| --- | ---: | ---: | ---: | ---: |
| Archived weak-gradient sensor holdout | 8,631 | 7,018 | 48 / 12 | 0.01108 / 0.02046 |
| Sensor seed 19350917 | 8,723 | 7,094 | 48 / 12 | 0.01531 / 0.01796 |
| Reserved sensor seed 78154023 | 8,786 | 7,076 | 48 / 12 | 0.01384 / 0.01622 |

Both detectors had zero unmatched detections, ID errors, rotation errors and stale results. RMSE covers the 12 shared labels on each sequence. Disabling `stationary_field_->medium_smooth_background_` in the same build removed 17 located labels from the archived weak-gradient sequence and one from mixed 1080p. Across the 21 catalog workloads containing medium-plane images, enabling the option preserved all previously matched required labels and produced no additional unmatched detections, wrong IDs or rotations. The optical fit alone reduced corner RMSE across all 48 archived labels from 0.04365 to 0.02964 px. The other 20 medium-input workloads retained their matched-label RMSE and detection counts. These timings cover DGX Spark. The first additional sequence can be reproduced with `apriltag/evaluation/weak_gradient_corpus.py OUTPUT --height 1080 --sensor --seed 19350917`. Its manifest SHA-256 is `e52954ac65362f43afafa732bf5ab601932a829dabbe0bf5984fcb2ed6aa0f82`. The archived manifest SHA-256 is `f73b35af1d68875953a9adbfefdd0d2afe26838378b8cbc0bb854a842aba65ac`. The same command with `--seed 78154023` generates the reserved manifest with SHA-256 `5c6024ef2f181e0f0fd7f97e668a5755fc5b6c871f14ff59bd180e25776799c2`. All three measurements used the project executable SHA-256 `754b962e237714c7ead2c3784ab73654b2a309b588e26e2060ed1a8d5bf54e50`.

### Fine-plane read noise and boundary entry in ArUco video

The DGX Spark comparison used the same core 9, compiler, OpenCV build and five-process protocol as the medium-plane experiment above. The reference run disabled `early_reference_`, `noise_.confirm_quiet_cold_frame_` and `noise_.enhance_edge_changes_` together in the same source revision. The default executable SHA-256 was `85b7c2d754dcb0f99c47aff906cce80e97d9542ee1d22a799707449da6dc2f18`. Shared corner RMSE covers the required labels located by both detectors.

| Sequence | Options disabled FPS | Default FPS | NAPA 0.6.1 FPS | Required labels, default / NAPA | Shared corner RMSE, default / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise σ10 | 2,720 | 6,910 | 5,486 | 72 / 43 of 72 | 0.148 / 0.336 |
| Held noise σ8 | 3,915 | 6,491 | 6,384 | 71 / 44 of 72 | 0.141 / 0.237 |
| Held noise σ10 | 2,391 | 4,963 | 5,954 | 68 / 45 of 72 | 0.169 / 0.309 |
| Noisy boundary entry | 1,498 | 2,338 | 4,634 | 98 / 75 of 105 | 0.262 / 0.492 |

The two detectors produced zero unmatched detections, ID errors, rotation errors and stale outputs on these four sequences. The held σ8 process ranges overlapped at 6,469–6,551 FPS for ArUco video and 6,360–6,485 FPS for NAPA. On held σ12, ArUco video obtained 669 FPS and missed one NAPA-required position. NAPA reached 7,331 FPS.

The same-source audit of 96 workloads found eight additional required boundary-entry labels, retained every previously located label, and introduced zero extra unmatched detections, ID errors or rotation errors. Boundary entry newly passed the NAPA and OpenCV quality criteria. All other quality decisions against NAPA, OpenCV and cuAprilTags were unchanged. Across the 90 boundary-entry labels common to the enabled and disabled builds, corner RMSE changed from 0.314 to 0.324 px.

### Adaptive read-noise guide and native residual contours

The following later run used the same DGX Spark core 9 five-process protocol. Each sequence has 60 predecoded 1280 × 720 frames. The options-disabled comparison set `noise_.adaptive_minimum_residual_` to zero in the same Release build. The default executable SHA-256 was `277a99e1875f1f7d115d835b23cfcdc7a595d4cbd581cd9f0d8907201c1ce143`. FPS is the median aggregate rate. The error columns cover the same required positions in both detectors.

| Sequence | Adaptive guide disabled FPS | Default FPS | NAPA 0.6.1 FPS | Required labels, default / NAPA | Shared corner RMSE, default / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held noise σ8 | 6,685 | 6,708 | 6,555 | 71 / 44 of 72 | 0.141 / 0.237 |
| Held noise σ10 | 5,061 | 6,229 | 6,005 | 72 / 45 of 72 | 0.170 / 0.309 |
| Held noise σ12 | 688 | 10,156 | 7,586 | 72 / 42 of 72 | 0.135 / 0.300 |
| Noisy boundary entry | 2,399 | 2,596 | 4,764 | 104 / 75 of 105 | 0.261 / 0.492 |
| Independent seed 61527833, σ10 | 4,615 | 6,373 | 5,998 | 72 / 46 of 72 | 0.154 / 0.273 |
| Reserved seed 172903461, σ10 | 6,490 | 5,950 | 5,813 | 72 / 46 of 72 | 0.171 / 0.981 |
| Reserved seed 172903461, σ12 | 3,273 | 4,838 | 5,202 | 72 / 45 of 72 | 0.186 / 0.702 |

All rows retained every required position that NAPA located and had zero unmatched detections, ID errors, rotation errors and stale outputs. On independent seed 61527833 at σ12, the default located 71 of 72 and NAPA located 42. NAPA was faster at 5,449 versus 5,060 FPS. The reserved σ10 sample was already faster than NAPA with adaptation disabled. On held σ8, the required positions and corners were identical with the adaptive guide enabled or disabled.

Across the 96 catalog workloads, the default added four required labels on held σ10, two on held σ12 and six at the image boundary compared with the preceding implementation. The comparison retained all previously matched required positions and introduced no unmatched outputs, ID errors or rotation errors. Held σ12 gained the NAPA and OpenCV quality passes. All other reference quality decisions stayed the same. A separate 44-exposure ramp added a fixed 29-level print over 24 exposures with independent σ12 read noise. The previous implementation read its correct ID on exposures 8–43. The adaptive guide with its immutable background check read exposures 7–43, using zero-based numbering. Without that check the running background absorbed the print throughout the ramp.

To reproduce the reserved corpus, use `apriltag/evaluation/structured_weak_corpus.py` with `SEEDS['held'] = 172903461`, `NOISE = {'s8': 8., 's10': 10., 's12': 12.}` and `generate(cache, output, 'held', True)` with the cached source photographs. The σ10 manifest SHA-256 is `6d495b44b442a583bee98362038c29110fdcf6d6e722ca04b54c7caa0a6ff681` and σ12 is `80a5509996c8f30243bf47d71e19e56b0f6264a1b3667edc8e13093a44b26d91`.

### Moderate read noise and tiny-marker controls

A subsequent DGX Spark core 9 run used the same five-process protocol. The paired control disabled only `noise_.moderate_minimum_residual_`. FPS is the median aggregate rate. Shared corner RMSE covers the positions located by both detectors.

| Sequence | Extension disabled FPS | Default FPS | NAPA FPS | Required labels, default / NAPA | Shared RMSE, default / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise σ5.5 | 1,167 | 7,534 | 5,516 | 72 / 45 | 0.135 / 0.234 |
| Independent seed 19489061, σ5.5 | 1,195 | 7,247 | 5,746 | 72 / 44 | 0.073 / 0.094 |
| Independent seed 19489061, σ6.5 | 2,219 | 7,149 | 4,975 | 72 / 47 | 0.095 / 0.224 |
| Held noise σ8 | 6,705 | 7,055 | 6,592 | 72 / 44 | 0.141 / 0.237 |
| Held noise σ10 | 6,281 | 6,262 | 6,219 | 72 / 45 | 0.170 / 0.309 |
| Tiny | 7,310 | 7,263 | 5,970 | 167 / 137 | 0.177 / 1.059 |
| Tiny-more | 6,700 | 6,650 | 5,960 | 165 / 133 | 0.155 / 0.203 |

The extension added seven previously missed required detections on noise σ5.5 and one on held σ8 across all 96 catalog workloads. The paired comparison retained every previously found required detection and introduced zero unmatched detections, ID errors or rotation errors. Noise σ5.5 gained the NAPA and OpenCV quality passes. The held σ10 timing margin over NAPA was 0.7% in this run. A separate held σ12 control reached 10,158 FPS versus 7,660 for NAPA and found 72 versus 42 required labels.

The reserved recordings use the same structured-weak renderer, `SEEDS['held'] = 19489061` and `NOISE = {'s55': 5.5, 's65': 6.5}`. The respective manifest SHA-256 values are `38cb820023f44ffa6d05e4381a74c8d27db882831485311ac342943714faf5a1` and `9ccd6b4cb075ef56cc5ca420f89d33992dcf3a2dfe8d0535653a90ef3530af9c`. The default executable SHA-256 was `303b4bf16bb708aaca0b5d2c9c59ee7e9a9a900de27f007b82094e9c827eff67`.

### Moving high-contrast prints on a fixed background

The next DGX Spark core 9 run used five processes per detector, two warm-ups and five measured passes over 80 predecoded 1280 × 720 frames. The disabled control set `strong_reference_minimum_side_px_` to zero in the same implementation. Each capture has eight clips with independently changing sensor noise, optical blur and moving prints.

| Sequence | Strong reference disabled FPS | Default FPS | NAPA FPS | Required labels, disabled / default / NAPA | Shared corner RMSE, default / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 1,962 | 4,568 | 4,410 | 144 / 148 / 148 | 0.401 / 1.942 |
| Mixed alternate | 1,882 | 4,783 | 4,327 | 146 / 148 / 148 | 0.237 / 3.000 |
| Reserved seed 34096718 | 1,895 | 4,538 | 4,398 | 142 / 148 / 147 | 0.217 / 1.771 |

The default found every required position in all three recordings with zero extra detections, wrong IDs, rotation errors or stale outputs. Across the 96 catalog workloads, only the two mixed rows gained required labels. Both gained all three reference quality passes, and every other reference quality decision was unchanged. On positions found with the strong search both enabled and disabled, project corner RMSE increased from 0.355 to 0.406 px on the original and from 0.101 to 0.238 px on the alternate. Paired control timings in this run were 7,347 / 5,437 FPS (project / NAPA) on noise σ5.5, 7,016 / 6,508 on held σ8, 6,243 / 6,092 on held σ10, 9,883 / 7,474 on held σ12, and 6,412 / 5,912 on tiny-more.

The reserved capture uses the original geometry and optical settings in `apriltag/evaluation/mixed_blur_corpus.py` with random seed 34096718. Its manifest SHA-256 is `c3c5a5b214dead88d03c791b4d22581660f3fa744a6173136e492588a91e757d`. The default executable SHA-256 was `fdb1ee14e4e28f9184fbd7f4994fe444bbda02f2740a0db46a94f9f55af7a834`.

A subsequent integration gave an established textured reference priority and staged the strong search after a confirmed directional empty frame. In a same-source A/B run across all 96 workloads, every required match, unmatched count, ID and rotation result and all reference quality decisions were preserved. On DGX Spark core 9, structure-noise140 reached 7,306 FPS versus NAPA’s 7,220. The original, alternate and reserved mixed sequences reached 4,639 / 4,434, 4,795 / 4,341 and 4,536 / 4,427 FPS respectively (project / NAPA). The executable SHA-256 was `80c56949bdaa661f4a90d8c85b0cc39bc210b25cc52192a6af69fca4717f8d18`.

### Prints entering a noisy image boundary

Three fixed-camera recordings each contain 60 predecoded 1280 × 720 frames. An added print moves through a physical edge while weak and strong interior tags move, disappear and change ID. The same DGX Spark core 9 protocol used five interleaved processes per detector, two warm-ups and five measured passes. The control disabled only `noise_.track_edge_changes_`. FPS is the median aggregate rate.

| Sequence | Edge tracking disabled FPS | Default FPS | NAPA FPS | Required positions, disabled / default / NAPA | Shared corner RMSE, default / NAPA (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Catalog noisy boundary entry | 2,501 | 5,460 | 4,778 | 104 / 105 / 75 of 105 | 0.243 / 0.492 |
| Independent seed 5920403 | 2,443 | 5,370 | 4,778 | 102 / 105 / 76 of 105 | 0.218 / 0.554 |
| Reserved geometry and noise seed 29148137 | 2,590 | 4,762 | 4,758 | 103 / 104 / 72 of 104 | 0.204 / 0.566 |

The default located every required position in all three recordings with zero unmatched detections, ID errors, rotation errors or stale outputs. Its four-FPS margin on the reserved geometry is within the observed process variation. Across the 96 catalog workloads, this option added the missing required label on the catalog boundary case. It retained all previous positions and every reference quality pass. A separate challenge placed an additional whole print beside a clipped one on 12 exposures of the independent recording. The default located 111 of 117 required positions and the preceding maintained detector located 109. Both had zero unmatched, wrong-ID and wrong-rotation outputs.

The catalog generator is `apriltag/evaluation/structured_optics_corpus.py`, partition `edge-sigma10`. The independent capture uses the same source frames and motion, IDs `(72,147,216,309,406,511)` and Gaussian noise seed 5920403. The reserved capture uses IDs `(81,142,220,312,419,527)`, sides `(26,29,45,48,39,58)`, center Y `115 + 66*clip + 5.5*frame`, angle `0.14*(clip-2) + 0.022*frame` and noise seed 29148137. The independent and reserved manifest SHA-256 values are `efa317b15ccc9f75b6b10e9203c6e4eaf4bce0f18ea44179f59ee60e5af1c36c` and `698a80123e31873bef0dd1931316c98a60d75aa6a3dcaf075ecf3c54188484ab`. The default executable SHA-256 was `0862434da91b8b6908903a9e8a16ab846ed6416a37f9bf4562529807cd13e646`.

## Goals

Acquire new and disappearing fixed-camera prints from current-frame pixels while preserving labelled recall and corner accuracy.

## Open questions

Performance and detection latency on long real-camera captures with automatic exposure changes and slow camera vibration remain unmeasured.
