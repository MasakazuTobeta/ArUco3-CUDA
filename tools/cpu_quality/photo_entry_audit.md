# Photographic ArUco entry audit

## Purpose

Measure first appearance, translation and removal with the same photographic
pixels for OpenCV, the project single-image detector and ordered video.

## Scope

The audit uses the 16 prepared photographs in the
[real-background manifest](../../cpu/experiments/real_background_manifest.json)
in manifest order. It decodes Gray8 and resizes to 960 × 540 with
`INTER_AREA`. Each of 18 ArUco dictionaries runs six placements per photo,
using both a strong and a weak contrast. Each four-frame sequence starts with
an empty patch, inserts a warped and blurred marker, translates it, and removes
it. The default set uses sides of 48, 84 and 144 px, contrast of 140 or 16–36
gray levels and a horizontal translation of 4 px. The `--diagonal` set changes
the IDs, placements, perspective and blur. It uses sides of 56, 96 and 132 px,
contrast of 125 or 14–39, and translation of (6.25, 2.5) px. Video history
resets between sequences. A match requires the rendered ID and four ordered
corners, each within 12% of the rendered side.

## Current state

Both sets contain 3,456 labeled positions each. On DGX Spark the ordered
detector retained every position matched by the previous release, OpenCV
4.14.0 or the project single-image detector. It produced zero unmatched
detections over 13,824 frames.

| Translation | OpenCV / single image | Previous ordered | Current ordered | Corner RMSE, OpenCV / single image → current ordered (px) |
| --- | ---: | ---: | ---: | ---: |
| Horizontal | 1,117 | 3,253 | **3,397** | 1.074 → 0.330 |
| Diagonal | 2,059 | 3,177 | **3,442** | 1.156 → 0.122 |

Corner RMSE uses the positions shared by both single-image routes and current
ordered video. The single-image routes agreed on every observation, including
four unmatched detections in the diagonal set. The photographs have no
independent annotations for incidental markers. [Corpus provenance](../../cpu/experiments/real_background.md)

```sh
python3 cpu/experiments/fetch_real_background.py
python3 cpu/experiments/fetch_real_background.py --verify-only
cmake -S cpu/standalone -B build/photo-entry -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4 -DARUCO3CUDA_BUILD_TESTS=OFF
cmake --build build/photo-entry --target aruco3cuda_cpu_photo_entry_audit
build/photo-entry/cpu/aruco3cuda_cpu_photo_entry_audit \
  cpu/experiments/real_background_manifest.json data/cpu-real-background
```

`--observations` adds one row per dictionary, zero-based photo, condition and
frame. Each route reports its matched count, unmatched count and mean squared
corner error in px², in OpenCV, single-image, ordered-video order. Summaries
report RMSE on positions matched by all three routes.

## Goals

Retain each position independently confirmed by OpenCV or the single-image
detector and avoid additional outputs. The executable exits unsuccessfully if
ordered video fails either check.

## Open questions

Recorded tag entry under changing illumination would extend this rendered
holdout beyond a static background and controlled translations.
