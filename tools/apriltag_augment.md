# AprilTag development augmentation

## Purpose

Produce repeatable photometric variants of disclosed development frames without
changing marker IDs, corner coordinates, tracks, or frame order.

## Scope

The standard benchmark manifest uses `dictionary: DICT_APRILTAG_36h11` and an
ordered `scenes` array. Each scene requires a distinct `name`, image `path`, and
`sha256`. Optional `markers` use integer `id` and eight finite `corners_px`
coordinates. An optional `gray_sha256` is validated against the decoded Gray8 pixels and
updated after augmentation. Other metadata is copied. Gray8 binary PGM images are required;
images default to a 64 Mi pixel limit, configurable with --max-pixels. Relative image paths resolve against the
source manifest directory; absolute paths are accepted.

## Current state

Run from the repository root:

```sh
python3 tools/apriltag_augment.py path/to/manifest.json build/augmented --seed 42
python3 -m unittest discover -s tools -p test_apriltag_augment.py
```

The destination must be new. The tool validates every source hash and image,
then writes to a temporary sibling directory and publishes the complete output
by renaming it. Failures clean temporary files and leave no partial destination.
Original images and manifests are never modified. Output `manifest.json` works
with `apriltag/benchmark/run_sequence.py` and contains ordered source image hashes
and the source manifest hash under `augmentation`.

`--exposure` (default 20) selects a per-frame integer offset uniformly in
`[-exposure, exposure]`. Each exposed pixel is clipped to `[0, 255]`.
`--noise` (default 3) adds independent integer noise uniformly in `[-noise, noise]`
and clips again. Both options accept integers in `[0, 255]`; setting both to zero
preserves raster bytes. A Python standard-library `Random` generator is seeded
per frame with the algorithm name, unsigned 64-bit seed, and frame ordinal.
Record the Python version when reproducing outputs across environments. This
utility is original implementation code using only the Python standard library.

## Goals

Keep derived data separate from evaluation inputs and retain explicit provenance.
Only choose disclosed development manifests. This tool does not decide whether
an input is development or holdout data. Synthetic augmentation does not replace
independent target accuracy or timing validation.

## Open questions

Cross-version Python RNG compatibility is not guaranteed. Preserve generated
checksums and the Python version for a frozen experiment. Geometric transforms
and label transformations are outside this tool's scope.
