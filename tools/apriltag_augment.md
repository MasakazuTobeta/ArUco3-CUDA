# Square-tag development augmentation

## Purpose

Produce repeatable photometric variants of disclosed development frames without
changing marker IDs, corner coordinates, tracks, or frame order.

## Scope

The manifest supplies a default `dictionary` and an ordered `scenes` array.
It accepts the bundled ArUco and AprilTag dictionary names, including
the short AprilTag names such as `tag36h11` used by corpus generators.
An explicit scene or marker `dictionary` overrides its parent default.
Each scene requires a distinct `name`, image `path`, and `sha256`.
Entries in `markers` and `partial_markers` use a dictionary-valid integer
`id` and eight finite `corners_px` coordinates. Negative scenes may
have empty marker arrays. Corner coordinates may extend beyond a cropped
frame for partially visible tags. Optional dimensions and a decoded
`gray_sha256` are checked against the source raster.

Input images can be Gray8 binary PGM or grayscale 8-bit PNG. PNG decoding
uses Pillow 10.2.0 in the checked environment. The default limit of 64 Mi
pixels is configurable with `--max-pixels`. Relative image paths resolve
against the source manifest directory. Absolute paths are accepted.

## Current state

Run from the repository root:

```sh
python3 tools/apriltag_augment.py path/to/manifest.json build/augmented --seed 42 --variants 3
python3 -m unittest discover -s tools -p test_apriltag_augment.py
```

The destination must be new. The tool validates every source hash and image,
then writes to a temporary sibling directory and publishes the complete output
by renaming it. Failures clean temporary files and leave no partial destination.
The output writes binary Gray8 PGM and updates `sha256` and any
`gray_sha256`. Labels, other metadata, and source files are preserved.
The `augmentation` object records the source manifest hash and ordered
source image hashes. The existing single-family `DICT_APRILTAG_36h11`
output remains compatible with `apriltag/benchmark/run_sequence.py`.

`--exposure` (default 20) selects a per-frame integer offset uniformly in
`[-exposure, exposure]`. Each exposed pixel is clipped to `[0, 255]`.
`--noise` (default 3) adds independent integer noise uniformly in `[-noise, noise]`
and clips again. Both options accept integers in `[0, 255]`; setting both to zero
preserves raster bytes. A Python standard-library `Random` generator is seeded
per frame with the algorithm name, unsigned 64-bit seed, and output frame ordinal.
Record the Python version when reproducing outputs across environments.
`--variants N` takes a positive integer and defaults to one. With multiple
variants, the output contains N copies of the ordered sequence, each with a
fresh random draw per frame and a variant prefix on each scene name. Output
size grows with N. The first sequence uses the same raster draws as the
default. Run each variant separately when evaluating video history.

## Goals

Keep derived data separate from evaluation inputs and retain explicit
provenance. Declared evaluation, test, validation, held-out, and full
partitions are rejected at the manifest or scene level. Use disclosed
development manifests and assign independent sources to the holdout before
augmentation.

## Open questions

Cross-version Python RNG compatibility is not guaranteed. Preserve generated
checksums and the Python version for a frozen experiment. Geometric transforms
and label transformations are outside this tool's scope.
