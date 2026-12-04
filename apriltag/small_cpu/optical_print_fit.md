# Optical print fit

## Purpose

Refine the corners of an already decoded small print whose short side is
foreshortened. The fit never supplies a payload by itself.

## Scope

The locked wide-frame reader uses this fit on a bounded number of
current-frame hypotheses when ordinary crop decoding declines.

## Current state

The oriented payload supplies the positions and signs of the cell
edges. Pixel-area integration and a separable blur model predict native
intensity. The fit adjusts a small projective displacement and blur
while fitting brightness, contrast and luma gradients separately.
The fit accepts corners when the normalized residual falls below 0.12
and improves on the starting estimate. The caller rechecks the word
and records its current corrected-bit count.

## Goals

Preserve corners on narrow, perspective-distorted prints during
local detection.

## Open questions

The fit does not currently model strong asymmetric motion blur.
