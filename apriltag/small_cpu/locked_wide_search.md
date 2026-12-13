# Locked wide-frame search

## Purpose

Find newly appearing tags in small, independent regions of a wide
fixed-camera scene without scanning unchanged texture again.

## Scope

The ordered CPU detector can use a fully searched empty frame. Clear
`VideoConfig::locked_wide_` to disable this search. It does not modify the
cold or explicitly configured stationary routes.

## Current state

The reader compares native source pixels against the stored empty
frame and merges touched tiles into bounded padded regions. It searches
each region in the current image. An unread region or unexplained
changes outside verified prints return control to the ordinary detector. A cut, size
change, reset, or reference age limit discards the empty frame.

Each changed region uses the ordinary native detector. If it finds no tag,
the reader reruns the detector at twice the crop resolution. It can also
refit a verified small tag on a larger sampling grid when the result
strengthens the signed transitions between cells. Limit the RMS corner motion
to one module so a locally biased corner can move within the joint budget.
A payload reread at the original resolution checks the oriented word.
After a successful locked-frame search, a small verified tag can receive
a final corner update from its projected cell coverage, measured blur in
each image axis, and local illumination. Publish the update only when it
reduces the pixel residual and preserves the oriented word within its
existing bit-correction budget. Unexplained pixel changes trigger
full-frame search. The outline area and optical
hypothesis limits remain range-checked for configuration compatibility.

## Goals

Preserve arrivals, removals, pose corners and corrected-bit counts while
reducing work in unchanged wide-frame areas.

## Open questions

Frame equality is deliberately exact. Distributed sensor noise or camera
motion can prevent use of the reference.
