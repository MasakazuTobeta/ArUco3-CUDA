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

Each changed region uses the ordinary native detector. A payload reread
and a check for unexplained pixel changes decide whether to accept the
regional results or search the full frame. The former outline and
optical-fit settings remain range-checked for configuration compatibility.

## Goals

Preserve arrivals, removals, pose corners and corrected-bit counts while
reducing work in unchanged wide-frame areas.

## Open questions

Frame equality is deliberately exact. Distributed sensor noise or camera
motion can prevent use of the reference.
