# Returning camera views for tag36h11

## Purpose

Use recurring camera views to localize native AprilTag acquisition on ordered Gray8 frames.

## Scope

The shared [view guard](../../cpu/cpu_returning_view_guard.md) uses quarter-scale guides within its configured area limits. Both source dimensions must be divisible by four. The detector retains at most four views. An image-size change or reset clears history. In a continuous view, a verified stationary reference takes precedence and retires returning-view state. Disengage `VideoConfig::returning_views_` to use ordinary acquisition.

## Current state

The [shared guide](../../cpu/cpu_returning_view_search.md) proposes windows. AprilTag reads the windows with its native component detector. Each current-frame decode supplies an ID, canonical corners and the number of corrected bits. The guide can verify a word in a filtered crop from the same frame when the raw image is noisy.

A recurring view may also supply change regions against its first ordinary reference.
The detector bounds differences at quarter resolution. If the guide threshold
exceeds the native threshold, each padded crop already contains a 4×4 block
whose luminance change proves that the native threshold was exceeded. The
detector keeps only the guide for this check. Other threshold combinations
retain a native reference for the crop comparison. The ordinary native detector
reads the crop from current pixels and requires an exact dictionary match.

The detector can finish this search from an empty reference if current decoded tags explain all significant change regions. A nonempty reference, dispersed change or unresolved region leaves ordinary search in charge. Repeated guide declines pause guide acquisition on that view for a configurable number of visits.

## Goals

Find arrivals and replacements at the same physical locations on repeated views. Return no detections from a removed print. Reduce one-core detector-call time on recurring cuts.

## Open questions

The guide admits one range of input sizes. Coverage on other source resolutions and optics needs separate validation.
