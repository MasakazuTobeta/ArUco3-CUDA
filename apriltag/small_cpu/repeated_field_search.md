# Repeated print detection

## Purpose

Recover multiple copies of a tag36h11 word in a row or column, including prints viewed at a shallow angle.

## Scope

The ordered CPU detector uses this search on textured frames. Clear `VideoConfig::repeated_field_` to disable it.

## Current state

The scout averages each 2×2 source block and extracts dark components. It samples the 64 cell centres of each proposed print in the source image, estimates a local black/white threshold, and checks the border and dictionary. Two or more spatially separated seeds with the same ID define the search band. A majority of small matching seeds can define the band even when the scout also reads an isolated ID. Without a dominant band, verified mixed IDs supplement ordinary discovery.

Compact seeds trigger a dense band search. Larger prints use two-row outlines and additional oblique proposals. The reader fits four visible edges in the source image, with a verified grid fit when the rim is ambiguous. It searches the neighborhood of foreshortened prints at full resolution for narrow adjacent copies. Small fields also search bounded native crops beyond the band and in changed regions after reliable registration. The brighter threshold requires partial rim contrast on two sides. A tiny print can retry the same oriented word at nearby subpixel positions. A narrower rim fit must decode the dominant ID without corrections. An independently found ID outside the repeated group must verify with zero corrected bits.

Crop results are reused only when the complete padded native ROI is byte-identical to the previous frame. This includes negative crop results. The bounded cache belongs to one detector and clears on reset or dimension changes. Clear `VideoConfig::repeated_field_->native_crops_` to keep the band search without native crops. Set its `maximum_cached_crops_` to zero to re-evaluate every crop.

## Goals

Preserve individual locations, orientations and correction counts when several prints share an ID. Share proposal and rim workspaces with the project's ArUco implementation.

## Open questions

The false-positive rate on photographs with incomplete annotations is unmeasured.
