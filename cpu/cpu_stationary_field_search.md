# Stationary tag36h11 field search

## Purpose

Recover current tags in low-contrast, fixed-camera views while bounding repeated full-frame acquisition.

## Scope

The tuned tag36h11 video detector uses this companion on its fine search plane and on medium- and large-plane frames with a smooth surround. `large_smooth_background_` controls the large-plane selection independently. Set `medium_smooth_background_ = false` to disable the medium-plane selection. Callers can disable the entire companion with `stationary_field_.reset()`, or disable the textured and read-noise paths independently through `regional_texture_search_` and `noise_.enabled_`.

## Current state

On the medium plane, the central 80% of sampled luminances must fit the configured background range. The proportion of sampled three-pixel steps reaching `medium_edge_difference_` must stay at or below `medium_maximum_edges_per_mille_`. These checks run on the current frame before the board and boundary searches. A failed native verification falls through to ordinary acquisition. On a cold smooth field, the native contrast bound and sparse faint-print search can confirm the absence of a decodable border. The more permissive cold bound, one gray level below the minimum decode contrast, also requires an empty native acquisition. Leaving the selected field discards its history.

For large prints on the medium plane, a five-pixel integral measures the fractional position of each current native transition. Three samples on each side establish local dark and light levels. Nonuniform plateaus are excluded. At least one third of the accepted samples must exhibit an optical transition wider than the central two-pixel difference. A projective fit weights the continuous outer rails and discounts short segments with little change in pixel phase. The fitted corners must verify the same oriented payload. `medium_refine_minimum_side_px_` sets the minimum length of all four sides and zero selects the ordinary fit.

The textured path records one four-pixel horizontal mean per 8×8 source cell on a previously searched empty frame. On subsequent frames it compares samples at the same positions, recomputes the ordinary quarter-resolution masks inside the padded change bounds and decodes candidates from source pixels. Ambiguous interior changes request ordinary acquisition. A small change touching an image edge receives a local faint search. The `StationaryPrintConfig` edge padding, maximum crop fraction and periodic acquisition limit bound this work.

For noisy fields, the guide averages four evenly spaced rows of each 8×8 cell by default. A candidate empty background requires a quiet local residual and an unsuccessful read-noise search. Ordinary detection can revoke that background on the same frame. A median filter suppresses isolated changes between independent exposures. Each remaining group receives a bounded native crop. Previously seen locations supply candidate geometry only. The detector decodes, fits and verifies the current pixels. If ordinary noisy acquisition cannot decode a crop, a locally amplified background difference can propose additional locations. The current filtered native image must verify the proposed code and refined grid.

A sparse grid of native Laplacian samples measures read noise in all four quadrants. When the spatial mean exceeds `noise_.adaptive_minimum_residual_` and every quadrant meets its floor, the guide averages all 64 pixels per cell. After the current prints explain every foreground change, the detector averages its background model only outside the dilated changes. A quiet exposure renews the short reference lifetime. The absolute limit `maximum_adaptive_reference_age_` still requires fresh acquisition. An immutable copy of the initial guide detects localized darkening in 32-pixel cells. It restores the affected part of the original background before the current-frame search, so successive subthreshold changes can reveal a fading-in print. A zero minimum residual disables adaptation.

For a remaining uncertain crop, the detector thresholds its darkening relative to the expanded background, fits quadrilateral contours on the current filtered pixels, and checks the oriented word again at a finer native filter scale. `adaptive_minimum_print_side_px_` bounds the contour search. A valid darkening pattern on its own cannot produce an ID.

When paper covers a textured background, it can brighten some pixels and darken others. With a positive `bright_surround_margin_ratio_`, a regional reference can propose both the outline of this change and an inset print. A noisy field first tries the ordinary regional fit. A quiet field tries the paper outline, the native regional fit, and the frame-edge fit before attempting a second segmentation. If the outline gives an inaccurate seed, the paper bounds a second segmentation against the current mean brightness. The current native image must confirm its four rails and code. The surrounding changes must match the observed paper or, at its soft boundary, a mixture of paper and the stored background. Remaining ink still requests ordinary acquisition.

On a confirmed smooth or textured background, `regional_texture_search_` allows a narrow unexplained component touching the image boundary to trigger a new native search in its padded window. This preserves the verified prints in other regions of the current frame when a partially visible print reaches the border. Each window must fit `maximum_edge_search_fraction_`. Interior components, too many windows, or excess isolated sensor changes return the frame to ordinary acquisition.

On the fine plane, `early_reference_` lets an established smooth or noisy reference verify the current frame before the sparse-ink and photometric searches. An ambiguous change continues through ordinary acquisition on the same frame. A previously unseen noisy field can finish early only after native spatial noise checks and independent eighth- and quarter-resolution residual checks. With `noise_.confirm_quiet_cold_frame_` enabled, isolated residuals up to `maximum_cold_witnesses_` receive a bounded native search. An unexplained residual requests ordinary acquisition.

For moderate read noise, the detector first checks whether at least two separated neighborhoods have a relatively uniform surround, then measures native high-pass residuals across the field. `noise_.moderate_surround_range_` limits the local luma range and `noise_.moderate_minimum_residual_` sets the residual threshold. Setting the latter to zero disables this extension. Its guide samples four rows per eight-row cell. Large changes in individual cells still request native verification when the median filter would erase a small entering print.

With `noise_.enhance_edge_changes_` enabled, small change groups at a physical image boundary also receive a locally contrast-amplified proposal. Its maximum dimensions and area are configurable in guide cells. The same oriented ID must decode in both the original and mildly filtered native crop, including one exact payload. Confirmed locations supplement ordinary acquisition when other groups remain unexplained.

With `noise_.track_edge_changes_` enabled, a current darkening can recenter a previously decoded boundary print or propose a new contour on the native crop. Both native views must verify the oriented word. A clipped group may finish locally when two separated dark runs cross the physical image boundary and every quarter-resolution ink response lies inside a single boundary-connected contour’s convex hull. An interior response between disconnected clipped sections still requests acquisition. Once a clipped change or an edge ID confirms a boundary sequence, its guide can sample four rows of each 8×8 cell. On an ambiguous edge, ordinary acquisition also receives the prints verified in independent regions of this frame. `edge_darkening_levels_` and `edge_minimum_run_px_` bound the crossing test, and `edge_minimum_print_side_px_` and `edge_maximum_tracked_side_px_` bound native proposals and prior geometry.

An ambiguous crop touching the image boundary also receives a contour proposal from a replicate-padded view. Only whole quads inside the physical crop qualify, and the visible-exterior verifier requires an exact current payload. These proposals supplement ordinary acquisition on that frame so the next frame retains its ordinary tracking history.

The read-noise path rejects oversized changes, expires the empty reference, and requests ordinary acquisition for unexplained groups. Successful stationary verification avoids redundant dense-field acquisition on that frame. An active dense-board track still runs first. The regression tests cover insertion of a 15-marker board after empty frames, two neighboring prints, ID replacement, removal and a scene cut. The [measurement record](../docs/measurements/2026-12-02-stationary-apriltag/README.md) includes independent noise seeds and NAPA comparisons.

A smooth field below the faint-guide resolution can retain a 16×16 luma signature after ordinary acquisition confirms an empty frame. While this signature stays stable, the family detector searches each current frame, including single-frame insertions. A scene cut invalidates the reference. `compact_reference_maximum_pixels_` bounds this route and `compact_refit_maximum_side_px_` bounds native area refinement of small prints.

With `early_textured_reference_`, fine-plane acquisition can retain a quarter-resolution textured reference. All current-frame search and supplement results must be empty before capture. On the next frame the detector reads current pixels in changed regions and checks for unexplained changes. A cut, expiry, or ambiguous region returns the frame to ordinary acquisition. The reference uses the existing faint guide's minimum resolution and textured-tile criterion.

On the fine plane above the compact-image budget, a fully searched empty frame with distributed read noise can also seed strong-print acquisition. A sampled native darkening requests a search of the current change regions. Each region must be accounted for by oriented current-frame decodes, with at least one print meeting `strong_reference_minimum_side_px_` and all meeting `strong_reference_minimum_contrast_`. Overlapping padded regions check each connected change separately. A small isolated change in an otherwise empty guide returns to ordinary detection. Setting the minimum side to zero disables this route. The existing noise guide can supply the empty reference when the first strong entrant appears. A confirmed directional empty frame can also seed the search. When an established textured reference is available, it handles the next change first.

A softly lit surface with narrow strokes can establish an empty reference through the directional-field search. A sparse survey checks the lighting gradient. On the quarter-resolution guide, each 8×8 tile counts horizontal and vertical changes. A tile with substantial support in both directions requests ordinary acquisition. Native two-pixel steps and corners then guard against small prints below guide resolution. The full-frame faint reader must also return empty. The reference expires at the ordinary search interval. A new, independently checked empty image starts a new interval only if its sampled 4×4 means change across a sufficient fraction of the view. The bounds are in `CpuDirectionalFieldOptions`.

In AVX2 builds the stationary region search and full quarter-resolution
guide share the same central 2×2 averaging operation on each 4×4 block.
The directional stroke test accumulates quiet steps across four adjacent
8×8 tiles, then applies the existing integer thresholds to each tile separately.
Partial tiles retain the replicated image border. The [stationary-field tests](../test/cpu/test_cpu_stationary_field.cpp) cover threshold ties and strided inputs.

On AVX2 the read-noise guide sums eight neighboring pixels per row with the
unsigned sum-of-absolute-differences instruction against zero. It accumulates
the selected four or eight rows, then rounds the cell average once. A scalar
tail covers any remaining columns. On Core i9 CPU 8, 13 pairs of full camera-cut
replays measured 4,555 to 4,701 FPS, with identical IDs and ordered corners
in all 286 detections. A separate ASan/UBSan comparison against scalar sums
matched 1,091,328 guide cells and all output borders on strided input.

In AVX2/FMA builds, eight independent faint-edge scanlines can share one search.
Each scanline keeps its first maximum and contributes to the fit in the original
order. Border samples and pitches outside the gather range use the scalar search.

## Goals

Keep newly visible tags and ordered current-frame corners while reducing acquisition cost across CPU architectures.

## Open questions

High read noise and very weak payload contrast can still defeat full and regional acquisition. Performance on long hardware-camera clips with correlated gain noise remains unmeasured.
