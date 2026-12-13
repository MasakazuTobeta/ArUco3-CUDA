# Returning camera views

## Purpose

Use verified changes of camera view to admit a current-frame marker search on ordered Gray8 video.

## Scope

The optional tag36h11 search uses quarter-scale guides. Source dimensions must be divisible by four. The guide short side must be 32–1024 pixels, and the source area must fit the configured limits. Set `CpuTag36h11VideoOptions::returning_views_` to enable it. The benchmark selector is `aruco-video-returning-views`. Each detector instance owns its view history.

## Current state

The guard compares sixteen 4 × 4 luma patches with up to four recent views. A match must satisfy both the distance and the separation from the runner-up. Repeated strong changes returning to distinct views within twelve frames can qualify the sequence. Two recent views must also have independently verified oriented payloads. Revisiting three views can briefly admit a first-time view to an additional current-frame entrant check. The detection of a small print on an ordinary frame keeps the ordinary search active for subsequent frames. The [guard options](cpu_returning_view_guard.hpp) expose the evidence thresholds and durations.

With one certified view, at least three strong returns and four recent returns,
the guard can check a frame before admitting the full returning-view route.
The current-frame reader can accept a verified empty frame. If it finds a
print, ordinary acquisition supplies the positions and corner fits. A separate
position is added only after its current native payload verifies. This check
does not update the stored acquisition guide. The next view and any reset
start with fresh candidate results. Set `guard_.check_early_arrivals_` to false
to require the usual admission criteria.

During a recently verified run of alternating views, the guard also records an 8 × 6 grid of patch means. An ambiguous primary match can use this distributed witness when the current grid has at least 24 levels of contrast between its sixth-lowest and sixth-highest samples. At least 40 of its 48 values must agree within eight levels. The clipped sum of differences must be at most 240 and the separation from another qualifying view at least 48. Low-texture views or a recent small detection use the primary decision. Set `use_distributed_witness_` to false to disable this second measurement.

Each reused slot receives a new generation. The acquisition stage can use an earlier guide from that generation to nominate a changed region. It verifies the printed word from current pixels. Search limits and ambiguous first-view evidence send the frame through the ordinary detector. On a successful handoff, the ordinary tracker drops its previous motion and pose histories. A reset, image geometry change, or failed detection invalidates the relevant state.

The integrated early check retained all 928 detections and their exact corners
on 1,680 independent planted frames after alternating views, and added two
verified tags. On a separate gradual-arrival sequence, the returning-view
detector confirmed all 36 final arrivals and all 36 replacements.

## Goals

Retain first arrivals, replacements and removals while reducing detection time on interleaved camera cuts. Qualify changes against paired video measurements and the separate changing-background fixtures. [Three-host camera-cut results](../docs/measurements/2026-12-02-aruco-napa/streamed-guide-hosts.md)

## Open questions

The coverage of new entrances on other resolutions and other noise distributions remains to be measured.
