# Prepared threshold masks

## Purpose

Remove the scanner normalization pass only when a trusted producer has completely
written a current 0/255 mask into that scanner's own padded center. The trusted producer avoids repeating the generic normalization pass.

## Scope

`CpuOptions::prepared_threshold_masks_` defaults to false. Eligibility requires the
ordinary non-ArUco3, multiwindow, filtered-contour route, with compact/component,
source decode, candidate-box, frame-edge, local-component, exposure and coarse
searches disabled. Threshold arithmetic, candidate/decode rules and configurations
are unchanged. The original `ThresholdWorkspace::apply` is byte-identical.

## Current state

Each detector owns independent `PreparedContourWorkspace` objects. The threshold
adapter references those windows, options/configuration and the detector's binary
header vector; those members outlive the adapter. The generic `ContourWorkspace`
API always normalizes arbitrary nonzero masks into owned, isolated pixels.

| Transition | Requirement and result |
| --- | --- |
| Invalidate | Revoke ready/writable states and advance generation, without reading pixels. |
| Prepare | Validate size, own a zero guard, expose only the strided center, return opaque owner/generation capability. Old center pixels are not read. |
| Write | Original synchronous threshold helper overwrites every center pixel. All row workers join before it returns. |
| Publish | After successful complete production, verify actual output headers still match all prepared centers. Publish each matching token. A transaction rolls all tokens/aliases back on failure. |
| Consume | Metadata is checked before even the run-density sample; no foreign/stale input is read. Prepared wrapper supplies the explicit token once. Scanner invalidates before validation/scanning, including every error. |
| Generic or packed entry | Invalidate older readiness; generic binary input is always normalized, and packed input keeps its original expansion behavior. |
| Frame/configuration exit | RAII guard revokes tokens, detaches borrowed binary headers, and retains scanner owners. Public initialize invalidates before any configuration attempt. |

Pointer equality alone never establishes readiness. Tokens identify the scanner and
its current generation; a writable state may be published only once, and a published
state may be scanned only once. Callers must never write after publication. Pixel
values are guaranteed by the original producer, not by another whole-plane scan.

If OpenCV unexpectedly replaces a destination header, no prepared token is published;
ordinary normalization processes the actual output instead. Normal shape/type-matched
ROI headers retain their padded stride, including tested OpenCV fallback paths.

Gray metadata is snapshotted before output alias detachment. A scanner allocation
that overlaps borrowed Gray is detached and retained until frame completion. Generic
scanner input that aliases an old center similarly retains the old owner while a new
center is allocated, preserving borrowed pixels. Default original threshold helpers
and their documented input/output alias handling remain unchanged.

A small `Impl::detect_guarded` surrounds the unchanged large detect/detect_pass bodies.
Prior-cache hits also pass through it, so bypassing threshold/trace cannot leave a
published capability. Public and friend detector entry points converge there.
Moves explicitly revoke prepared-wrapper publication. Each concurrent threshold
window uses a distinct owner; no overlapping stripe tracer writes were introduced.

## Goals

- Keep threshold pixels, ordered candidates and detections identical to the generic route.
- Preserve borrowed inputs, independent zero guards and current-frame ownership.
- Exercise readiness misuse, aliases, moves, failure recovery and OpenCV threads 1/2/4
  in the maintained CPU regression suite.

## Open questions

Eligibility is intentionally limited. Other search routes retain generic normalization;
expanding eligibility requires separate ownership and compatibility validation.
