# Current-frame camera print acquisition

## Purpose

Recover small and partly shadowed tag36h11 prints in ordered footage with changing views.

## Scope

The CPU video detector admits textured Gray8 frames within the configured area range. Sustained failure to match the preceding view can make camera acquisition the primary search. Before then, its observations supplement ordinary discovery. A dense result or an empty camera search leaves discovery to the ordinary detector. Clear `VideoConfig::camera_prints_` to use ordinary discovery for every input.

## Current state

The camera search selects between three exposure masks and a native-column mask with local thresholds. It searches short row bands and small component boxes for additional prints. A darker pass checks rows when a verified print has an edge no longer than 12 px by default (1.5 px per cell). The same source pixels supply all 36 payload bits. The decoder emits a canonical corner order and the verified correction count. An isolated oblique print can use a wider rim fit if the new corners retain the current word and orientation. A supplemental rim replaces matching ordinary corners only when it has no more bit corrections and better support from the native internal grid edges.

The two CPU video APIs share the mask, component, trace and rim stages. Each API owns its own acquisition state and result format.

## Goals

Capture entrants between full searches and keep distant-print work bounded. Preserve the correct ID, orientation and corner order through cuts, translation and resolution changes.

## Open questions

Independent footage with simultaneous optical blur and rapid exposure changes would extend the validation beyond the current camera sets.
