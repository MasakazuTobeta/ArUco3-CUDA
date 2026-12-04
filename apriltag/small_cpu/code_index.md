# Native tag36h11 word index

## Purpose

Remove dictionary index construction from the first CPU detection.

## Scope

The private native reader uses the index for Hamming radii zero through five.

## Current state

The dictionary and index share one generated list of codewords. A C++17 constant expression builds a 232,302-byte read-only table in the video library. Each of the three 12-bit partitions lists exact matches first, followed by the buckets one bit away. A full 36-bit Hamming comparison verifies each candidate. [First-call measurements](../../docs/measurements/2026-12-05-apriltag-first-call/README.md)

## Goals

Preserve the dictionary order for IDs and rotations, and keep the lookup free of allocations.

## Open questions

Smaller tables trade read-only storage for additional bucket lookups.
