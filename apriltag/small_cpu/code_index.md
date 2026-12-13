# Native tag36h11 word index

## Purpose

Keep dictionary index construction out of CPU detector startup and detection.

## Scope

The native reader supports Hamming radii zero through five. The border reader also handles erasures when a print extends beyond the image.

## Current state

The shared CPU square-tag reader samples the border and payload cells. The tag36h11
index supplies the family-specific ID and rotation, including when the border reader
reports clipped cells. [Shared sampler](../../cpu/square_tag_decode.hpp)

Both indexes and the dictionary share one generated list of codewords. A C++17 constant expression builds a 232,302-byte read-only table in the video library. Each of the three 12-bit partitions lists exact matches first, followed by the buckets one bit away. A full 36-bit Hamming comparison verifies each candidate.

The border reader shares a second read-only table (28,956 bytes) across all detector instances. Six 6-bit partitions list exact matches in dictionary order. The reader searches fully observed partitions when enough survive erasure, and scans the dictionary otherwise.

## Goals

Preserve the dictionary order for IDs and rotations, and keep the lookup free of allocations.

## Open questions

Smaller tables trade read-only storage for additional bucket lookups.
