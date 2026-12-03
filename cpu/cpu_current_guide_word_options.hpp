// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace aruco3cuda::cpu {
/// Native source verification for a word already decoded exactly in the current guide.
/// Ownership: stores its settings by value.
/// Synchronization: plain host values.
/// Example input: default native edge settings.
/// Example output: a maximum search radius of six pixels.
struct CpuCurrentGuideWordOptions {
    int maximum_edge_radius_px_ = 6;
    float maximum_corner_shift_px_ = 8.F;
    int minimum_payload_contrast_ = 48;
    int minimum_edge_contrast_ = 18;
    float near_edge_sample_px_ = 1.5F;
    float minimum_sharp_edge_fraction_ = .60F;
    int required_samples_per_edge_ = 4;
};
}  // namespace aruco3cuda::cpu
