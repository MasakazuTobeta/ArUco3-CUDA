// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace aruco3cuda {

/// Acceptance thresholds for integer translation estimated from Gray8 frames.
/// Ownership: stores thresholds by value.
/// Synchronization: modifying this value does not submit CUDA work.
/// Example input: default settings with a maximum residual of 8 Gray8 levels.
/// Example output: the detector accepts only translations within that residual limit.
struct VideoMotionConfidence {
    /// Minimum reduction from zero-motion mean absolute error in Gray8 levels (0–255).
    float min_improvement_levels_ = 2.0F;
    /// Minimum fraction of zero-motion error that must be removed (0–1).
    float min_relative_improvement_ = 0.25F;
    /// Maximum mean absolute error after alignment in Gray8 levels (0–255).
    float max_residual_levels_ = 12.0F;
    /// Minimum mean error gap to the best competing displacement in Gray8 levels (0–255).
    float min_separation_levels_ = 0.5F;

    /// Check that each confidence threshold is finite and in range.
    /// @return True if all four thresholds are valid.
    /// Ownership: retains no data.
    /// Synchronization: host only, with no synchronization point.
    /// Example input: the default settings. Example output: true.
    bool valid() const noexcept {
        return this->min_improvement_levels_ >= 0 && this->min_improvement_levels_ <= 255 &&
               this->min_relative_improvement_ >= 0 && this->min_relative_improvement_ <= 1 &&
               this->max_residual_levels_ >= 0 && this->max_residual_levels_ <= 255 &&
               this->min_separation_levels_ >= 0 && this->min_separation_levels_ <= 255;
    }
};

}  // namespace aruco3cuda
