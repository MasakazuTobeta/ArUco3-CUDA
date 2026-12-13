// SPDX-License-Identifier: Apache-2.0
#include "small_tag_refinement.hpp"

#include "geometry.hpp"
#include "grid_alignment.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kMinimumRingMatches = 25;
constexpr float kMinimumContrast = 7.5F;

bool within_refinement_size(const Quad& quad, const SmallTagRefinementConfig& config) {
    float shortest = std::numeric_limits<float>::infinity(), longest = 0;
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const float side = length(quad[(i + 1) % quad.size()] - quad[i]);
        shortest = std::min(shortest, side);
        longest = std::max(longest, side);
    }
    return shortest >= config.minimum_side_px_ && longest <= config.maximum_side_px_;
}

bool verify_native_refinement(const cv::Mat& gray, const Detection& seed, const Quad& fitted,
                              float maximum_move, float maximum_residual) {
    for (std::size_t i = 0; i < fitted.size(); ++i)
        if (length(fitted[i] - seed.corners_px_[i]) > maximum_move)
            return false;
    return accepts_grid_border_residual(gray, fitted, kMinimumContrast, maximum_residual) &&
           verify_payload<true>(gray, fitted, seed.id_, kMinimumRingMatches, kMinimumContrast, 0);
}

void refine_observation(const cv::Mat& gray, Detection& tag, float maximum_residual) {
    const auto read = decode<true>(gray, tag.corners_px_, kMinimumRingMatches, kMinimumContrast, 0);
    const bool exact = read.id == tag.id_ && read.rotation == 0 && tag.corrected_bits_ == 0;
    const bool retry = read.id < 0 && tag.corrected_bits_ != 0;
    if (!exact && !retry)
        return;
    auto fitted = tag.corners_px_;
    if (refine_quad(gray, fitted, false, 2) &&
        verify_native_refinement(gray, tag, fitted, exact ? 1.05F : 3.5F, maximum_residual)) {
        tag.corners_px_ = fitted;
        tag.corrected_bits_ = 0;
    }
}

}  // namespace

void refine_small_tag_corners(const cv::Mat& gray, std::vector<Detection>& tags,
                              const SmallTagRefinementConfig& config) {
    if (!config.enabled_ || gray.total() < config.minimum_frame_pixels_)
        return;
    for (auto& tag : tags)
        if (within_refinement_size(tag.corners_px_, config))
            refine_observation(gray, tag, config.maximum_relative_residual_);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
