// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Fits tag edges to weighted and robustly filtered samples.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#if defined(__CUDACC__)
#define ARUCO3_SQUARE_EDGE_HD __host__ __device__
#else
#define ARUCO3_SQUARE_EDGE_HD
#endif

namespace aruco3cuda::square_tag {

struct EdgeSample {
    float position_;   // Fraction of the original edge length.
    float offset_px_;  // Signed displacement along the edge normal.
    float strength_;
};

struct EdgeFit {
    float offset_px_;
    float slope_px_;
};

class WeightedEdgeFit {
public:
    ARUCO3_SQUARE_EDGE_HD void add(EdgeSample sample, float weight) {
        this->weight_ += weight;
        this->position_ += weight * sample.position_;
        this->position_squared_ += weight * sample.position_ * sample.position_;
        this->offset_ += weight * sample.offset_px_;
        this->offset_position_ += weight * sample.offset_px_ * sample.position_;
    }

    ARUCO3_SQUARE_EDGE_HD bool solve(float minimum_weight, EdgeFit& fit) const {
        const float determinant =
                this->weight_ * this->position_squared_ - this->position_ * this->position_;
        if (this->weight_ < minimum_weight || determinant < .018F * this->weight_ * this->weight_)
            return false;
        const float slope =
                (this->weight_ * this->offset_position_ - this->position_ * this->offset_) /
                determinant;
        fit = {(this->offset_ - slope * this->position_) / this->weight_, slope};
        return true;
    }

private:
    float weight_ = 0;
    float position_ = 0;
    float position_squared_ = 0;
    float offset_ = 0;
    float offset_position_ = 0;
};

template <std::size_t Count>
bool fit_robust_edge(const std::array<EdgeSample, Count>& samples, EdgeFit& result) {
    // Opposite-half samples seed lines. Use the first seed at equal support.
    constexpr float support_px = 2.5F;
    float best_support = 0, offset = 0, slope = 0;
    for (std::size_t i = 0; i < Count / 2; ++i) {
        const auto a = samples[i], b = samples[i + Count / 2];
        if (a.strength_ < 1 || b.strength_ < 1)
            continue;
        const float candidate_slope = (b.offset_px_ - a.offset_px_) / (b.position_ - a.position_);
        const float candidate_offset = a.offset_px_ - a.position_ * candidate_slope;
        float support = 0;
        for (const auto sample : samples) {
            const float residual =
                    sample.offset_px_ - candidate_offset - candidate_slope * sample.position_;
            support += sample.strength_ * std::max(0.0F, 1.0F - std::abs(residual) / support_px);
        }
        if (support > best_support) {
            best_support = support;
            offset = candidate_offset;
            slope = candidate_slope;
        }
    }

    WeightedEdgeFit weighted;
    for (const auto sample : samples) {
        const float residual = sample.offset_px_ - offset - slope * sample.position_;
        weighted.add(sample,
                     sample.strength_ * std::max(0.0F, 1.0F - residual * residual /
                                                                       (support_px * support_px)));
    }
    return weighted.solve(32.0F, result);
}

}  // namespace aruco3cuda::square_tag

#undef ARUCO3_SQUARE_EDGE_HD
