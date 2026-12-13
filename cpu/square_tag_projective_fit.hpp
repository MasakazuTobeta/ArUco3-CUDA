// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Accumulates and applies bounded projective corner corrections.
#pragma once

#include "square_tag_geometry.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace aruco3cuda::square_tag {

using ProjectiveParameters = cv::Vec<double, 8>;

// First-order displacement along the edge normal at a tag-relative position.
template <typename Value = double, typename T>
cv::Vec<Value, 8> projective_jacobian(cv::Point_<T> p, cv::Point_<T> n) {
    const auto projection = static_cast<Value>(n.dot(p));
    return {static_cast<Value>(n.x * p.x),
            static_cast<Value>(n.x * p.y),
            static_cast<Value>(n.x),
            static_cast<Value>(n.y * p.x),
            static_cast<Value>(n.y * p.y),
            static_cast<Value>(n.y),
            -static_cast<Value>(p.x) * projection,
            -static_cast<Value>(p.y) * projection};
}

// Finish normal equations accumulated in the lower triangle.
template <typename T, int N>
bool solve_symmetric(cv::Matx<T, N, N>& normal, const cv::Vec<T, N>& rhs, cv::Vec<T, N>& solution) {
    for (int row = 0; row < N; ++row)
        for (int col = 0; col < row; ++col)
            normal(col, row) = normal(row, col);
    return cv::solve(normal, rhs, solution, cv::DECOMP_CHOLESKY);
}

enum class ProjectiveWeightOrder { kRow, kColumn };

class ProjectiveNormalEquations {
public:
    template <ProjectiveWeightOrder WeightOrder>
    void add(const ProjectiveParameters& jacobian, double weight, double displacement) {
        const auto weighted = weight * jacobian;
        this->rhs_ += weighted * displacement;
        // Preserve multiplication order in the triangle consumed by Cholesky.
        for (int row = 0; row < 8; ++row)
            for (int col = 0; col <= row; ++col)
                this->matrix_(row, col) += WeightOrder == ProjectiveWeightOrder::kRow
                                                   ? weighted[row] * jacobian[col]
                                                   : weighted[col] * jacobian[row];
        ++this->count_;
    }

    int count() const { return this->count_; }

    bool solve(ProjectiveParameters& solution) {
        return solve_symmetric(this->matrix_, this->rhs_, solution);
    }

private:
    cv::Matx<double, 8, 8> matrix_{};
    ProjectiveParameters rhs_{};
    int count_ = 0;
};

// Publish the correction only if all four corners meet the displacement limit.
template <typename Quad>
bool apply_projective_fit(Quad& quad, Point center, float span,
                          const ProjectiveParameters& solution, float limit_px) {
    std::array<Point, 4> fitted;
    for (std::size_t i = 0; i < fitted.size(); ++i) {
        const cv::Point2d p = (quad[i] - center) * (1.F / span);
        const double scale = solution[6] * p.x + solution[7] * p.y;
        const Point move(static_cast<float>(solution[0] * p.x + solution[1] * p.y + solution[2] -
                                            p.x * scale),
                         static_cast<float>(solution[3] * p.x + solution[4] * p.y + solution[5] -
                                            p.y * scale));
        if (!(length(move) < limit_px))
            return false;
        fitted[i] = quad[i] + move;
    }
    std::copy(fitted.begin(), fitted.end(), quad.begin());
    return true;
}

}  // namespace aruco3cuda::square_tag
