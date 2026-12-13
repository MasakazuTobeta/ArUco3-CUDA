// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <opencv2/core/simd_intrinsics.hpp>
#include "geometry.hpp"
namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling {
#if defined(__AVX2__)
using EdgeVector = cv::v_float32x8;
constexpr int lanes = 8;
constexpr int required_margin = 5;  // The AVX2 gather also reads one byte on each side.
inline EdgeVector broadcast(float value) {
    return cv::v256_setall_f32(value);
}
inline EdgeVector load_edge_values(const float* values) {
    return cv::v256_load(values);
}
#else
using EdgeVector = cv::v_float32x4;
constexpr int lanes = 4;
constexpr int required_margin = 4;
inline EdgeVector broadcast(float value) {
    return cv::v_setall_f32(value);
}
inline EdgeVector load_edge_values(const float* values) {
    return cv::v_load(values);
}
#endif
}  // namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling

#if defined(__aarch64__)
#include "robust_edge_samples_neon.hpp"
#else
#include "robust_edge_samples_x86.hpp"
#endif

namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling {
// Each lane follows one tangential location on the same side. All nine weighted
// gradient votes keep their scalar order, including repeated votes at adjacent offsets.
template <int MaximumRadius, typename Samples>
void sample_side(const cv::Mat& gray, Point initial, Point delta, Point normal, int radius,
                 const std::array<float, 2 * MaximumRadius + 1>& penalties, Samples& samples) {
    constexpr int count = std::tuple_size<Samples>::value;
    static_assert(count % lanes == 0);
    constexpr int center = MaximumRadius + 3;
    const auto zero = broadcast(0.F);
    for (int base = 0; base < count; base += lanes) {
        std::array<float, lanes> x, y;
        for (int lane = 0; lane < lanes; ++lane) {
            const float t = .07F + (.86F / (count - 1)) * (base + lane);
            const Point p = initial + t * delta;
            x[lane] = p.x;
            y[lane] = p.y;
            samples[base + lane].position_ = t;
        }
        const auto px = load_edge_values(x.data()), py = load_edge_values(y.data());
        const auto sample = [&](EdgeVector offset) {
            return sample_line(gray, px, py, normal, offset);
        };
        std::array<EdgeVector, 2 * center + 1> luma;
        for (int k = -radius - 3; k <= radius + 3; ++k)
            luma[center + k] = sample(broadcast(static_cast<float>(k)));
        std::array<std::array<float, lanes>, 2 * center + 1> gradients;
        const auto gradient_at = [&](int k) {
            const auto g = cv::v_max(zero, cv::v_sub(luma[center + k + 1], luma[center + k - 1]));
            cv::v_store(gradients[center + k].data(), g);
            return g;
        };
        auto strength = zero, best = zero;
        for (int k = -radius; k <= radius; ++k) {
            const auto value = cv::v_mul(gradient_at(k), broadcast(penalties[MaximumRadius + k]));
            best = cv::v_select(cv::v_gt(value, strength), broadcast(static_cast<float>(k)), best);
            strength = cv::v_max(value, strength);
        }
        gradient_at(-radius - 2);
        gradient_at(-radius - 1);
        gradient_at(radius + 1);
        gradient_at(radius + 2);
        std::array<EdgeVector, 6> halves;
        for (int j = 0; j < 6; ++j)
            halves[j] = sample(cv::v_add(best, broadcast(j - 2.5F)));
        std::array<int, lanes> chosen;
        cv::v_store(chosen.data(), cv::v_trunc(best));
        auto weight = zero, position = zero;
        for (int j = -4; j <= 4; ++j) {
            const auto distance = cv::v_add(best, broadcast(.5F * j));
            EdgeVector gradient;
            if (j % 2 != 0) {
                const int k = (j + 3) / 2;
                gradient = cv::v_max(zero, cv::v_sub(halves[k + 2], halves[k]));
            } else {
                std::array<float, lanes> selected;
                for (int lane = 0; lane < lanes; ++lane)
                    selected[lane] = gradients[center + chosen[lane] + j / 2][lane];
                gradient = load_edge_values(selected.data());
            }
            weight = cv::v_fma(gradient, gradient, weight);
            position = cv::v_fma(cv::v_mul(distance, gradient), gradient, position);
        }
        const auto has_weight = cv::v_gt(weight, zero);
        const auto denominator = cv::v_select(has_weight, weight, broadcast(1.F));
        std::array<float, lanes> strengths, displacements;
        cv::v_store(strengths.data(), strength);
        cv::v_store(displacements.data(),
                    cv::v_select(has_weight, cv::v_div(position, denominator), best));
        for (int lane = 0; lane < lanes; ++lane) {
            samples[base + lane].strength_ = strengths[lane];
            samples[base + lane].offset_px_ = displacements[lane];
        }
    }
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling
