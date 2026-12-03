// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arm_neon.h>

#include <array>
#include <cstdint>
#include <cstring>
#include "geometry.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling {
template <int TangentSamples>
constexpr bool supports_radius(int) {
    return true;
}

inline float32x4_t interpolate_rows(const std::uint8_t* row, const std::array<int, 4>& offsets,
                                    float32x4_t fraction) {
    std::array<std::uint16_t, 4> pairs;
    for (int lane = 0; lane < 4; ++lane)
        std::memcpy(&pairs[lane], row + offsets[lane], sizeof(pairs[lane]));
    const auto pair = vmovl_u16(vld1_u16(pairs.data()));
    const auto left = vcvtq_f32_u32(vandq_u32(pair, vdupq_n_u32(255)));
    const auto right = vcvtq_f32_u32(vshrq_n_u32(pair, 8));
    return vfmaq_f32(left, fraction, vsubq_f32(right, left));
}

// The caller guarantees visible neighbors at every normal offset and 32-bit byte offsets.
inline EdgeVector sample_line(const cv::Mat& gray, EdgeVector x, EdgeVector y, Point normal,
                              EdgeVector distance) {
    const auto px = vfmaq_n_f32(x.val, distance.val, normal.x);
    const auto py = vfmaq_n_f32(y.val, distance.val, normal.y);
    const auto ix = vcvtq_s32_f32(px), iy = vcvtq_s32_f32(py);
    const auto u = vsubq_f32(px, vcvtq_f32_s32(ix)), v = vsubq_f32(py, vcvtq_f32_s32(iy));
    std::array<int, 4> offsets;
    vst1q_s32(offsets.data(), vmlaq_n_s32(ix, iy, static_cast<int>(gray.step[0])));
    const auto top = interpolate_rows(gray.data, offsets, u);
    const auto bottom = interpolate_rows(gray.data + gray.step[0], offsets, u);
    return EdgeVector(vfmaq_f32(vmulq_f32(bottom, v), top, vsubq_f32(vdupq_n_f32(1.F), v)));
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling
