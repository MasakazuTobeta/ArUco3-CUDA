// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <immintrin.h>
#include <cstring>

namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling {
// Wider fits can move a downstream cell across a rounding boundary. Keep the
// scalar interpolation for coarse eight-tap edges and broad 24-tap profiles.
template <int TangentSamples>
constexpr bool supports_radius(int radius) {
    return radius <= (TangentSamples == 8 ? 2 : 6);
}

#if defined(__AVX2__)
inline EdgeVector interpolate_rows(const std::uint8_t* row, cv::v_int32x8 offsets, EdgeVector u) {
    // Load the two horizontal neighbors in one unaligned gather. The two
    // outer bytes are discarded and lie inside the guard around the segment.
    const auto shifted = _mm256_sub_epi32(offsets.val, _mm256_set1_epi32(1));
    const auto pixels = _mm256_i32gather_epi32(reinterpret_cast<const int*>(row), shifted, 1);
    const auto byte = _mm256_set1_epi32(255);
    const auto left =
            cv::v_cvt_f32(cv::v_int32x8(_mm256_and_si256(_mm256_srli_epi32(pixels, 8), byte)));
    const auto right =
            cv::v_cvt_f32(cv::v_int32x8(_mm256_and_si256(_mm256_srli_epi32(pixels, 16), byte)));
    return cv::v_fma(u, cv::v_sub(right, left), left);
}
#else
inline EdgeVector interpolate_rows(const std::uint8_t* row, cv::v_int32x4 indices, EdgeVector u) {
    std::array<int, lanes> offsets;
    cv::v_store(offsets.data(), indices);
    std::array<std::uint16_t, lanes> pairs;
    for (int lane = 0; lane < lanes; ++lane)
        std::memcpy(&pairs[lane], row + offsets[lane], sizeof(pairs[lane]));
    const auto bytes = _mm_unpacklo_epi16(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pairs.data())), _mm_setzero_si128());
    const auto left = cv::v_cvt_f32(cv::v_int32x4(_mm_and_si128(bytes, _mm_set1_epi32(255))));
    const auto right = cv::v_cvt_f32(cv::v_int32x4(_mm_srli_epi32(bytes, 8)));
    return cv::v_fma(u, cv::v_sub(right, left), left);
}
#endif

inline EdgeVector sample_line(const cv::Mat& gray, EdgeVector x, EdgeVector y, Point normal,
                              EdgeVector distance) {
    const auto px = cv::v_fma(distance, broadcast(normal.x), x),
               py = cv::v_fma(distance, broadcast(normal.y), y);
    const auto ix = cv::v_trunc(px), iy = cv::v_trunc(py);
#if defined(__AVX2__)
    const auto stride = cv::v256_setall_s32(static_cast<int>(gray.step[0]));
#else
    const auto stride = cv::v_setall_s32(static_cast<int>(gray.step[0]));
#endif
    const auto offsets = cv::v_add(ix, cv::v_mul(iy, stride));
    const auto u = cv::v_sub(px, cv::v_cvt_f32(ix)), v = cv::v_sub(py, cv::v_cvt_f32(iy));
    const auto top = interpolate_rows(gray.data, offsets, u);
    const auto bottom = interpolate_rows(gray.data + gray.step[0], offsets, u);
    return cv::v_fma(top, cv::v_sub(broadcast(1.F), v), cv::v_mul(bottom, v));
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail::edge_sampling
