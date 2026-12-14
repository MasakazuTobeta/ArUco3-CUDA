// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/video_motion_confidence.hpp"
#include "square_tag_changed_region.hpp"
#include "square_tag_projection.cuh"

namespace aruco3cuda::square_tag {

namespace frame_translation {

constexpr int kMaximumRadius = 32;
constexpr int kCandidateWidth = 2 * kMaximumRadius + 1;
constexpr int kThreads = 128;
constexpr int kColumns = 32;
constexpr int kRows = 24;
constexpr int kSamples = kColumns * kRows;

__device__ inline int gray_at(DeviceGrayImage image, int x, int y) {
    return image.data[static_cast<std::size_t>(y) * image.pitch + x];
}

__device__ inline int reduce_min(int* shared, int value) {
    const int thread = static_cast<int>(threadIdx.x);
    shared[thread] = value;
    for (int step = kThreads / 2; step > 0; step /= 2) {
        __syncthreads();
        if (thread < step)
            shared[thread] = min(shared[thread], shared[thread + step]);
    }
    __syncthreads();
    const int result = shared[0];
    __syncthreads();
    return result;
}

// One block scores a candidate displacement. All candidates compare the same
// reference grid entirely within the overlap for the whole search range.
static __global__ void score_translations(DeviceGrayImage image, DeviceGrayImage reference,
                                          int radius, int* scores) {
    const int side = 2 * radius + 1;
    const int i = static_cast<int>(blockIdx.x);
    const int dx = i % side - radius;
    const int dy = i / side - radius;
    int difference = 0;
    for (int sample = static_cast<int>(threadIdx.x); sample < kSamples; sample += kThreads) {
        const int x = radius +
                      (2 * (sample % kColumns) + 1) * (image.width - 2 * radius) / (2 * kColumns);
        const int y =
                radius + (2 * (sample / kColumns) + 1) * (image.height - 2 * radius) / (2 * kRows);
        difference += abs(gray_at(reference, x, y) - gray_at(image, x + dx, y + dy));
    }
    __shared__ int sums[kThreads];
    const int thread = static_cast<int>(threadIdx.x);
    sums[thread] = difference;
    for (int step = kThreads / 2; step > 0; step /= 2) {
        __syncthreads();
        if (thread < step)
            sums[thread] += sums[thread + step];
    }
    if (thread == 0)
        scores[i] = sums[0];
}

// A candidate must improve over zero displacement and stand apart from
// distant alternatives. This rejects flat, periodic, and unrelated views.
static __global__ void select_translation(const int* scores, int radius,
                                          VideoMotionConfidence confidence, FrameTranslation* out) {
    constexpr int kIndexBits = 13;  // Holds every candidate in the largest search.
    constexpr int kIndexMask = (1 << kIndexBits) - 1;
    constexpr int kUnranked = 0x7fffffff;
    const int side = 2 * radius + 1;
    const int count = side * side;
    const int thread = static_cast<int>(threadIdx.x);
    int best = kUnranked;
    for (int i = thread; i < count; i += kThreads)
        best = min(best, (scores[i] << kIndexBits) | i);
    __shared__ int candidates[kThreads];
    const int winner = reduce_min(candidates, best);
    const int index = winner & kIndexMask;
    const int dx = index % side - radius;
    const int dy = index / side - radius;
    const int error = winner >> kIndexBits;
    int alternative = kUnranked;
    for (int i = thread; i < count; i += kThreads) {
        if (abs(i % side - radius - dx) > 1 || abs(i / side - radius - dy) > 1)
            alternative = min(alternative, scores[i]);
    }
    const int other = reduce_min(candidates, alternative);
    if (thread == 0) {
        const int zero = scores[radius * side + radius];
        const float improvement = static_cast<float>(zero - error);
        const bool useful = (dx != 0 || dy != 0) && improvement > 0 &&
                            improvement >= confidence.min_improvement_levels_ * kSamples &&
                            improvement >= confidence.min_relative_improvement_ * zero;
        const bool plausible = error <= confidence.max_residual_levels_ * kSamples &&
                               other - error >= confidence.min_separation_levels_ * kSamples;
        *out = {dx, dy, useful && plausible};
    }
}

}  // namespace frame_translation
}  // namespace aruco3cuda::square_tag
