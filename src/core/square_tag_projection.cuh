// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace aruco3cuda::square_tag {

struct DeviceGrayImage {
    const std::uint8_t* data;
    std::size_t pitch;
    int width;
    int height;
};

// A negative sample marks a point whose full bilinear footprint is outside the image.
__host__ __device__ inline float gray_bilinear(DeviceGrayImage image, float px, float py) {
    if (!(px >= 0 && py >= 0 && px < image.width - 1 && py < image.height - 1))
        return -1;
    const int col = static_cast<int>(px), row = static_cast<int>(py);
    const float fx = px - col, fy = py - row;
    const auto* top = image.data + static_cast<std::size_t>(row) * image.pitch + col;
    const auto* bottom = top + image.pitch;
    return (top[0] + fx * (top[1] - top[0])) * (1 - fy) +
           (bottom[0] + fx * (bottom[1] - bottom[0])) * fy;
}

// Maps cell coordinates through the same four-corner homography as the CPU reader.
struct ProjectedGray {
    DeviceGrayImage image;
    float2 x{}, y{}, origin{};
    float z_x = 0;
    float z_y = 0;

    __device__ bool project(const float2* corners) {
        const float2 a{corners[1].x - corners[2].x, corners[1].y - corners[2].y};
        const float2 b{corners[3].x - corners[2].x, corners[3].y - corners[2].y};
        const float2 diff{corners[0].x - corners[1].x - b.x, corners[0].y - corners[1].y - b.y};
        const float det = a.x * b.y - a.y * b.x;
        if (fabsf(det) < 1e-5F)
            return false;
        z_x = (diff.x * b.y - diff.y * b.x) / det;
        z_y = (a.x * diff.y - a.y * diff.x) / det;
        origin = corners[0];
        x = {(1 + z_x) * corners[1].x - origin.x, (1 + z_x) * corners[1].y - origin.y};
        y = {(1 + z_y) * corners[3].x - origin.x, (1 + z_y) * corners[3].y - origin.y};
        return true;
    }

    __host__ __device__ float operator()(float u, float v) const {
        const float depth = 1 + z_x * u + z_y * v;
        if (depth < 1e-5F)
            return -1;
        const float px = (origin.x + u * x.x + v * y.x) / depth;
        const float py = (origin.y + u * x.y + v * y.y) / depth;
        return gray_bilinear(image, px, py);
    }
};

}  // namespace aruco3cuda::square_tag
