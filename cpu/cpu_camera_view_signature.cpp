// SPDX-License-Identifier: Apache-2.0
#include "cpu_camera_reacquisition.hpp"

#include <algorithm>
#include <cmath>

namespace aruco3cuda::cpu::detail {
namespace {
constexpr int kCellsPerSide = 4;
constexpr int kSampleSide = 4;
constexpr int kClippedCellDifference = 16 * kSampleSide * kSampleSide;
}  // namespace

CameraViewSignature sample_camera_view(const cv::Mat& gray) {
    CameraViewSignature signature;
    std::size_t i = 0;
    for (int sy = 1; sy <= kCellsPerSide; ++sy) {
        const int top = gray.rows * sy / (kCellsPerSide + 1);
        for (int sx = 1; sx <= kCellsPerSide; ++sx) {
            const int left = gray.cols * sx / (kCellsPerSide + 1);
            unsigned sum = 0;
            for (int y = 0; y < kSampleSide; ++y) {
                const auto* row = gray.ptr<std::uint8_t>(top + y) + left;
                sum += row[0] + row[1] + row[2] + row[3];
            }
            signature[i++] = static_cast<std::uint16_t>(sum);
        }
    }
    return signature;
}

int camera_view_difference(const CameraViewSignature& first, const CameraViewSignature& second) {
    int difference = 0;
    for (std::size_t i = 0; i < first.size(); ++i)
        difference += std::min(kClippedCellDifference, std::abs(int(first[i]) - int(second[i])));
    return difference;
}
}  // namespace aruco3cuda::cpu::detail
