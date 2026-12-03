// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>
#include "cpu_exposure_bracket.hpp"

namespace aruco3cuda::cpu::detail {
/// Local illumination thresholds on native columns. Each mask row covers two source rows.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Complete each call before reusing the workspace (applies to all public member
/// functions). Example input: Gray8 frame. Example output: Packed local threshold mask.
class NativeTileMask {
public:
    cv::Size build(const cv::Mat& image, const CpuNativeTileOptions& options,
                   std::vector<std::uint64_t>& bits);

private:
    std::vector<std::uint64_t> unfiltered_;
    std::vector<std::uint8_t> limits_;
};
}  // namespace aruco3cuda::cpu::detail
