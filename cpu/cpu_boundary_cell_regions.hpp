// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_tag36h11_video.hpp"
namespace aruco3cuda::cpu::detail {
/// Locate compact groups of light payload pixels with dark neighbors from three directions.
/// Ownership: owns temporary component storage; the caller owns the guide and output rectangles.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a quarter-scale guide with isolated payload cells.
/// Example output: candidate regions in guide coordinates.
class CpuBoundaryCellRegions {
public:
    bool find(const cv::Mat& guide, const CpuTexturedBoundaryOptions& options,
              std::vector<cv::Rect>& regions, bool& interior);

private:
    cv::Mat peaks_, dilated_;
    std::vector<std::vector<cv::Point>> paths_;
};
}  // namespace aruco3cuda::cpu::detail
