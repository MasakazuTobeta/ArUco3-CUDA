// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace aruco3cuda::cpu::detail {

/// Build the packed 3x3 adaptive dark mask around tiles with bidirectional contrast.
/// Each 16x16 tile samples horizontal and vertical differences on a 2-pixel grid.
/// The mask includes one adjacent tile around qualifying tiles for complete borders.
/// All current-frame buffers belong to the caller. Inputs may have a row pitch.
void local_component_mask(const cv::Mat& gray, int min_count, int contrast, int mean_offset,
                          cv::Mat& tiles, std::vector<std::uint64_t>& packed);
}  // namespace aruco3cuda::cpu::detail
