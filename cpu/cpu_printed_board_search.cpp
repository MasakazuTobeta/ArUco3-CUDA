// SPDX-License-Identifier: Apache-2.0
#include "cpu_printed_board_search.hpp"

#include "curved_edges.hpp"
#include "grid_alignment.hpp"

#include <stdexcept>

namespace aruco3cuda::cpu::detail {

CpuPrintedBoardSearch::CpuPrintedBoardSearch(const CpuPrintedBoardOptions& options)
    : options_(options) {
    if (options.maximum_dark_luma_ < 0 ||
        options.maximum_dark_luma_ >= options.minimum_light_luma_ ||
        options.minimum_light_luma_ > 255 || options.minimum_midtones_per_mille_ < 0 ||
        options.minimum_midtones_per_mille_ > 1000 || options.maximum_edges_per_mille_ < 0 ||
        options.maximum_edges_per_mille_ > 1000 || options.rail_sample_spacing_px_ < 0)
        throw std::invalid_argument("invalid printed board field thresholds");
}

bool CpuPrintedBoardSearch::supports_board(const cv::Mat& gray) const {
    const int row_step = std::max(13, gray.rows / 48), col_step = std::max(17, gray.cols / 64);
    int dark = 0, light = 0, midtones = 0, rough = 0, count = 0;
    for (int y = 4; y + 3 < gray.rows; y += row_step) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* lower = gray.ptr<std::uint8_t>(y + 3);
        for (int x = 4; x + 3 < gray.cols; x += col_step) {
            const int value = row[x];
            dark += value <= options_.maximum_dark_luma_;
            light += value >= options_.minimum_light_luma_;
            midtones += value >= 30 && value < 180;
            rough += std::max(std::abs(value - row[x + 3]), std::abs(value - lower[x])) >= 16;
            ++count;
        }
    }
    return count > 0 && 10 * dark >= count && 10 * light > count &&
           1000 * midtones >= count * options_.minimum_midtones_per_mille_ &&
           1000 * rough <= count * options_.maximum_edges_per_mille_;
}

bool CpuPrintedBoardSearch::detect(const cv::Mat& gray, CpuVideoResult& result) {
    isolated_ = {};
    if (!supports_board(gray))
        return false;
    auto tags = board_.detect_mixed(gray, true);
    if (tags.empty())
        return false;
    const bool pitched = board_.has_board_pitch();
    apriltag_small_cpu::detail::refine_large_tags(gray, tags, {}, true,
                                                  options_.rail_sample_spacing_px_);
    CpuResult acquired;
    for (auto& tag : tags) {
        if (!pitched && tag.corrected_bits_ != 0)
            continue;
        apriltag_small_cpu::detail::try_align_sharp_grid(gray, tag);
        acquired.ids_.push_back(tag.id_);
        auto& quad = acquired.corners_.emplace_back();
        quad.reserve(tag.corners_px_.size());
        for (const auto pt : tag.corners_px_)
            quad.push_back(pt);
    }
    if (!pitched) {
        isolated_ = std::move(acquired);
        return false;
    }
    result = {};
    result.full_frame_ = true;
    result.detections_ = std::move(acquired);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
