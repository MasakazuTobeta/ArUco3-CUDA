// SPDX-License-Identifier: Apache-2.0
#include "cpu_compact_board_search.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {

CpuCompactBoardSearch::CpuCompactBoardSearch(const CpuCompactBoardOptions& options)
    : options_(options) {
    if (options.sample_step_px_ < 8 || options.sample_step_px_ > 256 || options.dark_level_ < 1 ||
        options.light_level_ > 254 || options.dark_level_ >= options.light_level_ ||
        options.padding_px_ < 0 || options.padding_px_ > 1024 || options.minimum_tags_ < 2 ||
        options.minimum_tags_ > 512 ||
        !(options.minimum_fill_ratio_ > 0 && options.minimum_fill_ratio_ <= 1) ||
        !(options.maximum_area_ratio_ > 0 && options.maximum_area_ratio_ <= 1) ||
        !(options.minimum_junction_ratio_ >= 0 && options.minimum_junction_ratio_ <= 1) ||
        !(options.filled_grid_ratio_ > 0 && options.filled_grid_ratio_ <= 1) ||
        !(options.maximum_filled_aspect_ratio_ >= 1 && options.maximum_filled_aspect_ratio_ <= 64))
        throw std::invalid_argument("invalid compact board search settings");
}

namespace {
struct ContrastSamples {
    cv::Rect bounds;
    int count = 0, junctions = 0;
};

ContrastSamples collect_crosses(const cv::Mat& gray, cv::Rect region, int step,
                                const CpuCompactBoardOptions& options,
                                const std::vector<cv::Rect>& explained) {
    constexpr int radius = 8;
    // Align both search planes to the same native origin even on a restricted second pass.
    const int begin_x = std::max(0, (region.x - radius + step - 1) / step) * step + radius;
    const int begin_y = std::max(0, (region.y - radius + step - 1) / step) * step + radius;
    const int end_x = std::min(gray.cols - radius, region.x + region.width);
    const int end_y = std::min(gray.rows - radius, region.y + region.height);
    int x0 = gray.cols, y0 = gray.rows, x1 = 0, y1 = 0, count = 0, junctions = 0;
    for (int y = begin_y; y < end_y; y += step) {
        const auto *row = gray.ptr<uchar>(y), *up = gray.ptr<uchar>(y - 8),
                   *down = gray.ptr<uchar>(y + 8), *near_up = gray.ptr<uchar>(y - 4),
                   *near_down = gray.ptr<uchar>(y + 4);
        for (int x = begin_x; x < end_x; x += step) {
            const std::array<uchar, 5> horizontal{row[x - 8], row[x - 4], row[x], row[x + 4],
                                                  row[x + 8]};
            const std::array<uchar, 5> vertical{up[x], near_up[x], row[x], near_down[x], down[x]};
            const auto [hlo, hhi] = std::minmax_element(horizontal.begin(), horizontal.end());
            const auto [vlo, vhi] = std::minmax_element(vertical.begin(), vertical.end());
            if (std::min(*hlo, *vlo) >= options.dark_level_ ||
                std::max(*hhi, *vhi) <= options.light_level_)
                continue;
            const cv::Point point(x, y);
            if (std::any_of(explained.begin(), explained.end(),
                            [&](auto box) { return box.contains(point); }))
                continue;
            x0 = std::min(x0, x);
            y0 = std::min(y0, y);
            x1 = std::max(x1, x);
            y1 = std::max(y1, y);
            ++count;
            junctions += std::max(*hlo, *vlo) < options.dark_level_ &&
                         std::min(*hhi, *vhi) > options.light_level_;
        }
    }
    return {count ? cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1) : cv::Rect{}, count, junctions};
}

bool concentrated(const ContrastSamples& samples, int step, int minimum, double ratio) {
    if (samples.count < minimum)
        return false;
    const int cols = (samples.bounds.width - 1) / step + 1;
    const int rows = (samples.bounds.height - 1) / step + 1;
    return samples.count >= ratio * rows * cols;
}
}  // namespace

cv::Rect CpuCompactBoardSearch::candidate_region(const cv::Mat& gray,
                                                 const CpuResult& known) const {
    constexpr int radius = 8;
    std::vector<cv::Rect> explained;
    for (const auto& corners : known.corners_)
        explained.emplace_back(cv::boundingRect(corners) + cv::Size(2 * radius, 2 * radius) -
                               cv::Point(radius, radius));
    const cv::Rect whole({}, gray.size());
    const int coarse_step = 3 * options_.sample_step_px_;
    const auto coarse = collect_crosses(gray, whole, coarse_step, options_, explained);
    if (!concentrated(coarse, coarse_step, 1, options_.minimum_fill_ratio_) ||
        coarse.bounds.area() > options_.maximum_area_ratio_ * static_cast<double>(gray.total()))
        return {};
    const int guard = 2 * coarse_step;
    const auto region_to_scan =
            (coarse.bounds + cv::Size(2 * guard, 2 * guard) - cv::Point(guard, guard)) & whole;
    const auto fine =
            collect_crosses(gray, region_to_scan, options_.sample_step_px_, options_, explained);
    // An isolated rail can fill a narrow strip. Accept sparse groups with two-axis
    // transitions and allow densely packed grids to alias the probe along one axis.
    const bool two_dimensional =
            std::max(fine.bounds.width, fine.bounds.height) <=
            options_.maximum_filled_aspect_ratio_ * std::min(fine.bounds.width, fine.bounds.height);
    const bool filled_grid = two_dimensional && concentrated(fine, options_.sample_step_px_, 4,
                                                             options_.filled_grid_ratio_);
    if (!concentrated(fine, options_.sample_step_px_, 4, options_.minimum_fill_ratio_) ||
        (!filled_grid && fine.junctions < options_.minimum_junction_ratio_ * fine.count))
        return {};
    const int x0 = fine.bounds.x, y0 = fine.bounds.y;
    const int x1 = x0 + fine.bounds.width - 1, y1 = y0 + fine.bounds.height - 1;
    // Align the native search with its component-sampling plane and include the outer tags.
    constexpr int tile = 32;
    const int pad = options_.padding_px_;
    const int left = std::max(0, x0 / tile * tile - pad), top = std::max(0, y0 / tile * tile - pad);
    const cv::Rect region(left, top, std::min(gray.cols, x1 + pad + tile) - left,
                          std::min(gray.rows, y1 + pad + tile) - top);
    return region.area() <= options_.maximum_area_ratio_ * static_cast<double>(gray.total())
                   ? region
                   : cv::Rect{};
}

CpuResult CpuCompactBoardSearch::detect(const cv::Mat& gray, const CpuResult& known) {
    CpuResult result;
    const auto region = candidate_region(gray, known);
    if (region.empty())
        return result;
    auto tags = dense_.detect(gray(region));
    if (tags.size() < options_.minimum_tags_)
        return result;
    for (auto& tag : tags)
        for (auto& point : tag.corners_px_)
            point += cv::Point2f(region.tl());
    neighbors_.recover_oblique(gray, tags);
    for (const auto& tag : tags) {
        result.ids_.push_back(tag.id_);
        result.corners_.emplace_back(tag.corners_px_.begin(), tag.corners_px_.end());
    }
    result.candidate_count_ = tags.size();
    return result;
}

}  // namespace aruco3cuda::cpu::detail
