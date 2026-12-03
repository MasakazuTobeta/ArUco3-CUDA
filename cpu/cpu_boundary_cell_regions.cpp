// SPDX-License-Identifier: Apache-2.0
#include "cpu_boundary_cell_regions.hpp"
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

namespace aruco3cuda::cpu::detail {
namespace {
constexpr int kStep = 4;
bool light_cell(const cv::Mat& image, int x, int y, const CpuTexturedBoundaryOptions& options) {
    const auto* row = image.ptr<std::uint8_t>(y);
    if (row[x] < options.minimum_light_level_)
        return false;
    const int limit = std::min(options.maximum_dark_level_, int(row[x]) - options.cell_contrast_);
    for (int r : options.cell_radii_px_) {
        const int flanks = (row[std::max(0, x - r)] <= limit) +
                           (row[std::min(image.cols - 1, x + r)] <= limit) +
                           (image.ptr<std::uint8_t>(std::max(0, y - r))[x] <= limit) +
                           (image.ptr<std::uint8_t>(std::min(image.rows - 1, y + r))[x] <= limit);
        if (flanks >= 3)
            return true;
    }
    return false;
}
#if CV_SIMD128
cv::v_uint8x16 every_fourth(const std::uint8_t* row) {
    cv::v_uint8x16 a, b, c, d;
    cv::v_load_deinterleave(row, a, b, c, d);
    return a;
}
#endif
}  // namespace
bool CpuBoundaryCellRegions::find(const cv::Mat& guide, const CpuTexturedBoundaryOptions& options,
                                  std::vector<cv::Rect>& regions, bool& interior) {
    peaks_.create((guide.rows + 3) / 4, (guide.cols + 3) / 4, CV_8UC1);
    for (int y = 0; y < guide.rows; y += kStep) {
        auto* out = peaks_.ptr<std::uint8_t>(y / kStep);
        int x = 0;
#if CV_SIMD128
        const int margin =
                *std::max_element(options.cell_radii_px_.begin(), options.cell_radii_px_.end());
        for (; x < std::min(margin, guide.cols); x += kStep)
            out[x / kStep] = light_cell(guide, x, y, options) ? 255 : 0;
        const auto* row = guide.ptr<std::uint8_t>(y);
        for (; x + 64 + margin <= guide.cols; x += 64) {
            const auto center = every_fourth(row + x);
            const auto limit =
                    cv::v_min(cv::v_setall_u8(options.maximum_dark_level_),
                              cv::v_sub(center, cv::v_setall_u8(options.cell_contrast_)));
            auto peak = cv::v_setzero_u8();
            for (int r : options.cell_radii_px_) {
                const auto left = cv::v_le(every_fourth(row + x - r), limit),
                           right = cv::v_le(every_fourth(row + x + r), limit);
                const auto up = cv::v_le(
                        every_fourth(guide.ptr<std::uint8_t>(std::max(0, y - r)) + x), limit);
                const auto down = cv::v_le(
                        every_fourth(guide.ptr<std::uint8_t>(std::min(guide.rows - 1, y + r)) + x),
                        limit);
                const auto horizontal = cv::v_and(cv::v_and(left, right), cv::v_or(up, down));
                const auto vertical = cv::v_and(cv::v_and(up, down), cv::v_or(left, right));
                peak = cv::v_or(peak, cv::v_or(horizontal, vertical));
            }
            cv::v_store(out + x / kStep,
                        cv::v_and(peak,
                                  cv::v_ge(center, cv::v_setall_u8(options.minimum_light_level_))));
        }
#endif
        for (; x < guide.cols; x += kStep)
            out[x / kStep] = light_cell(guide, x, y, options) ? 255 : 0;
    }
    // Join nearby cell samples before padding each group in guide coordinates.
    cv::dilate(peaks_, dilated_, cv::Mat(), cv::Point(0, 0), 2);
    cv::findContours(dilated_, paths_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    regions.clear();
    interior = false;
    for (const auto& path : paths_) {
        const auto b = cv::boundingRect(path);
        if (cv::countNonZero(peaks_(b)) < options.minimum_cell_samples_)
            continue;
        const int clearance = std::min({b.x, b.y, peaks_.cols - b.br().x, peaks_.rows - b.br().y});
        if (clearance > options.interior_clearance_ratio_ * std::max(b.width, b.height)) {
            interior = true;
            continue;
        }
        const int pad =
                std::max(options.minimum_region_padding_px_, kStep * std::max(b.width, b.height));
        cv::Rect box(b.x * kStep, b.y * kStep, b.width * kStep, b.height * kStep);
        regions.push_back((box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                          cv::Rect({}, guide.size()));
        if (regions.size() > static_cast<std::size_t>(options.maximum_regions_))
            return false;
    }
    return true;
}
}  // namespace aruco3cuda::cpu::detail
