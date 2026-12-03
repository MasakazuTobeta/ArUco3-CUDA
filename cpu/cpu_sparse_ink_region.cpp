// SPDX-License-Identifier: Apache-2.0
#include "cpu_sparse_ink_region.hpp"

#include <algorithm>
#include <cmath>

namespace aruco3cuda::cpu::detail {

bool valid_sparse_ink_options(const CpuSparseInkOptions& o) noexcept {
    return o.sample_columns_ >= 4 && o.sample_columns_ <= 256 && o.sample_rows_ >= 4 &&
           o.sample_rows_ <= 256 && o.minimum_background_ > 0 && o.minimum_background_ <= 255 &&
           o.background_tolerance_ >= 0 && o.background_tolerance_ < o.minimum_ink_contrast_ &&
           o.minimum_ink_contrast_ <= 255 && o.highlight_level_ >= o.minimum_background_ &&
           o.highlight_level_ <= 255 && o.maximum_intermediate_samples_ >= 0 &&
           o.maximum_intermediate_samples_ < o.sample_columns_ * o.sample_rows_ &&
           o.maximum_ink_samples_ > 0 &&
           o.maximum_ink_samples_ <= o.sample_columns_ * o.sample_rows_ &&
           o.maximum_span_fraction_ > 0 && o.maximum_span_fraction_ <= 1 &&
           o.padding_fraction_ >= 0 && o.padding_fraction_ <= 2 && o.padding_steps_ >= 1 &&
           o.padding_steps_ <= 16 && o.regional_stride_px_ >= 2 && o.regional_stride_px_ <= 8 &&
           o.regional_background_tolerance_ >= 0 && o.regional_background_tolerance_ <= 12 &&
           o.regional_frame_limit_pixels_ > 0 && o.regional_maximum_side_px_ >= 16 &&
           o.regional_maximum_side_px_ <= 512 && o.regional_minimum_border_refit_px_ >= 0.F &&
           o.regional_minimum_border_refit_px_ <= 2.F;
}

cv::Rect sparse_ink_region(const cv::Mat& gray, const CpuSparseInkOptions& o) {
    const int dx = gray.cols / o.sample_columns_, dy = gray.rows / o.sample_rows_;
    if (dx < 2 || dy < 2)
        return {};
    const int reference = gray.ptr<unsigned char>(dy / 2)[dx / 2];
    if (reference < o.minimum_background_)
        return {};
    int dark = 0, intermediate = 0;
    int left = gray.cols, right = -1, top = gray.rows, bottom = -1;
    int foreign_left = gray.cols, foreign_right = -1, foreign_top = gray.rows, foreign_bottom = -1;
    for (int y = dy / 2; y < gray.rows; y += dy) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = dx / 2; x < gray.cols; x += dx) {
            const int value = row[x];
            if (value + o.minimum_ink_contrast_ < reference) {
                if (++dark > o.maximum_ink_samples_)
                    return {};
                left = std::min(left, x);
                right = std::max(right, x);
                top = std::min(top, y);
                bottom = y;
            } else if (std::abs(reference - value) > o.background_tolerance_) {
                if (value < o.highlight_level_ && ++intermediate > o.maximum_intermediate_samples_)
                    return {};
                foreign_left = std::min(foreign_left, x);
                foreign_right = std::max(foreign_right, x);
                foreign_top = std::min(foreign_top, y);
                foreign_bottom = y;
            }
        }
    }
    const int width = right - left, height = bottom - top;
    if (!dark || width > gray.cols * o.maximum_span_fraction_ ||
        height > gray.rows * o.maximum_span_fraction_)
        return {};
    const int pad = std::max(o.padding_steps_ * std::max(dx, dy),
                             static_cast<int>(o.padding_fraction_ * std::max(width, height)));
    const cv::Rect box =
            cv::Rect(left - pad, top - pad, width + 2 * pad + 1, height + 2 * pad + 1) &
            cv::Rect({}, gray.size());
    const auto end = box.br();
    // Non-ink guide samples outside the crop already disprove a flat exterior.
    if (foreign_right >= 0 && (foreign_left < box.x || foreign_right >= end.x ||
                               foreign_top < box.y || foreign_bottom >= end.y))
        return {};
    // Check all pixels outside the proposed crop. A small marker may fall between
    // guide samples even when the dominant print is clearly visible.
    auto clear = [&](int x, int y, int w, int h) {
        if (w == 0 || h == 0)
            return true;
        for (int row = y; row < y + h; ++row) {
            const auto* samples = gray.ptr<unsigned char>(row) + x;
            unsigned char minimum = 255, maximum = 0;
            for (int col = 0; col < w; ++col) {
                minimum = std::min(minimum, samples[col]);
                maximum = std::max(maximum, samples[col]);
            }
            if (minimum < reference - o.background_tolerance_ ||
                maximum > reference + o.background_tolerance_)
                return false;
        }
        return true;
    };
    if (!clear(0, 0, gray.cols, box.y) || !clear(0, end.y, gray.cols, gray.rows - end.y) ||
        !clear(0, box.y, box.x, box.height) || !clear(end.x, box.y, gray.cols - end.x, box.height))
        return {};
    return box;
}

}  // namespace aruco3cuda::cpu::detail
