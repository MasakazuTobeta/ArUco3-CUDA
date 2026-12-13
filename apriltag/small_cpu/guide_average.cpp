// SPDX-License-Identifier: Apache-2.0
#include "guide_average.hpp"
#include "faint_guide.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cfenv>
#include <cstdint>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kBlock = 4;
using Pixel = std::uint8_t;

}  // namespace

void average_gray4x4(const cv::Mat& gray, cv::Mat& guide) {
    CV_Assert(gray.dims == 2 && !gray.empty() && gray.type() == CV_8UC1);
    const cv::Size complete(gray.cols / kBlock, gray.rows / kBlock);
    const cv::Size extent(complete.width + (gray.cols % kBlock != 0),
                          complete.height + (gray.rows % kBlock != 0));
    guide.create(extent, CV_8UC1);
    if (!complete.empty()) {
        auto interior = guide(cv::Rect({}, complete));
        const cv::Rect native(0, 0, complete.width * kBlock, complete.height * kBlock);
        cv::resize(gray(native), interior, complete, 0, 0, cv::INTER_AREA);
    }
    const auto partial = [&](int col, int row) {
        const int x = col * kBlock;
        const int y = row * kBlock;
        const int width = std::min(kBlock, gray.cols - x);
        const int height = std::min(kBlock, gray.rows - y);
        int sum = 0;
        for (int dy = 0; dy < height; ++dy) {
            const auto* source = gray.ptr<Pixel>(y + dy) + x;
            for (int dx = 0; dx < width; ++dx)
                sum += source[dx];
        }
        return cv::saturate_cast<Pixel>(float(sum) / (width * height));
    };
    if (extent.width != complete.width) {
        for (int row = 0; row < complete.height; ++row)
            guide.ptr<Pixel>(row)[complete.width] = partial(complete.width, row);
    }
    if (extent.height != complete.height) {
        auto* last = guide.ptr<Pixel>(complete.height);
        for (int col = 0; col < extent.width; ++col)
            last[col] = partial(col, complete.height);
    }
}

bool try_sample_gray4x4(const cv::Mat& gray, cv::Mat& area, cv::Mat& guide,
                        QuarterGuideSample sample) {
    if (gray.empty() || gray.cols % 64 != 0 || gray.rows % 4 != 0 ||
        std::fegetround() != FE_TONEAREST)
        return false;
    average_gray4x4(gray, area);
    if (sample == QuarterGuideSample::central_area)
        sample_area4(gray, guide);
    else
        cv::resize(gray, guide, area.size(), 0, 0, cv::INTER_NEAREST_EXACT);
    return true;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
