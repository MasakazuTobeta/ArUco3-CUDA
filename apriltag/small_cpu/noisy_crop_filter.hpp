// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {

class NoisyCropFilter {
public:
    // The detector supplies a borrowed source crop and separately owned output.
    void filter(const cv::Mat& source, float sigma, cv::Mat& output) {
        if (can_stream(source, sigma, output)) {
            this->stream(source, output);
            return;
        }
        cv::resize(source, output, {source.cols / 2, source.rows / 2}, 0, 0, cv::INTER_AREA);
        const double blur = static_cast<double>(sigma);
        cv::GaussianBlur(output, output, {3, 3}, blur, blur);
    }

private:
    static bool can_stream(const cv::Mat& source, float sigma, const cv::Mat& output) {
        return sigma == .8F && source.type() == CV_8UC1 && source.cols >= 2 && source.rows >= 2 &&
               ((source.cols | source.rows) & 1) == 0 && !output.isSubmatrix() &&
               source.datastart != output.datastart && cv::useOptimized() &&
               cv::getNumThreads() == 1;
    }

    // The pinned Gray8 Gaussian at sigma .8 uses [61, 134, 61]/256.
    // Round the area samples before filtering and the Gaussian only after both axes.
    static constexpr int kNeighbor = 61;
    static constexpr int kCenter = 134;

    void prepare_row(const cv::Mat& source, int y, int width, std::uint16_t* horizontal) {
        const auto* top = source.ptr<std::uint8_t>(2 * y);
        const auto* bottom = source.ptr<std::uint8_t>(2 * y + 1);
        auto* half = this->half_row_.data() + 1;
        for (int x = 0; x < width; ++x)
            half[x] = (top[2 * x] + top[2 * x + 1] + bottom[2 * x] + bottom[2 * x + 1] + 2) >> 2;
        // REFLECT_101 operates on the resized image, inside the crop.
        half[-1] = half[std::min(1, width - 1)];
        half[width] = half[std::max(0, width - 2)];
        for (int x = 0; x < width; ++x)
            horizontal[x] = kNeighbor * (half[x - 1] + half[x + 1]) + kCenter * half[x];
    }

    void stream(const cv::Mat& source, cv::Mat& output) {
        const int width = source.cols / 2, height = source.rows / 2;
        output.create(height, width, CV_8UC1);
        this->half_row_.resize(width + 2);
        this->horizontal_.resize(3 * width);
        const auto row = [&](int y) { return this->horizontal_.data() + (y % 3) * width; };
        this->prepare_row(source, 0, width, row(0));
        if (height > 1)
            this->prepare_row(source, 1, width, row(1));
        for (int y = 0; y < height; ++y) {
            if (y > 0 && y + 1 < height)
                this->prepare_row(source, y + 1, width, row(y + 1));
            const auto* above = row(y > 0 ? y - 1 : std::min(1, height - 1));
            const auto* center = row(y);
            const auto* below = row(y + 1 < height ? y + 1 : std::max(0, y - 1));
            auto* dst = output.ptr<std::uint8_t>(y);
            for (int x = 0; x < width; ++x) {
                const int sum = kNeighbor * (above[x] + below[x]) + kCenter * center[x];
                dst[x] = (sum + 32768) >> 16;
            }
        }
    }

    std::vector<std::uint8_t> half_row_;
    std::vector<std::uint16_t> horizontal_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
