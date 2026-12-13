// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_patch_threshold.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {

// Read tag36h11 directly from the current source quad and keep its true Hamming distance.
class PrintReader {
public:
    Decode rectify(const cv::Mat& gray, const Quad& quad) {
        // Some OpenCV warp backends use signed 16-bit source indices. The
        // source-native sampler and ordinary detector cover the largest extent.
        constexpr int index_limit = std::numeric_limits<short>::max();
        if (gray.cols >= index_limit || gray.rows >= index_limit)
            return {};
        static const std::array<cv::Point2f, 4> destination = {
                {{0, 0}, {23, 0}, {23, 23}, {0, 23}}};
        const auto transform = cv::getPerspectiveTransform(quad.data(), destination.data());
        cv::warpPerspective(gray, this->canonical_, transform, {24, 24}, cv::INTER_NEAREST);
        if (!has_contrast())
            return {};
        const auto compact_cutoff = cpu::detail::small_patch_otsu(this->canonical_);
        if (!compact_cutoff)
            return {};
        const int cutoff = *compact_cutoff;
        return this->decode_canonical(cutoff);
    }

    static Decode read_interior(const cv::Mat& gray, const std::vector<cv::Point2f>& quad,
                                const cpu::CpuNativeTileOptions& options) {
        const auto packed = cpu::detail::read_small_tag36h11(gray, quad, options,
                                                             options.subpixel_max_border_errors_);
        if (!packed)
            return {};
        std::uint64_t word = 0;
        for (int i = 0; i < 36; ++i) {
            const int base = i / 8 * 8;
            const int bit = base + std::min(8, 36 - base) - 1 - i % 8;
            word |= ((*packed >> bit) & 1) << i;
        }
        return match(word, 1);
    }

private:
    Decode decode_canonical(int cutoff) const {
        int border_errors = 0;
        std::uint64_t word = 0;
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) {
                const bool white =
                        this->canonical_.ptr<std::uint8_t>(3 * y + 1)[3 * x + 1] > cutoff;
                if (x == 0 || x == 7 || y == 0 || y == 7)
                    border_errors += white;
                else if (white)
                    word |= std::uint64_t{1} << ((y - 1) * 6 + x - 1);
            }
        return border_errors <= 12 ? match(word, 3) : Decode{};
    }

    bool has_contrast() const {
        if (!cpu::detail::sampled_patch_has_contrast(this->canonical_, 1, 5)) {
            cv::Scalar mean, deviation;
            cv::meanStdDev(this->canonical_({1, 1, 22, 22}), mean, deviation);
            if (deviation[0] < 5)
                return false;
        }
        return true;
    }

    static Decode match(std::uint64_t word, int maximum) {
        const auto [entry, distance] = CodeIndex::match(word, maximum);
        return entry >= 0 && distance <= maximum ? Decode{entry / 4, entry % 4, distance, true}
                                                 : Decode{};
    }

    cv::Mat canonical_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
