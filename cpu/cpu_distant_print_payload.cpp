// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_options.hpp"
#include "tag_decode.hpp"

#include <algorithm>

namespace aruco3cuda::cpu::detail {
namespace {
namespace tag = apriltag_small_cpu::detail;

// A coarse affine grid accepts most textured candidates without building a homography.
bool distinct_payload(const cv::Mat& image, const tag::Quad& corners,
                      const CpuDistantPayloadOptions& options) {
    int low = 255, high = 0;
    constexpr float step = 1.F / 6.F;
    for (int j = 0; j < 4 && high - low < options.maximum_span_; ++j) {
        const float v = (j + 1.5F) * step;
        const auto left = corners[0] + v * (corners[3] - corners[0]);
        const auto advance = (corners[1] + v * (corners[2] - corners[1]) - left) * step;
        for (int i = 0; i < 4; ++i) {
            const auto q = left + (i + 1.5F) * advance;
            const int value = image.ptr<std::uint8_t>(cvRound(q.y))[cvRound(q.x)];
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    return high - low >= std::clamp(high / options.peak_luma_divisor_, options.minimum_span_,
                                    options.maximum_span_);
}
}  // namespace

bool DistantPrintRegions::supports_payload(const cv::Mat& image, const tag::Quad& corners,
                                           int shortest_extent) const {
    if (!options_.payload_ || distinct_payload(image, corners, *options_.payload_))
        return true;
    const auto& config = *options_.payload_;
    tag::Projection projection;
    if (!tag::project(corners, projection))
        return false;
    std::array<std::array<int, 6>, 6> samples;
    int low = 255, high = 0;
    bool rises_x = false, falls_x = false, rises_y = false, falls_y = false;
    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 6; ++i) {
            const float u = (i + 1.5F) / 8, v = (j + 1.5F) / 8;
            const float z = 1 + projection.z_x * u + projection.z_y * v;
            if (z < 1e-5F)
                return true;
            const auto q = (projection.initial + u * projection.x + v * projection.y) / z;
            const int x = std::clamp(cvRound(q.x), 0, image.cols - 1);
            const int y = std::clamp(cvRound(q.y), 0, image.rows - 1);
            const int value = image.ptr<std::uint8_t>(y)[x];
            samples[j][i] = value;
            low = std::min(low, value);
            high = std::max(high, value);
            if (i != 0) {
                rises_x |= value > samples[j][i - 1];
                falls_x |= value < samples[j][i - 1];
            }
            if (j != 0) {
                rises_y |= value > samples[j - 1][i];
                falls_y |= value < samples[j - 1][i];
            }
        }
    }
    if (high - low < config.minimum_cell_span_ || !rises_x || !falls_x || !rises_y || !falls_y)
        return false;
    const int middle = (low + high) / 2;
    int horizontal = 0, vertical = 0;
    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 6; ++i) {
            const bool ink = samples[j][i] <= middle;
            if (i)
                horizontal += (samples[j][i - 1] <= middle) != ink;
            if (j)
                vertical += (samples[j - 1][i] <= middle) != ink;
        }
    }
    const int required = shortest_extent < config.small_side_px_ ? config.small_transitions_
                                                                 : config.large_transitions_;
    return std::min(horizontal, vertical) >= required;
}
}  // namespace aruco3cuda::cpu::detail
