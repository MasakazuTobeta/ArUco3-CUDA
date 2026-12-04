// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "cpu_returning_view_options.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace aruco3cuda::cpu::detail {
/// Localize returning-view prints on a reduced guide and read current source crops.
/// Ownership: owns guide, contour and crop workspaces and copies the crop callback.
/// Synchronization: calls are synchronous and each stream uses its own guide.
/// Example input: a known Gray8 view with a changed print.
/// Example output: canonical current-frame detections with verified payload bits.
class ReturningViewGuide {
public:
    using Detections = std::vector<apriltag_small_cpu::Detection>;
    using CropReader = std::function<bool(const cv::Mat&, bool, Detections&)>;
    ReturningViewGuide(const CpuReturningViewSearchOptions& options, CropReader reader);
    ~ReturningViewGuide();
    void reset() noexcept;
    bool supports(const cv::Mat& image) const noexcept;
    bool detect(const cv::Mat& image, bool first_view, Detections& result, int slot,
                std::uint64_t generation);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aruco3cuda::cpu::detail
