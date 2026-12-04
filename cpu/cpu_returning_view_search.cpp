// SPDX-License-Identifier: Apache-2.0
#include "cpu_returning_view_search.hpp"
#include "cpu_returning_view_guide.hpp"

#include <algorithm>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
struct CpuReturningViewSearch::Impl {
    explicit Impl(const CpuReturningViewSearchOptions& options)
        : guide_(options,
                 [this](const cv::Mat& image, bool matte, ReturningViewGuide::Detections& result) {
                     return read(image, matte ? matte_ : patch_, result);
                 }) {
        DetectorConfig config;
        CpuOptions settings;
        configure_native_tiles(config, settings);
        settings.exposure_bracket_->native_tiles_->contrast_floor_ = options.native_crop_contrast_;
        if (patch_.initialize("DICT_APRILTAG_36h11", config, nullptr, settings) != Status::kOk)
            throw std::runtime_error("returning view crop detector initialization failed");
        settings.exposure_bracket_->native_tiles_->contrast_floor_ = options.matte_crop_contrast_;
        settings.exposure_bracket_->native_tiles_->minimum_component_side_ = 4;
        if (matte_.initialize("DICT_APRILTAG_36h11", config, nullptr, settings) != Status::kOk)
            throw std::runtime_error("returning view matte detector initialization failed");
    }

    static bool read(const cv::Mat& image, CpuDetector& reader,
                     ReturningViewGuide::Detections& result) {
        CpuResult current;
        if (reader.detect(image, &current) != Status::kOk)
            return false;
        result.clear();
        result.reserve(current.ids_.size());
        for (std::size_t i = 0; i < current.ids_.size(); ++i) {
            apriltag_small_cpu::Detection detection;
            detection.id_ = current.ids_[i];
            std::copy_n(current.corners_[i].begin(), detection.corners_px_.size(),
                        detection.corners_px_.begin());
            // The shared guide re-verifies every supplied crop word in the current source.
            detection.corrected_bits_ = 0;
            result.push_back(detection);
        }
        return true;
    }

    CpuDetector patch_, matte_;
    ReturningViewGuide guide_;
};
CpuReturningViewSearch::CpuReturningViewSearch(const CpuReturningViewSearchOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}
CpuReturningViewSearch::~CpuReturningViewSearch() = default;
void CpuReturningViewSearch::reset() noexcept {
    impl_->guide_.reset();
}
bool CpuReturningViewSearch::supports(const cv::Mat& image) const noexcept {
    return impl_->guide_.supports(image);
}
bool CpuReturningViewSearch::detect(const cv::Mat& image, bool first_view, CpuResult& result,
                                    int slot, std::uint64_t generation) {
    ReturningViewGuide::Detections current;
    if (!impl_->guide_.detect(image, first_view, current, slot, generation))
        return false;
    result = {};
    result.ids_.reserve(current.size());
    result.corners_.reserve(current.size());
    for (const auto& detection : current) {
        result.ids_.push_back(detection.id_);
        result.corners_.emplace_back(detection.corners_px_.begin(), detection.corners_px_.end());
    }
    return true;
}
}  // namespace aruco3cuda::cpu::detail
