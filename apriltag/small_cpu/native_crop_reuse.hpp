// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "native_crop.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <tuple>

namespace aruco3cuda::apriltag_small_cpu::detail {

// Reuse only a result whose complete native input view equals current pixels.
class NativeCropReuse {
public:
    void begin_frame(cv::Size size) {
        if (size != this->size_) {
            reset();
            this->size_ = size;
        }
        this->previous_.swap(this->current_);
        this->current_.clear();
    }

    void reset() noexcept {
        this->previous_.clear();
        this->current_.clear();
        this->size_ = {};
    }

    std::optional<Detection> find(const cv::Mat& gray, const Quad& rough, int level,
                                  const FieldCropConfig& config = {}, int primary = -1) {
        const auto center = .25F * (rough[0] + rough[1] + rough[2] + rough[3]);
        const auto bounds = cv::boundingRect(rough);
        const int side = std::max(bounds.width, bounds.height);
        if (side < 6 || side > 40)
            return std::nullopt;
        // The reader cannot sample outside its owned, padded image.
        const int radius = side + 12;
        const cv::Rect box = cv::Rect(cvRound(center.x) - radius, cvRound(center.y) - radius,
                                      2 * radius + 1, 2 * radius + 1) &
                             cv::Rect({}, gray.size());
        if (box.empty())
            return std::nullopt;
        const cv::Mat roi = gray(box);
        const auto local = center - cv::Point2f(box.tl());
        const auto read = [&](const cv::Mat& image) {
            return this->reader_.find(image, local, side, config.minimum_decode_contrast_, level,
                                      config.maximum_tiny_side_px_, primary);
        };
        if (config.maximum_cached_crops_ == 0)
            return to_absolute(read(roi), box.tl());
        const auto key = std::make_tuple(box.x, box.y, local.x, local.y, side, level,
                                         config.minimum_decode_contrast_,
                                         config.maximum_tiny_side_px_, primary);
        auto it = this->current_.find(key);
        if (it == this->current_.end()) {
            if (this->current_.size() >= config.maximum_cached_crops_)
                return to_absolute(read(roi), box.tl());
            it = this->current_.try_emplace(key).first;
            const auto old = this->previous_.find(key);
            if (old != this->previous_.end())
                it->second = std::move(old->second);
        }
        auto& entry = it->second;
        if (!equal(roi, entry.pixels_)) {
            roi.copyTo(entry.pixels_);
            entry.tag_ = read(entry.pixels_);
        }
        return to_absolute(entry.tag_, box.tl());
    }

private:
    using Key = std::tuple<int, int, float, float, int, int, int, int, int>;
    struct Entry {
        cv::Mat pixels_;
        std::optional<Detection> tag_;
    };
    static bool equal(const cv::Mat& a, const cv::Mat& b) {
        if (a.size() != b.size())
            return false;
        for (int row = 0; row < a.rows; ++row)
            if (std::memcmp(a.ptr(row), b.ptr(row), a.cols) != 0)
                return false;
        return true;
    }
    static std::optional<Detection> to_absolute(std::optional<Detection> tag, cv::Point offset) {
        if (tag)
            for (auto& p : tag->corners_px_)
                p += cv::Point2f(offset);
        return tag;
    }
    NativeCropReader reader_;
    cv::Size size_;
    std::map<Key, Entry> previous_, current_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
