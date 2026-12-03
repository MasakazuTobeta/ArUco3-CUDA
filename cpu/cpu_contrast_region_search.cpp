// SPDX-License-Identifier: Apache-2.0
#include "cpu_contrast_region_search.hpp"

#include "cpu_exposure_bracket.hpp"
#include "grid_alignment.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace aruco3cuda::cpu::detail {
namespace {
using Corners = std::vector<cv::Point2f>;

std::size_t matching_observation(const CpuResult& result, int id, const Corners& quad) {
    const cv::Point2f center = (quad[0] + quad[2]) * .5F;
    const double radius = .25 * cv::norm(quad[0] - quad[2]);
    for (std::size_t i = 0; i < result.ids_.size(); ++i) {
        const auto& other = result.corners_[i];
        if (result.ids_[i] == id && cv::norm(center - (other[0] + other[2]) * .5F) < radius)
            return i;
    }
    return result.ids_.size();
}

int percentile(const std::array<int, 256>& counts, int rank) {
    int sum = 0;
    for (int i = 0; i < 256; ++i) {
        sum += counts[i];
        if (sum >= rank)
            return i;
    }
    return 255;
}
}  // namespace

CpuContrastRegionSearch::CpuContrastRegionSearch(const CpuContrastRegionOptions& options)
    : options_(options) {
    if (!(options.default_marker_length_ratio_ >= 0 && options.default_marker_length_ratio_ <= 1) ||
        options.sample_step_px_ < 2 || options.sample_step_px_ > 256 ||
        options.background_tail_percent_ < 1 || options.background_tail_percent_ >= 50 ||
        options.minimum_background_luma_ < 0 || options.maximum_background_luma_ > 255 ||
        options.minimum_background_luma_ >= options.maximum_background_luma_ ||
        options.maximum_background_span_ < 0 || options.maximum_background_span_ > 255 ||
        options.excursion_levels_ <= 0 || options.excursion_levels_ > 255 ||
        options.minimum_extent_samples_ < 2 || options.minimum_extent_samples_ > 1024 ||
        !(options.maximum_region_fraction_ > 0 && options.maximum_region_fraction_ <= 1) ||
        !(options.maximum_aspect_ratio_ >= 1 && options.maximum_aspect_ratio_ <= 128) ||
        options.padding_samples_ < 0 || options.padding_samples_ > 16)
        throw std::invalid_argument("invalid contrast-region guide or luminance thresholds");
    DetectorConfig config;
    CpuOptions detector_options;
    configure_exposure_bracket(config, detector_options);
    std::string message;
    if (this->detector_.initialize("DICT_APRILTAG_36h11", config, &message, detector_options) !=
        Status::kOk)
        throw std::invalid_argument(message);
}

bool CpuContrastRegionSearch::find_field(const cv::Mat& gray, int& dark, int& bright) {
    const int step = this->options_.sample_step_px_;
    const cv::Size size{(gray.cols + step - 1) / step, (gray.rows + step - 1) / step};
    cv::resize(gray, this->guide_, size, 0, 0, cv::INTER_NEAREST);
    std::array<int, 256> counts{};
    for (int y = 0; y < size.height; ++y) {
        const auto* row = this->guide_.ptr<uchar>(y);
        for (int x = 0; x < size.width; ++x)
            ++counts[row[x]];
    }
    const int tail = std::max(1, static_cast<int>(static_cast<std::int64_t>(size.area()) *
                                                  this->options_.background_tail_percent_ / 100));
    const int low = percentile(counts, tail);
    const int high = percentile(counts, size.area() - tail + 1);
    dark = low - this->options_.excursion_levels_;
    bright = high + this->options_.excursion_levels_;
    return low >= this->options_.minimum_background_luma_ &&
           high <= this->options_.maximum_background_luma_ &&
           high - low <= this->options_.maximum_background_span_ && dark > 0 && bright < 255;
}

bool CpuContrastRegionSearch::read_region(const cv::Mat& gray, const cv::Rect& box, int dark,
                                          int bright) {
    const int smaller = std::min(box.width, box.height), larger = std::max(box.width, box.height);
    if (smaller < this->options_.minimum_extent_samples_ ||
        larger > this->options_.maximum_aspect_ratio_ * smaller ||
        box.area() > this->options_.maximum_region_fraction_ * this->guide_.total())
        return false;
    double low, high;
    cv::minMaxLoc(this->guide_(box), &low, &high);
    if (low >= dark || high <= bright)
        return false;
    const int step = this->options_.sample_step_px_;
    const int pad = step * this->options_.padding_samples_;
    cv::Rect source{box.x * step - pad, box.y * step - pad, box.width * step + 2 * pad,
                    box.height * step + 2 * pad};
    source &= cv::Rect({}, gray.size());
    CpuResult markers;
    if (this->detector_.detect(gray(source), &markers) != Status::kOk)
        return false;
    this->pending_.candidate_count_ += markers.candidate_count_;
    this->pending_.rejected_count_ += markers.rejected_count_;
    if (markers.ids_.empty())
        return false;
    std::vector<cv::Rect> footprints;
    for (std::size_t i = 0; i < markers.ids_.size(); ++i) {
        auto& corners = markers.corners_[i];
        for (auto& corner : corners)
            corner += cv::Point2f(source.tl());
        auto footprint = cv::boundingRect(corners);
        footprints.push_back(footprint + cv::Size(2 * step, 2 * step) - cv::Point(step, step));
        if (matching_observation(this->pending_, markers.ids_[i], corners) ==
            this->pending_.ids_.size()) {
            this->pending_.ids_.push_back(markers.ids_[i]);
            this->pending_.corners_.push_back(std::move(corners));
        }
    }
    // A bright surround can extend well beyond a print. An unexplained dark border in
    // the same component may belong to a neighboring print and requires ordinary search.
    for (int y = box.y; y < box.y + box.height; ++y) {
        const auto* row = this->guide_.ptr<uchar>(y);
        for (int x = box.x; x < box.x + box.width; ++x) {
            if (row[x] >= dark)
                continue;
            const cv::Point native{
                    static_cast<int>(static_cast<std::int64_t>(x) * gray.cols / this->guide_.cols),
                    static_cast<int>(static_cast<std::int64_t>(y) * gray.rows / this->guide_.rows)};
            if (std::none_of(footprints.begin(), footprints.end(),
                             [&](const cv::Rect& area) { return area.contains(native); }))
                return false;
        }
    }
    return true;
}

bool CpuContrastRegionSearch::detect(const cv::Mat& gray, CpuVideoResult& out) {
    this->reset();
    int dark, bright;
    if (!this->find_field(gray, dark, bright))
        return false;
    this->eligible_ = true;
    cv::inRange(this->guide_, dark, bright, this->mask_);
    cv::bitwise_not(this->mask_, this->mask_);
    cv::dilate(this->mask_, this->mask_, cv::Mat());
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(this->mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    bool complete = true;
    for (const auto& contour : contours) {
        if (!this->read_region(gray, cv::boundingRect(contour), dark, bright))
            complete = false;
    }
    if (!complete || this->pending_.ids_.empty())
        return false;
    out = {};
    out.full_frame_ = true;
    this->supplement(gray, out);
    return true;
}

void CpuContrastRegionSearch::supplement(const cv::Mat& gray, CpuVideoResult& out) {
    if (!this->eligible_)
        return;
    auto& current = out.detections_;
    current.candidate_count_ += this->pending_.candidate_count_;
    current.rejected_count_ += this->pending_.rejected_count_;
    for (std::size_t i = 0; i < this->pending_.ids_.size(); ++i) {
        const int id = this->pending_.ids_[i];
        auto& corners = this->pending_.corners_[i];
        const auto match = matching_observation(current, id, corners);
        apriltag_small_cpu::Detection tag{id, {}, 0};
        std::copy_n(corners.begin(), 4, tag.corners_px_.begin());
        const bool refined = apriltag_small_cpu::detail::try_align_curved_grid(gray, tag);
        if (match < current.ids_.size()) {
            if (refined)
                std::copy_n(tag.corners_px_.begin(), 4, current.corners_[match].begin());
        } else {
            if (refined)
                std::copy_n(tag.corners_px_.begin(), 4, corners.begin());
            current.ids_.push_back(id);
            current.corners_.push_back(std::move(corners));
        }
    }
    this->reset();
}

void CpuContrastRegionSearch::reset() noexcept {
    this->eligible_ = false;
    this->pending_.ids_.clear();
    this->pending_.corners_.clear();
    this->pending_.candidate_count_ = 0;
    this->pending_.rejected_count_ = 0;
}
}  // namespace aruco3cuda::cpu::detail
