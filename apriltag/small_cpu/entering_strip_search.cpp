// SPDX-License-Identifier: Apache-2.0
#include "entering_strip_search.hpp"

#include "gray_view.hpp"
#include "regional_detection.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kEdgeSlackPx = 4;
constexpr int kExposureTile = 40;
constexpr int kExposureStride = 4;
constexpr int kExposureMargin = 80;
constexpr int kExposureVotes = 4;
constexpr int kExposureBin = 16;

constexpr int kSampleStride = 2;
cv::Size sampled_size(const cv::Mat& source) {
    return {(source.cols + kSampleStride - 1) / kSampleStride,
            (source.rows + kSampleStride - 1) / kSampleStride};
}

ComponentConfig strip_components(int threshold) {
    ComponentConfig config;
    config.sample_stride_px_ = kSampleStride;
    config.sampled_contours_ = true;
    config.threshold_ = threshold;
    return config;
}

Config strip_config(int threshold) {
    Config config;
    config.components_ = strip_components(threshold);
    return config;
}

bool touches_seed(const std::vector<cv::Point>& contour, cv::Rect seed) {
    if (contour.size() < 4)
        return false;
    cv::Point previous = contour.back();
    for (auto point : contour) {
        auto start = previous, end = point;
        if (cv::clipLine(seed, start, end))
            return true;
        previous = point;
    }
    return false;
}

}  // namespace

const std::vector<std::vector<cv::Point>>& EnteringContours::find(const cv::Mat& band,
                                                                  int threshold, cv::Rect seed) {
    this->contours_.clear();
    seed &= cv::Rect({}, sampled_size(band));
    if (seed.empty())
        return this->contours_;
    const auto& mask = this->mask_.build_components(band, strip_components(threshold));
    cv::findContours(mask, this->contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    this->contours_.erase(
            std::remove_if(this->contours_.begin(), this->contours_.end(),
                           [&](const auto& contour) { return !touches_seed(contour, seed); }),
            this->contours_.end());
    return this->contours_;
}

EnteringStripSearch::EnteringStripSearch(int width_px, int threshold, int minimum_contrast)
    : width_px_(width_px),
      minimum_contrast_(minimum_contrast),
      threshold_(threshold),
      decoder_(strip_config(threshold)) {
    if (width_px < 0)
        throw std::invalid_argument("Negative video pan strip width");
    if (minimum_contrast < 0 || minimum_contrast > 255)
        throw std::invalid_argument("Invalid video pan photometric contrast");
}

namespace {
// A sharp transition between two plateaus can reveal both printed levels even when
// neither crosses the nominal threshold. Reject gradual ramps and isolated noise.
template <class Pixel>
int exposure_vote_bin(const Pixel& pixel, int along, int inward, int da, int di, int first,
                      int nominal, int minimum_contrast) {
    const int last = pixel(along + 3 * da, inward + 3 * di);
    const int step = std::abs(last - first);
    if (step < minimum_contrast || (first <= nominal) != (last <= nominal))
        return -1;
    const int outer = pixel(along - da, inward - di);
    const int inner = pixel(along + 4 * da, inward + 4 * di);
    if (std::abs(first - outer) + std::abs(last - inner) > step / 6 + 2)
        return -1;
    const auto disagreement = [&](int side) {
        const int a = along + side * di, b = inward + side * da;
        return std::abs(first - pixel(a, b)) + std::abs(last - pixel(a + 3 * da, b + 3 * di));
    };
    if (std::min(disagreement(2), disagreement(-2)) > step / 3 + 3)
        return -1;
    const int bin = (first + last) / (2 * kExposureBin);
    const int threshold = bin * kExposureBin + kExposureBin / 2;
    return (first <= threshold) != (last <= threshold) ? bin : -1;
}

template <class Pixel>
std::array<int, 256 / kExposureBin> exposure_votes(const Pixel& pixel, int tile, int along_size,
                                                   int reach, int nominal, int minimum_contrast) {
    std::array<int, 256 / kExposureBin> votes{};
    const auto vote = [&](int along, int inward, int da, int di, int first) {
        const int bin =
                exposure_vote_bin(pixel, along, inward, da, di, first, nominal, minimum_contrast);
        if (bin >= 0)
            ++votes[bin];
    };
    for (int along = std::max(4, tile); along < std::min(along_size - 5, tile + kExposureTile);
         along += kExposureStride) {
        for (int inward = 2; inward < reach; inward += kExposureStride) {
            const int value = pixel(along, inward);
            vote(along, inward, 1, 0, value);
            vote(along, inward, 0, 1, value);
        }
    }
    return votes;
}
}  // namespace

void EnteringStripSearch::exposure_ranges(const cv::Mat& gray, int shift, bool vertical) {
    this->ranges_.clear();
    const int along_size = vertical ? gray.rows : gray.cols;
    const int across_size = vertical ? gray.cols : gray.rows;
    const int reach = static_cast<int>(
            std::min<std::int64_t>(across_size - 5, std::abs(std::int64_t{shift}) + 14));
    const auto pixel = [&](int along, int inward) {
        const int across = shift > 0 ? inward : across_size - 1 - inward;
        return vertical ? int(gray.ptr<std::uint8_t>(along)[across])
                        : int(gray.ptr<std::uint8_t>(across)[along]);
    };

    for (int tile = 0; tile < along_size; tile += kExposureTile) {
        const auto votes = exposure_votes(pixel, tile, along_size, reach, this->threshold_,
                                          this->minimum_contrast_);
        for (int bin = 0; bin < static_cast<int>(votes.size()); ++bin) {
            if (votes[bin] < kExposureVotes)
                continue;
            int first = std::max(0, tile - kExposureMargin);
            first -= first % kSampleStride;
            const int end = std::min(along_size, tile + kExposureTile + kExposureMargin);
            const int threshold = bin * kExposureBin + kExposureBin / 2;
            auto previous =
                    std::find_if(ranges_.begin(), ranges_.end(), [&](const ExposureRange& r) {
                        return r.threshold == threshold && first <= r.end;
                    });
            if (previous == ranges_.end())
                ranges_.push_back({first, end, threshold});
            else
                previous->end = end;
        }
    }
}

namespace {
cv::Rect entering_seed(const cv::Mat& band, int shift, bool vertical) {
    const auto samples_xy = sampled_size(band);
    const int depth = vertical ? band.cols : band.rows;
    const int reach = static_cast<int>(
            std::min<std::int64_t>(depth, std::abs(std::int64_t{shift}) + kEdgeSlackPx));
    constexpr int stride = kSampleStride;
    // Map bounds measured on the sampled foreground back to native coordinates. Far-edge
    // extents use exclusive ends, including the shortened last sample on odd-sized strips.
    const int samples = vertical ? samples_xy.width : samples_xy.height;
    const int begin = shift > 0 ? 0 : std::max(0, (depth - reach + stride - 1) / stride - 1);
    const int end = shift > 0 ? std::min(samples, reach / stride + 1) : samples;
    return vertical ? cv::Rect(begin, 0, end - begin, samples_xy.height)
                    : cv::Rect(0, begin, samples_xy.width, end - begin);
}
}  // namespace

void EnteringStripSearch::search_edge(const cv::Mat& gray, int shift, bool vertical,
                                      std::vector<Detection>& result) {
    const int extent = vertical ? gray.cols : gray.rows;
    const int depth = std::min(this->width_px_, extent);
    const int origin = shift > 0 ? 0 : extent - depth;
    const auto strip_region = [&](int start, int length) {
        return vertical ? cv::Rect(origin, start, depth, length)
                        : cv::Rect(start, origin, length, depth);
    };
    const auto append = [&](cv::Rect region, int threshold) {
        const auto tags = detect_region(gray, region, [&](const cv::Mat& band) {
            const auto& curves =
                    this->contours_.find(band, threshold, entering_seed(band, shift, vertical));
            return this->decoder_.decode_sampled_contours(band, curves);
        });
        result.insert(result.end(), tags.begin(), tags.end());
    };
    const cv::Rect strip = strip_region(0, vertical ? gray.rows : gray.cols);
    append(strip, this->threshold_);
    if (!this->minimum_contrast_)
        return;
    this->exposure_ranges(gray(strip), shift, vertical);
    for (const auto& range : this->ranges_)
        append(strip_region(range.first, range.end - range.first), range.threshold);
}

std::vector<Detection> EnteringStripSearch::detect(const cv::Mat& gray, cv::Point translation) {
    validate_image(gray);
    std::vector<Detection> result;
    if (!this->width_px_)
        return result;
    if (translation.x)
        this->search_edge(gray, translation.x, true, result);
    if (translation.y)
        this->search_edge(gray, translation.y, false, result);
    return result;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
