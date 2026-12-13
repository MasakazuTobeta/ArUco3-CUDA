// SPDX-License-Identifier: Apache-2.0
#include "motion_regions.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kStride = 4;
constexpr int kTile = 8;
constexpr int kMinimumChangedSamples = 3;
constexpr int kSearchRadius = 14;

void sample(const cv::Mat& frame, cv::Mat& thumbnail, cv::Point phase) {
    thumbnail.create(frame.rows / kStride, frame.cols / kStride, CV_8UC1);
    for (int y = 0; y < thumbnail.rows; ++y) {
        const auto* src = frame.ptr<std::uint8_t>(kStride * y + phase.y);
        auto* dst = thumbnail.ptr<std::uint8_t>(y);
        int x = 0;
#if CV_SIMD128
        for (; x + 16 <= thumbnail.cols; x += 16) {
            cv::v_uint8x16 lanes[4];
            cv::v_load_deinterleave(src + kStride * x, lanes[0], lanes[1], lanes[2], lanes[3]);
            cv::v_store(dst + x, lanes[phase.x]);
        }
#endif
        for (; x < thumbnail.cols; ++x)
            dst[x] = src[kStride * x + phase.x];
    }
}

// Tiles remain anchored to the current thumbnail. Only samples in the overlap can
// contribute, because newly exposed pixels are searched separately at the leading edge.
int count_active_tiles(const cv::Mat& mask, cv::Rect overlap, cv::Size size, cv::Mat& tiles) {
    const auto support = cv::boundingRect(mask);
    if (support.empty())
        return 0;
    const auto changed = support + overlap.tl();
    tiles.create((size.height + kTile - 1) / kTile, (size.width + kTile - 1) / kTile, CV_8UC1);
    tiles.setTo(0);
    int active = 0;
    for (int y = changed.y / kTile; y * kTile < changed.br().y; ++y) {
        auto* row = tiles.ptr<std::uint8_t>(y);
        for (int x = changed.x / kTile; x * kTile < changed.br().x; ++x) {
            const auto tile = cv::Rect(x * kTile, y * kTile, kTile, kTile) & overlap;
            const bool enough = !tile.empty() && cv::countNonZero(mask(tile - overlap.tl())) >=
                                                         kMinimumChangedSamples;
            row[x] = enough ? 255 : 0;
            active += enough;
        }
    }
    return active;
}

}  // namespace

MotionRegions::MotionRegions(int quiet_threshold, int change_threshold, int padding_px,
                             int minimum_close_percent, int maximum_regions)
    : quiet_threshold_(quiet_threshold),
      change_threshold_(change_threshold),
      padding_px_(padding_px),
      minimum_close_percent_(minimum_close_percent),
      maximum_regions_(maximum_regions) {
    if (quiet_threshold < 0 || change_threshold < quiet_threshold || change_threshold > 255 ||
        padding_px < 0 || minimum_close_percent < 0 || minimum_close_percent > 100 ||
        maximum_regions < 0) {
        throw std::invalid_argument("invalid video change-region configuration");
    }
}

void MotionRegions::reset() {
    previous_.release();
    size_ = {};
    phase_ = {};
    last_shift_ = {};
}

namespace {
struct Anchor {
    int x;
    int y;
    int intensity;
};
int collect_anchors(const cv::Mat& previous, cv::Point phase, bool retry,
                    std::array<Anchor, 768>& anchors) {
    const int rows = retry ? 24 : 10;
    const int columns = retry ? 32 : 12;
    const int limit = retry ? static_cast<int>(anchors.size()) : 160;
    int count = 0;
    // A four-thumbnail-pixel margin permits every trial shift in [-14, 14] at every phase.
    for (int y = 4; y < previous.rows - 4; y += std::max(5, previous.rows / rows)) {
        const auto* row = previous.ptr<std::uint8_t>(y);
        const auto* up = previous.ptr<std::uint8_t>(y - 1);
        const auto* down = previous.ptr<std::uint8_t>(y + 1);
        for (int x = 4; x < previous.cols - 4; x += std::max(5, previous.cols / columns)) {
            int contrast = std::abs(row[x + 1] - row[x - 1]) + std::abs(up[x] - down[x]);
            if (contrast >= 6 && count < limit) {
                anchors[count++] = {kStride * x + phase.x, kStride * y + phase.y, row[x]};
            }
        }
    }
    return count;
}

int alignment_cost(const cv::Mat& gray, const Anchor* anchors, int count, cv::Point shift) {
    int sum = 0;
    for (int i = 0; i < count; ++i) {
        const auto& a = anchors[i];
        const int difference = gray.ptr<std::uint8_t>(a.y + shift.y)[a.x + shift.x] - a.intensity;
        sum += std::min(26, std::abs(difference));
    }
    return sum;
}

template <class Check>
void probe_translation_grid(cv::Point origin, int radius, int step, Check check) {
    for (int y = -radius; y <= radius; y += step)
        for (int x = -radius; x <= radius; x += step)
            check(origin + cv::Point(x, y));
}
std::pair<cv::Point, int> best_translation(const cv::Mat& gray, const Anchor* anchors, int count,
                                           const cv::Point* retry_shift, cv::Point last_shift) {
    const auto cost = [&](cv::Point shift) { return alignment_cost(gray, anchors, count, shift); };
    cv::Point shift;
    shift = retry_shift ? *retry_shift : last_shift;
    int best = cost(shift);
    const auto check = [&](cv::Point candidate) {
        if (std::max(std::abs(candidate.x), std::abs(candidate.y)) > kSearchRadius)
            return;
        int trial = cost(candidate);
        if (trial < best) {
            best = trial;
            shift = candidate;
        }
    };
    if (!retry_shift && best > count * 2)
        check({});
    if (retry_shift || best > count * 3)
        probe_translation_grid(shift, 2, 1, check);
    if (!retry_shift && best > count * 5) {
        probe_translation_grid({}, 12, 4, check);
        probe_translation_grid(shift, 2, 1, check);
    }
    return {shift, best};
}
}  // namespace

MotionRegions::Alignment MotionRegions::align(const cv::Mat& gray,
                                              const cv::Point* retry_shift) const {
    std::array<Anchor, 768> anchors;
    const int count =
            collect_anchors(this->previous_, this->phase_, retry_shift != nullptr, anchors);
    Alignment result;
    if (count < 8) {
        result.reliable = !retry_shift;
        return result;
    }

    const auto [shift, best] =
            best_translation(gray, anchors.data(), count, retry_shift, this->last_shift_);
    result.shift = shift;
    std::array<int, 768> differences;
    for (int i = 0; i < count; ++i) {
        const auto& a = anchors[i];
        differences[i] =
                gray.ptr<std::uint8_t>(a.y + result.shift.y)[a.x + result.shift.x] - a.intensity;
    }
    auto middle = differences.begin() + count / 2;
    const auto end = differences.begin() + count;
    std::nth_element(differences.begin(), middle, end);
    result.exposure = *middle;
    const auto close = std::count_if(differences.begin(), end,
                                     [&](int d) { return std::abs(d - result.exposure) <= 3; });
    result.quiet = close * 10 >= count * 9;
    result.reliable = best <= count * 9 && close * 100 >= count * minimum_close_percent_;
    return result;
}

bool MotionRegions::regions(cv::Size image_size, cv::Rect overlap, cv::Point phase, int threshold,
                            std::vector<cv::Rect>& changed) {
    cv::compare(this->difference_, threshold, this->change_mask_, cv::CMP_GT);
    const int active =
            count_active_tiles(this->change_mask_, overlap, this->current_.size(), this->tiles_);
    if (!active)
        return true;
    if (static_cast<std::size_t>(active) * 5 > tiles_.total())
        return false;
    cv::findContours(tiles_, contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours_.size() > maximum_regions_)
        return false;
    const auto clamp = [](std::int64_t v, int upper) {
        return static_cast<int>(std::clamp<std::int64_t>(v, 0, upper));
    };
    std::int64_t area = 0;
    for (const auto& contour : contours_) {
        cv::Rect r = cv::boundingRect(contour);
        constexpr std::int64_t tile_pixels = kStride * kTile;
        const int x0 = clamp(tile_pixels * r.x + phase.x - padding_px_, image_size.width);
        const int y0 = clamp(tile_pixels * r.y + phase.y - padding_px_, image_size.height);
        const int x1 =
                clamp(tile_pixels * (r.x + r.width) + phase.x + padding_px_, image_size.width);
        const int y1 =
                clamp(tile_pixels * (r.y + r.height) + phase.y + padding_px_, image_size.height);
        changed.emplace_back(x0, y0, x1 - x0, y1 - y0);
        area += std::int64_t{x1 - x0} * (y1 - y0);
    }
    return static_cast<double>(area) < .23 * image_size.width * image_size.height;
}

bool MotionRegions::locate(const cv::Mat& gray, const Alignment& alignment, cv::Point& phase,
                           std::vector<cv::Rect>& changed, bool& has_overlap) {
    bool use_regions = false;
    has_overlap = false;
    cv::Point offset = phase_ + alignment.shift;
    phase = {(offset.x % kStride + kStride) % kStride, (offset.y % kStride + kStride) % kStride};
    cv::Point shift{(offset.x - phase.x) / kStride, (offset.y - phase.y) / kStride};
    sample(gray, current_, phase);
    const cv::Rect whole({}, current_.size());
    const cv::Rect overlap = whole & (whole + shift);
    if (!overlap.empty()) {
        has_overlap = true;
        const cv::Mat previous_overlap = previous_(overlap - shift);
        const bool adjust = std::abs(alignment.exposure) > 2;
        if (adjust)
            cv::add(previous_overlap, cv::Scalar(alignment.exposure), adjusted_);
        cv::absdiff(this->current_(overlap), adjust ? adjusted_ : previous_overlap,
                    this->difference_);
        const int threshold = alignment.quiet ? quiet_threshold_ : change_threshold_;
        use_regions = regions(gray.size(), overlap, phase, threshold, changed);
        if (!use_regions && threshold < change_threshold_) {
            changed.clear();
            use_regions = regions(gray.size(), overlap, phase, change_threshold_, changed);
        }
    }
    return use_regions;
}

bool MotionRegions::locate_with_retry(const cv::Mat& gray, Alignment& alignment, cv::Point& phase,
                                      std::vector<cv::Rect>& changed, bool* reliable_overlap) {
    bool has_overlap = false;
    bool use_regions = locate(gray, alignment, phase, changed, has_overlap);
    // Uniform patches can make the previous shift cheap despite a one- or two-pixel
    // error. Only expand the translation search if the residual would force discovery.
    if (!use_regions && has_overlap) {
        const Alignment candidate = align(gray, &alignment.shift);
        if (candidate.reliable && candidate.shift != alignment.shift) {
            alignment = candidate;
            changed.clear();
            use_regions = locate(gray, alignment, phase, changed, has_overlap);
        }
    }
    if (reliable_overlap)
        *reliable_overlap = has_overlap;
    return use_regions;
}

bool MotionRegions::can_compare(cv::Size size, bool force_full) const {
    return !force_full && !this->previous_.empty() && this->size_ == size;
}

void MotionRegions::advance(cv::Size size, cv::Point phase, bool compare, cv::Point shift) {
    // Periodic discovery keeps the translation estimate, while changing image size starts a new
    // sequence.
    if (compare)
        last_shift_ = shift;
    else if (size_ != size)
        last_shift_ = {};
    phase_ = phase;
    size_ = size;
    std::swap(previous_, current_);
}

bool MotionRegions::update(const cv::Mat& gray, bool force_full, cv::Point& translation,
                           std::vector<cv::Rect>& changed, bool* reliable_overlap) {
    CV_Assert(gray.dims == 2 && !gray.empty() && gray.type() == CV_8UC1);
    if (reliable_overlap)
        *reliable_overlap = false;
    translation = {};
    changed.clear();
    if (std::min(gray.rows, gray.cols) < kStride) {
        reset();
        return false;
    }

    cv::Point phase;
    bool use_regions = false;
    const bool compare = this->can_compare(gray.size(), force_full);
    Alignment alignment = compare ? this->align(gray) : Alignment{{}, 0, true, false};
    if (alignment.reliable) {
        use_regions = this->locate_with_retry(gray, alignment, phase, changed, reliable_overlap);
        translation = alignment.shift;
    } else {
        sample(gray, current_, phase);
    }
    if (!use_regions)
        changed.clear();
    this->advance(gray.size(), phase, compare, alignment.shift);
    return use_regions;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
