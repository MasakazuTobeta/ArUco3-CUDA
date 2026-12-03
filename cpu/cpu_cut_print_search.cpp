// SPDX-License-Identifier: Apache-2.0
#include "cpu_cut_print_search.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include "cpu_registered_print.hpp"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
float luma(const cv::Mat& gray, cv::Point2f point) {
    const int x = cvFloor(point.x), y = cvFloor(point.y);
    const float fx = point.x - x, fy = point.y - y;
    const auto* upper = gray.ptr<uchar>(y) + x;
    const auto* lower = gray.ptr<uchar>(y + 1) + x;
    return (1 - fy) * ((1 - fx) * upper[0] + fx * upper[1]) +
           fy * ((1 - fx) * lower[0] + fx * lower[1]);
}

struct Line {
    cv::Point2f center, direction;
};

bool fit_edge(const cv::Mat& gray, cv::Point2f start, cv::Point2f end, Line& line) {
    auto direction = end - start;
    const float length = static_cast<float>(cv::norm(direction));
    if (length < 8 || length > 70)
        return false;
    direction *= 1.F / length;
    const cv::Point2f normal(-direction.y, direction.x);
    const float span = std::clamp(length * .085F, 1.15F, 2.8F);
    double count = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < static_cast<int>(length * .8F); ++i) {
        const float x = i + .1F * length;
        const auto center = start + direction * x;
        if (center.x < 5 || center.y < 5 || center.x + 5 >= gray.cols || center.y + 5 >= gray.rows)
            return false;
        const float light = luma(gray, center - normal * span);
        const float dark = luma(gray, center + normal * span);
        if (light - dark < 22)
            continue;
        const float midpoint = .5F * (light + dark);
        float previous = light;
        for (float t = -span + .25F; t <= span; t += .25F) {
            const float value = luma(gray, center + normal * t);
            if (previous >= midpoint && value <= midpoint && previous > value) {
                const double shift = static_cast<double>(
                        t - .25F + .25F * (previous - midpoint) / (previous - value));
                if (std::abs(shift) < 1.5) {
                    const double z = static_cast<double>(x - length / 2);
                    ++count;
                    sx += z;
                    sy += shift;
                    sxx += z * z;
                    sxy += z * shift;
                }
                break;
            }
            previous = value;
        }
    }
    const double determinant = count * sxx - sx * sx;
    if (count < 4 || determinant < 1)
        return false;
    const auto slope = static_cast<float>((count * sxy - sx * sy) / determinant);
    line.center = start + direction * (.5F * length) +
                  normal * static_cast<float>((sy - static_cast<double>(slope) * sx) / count);
    line.direction = direction + normal * slope;
    return true;
}

void fit_small_print(const cv::Mat& gray, std::vector<cv::Point2f>& corners) {
    for (int pass = 0; pass < 2; ++pass) {
        std::array<Line, 4> lines;
        for (int i = 0; i < 4; ++i)
            if (!fit_edge(gray, corners[i], corners[(i + 1) % 4], lines[i]))
                return;
        auto next = corners;
        for (int i = 0; i < 4; ++i) {
            const auto& a = lines[i];
            const auto& b = lines[(i + 3) % 4];
            const double cross = a.direction.cross(b.direction);
            if (std::abs(cross) < .4)
                return;
            next[i] = a.center +
                      a.direction *
                              static_cast<float>((b.center - a.center).cross(b.direction) / cross);
            if (cv::norm(next[i] - corners[i]) > 1.8)
                return;
        }
        corners.swap(next);
    }
}
}  // namespace

bool valid_cut_print_options(const CpuCutPrintOptions& o) noexcept {
    return o.maximum_frame_pixels_ > 0 && o.changed_luma_ >= 0 && o.changed_luma_ < 255 &&
           o.supplemental_changed_samples_ >= 1 &&
           o.minimum_changed_samples_ >= o.supplemental_changed_samples_ &&
           o.minimum_changed_samples_ <= 256 && o.cuts_per_eight_frames_ >= 1 &&
           o.cuts_per_eight_frames_ <= 8 && o.minimum_background_ >= 0 &&
           o.minimum_background_ < o.maximum_background_ && o.maximum_background_ <= 255 &&
           o.ink_margin_ >= 1 && o.ink_margin_ <= 255 && o.maximum_proposals_ >= 1 &&
           o.maximum_proposals_ <= 128 && o.maximum_side_samples_ >= 3 &&
           o.maximum_side_samples_ <= 128;
}

void CpuCutPrintSearch::reset() noexcept {
    previous_size_ = {};
    cuts_ = supplemental_cuts_ = 0;
    startup_frames_ = 0;
    replace_ = false;
}

bool CpuCutPrintSearch::repeated_cuts(const cv::Mat& gray) {
    const bool comparable = previous_size_ == gray.size();
    unsigned changed = 0;
    for (int i = 0; i < 256; ++i) {
        const int y = (2 * (i / 16) + 1) * gray.rows / 32;
        const int x = (2 * (i % 16) + 1) * gray.cols / 32;
        const auto current = gray.ptr<uchar>(y)[x];
        changed += std::abs(current - previous_[i]) > options_.changed_luma_;
        previous_[i] = current;
    }
    previous_size_ = gray.size();
    if (!comparable) {
        cuts_ = supplemental_cuts_ = 0;
        startup_frames_ = 0;
    }
    const auto update_history = [&](unsigned& history, int threshold) {
        history = ((history << 1) | (comparable && changed >= static_cast<unsigned>(threshold))) &
                  255U;
        int count = 0;
        for (unsigned bits = history; bits; bits &= bits - 1)
            ++count;
        return count >= options_.cuts_per_eight_frames_;
    };
    replace_ = update_history(cuts_, options_.minimum_changed_samples_);
    const bool supplement =
            update_history(supplemental_cuts_, options_.supplemental_changed_samples_);
    const bool starting = startup_frames_ < 3;
    if (starting)
        ++startup_frames_;
    return replace_ || supplement || starting;
}

bool CpuCutPrintSearch::background_eligible(const cv::Mat& gray) const {
    int count = 0, low = 0, high = 0, minimum = 255, maximum = 0;
    for (int y = 9; y < gray.rows; y += 27) {
        for (int x = 11; x < gray.cols; x += 29) {
            const int value = gray.ptr<uchar>(y)[x];
            low += value < options_.minimum_background_;
            high += value > options_.maximum_background_;
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
            ++count;
        }
    }
    return count && low * 70 < count && high * 70 < count && maximum - minimum >= 14;
}

bool CpuCutPrintSearch::locate(const cv::Mat& gray) {
    std::array<int, 256> histogram{};
    int samples = 0, rough = 0;
    for (int y = 1; y < gray.rows; y += 15) {
        const auto* row = gray.ptr<uchar>(y);
        for (int x = 1; x + 3 < gray.cols; x += 15) {
            ++histogram[row[x]];
            rough += std::abs(row[x] - row[x + 3]) > 65;
            ++samples;
        }
    }
    if (rough * 150 > samples)
        return false;
    int low = 0, accumulated = 0;
    while (low < 255 && (accumulated += histogram[low]) < std::max(1, samples / 200))
        ++low;
    const int cutoff = low - options_.ink_margin_;
    if (cutoff < 0)
        return false;
    groups_.clear();
    const auto add = [&](int x, int y) {
        for (auto it = groups_.rbegin(); it != groups_.rend(); ++it) {
            if (y <= it->br().y + 2 && x >= it->x - 3 && x <= it->br().x + 2) {
                *it |= cv::Rect(x, y, 1, 1);
                return;
            }
        }
        groups_.emplace_back(x, y, 1, 1);
    };
    for (int y = 0; y < gray.rows; y += 3) {
        const auto* row = gray.ptr<uchar>(y);
        int x = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; x + 48 <= gray.cols; x += 48) {
            if (vminvq_u8(vld3q_u8(row + x).val[0]) > cutoff)
                continue;
            for (int offset = 0; offset < 48; offset += 3)
                if (row[x + offset] <= cutoff)
                    add((x + offset) / 3, y / 3);
        }
#elif defined(__SSE2__)
        const auto threshold = _mm_set1_epi8(static_cast<char>(cutoff));
        for (; x + 48 <= gray.cols; x += 48) {
            const auto* block = reinterpret_cast<const __m128i*>(row + x);
            const auto minimum = _mm_min_epu8(
                    _mm_loadu_si128(block),
                    _mm_min_epu8(_mm_loadu_si128(block + 1), _mm_loadu_si128(block + 2)));
            if (!_mm_movemask_epi8(
                        _mm_cmpeq_epi8(_mm_subs_epu8(minimum, threshold), _mm_setzero_si128())))
                continue;
            for (int offset = 0; offset < 48; offset += 3)
                if (row[x + offset] <= cutoff)
                    add((x + offset) / 3, y / 3);
        }
#endif
        for (; x < gray.cols; x += 3)
            if (row[x] <= cutoff)
                add(x / 3, y / 3);
        if (groups_.size() > 128)
            return false;
    }
    // Join separate dark runs belonging to the same printed border.
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        for (std::size_t j = i + 1; j < groups_.size();) {
            const auto padded = groups_[i] + cv::Size(6, 6) - cv::Point(3, 3);
            if ((padded & groups_[j]).empty()) {
                ++j;
            } else {
                groups_[i] |= groups_[j];
                groups_.erase(groups_.begin() + static_cast<std::ptrdiff_t>(j));
                j = i + 1;
            }
        }
    }
    groups_.erase(std::remove_if(groups_.begin(), groups_.end(),
                                 [](cv::Rect region) { return region.area() < 3; }),
                  groups_.end());
    if (groups_.empty() || groups_.size() > static_cast<std::size_t>(options_.maximum_proposals_))
        return false;
    for (const auto& region : groups_) {
        if (std::max(region.width, region.height) > options_.maximum_side_samples_ ||
            region.x < 4 || region.y < 4 || (region.br().x + 4) * 3 >= gray.cols ||
            (region.br().y + 4) * 3 >= gray.rows)
            return false;
    }
    return true;
}

bool CpuCutPrintSearch::detect(const cv::Mat& gray, CpuDetector& native, CpuResult& result) {
    if (gray.total() > options_.maximum_frame_pixels_) {
        reset();
        return false;
    }
    if (!repeated_cuts(gray) || !background_eligible(gray) || !locate(gray))
        return false;
    CpuResult acquired;
    for (const auto& region : groups_) {
        const auto padded = cv::Rect((region.x - 5) * 3, (region.y - 5) * 3,
                                     (region.width + 10) * 3, (region.height + 10) * 3) &
                            cv::Rect({}, gray.size());
        const auto crop = gray(padded);
        CpuResult local;
        read_registered_prints(crop, local);
        int scale = 1;
        if (local.ids_.empty()) {
            scale = 3;
            cv::resize(crop, zoom_, {}, scale, scale, cv::INTER_CUBIC);
            if (native.detect(zoom_, &local) != Status::kOk)
                return false;
        }
        if (local.ids_.empty()) {
            scale = 2;
            cv::resize(crop, zoom_, {}, scale, scale, cv::INTER_LINEAR);
            cv::GaussianBlur(zoom_, zoom_, {3, 3}, .7);
            if (native.detect(zoom_, &local) != Status::kOk)
                return false;
        }
        for (std::size_t i = 0; i < local.ids_.size(); ++i) {
            auto corners = std::move(local.corners_[i]);
            for (auto& p : corners)
                p = (p + cv::Point2f(.5F, .5F)) * (1.F / scale) - cv::Point2f(.5F, .5F) +
                    cv::Point2f(padded.tl());
            refine_registered_print(gray, local.ids_[i], corners);
            fit_small_print(gray, corners);
            acquired.ids_.push_back(local.ids_[i]);
            acquired.corners_.push_back(std::move(corners));
        }
        acquired.candidate_count_ += local.candidate_count_;
        acquired.rejected_count_ += local.rejected_count_;
    }
    if (acquired.ids_.empty())
        return false;
    result = std::move(acquired);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
