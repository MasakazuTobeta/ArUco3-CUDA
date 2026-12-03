// SPDX-License-Identifier: Apache-2.0
#include <opencv2/imgproc.hpp>
#include "cpu_detector.hpp"
#include "cpu_registered_print.hpp"
#include "cpu_sparse_ink_region.hpp"
#include "grid_alignment.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace tag = aruco3cuda::apriltag_small_cpu::detail;
namespace {
constexpr std::size_t kMaximumRegions = 8;
bool native_flat_span(const uchar* start, int length, uchar background, int tolerance) {
    int x = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const auto expected = vdupq_n_u8(background);
    uint8x16_t peak = vdupq_n_u8(0);
    for (; x + 16 <= length; x += 16)
        peak = vmaxq_u8(peak, vabdq_u8(vld1q_u8(start + x), expected));
    if (vmaxvq_u8(peak) > tolerance)
        return false;
#elif defined(__SSE2__)
    const __m128i expected = _mm_set1_epi8(static_cast<char>(background));
    const __m128i zero = _mm_setzero_si128();
    __m128i peak = zero;
    for (; x + 16 <= length; x += 16) {
        const __m128i pixels = _mm_loadu_si128(reinterpret_cast<const __m128i*>(start + x));
        const __m128i difference =
                _mm_or_si128(_mm_subs_epu8(pixels, expected), _mm_subs_epu8(expected, pixels));
        peak = _mm_max_epu8(peak, difference);
    }
    const __m128i excess = _mm_subs_epu8(peak, _mm_set1_epi8(static_cast<char>(tolerance)));
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(excess, zero)) != 0xffff)
        return false;
#endif
    for (; x < length; ++x)
        if (std::abs(int(start[x]) - background) > tolerance)
            return false;
    return true;
}

struct Line {
    cv::Point2d point, direction;
};
bool fit_area_edge(const cv::Mat& gray, cv::Point2f a, cv::Point2f b, int support, Line& edge) {
    const bool vertical = std::abs(b.y - a.y) > std::abs(b.x - a.x);
    const float m0 = vertical ? a.y : a.x, m1 = vertical ? b.y : b.x, n0 = vertical ? a.x : a.y,
                n1 = vertical ? b.x : b.y;
    const int sign = (m1 > m0) != vertical ? 1 : -1;
    const int start = cvCeil(std::min(m0, m1) + .18F * std::abs(m1 - m0));
    const int end = cvFloor(std::max(m0, m1) - .18F * std::abs(m1 - m0));
    if (end - start < 7 || start < 0 || end >= (vertical ? gray.rows : gray.cols))
        return false;
    const float slope = (n1 - n0) / (m1 - m0);
    const double mid = (start + end) * .5;
    double w = 0, wx = 0, wy = 0, wxx = 0, wxy = 0;
    int accepted = 0;
    for (int x = start; x <= end; ++x) {
        const float predicted = n0 + (x - m0) * slope;
        const int nearest = cvRound(predicted);
        if (nearest - support - 1 < 0 ||
            nearest + support + 1 >= (vertical ? gray.cols : gray.rows))
            continue;
        const auto at = [&](int k) {
            const int y = nearest + sign * k;
            return static_cast<int>(vertical ? gray.ptr<uchar>(x)[y] : gray.ptr<uchar>(y)[x]);
        };
        const int light = std::max(at(-support - 1), at(-support));
        const int dark = std::min(at(support + 1), at(support));
        const int contrast = light - dark;
        if (contrast < 18 || at(-1) - at(1) < .20 * contrast)
            continue;
        double integral = 0;
        for (int k = -support; k <= support; ++k)
            integral += std::clamp(at(k) - dark, 0, contrast);
        const double offset = integral / contrast - (support + .5);
        const double value = nearest + sign * offset;
        if (std::abs(value - static_cast<double>(predicted)) > 1.3)
            continue;
        const double dx = x - mid;
        w += contrast;
        wx += contrast * dx;
        wy += contrast * value;
        wxx += contrast * dx * dx;
        wxy += contrast * dx * value;
        ++accepted;
    }
    if (accepted * 4 < 3 * (end - start + 1) || accepted < 7)
        return false;
    const double fit = (wxy - wx * wy / w) / (wxx - wx * wx / w);
    const double at_center = (wy - fit * wx) / w;
    edge.point = vertical ? cv::Point2d(at_center, mid) : cv::Point2d(mid, at_center);
    edge.direction = vertical ? cv::Point2d(fit, 1) : cv::Point2d(1, fit);
    return true;
}
bool fit_area_quad(const cv::Mat& img, tag::Quad& q, float size) {
    const int support = std::clamp(int(size / 16), 1, 3);
    std::array<Line, 4> edges;
    for (int i = 0; i < 4; ++i)
        if (!fit_area_edge(img, q[i], q[(i + 1) % 4], support, edges[i]))
            return false;
    tag::Quad trial;
    for (int i = 0; i < 4; ++i) {
        const auto& before = edges[(i + 3) % 4];
        const auto& after = edges[i];
        const double d = before.direction.cross(after.direction);
        if (std::abs(d) < .01)
            return false;
        const double t = (after.point - before.point).cross(after.direction) / d;
        trial[i] = cv::Point2f(before.point + t * before.direction);
        if (cv::norm(trial[i] - q[i]) > 1.5)
            return false;
    }
    q = trial;
    return true;
}

float minimum_side(const tag::Quad& q) {
    float a = 1000;
    for (int i = 0; i < 4; ++i)
        a = std::min(a, float(cv::norm(q[i] - q[(i + 1) % 4])));
    return a;
}
bool append_sharp_print(const cv::Mat& region, int reference, CpuResult& out) {
    double lo, hi;
    cv::minMaxLoc(region, &lo, &hi);
    if (hi - lo < 24 || reference - lo < 12)
        return false;
    const int threshold = static_cast<int>(lo + std::min((hi - lo) / 3., (reference - lo) / 2.));
    int top = region.rows, bottom = -1, left = region.cols, right = -1;
    for (int y = 0; y < region.rows; ++y) {
        const auto* row = region.ptr<uchar>(y);
        for (int x = 0; x < region.cols; ++x) {
            if (row[x] > threshold)
                continue;
            top = std::min(top, y);
            bottom = y;
            left = std::min(left, x);
            right = std::max(right, x);
        }
    }
    const int width = right - left + 1, height = bottom - top + 1;
    if (left < 2 || top < 2 || right + 2 >= region.cols || bottom + 2 >= region.rows ||
        width < 14 || height < 14 || std::abs(width - height) > 2)
        return false;
    const int dark = static_cast<int>(lo);
    for (int x = left; x <= right; ++x) {
        if (region.ptr<uchar>(top)[x] != dark || region.ptr<uchar>(bottom)[x] != dark ||
            region.ptr<uchar>(top - 1)[x] < dark + 16 ||
            region.ptr<uchar>(bottom + 1)[x] < dark + 16)
            return false;
    }
    for (int y = top; y <= bottom; ++y) {
        if (region.ptr<uchar>(y)[left] != dark || region.ptr<uchar>(y)[right] != dark ||
            region.ptr<uchar>(y)[left - 1] < dark + 16 ||
            region.ptr<uchar>(y)[right + 1] < dark + 16)
            return false;
    }
    const auto integrate = [&](bool vertical, int fixed, int from, int to, int direction) {
        float shift = 0, minimum_shift = 1, maximum_shift = -1;
        const int trim = (to - from) / 5;
        for (int p = from + trim; p <= to - trim; ++p) {
            const auto at = [&](int d) {
                return vertical ? region.ptr<uchar>(p)[fixed + d * direction]
                                : region.ptr<uchar>(fixed + d * direction)[p];
            };
            const int plateau = at(2), first = at(1);
            const float part = float(plateau - first) / std::max(16, plateau - dark);
            shift += part;
            minimum_shift = std::min(minimum_shift, part);
            maximum_shift = std::max(maximum_shift, part);
        }
        if (maximum_shift - minimum_shift > .12F || minimum_shift < -.05F || maximum_shift > .95F)
            return std::numeric_limits<float>::infinity();
        return fixed + direction * (.5F + shift / (to - from - 2 * trim + 1));
    };
    const float x1 = integrate(true, left, top, bottom, -1),
                x2 = integrate(true, right, top, bottom, 1);
    const float y1 = integrate(false, top, left, right, -1),
                y2 = integrate(false, bottom, left, right, 1);
    if (!std::isfinite(x1 + x2 + y1 + y2))
        return false;
    tag::Quad quad{cv::Point2f(x1, y1), cv::Point2f(x2, y1), cv::Point2f(x2, y2),
                   cv::Point2f(x1, y2)};
    const auto match = tag::decode(region, quad, 28, 16, 2);
    if (match.id < 0)
        return false;
    out.ids_.push_back(match.id);
    auto& corners = out.corners_.emplace_back();
    for (int j = 0; j < 4; ++j)
        corners.push_back(quad[(j + 4 - match.rotation) % 4]);
    return true;
}

void refine_print(const cv::Mat& source, int id, float minimum_border_refit,
                  std::vector<cv::Point2f>& corners) {
    tag::Quad initial;
    std::copy_n(corners.begin(), 4, initial.begin());
    auto fitted = initial;
    bool proposed = tag::propose_diffuse_grid(source, id, 16, fitted);
    const float side = minimum_side(fitted);
    if (side > 34.F) {
        auto area_fit = fitted;
        if (fit_area_quad(source, area_fit, side)) {
            double displacement = 0.;
            for (int j = 0; j < 4; ++j)
                displacement = std::max(displacement, cv::norm(area_fit[j] - fitted[j]));
            if (displacement > static_cast<double>(minimum_border_refit)) {
                fitted = area_fit;
                proposed = true;
            }
        }
    }
    if (proposed && tag::verify_payload(source, fitted, id, 26, 16, 2))
        std::copy_n(fitted.begin(), 4, corners.begin());
}
}  // namespace

void refine_compact_print_area(const cv::Mat& image, int id, int minimum_contrast,
                               float maximum_side_px, std::array<cv::Point2f, 4>& corners) {
    const auto side = static_cast<float>(cv::norm(corners[1] - corners[0]));
    if (side > maximum_side_px)
        return;
    auto fitted = corners;
    if (fit_area_quad(image, fitted, side) &&
        tag::verify_payload(image, fitted, id, 26, static_cast<float>(minimum_contrast), 1))
        corners = fitted;
}

bool CpuSparseInkRegionalSearch::collect_regions(const cv::Mat& gray,
                                                 const CpuSparseInkOptions& options,
                                                 int& background) {
    if (gray.total() > options.regional_frame_limit_pixels_ || gray.cols < 80 || gray.rows < 80)
        return false;
    const int tolerance = options.regional_background_tolerance_;
    const int stride = options.regional_stride_px_;
    std::array<int, 256> distribution{};
    const int dx = std::max(1, gray.cols / 14), dy = std::max(1, gray.rows / 12);
    int samples = 0;
    for (int y = 0; y < gray.rows; y += dy) {
        const auto* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; x += dx) {
            ++distribution[row[x]];
            ++samples;
        }
    }
    const auto peak = std::max_element(distribution.begin(), distribution.end());
    background = static_cast<int>(peak - distribution.begin());
    if (background < options.minimum_background_)
        return false;
    int compatible = 0;
    for (int level = std::max(0, background - tolerance);
         level <= std::min(255, background + tolerance); ++level)
        compatible += distribution[level];
    if (compatible < samples - 8)
        return false;

    guide_.create((gray.rows + stride - 1) / stride, (gray.cols + stride - 1) / stride, CV_8U);
    for (int y = 0; y < guide_.rows; ++y) {
        const auto* row = gray.ptr<uchar>(y * stride);
        auto* sampled = guide_.ptr<uchar>(y);
        for (int x = 0; x < guide_.cols; ++x)
            sampled[x] = std::abs(int(row[x * stride]) - background) > tolerance ? 255 : 0;
    }
    cv::findContours(guide_, contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours_.size() > 3 * kMaximumRegions)
        return false;
    regions_.clear();
    for (const auto& contour : contours_) {
        const auto bounds = cv::boundingRect(contour);
        if (bounds.width < 2 || bounds.height < 2)
            continue;
        if (stride * std::max(bounds.width, bounds.height) > options.regional_maximum_side_px_ ||
            regions_.size() == kMaximumRegions)
            return false;
        const cv::Rect padded((bounds.x - 2) * stride, (bounds.y - 2) * stride,
                              (bounds.width + 4) * stride, (bounds.height + 4) * stride);
        regions_.push_back(padded & cv::Rect({}, gray.size()));
    }
    return !regions_.empty();
}

bool CpuSparseInkRegionalSearch::unexplained_foreground(const cv::Mat& gray,
                                                        const CpuSparseInkOptions& options,
                                                        int background, const CpuResult& result) {
    if (result.ids_.size() > kMaximumRegions)
        return true;
    envelopes_.clear();
    for (const auto& q : result.corners_) {
        const auto center = .25F * (q[0] + q[1] + q[2] + q[3]);
        const float side = std::max(12.F, float(cv::norm(q[0] - q[2])) * .7071068F);
        // Allow the quiet zone plus three source pixels for an optical transition.
        const float scale = 1.24F + 6.F / side;
        std::array<cv::Point2f, 4> envelope;
        for (int j = 0; j < 4; ++j)
            envelope[j] = center + (q[j] - center) * scale;
        envelopes_.push_back(envelope);
    }
    for (int y = 0; y < gray.rows; ++y) {
        std::array<std::pair<int, int>, kMaximumRegions> covered{};
        std::size_t count = 0;
        for (const auto& envelope : envelopes_) {
            float left = float(gray.cols), right = -1.F;
            for (int j = 0; j < 4; ++j) {
                auto a = envelope[j], b = envelope[(j + 1) % 4];
                if (a.y > b.y)
                    std::swap(a, b);
                if (y < a.y || y >= b.y)
                    continue;
                const float sample = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
                left = std::min(left, sample);
                right = std::max(right, sample);
            }
            if (left < right)
                covered[count++] = {std::clamp(cvFloor(left), 0, gray.cols),
                                    std::clamp(cvCeil(right) + 1, 0, gray.cols)};
        }
        for (std::size_t j = 1; j < count; ++j)
            for (std::size_t k = j; k > 0 && covered[k].first < covered[k - 1].first; --k)
                std::swap(covered[k], covered[k - 1]);
        int x = 0;
        const auto* row = gray.ptr<uchar>(y);
        const auto clear = [&](int end) {
            return native_flat_span(row + x, end - x, static_cast<uchar>(background),
                                    options.regional_background_tolerance_);
        };
        for (std::size_t j = 0; j < count; ++j) {
            if (covered[j].first > x && !clear(covered[j].first))
                return true;
            x = std::max(x, covered[j].second);
        }
        if (!clear(gray.cols))
            return true;
    }
    return false;
}

bool CpuSparseInkRegionalSearch::detect(const cv::Mat& gray, const CpuSparseInkOptions& options,
                                        CpuDetector& native, CpuResult& result,
                                        std::size_t& region_count) {
    int background;
    if (!collect_regions(gray, options, background))
        return false;
    for (const auto& region : regions_) {
        const auto source = gray(region);
        CpuResult local;
        if (!append_sharp_print(source, background, local)) {
            read_registered_prints(source, local);
            if (local.ids_.empty()) {
                std::string message;
                if (native.detect(source, &local, &message) != Status::kOk)
                    throw std::runtime_error(message);
            }
            for (std::size_t i = 0; i < local.ids_.size(); ++i)
                refine_print(source, local.ids_[i], options.regional_minimum_border_refit_px_,
                             local.corners_[i]);
        }
        if (local.ids_.empty())
            continue;
        ++region_count;
        result.candidate_count_ += local.candidate_count_;
        result.rejected_count_ += local.rejected_count_;
        for (std::size_t i = 0; i < local.ids_.size(); ++i) {
            const auto& corners = local.corners_[i];
            const auto center = .5F * (corners[0] + corners[2]) + cv::Point2f(region.tl());
            bool covered = false;
            for (std::size_t k = 0; k < result.ids_.size(); ++k) {
                const auto& known = result.corners_[k];
                if (local.ids_[i] == result.ids_[k] &&
                    cv::norm(center - .5F * (known[0] + known[2])) < 4.) {
                    covered = true;
                    break;
                }
            }
            if (covered)
                continue;
            result.ids_.push_back(local.ids_[i]);
            auto& kept = result.corners_.emplace_back();
            kept.reserve(4);
            for (auto pt : corners)
                kept.push_back(pt + cv::Point2f(region.tl()));
        }
    }
    return region_count == regions_.size() && !result.ids_.empty() &&
           !unexplained_foreground(gray, options, background, result);
}
}  // namespace aruco3cuda::cpu::detail
