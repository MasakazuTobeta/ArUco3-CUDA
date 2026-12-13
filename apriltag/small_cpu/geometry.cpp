// SPDX-License-Identifier: Apache-2.0
#include "geometry.hpp"
#include "../../cpu/square_tag_line_fit.hpp"

#include <algorithm>
#include <limits>

#if ((defined(ARUCO3CPU_NEON_EDGE_SAMPLES) || defined(ARUCO3APRILTAG_PACKED_EDGE_SAMPLES)) &&    \
     defined(__aarch64__) && defined(__AARCH64EL__) && defined(__ARM_NEON)) ||                   \
        ((defined(ARUCO3CPU_X86_EDGE_SAMPLES) || defined(ARUCO3APRILTAG_PACKED_EDGE_SAMPLES)) && \
         (defined(__SSE2__) || defined(_M_X64)))
#define ARUCO3_HAS_PACKED_EDGE_SAMPLES
#endif

#if (defined(ARUCO3CPU_NEON_EDGE_SAMPLES) || defined(ARUCO3APRILTAG_NEON_NARROW_EDGE_SAMPLES)) && \
        defined(__aarch64__) && defined(__AARCH64EL__) && defined(__ARM_NEON)
#define ARUCO3_HAS_NARROW_NEON
#endif

#if defined(ARUCO3_HAS_PACKED_EDGE_SAMPLES) || defined(ARUCO3_HAS_NARROW_NEON)
#include "robust_edge_samples.hpp"
#endif

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

struct Line {
    Point point;
    Point direction;
};

using square_tag::EdgeSample;
using square_tag::WeightedEdgeFit;

Line fitted_line(Point initial, Point delta, Point normal, const square_tag::EdgeFit& fit) {
    const Point direction = delta + fit.slope_px_ * normal;
    return {initial + fit.offset_px_ * normal, direction / length(direction)};
}

bool solve_line(const WeightedEdgeFit& weighted, Point initial, Point delta, Point normal,
                float minimum_weight, Line& out) {
    square_tag::EdgeFit fit;
    if (!weighted.solve(minimum_weight, fit))
        return false;
    out = fitted_line(initial, delta, normal, fit);
    return true;
}

template <bool check_bounds>
float signed_gradient(float dark, float light) {
    return check_bounds && (dark < 0 || light < 0) ? 0.0F : std::max(0.0F, light - dark);
}

float border_gradient(const cv::Mat& image, Point point, Point normal, float displacement) {
    return signed_gradient<true>(bilinear(image, point + (displacement - 1) * normal),
                                 bilinear(image, point + (displacement + 1) * normal));
}

// Adapt the project CUDA AprilTag edge estimator to serial CPU execution.
// Opposite-half samples propose lines, and supported offsets refine the best fit.
constexpr int kMaxRobustRadius = 32;

EdgeSample refine_robust_sample(const cv::Mat& gray, Point point, Point normal, float t, int radius,
                                const std::array<float, 2 * kMaxRobustRadius + 1>& gradients,
                                float displacement, float strength) {
    float weight_sum = 0;
    float weighted_position = 0;
    for (int half_step = -4; half_step <= 4; ++half_step) {
        const float v = displacement + 0.5F * half_step;
        // Even half-steps inside the scanned interval have the same two native samples.
        const float g = half_step % 2 == 0 && std::abs(v) <= radius
                                ? gradients[kMaxRobustRadius + static_cast<int>(v)]
                                : border_gradient(gray, point, normal, v);
        weight_sum += g * g;
        weighted_position += v * g * g;
    }
    return {t, weight_sum > 0 ? weighted_position / weight_sum : displacement, strength};
}

template <bool check_bounds>
EdgeSample scalar_robust_sample(const cv::Mat& gray, Point point, Point normal, float t, int radius,
                                const std::array<float, 2 * kMaxRobustRadius + 1>& penalties) {
    // A bright-side intensity is read again as the dark side two steps later.
    constexpr int kCenter = kMaxRobustRadius + 1;
    std::array<float, 2 * kCenter + 1> luma;
    for (int offset = -radius - 1; offset <= radius + 1; ++offset) {
        const Point sample = point + static_cast<float>(offset) * normal;
        luma[kCenter + offset] =
                check_bounds ? bilinear(gray, sample) : visible_bilinear(gray, sample);
    }
    std::array<float, 2 * kMaxRobustRadius + 1> gradients;
    float strength = 0;
    float displacement = 0;
    for (int offset = -radius; offset <= radius; ++offset) {
        const float dark = luma[kCenter + offset - 1];
        const float light = luma[kCenter + offset + 1];
        const float gradient = signed_gradient<check_bounds>(dark, light);
        gradients[kMaxRobustRadius + offset] = gradient;
        const float candidate = gradient * penalties[kMaxRobustRadius + offset];
        if (candidate > strength) {
            strength = candidate;
            displacement = static_cast<float>(offset);
        }
    }
    return refine_robust_sample(gray, point, normal, t, radius, gradients, displacement, strength);
}

bool inside_margin(const cv::Mat& gray, Point point, float margin) {
    return point.x >= margin && point.y >= margin && point.x < gray.cols - 1 - margin &&
           point.y < gray.rows - 1 - margin;
}

template <int kSamples, bool check_bounds>
Line sample_robust_edge(const cv::Mat& gray, Point initial, Point delta, float side_px,
                        int radius) {
    const Point normal(delta.y / side_px, -delta.x / side_px);
    std::array<float, 2 * kMaxRobustRadius + 1> penalties;
    for (int offset = -radius; offset <= radius; ++offset) {
        penalties[kMaxRobustRadius + offset] = 1.0F - 0.32F * std::abs(offset) / radius;
    }
    std::array<EdgeSample, kSamples> samples{};
    int first_scalar = 0;
#ifdef ARUCO3_HAS_PACKED_EDGE_SAMPLES
    if constexpr (!check_bounds) {
        const auto max_offset = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (edge_sampling::supports_radius<kSamples>(radius) &&
            gray.step[0] <= max_offset / static_cast<std::size_t>(gray.rows) &&
            inside_margin(gray, initial, radius + edge_sampling::required_margin) &&
            inside_margin(gray, initial + delta, radius + edge_sampling::required_margin)) {
            edge_sampling::sample_side<kMaxRobustRadius>(gray, initial, delta, normal, radius,
                                                         penalties, samples);
            first_scalar = kSamples;
        }
    }
#endif
    for (int i = first_scalar; i < kSamples; ++i) {
        const float t = 0.07F + (0.86F / (kSamples - 1)) * i;
        const Point point = initial + t * delta;
        samples[i] = scalar_robust_sample<check_bounds>(gray, point, normal, t, radius, penalties);
    }

    Line line{initial, delta / side_px};
    square_tag::EdgeFit fit;
    if (square_tag::fit_robust_edge(samples, fit))
        line = fitted_line(initial, delta, normal, fit);
    return line;
}

template <int kSamples>
Line robust_edge(const cv::Mat& gray, Point initial, Point delta, float side_px, int limit) {
    const int radius =
            static_cast<int>(std::clamp(std::ceil(side_px / 16), 2.F, static_cast<float>(limit)));
    // The segment endpoints bound the tangential samples. The extra pixel
    // accommodates rounding after the largest normal offset (radius + 1).
    const float margin = static_cast<float>(radius + 2);
    if (inside_margin(gray, initial, margin) && inside_margin(gray, initial + delta, margin)) {
        return sample_robust_edge<kSamples, false>(gray, initial, delta, side_px, radius);
    }
    return sample_robust_edge<kSamples, true>(gray, initial, delta, side_px, radius);
}

constexpr int kNarrowSamples = 8;
constexpr int kNarrowBins = 9;

template <bool in_image>
void vote_narrow_sample(const std::array<float, kNarrowBins>& luma, float t, WeightedEdgeFit& fit) {
    int best = -1;
    float strength = 0;
    std::array<float, kNarrowBins> gradient{};
    for (int k = 1; k < kNarrowBins - 1; ++k) {
        gradient[k] = signed_gradient<!in_image>(luma[k - 1], luma[k + 1]);
        const float candidate = gradient[k] * (1.0F - 0.06F * std::abs(k - 4));
        if (candidate > strength) {
            strength = candidate;
            best = k;
        }
    }
    if (strength < 7.0F) {
        return;
    }
    const float sum = gradient[best - 1] + gradient[best] + gradient[best + 1];
    const float position = 0.5F * (best - 4 + (gradient[best + 1] - gradient[best - 1]) / sum);
    fit.add({t, position, strength}, strength);
}
#ifdef ARUCO3_HAS_NARROW_NEON
WeightedEdgeFit vote_narrow_edge(const cv::Mat& gray, Point initial, Point delta, Point normal) {
    constexpr int lanes = edge_sampling::lanes;
    WeightedEdgeFit fit;
    for (int base = 0; base < kNarrowSamples; base += lanes) {
        std::array<float, lanes> x, y;
        for (int lane = 0; lane < lanes; ++lane) {
            const float t = (base + lane + 1.F) / (kNarrowSamples + 1.F);
            const Point point = initial + t * delta;
            x[lane] = point.x;
            y[lane] = point.y;
        }
        const auto px = edge_sampling::load_edge_values(x.data());
        const auto py = edge_sampling::load_edge_values(y.data());
        std::array<std::array<float, lanes>, kNarrowBins> values;
        for (int k = 0; k < kNarrowBins; ++k) {
            const auto distance = edge_sampling::broadcast((k - kNarrowBins / 2) * .5F);
            cv::v_store(values[k].data(),
                        edge_sampling::sample_line(gray, px, py, normal, distance));
        }
        for (int lane = 0; lane < lanes; ++lane) {
            std::array<float, kNarrowBins> luma;
            for (int k = 0; k < kNarrowBins; ++k)
                luma[k] = values[k][lane];
            vote_narrow_sample<true>(luma, (base + lane + 1.F) / (kNarrowSamples + 1.F), fit);
        }
    }
    return fit;
}
#endif

// A crop inside a flat surround only needs the narrow signed transition fit.
template <bool in_image>
void add_narrow_sample(const cv::Mat& gray, Point point, Point normal, float t,
                       WeightedEdgeFit& fit) {
    std::array<float, kNarrowBins> luma{};
    for (int k = 0; k < kNarrowBins; ++k) {
        const Point at = point + ((k - kNarrowBins / 2) * 0.5F) * normal;
        luma[k] = in_image ? visible_bilinear(gray, at) : bilinear(gray, at);
    }
    vote_narrow_sample<in_image>(luma, t, fit);
}

template <bool in_image>
bool narrow_edge(const cv::Mat& gray, Point initial, Point delta, float side_px, Line& line) {
    const Point unit = delta / side_px;
    const Point normal(unit.y, -unit.x);
#ifdef ARUCO3_HAS_NARROW_NEON
    if (in_image && gray.step[0] <= static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                                            static_cast<std::size_t>(gray.rows))
        return solve_line(vote_narrow_edge(gray, initial, delta, normal), initial, delta, normal,
                          24.F, line);
#endif
    WeightedEdgeFit fit;
    for (int i = 0; i < kNarrowSamples; ++i) {
        const float t = (i + 1.0F) / (kNarrowSamples + 1.0F);
        const Point point = initial + t * delta;
        add_narrow_sample<in_image>(gray, point, normal, t, fit);
    }
    return solve_line(fit, initial, delta, normal, 24.0F, line);
}

bool intersect_fitted_edges(const std::array<Line, 4>& lines, const Quad& corners,
                            const std::array<float, 4>& lengths, bool uniform_surround, int corner,
                            Quad& fitted) {
    const Line& a = lines[(corner + 3) % 4];
    const Line& b = lines[corner];
    if (!square_tag::intersect_lines(a.point, a.direction, b.point, b.direction,
                                     uniform_surround ? 0.2F : 0.12F, fitted[corner]))
        return false;
    const float max_shift_px = uniform_surround ? 3.0F : 0.2F * lengths[corner];
    if (length(fitted[corner] - corners[corner]) > max_shift_px) {
        return false;
    }
    return true;
}

bool fit_uniform_edge(const cv::Mat& gray, Point initial, Point end, Point delta, float side_px,
                      Line& line) {
    // Half-step normal offsets extend two pixels beyond the segment.
    constexpr float kInset = 3.F;
    const bool in_image = inside_margin(gray, initial, kInset) && inside_margin(gray, end, kInset);
    return in_image ? narrow_edge<true>(gray, initial, delta, side_px, line)
                    : narrow_edge<false>(gray, initial, delta, side_px, line);
}

bool measure_quad_sides(const Quad& corners, bool uniform_surround, std::array<Point, 4>& deltas,
                        std::array<float, 4>& lengths) {
    const float minimum_side = uniform_surround ? 6.F : 8.F;
    for (int side = 0; side < 4; ++side) {
        deltas[side] = corners[(side + 1) % 4] - corners[side];
        lengths[side] = length(deltas[side]);
        if (!std::isfinite(lengths[side]) || lengths[side] < minimum_side)
            return false;
    }
    return true;
}

template <typename FitEdge>
bool fit_quad(Quad& corners, bool uniform_surround, FitEdge fit_edge) {
    std::array<Line, 4> lines{};
    std::array<Point, 4> deltas;
    std::array<float, 4> lengths;
    if (!measure_quad_sides(corners, uniform_surround, deltas, lengths))
        return false;
    Quad fitted;
    // A failing adjacent intersection disqualifies this entire quad.
    const auto intersect = [&](int corner) {
        return intersect_fitted_edges(lines, corners, lengths, uniform_surround, corner, fitted);
    };
    for (int side = 0; side < 4; ++side) {
        if (!fit_edge(side, deltas[side], lengths[side], lines[side]) || (side && !intersect(side)))
            return false;
    }
    if (!intersect(0))
        return false;
    corners = fitted;
    return true;
}

}  // namespace

bool refine_quad(const cv::Mat& gray, Quad& corners, bool uniform_surround, int coarse_stride) {
    return fit_quad(
            corners, uniform_surround, [&](int side, Point delta, float side_px, Line& line) {
                const Point initial = corners[side];
                if (uniform_surround)
                    return fit_uniform_edge(gray, initial, corners[(side + 1) % 4], delta, side_px,
                                            line);
                line = coarse_stride
                               ? robust_edge<8>(gray, initial, delta, side_px, 2 * coarse_stride)
                               : robust_edge<24>(gray, initial, delta, side_px, kMaxRobustRadius);
                return true;
            });
}

bool refine_current_guide_quad(const cv::Mat& gray, Quad& corners, int maximum_radius_px) {
    if (maximum_radius_px < 2 || maximum_radius_px > kMaxRobustRadius)
        return false;
    return fit_quad(corners, false, [&](int side, Point delta, float side_px, Line& line) {
        line = robust_edge<16>(gray, corners[side], delta, side_px, maximum_radius_px);
        return true;
    });
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
