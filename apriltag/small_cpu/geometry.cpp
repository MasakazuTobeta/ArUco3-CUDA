// SPDX-License-Identifier: Apache-2.0
#include "geometry.hpp"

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

struct Sample {
    float t;
    float displacement;
    float strength;
};

struct Fit {
    float weight = 0;
    float t1 = 0;
    float t2 = 0;
    float v0 = 0;
    float v1 = 0;

    void add(Sample sample, float w) {
        weight += w;
        t1 += w * sample.t;
        t2 += w * sample.t * sample.t;
        v0 += w * sample.displacement;
        v1 += w * sample.displacement * sample.t;
    }

    bool line(Point initial, Point delta, Point normal, float minimum_weight, Line& out) const {
        const float determinant = weight * t2 - t1 * t1;
        if (weight < minimum_weight || determinant < 0.018F * weight * weight) {
            return false;
        }
        const float slope = (weight * v1 - t1 * v0) / determinant;
        const float offset = (v0 - slope * t1) / weight;
        const Point direction = delta + slope * normal;
        out = {initial + offset * normal, direction / length(direction)};
        return true;
    }
};

float border_gradient(const cv::Mat& image, Point point, Point normal, float displacement) {
    const float dark = bilinear(image, point + (displacement - 1) * normal);
    const float light = bilinear(image, point + (displacement + 1) * normal);
    return dark < 0 || light < 0 ? 0.0F : std::max(0.0F, light - dark);
}

float visible_bilinear(const cv::Mat& image, Point point) {
    const int x = static_cast<int>(point.x);
    const int y = static_cast<int>(point.y);
    const float u = point.x - x;
    const float v = point.y - y;
    const auto* top = image.ptr<std::uint8_t>(y) + x;
    const auto* bottom = top + image.step[0];
    return (top[0] + u * (top[1] - top[0])) * (1 - v) +
           (bottom[0] + u * (bottom[1] - bottom[0])) * v;
}

// Adapt the project CUDA AprilTag edge estimator to serial CPU execution.
// Opposite-half samples propose lines, and supported offsets refine the best fit.
constexpr int kMaxRobustRadius = 32;

template <int kSamples, bool check_bounds>
Line sample_robust_edge(const cv::Mat& gray, Point initial, Point delta, float side_px,
                        int radius) {
    constexpr float kSupportPx = 2.5F;
    const Point normal(delta.y / side_px, -delta.x / side_px);
    std::array<float, 2 * kMaxRobustRadius + 1> penalties;
    for (int offset = -radius; offset <= radius; ++offset) {
        penalties[kMaxRobustRadius + offset] = 1.0F - 0.32F * std::abs(offset) / radius;
    }
    std::array<Sample, kSamples> samples{};
    int first_scalar = 0;
#ifdef ARUCO3_HAS_PACKED_EDGE_SAMPLES
    if constexpr (!check_bounds) {
        // Half-step refinement can read three pixels beyond the winning offset.
        const float margin = static_cast<float>(radius + edge_sampling::required_margin);
        const auto inside = [&](Point point) {
            return point.x >= margin && point.y >= margin && point.x < gray.cols - 1 - margin &&
                   point.y < gray.rows - 1 - margin;
        };
        const auto max_offset = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (edge_sampling::supports_radius<kSamples>(radius) &&
            gray.step[0] <= max_offset / static_cast<std::size_t>(gray.rows) && inside(initial) &&
            inside(initial + delta)) {
            edge_sampling::sample_side<kMaxRobustRadius>(gray, initial, delta, normal, radius,
                                                         penalties, samples);
            first_scalar = kSamples;
        }
    }
#endif
    for (int i = first_scalar; i < kSamples; ++i) {
        const float t = 0.07F + (0.86F / (kSamples - 1)) * i;
        const Point point = initial + t * delta;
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
            const float gradient =
                    check_bounds && (dark < 0 || light < 0) ? 0.0F : std::max(0.0F, light - dark);
            gradients[kMaxRobustRadius + offset] = gradient;
            const float candidate = gradient * penalties[kMaxRobustRadius + offset];
            if (candidate > strength) {
                strength = candidate;
                displacement = static_cast<float>(offset);
            }
        }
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
        samples[i] = {t, weight_sum > 0 ? weighted_position / weight_sum : displacement, strength};
    }

    float best_support = 0;
    float offset = 0;
    float slope = 0;
    for (int i = 0; i < kSamples / 2; ++i) {
        const Sample a = samples[i];
        const Sample b = samples[i + kSamples / 2];
        if (a.strength < 1 || b.strength < 1) {
            continue;
        }
        const float candidate_slope = (b.displacement - a.displacement) / (b.t - a.t);
        const float candidate_offset = a.displacement - a.t * candidate_slope;
        float support = 0;
        for (const Sample sample : samples) {
            const float residual =
                    sample.displacement - candidate_offset - candidate_slope * sample.t;
            support += sample.strength * std::max(0.0F, 1.0F - std::abs(residual) / kSupportPx);
        }
        if (support > best_support) {
            best_support = support;
            offset = candidate_offset;
            slope = candidate_slope;
        }
    }

    Fit fit;
    for (const Sample sample : samples) {
        const float residual = sample.displacement - offset - slope * sample.t;
        fit.add(sample,
                sample.strength *
                        std::max(0.0F, 1.0F - residual * residual / (kSupportPx * kSupportPx)));
    }
    Line line{initial, delta / side_px};
    fit.line(initial, delta, normal, 32.0F, line);
    return line;
}

template <int kSamples>
Line robust_edge(const cv::Mat& gray, Point initial, Point delta, float side_px, int limit) {
    const int radius =
            static_cast<int>(std::clamp(std::ceil(side_px / 16), 2.F, static_cast<float>(limit)));
    // The segment endpoints bound the tangential samples. The extra pixel
    // accommodates rounding after the largest normal offset (radius + 1).
    const float margin = static_cast<float>(radius + 2);
    const auto inside = [&](Point point) {
        return point.x >= margin && point.y >= margin && point.x < gray.cols - 1 - margin &&
               point.y < gray.rows - 1 - margin;
    };
    if (inside(initial) && inside(initial + delta)) {
        return sample_robust_edge<kSamples, false>(gray, initial, delta, side_px, radius);
    }
    return sample_robust_edge<kSamples, true>(gray, initial, delta, side_px, radius);
}

constexpr float kNarrowFitRadiusPx = 2.F;

// The two endpoints bound all tangential samples. Leave another pixel for
// rounding when adding a normal offset of at most kNarrowFitRadiusPx.
bool inside_for_narrow_fit(const cv::Mat& gray, Point point) {
    constexpr float inset = kNarrowFitRadiusPx + 1.F;
    return point.x >= inset && point.y >= inset && point.x < gray.cols - 1 - inset &&
           point.y < gray.rows - 1 - inset;
}

constexpr int kNarrowSamples = 8;
constexpr int kNarrowBins = 9;

#ifdef ARUCO3_HAS_NARROW_NEON
// Each lane samples and votes for one position along the edge. Ties keep the
// earlier bin, and the fit consumes the winning gradients in scalar order.
Fit vote_narrow_edge(const cv::Mat& gray, Point initial, Point delta, Point normal) {
    constexpr int lanes = edge_sampling::lanes;
    const auto zero = edge_sampling::broadcast(0.F);
    Fit fit;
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
        std::array<edge_sampling::EdgeVector, kNarrowBins> values, gradient;
        for (int k = 0; k < kNarrowBins; ++k) {
            const auto distance = edge_sampling::broadcast((k - kNarrowBins / 2) * .5F);
            values[k] = edge_sampling::sample_line(gray, px, py, normal, distance);
        }
        gradient.front() = gradient.back() = zero;
        for (int k = 1; k < kNarrowBins - 1; ++k)
            gradient[k] = cv::v_max(zero, cv::v_sub(values[k + 1], values[k - 1]));
        auto strength = zero, best = zero;
        auto previous = zero, middle = zero, following = zero;
        for (int k = 1; k < kNarrowBins - 1; ++k) {
            const auto penalty = edge_sampling::broadcast(1.F - .06F * std::abs(k - 4));
            const auto score = cv::v_mul(gradient[k], penalty);
            const auto better = cv::v_gt(score, strength);
            strength = cv::v_select(better, score, strength);
            best = cv::v_select(better, edge_sampling::broadcast(float(k)), best);
            previous = cv::v_select(better, gradient[k - 1], previous);
            middle = cv::v_select(better, gradient[k], middle);
            following = cv::v_select(better, gradient[k + 1], following);
        }
        std::array<float, lanes> raw_strength, raw_best, raw_previous, raw_middle, raw_following;
        cv::v_store(raw_strength.data(), strength);
        cv::v_store(raw_best.data(), best);
        cv::v_store(raw_previous.data(), previous);
        cv::v_store(raw_middle.data(), middle);
        cv::v_store(raw_following.data(), following);
        for (int lane = 0; lane < lanes; ++lane) {
            if (raw_strength[lane] < 7.F)
                continue;
            const float t = (base + lane + 1.F) / (kNarrowSamples + 1.F);
            const float sum = raw_previous[lane] + raw_middle[lane] + raw_following[lane];
            const float offset =
                    .5F * (raw_best[lane] - 4 + (raw_following[lane] - raw_previous[lane]) / sum);
            fit.add({t, offset, raw_strength[lane]}, raw_strength[lane]);
        }
    }
    return fit;
}
#endif

// A crop inside a flat surround only needs the narrow signed transition fit.
template <bool in_image>
bool narrow_edge(const cv::Mat& gray, Point initial, Point delta, float side_px, Line& line) {
    const Point unit = delta / side_px;
    const Point normal(unit.y, -unit.x);
#ifdef ARUCO3_HAS_NARROW_NEON
    if (in_image && gray.step[0] <= static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                                            static_cast<std::size_t>(gray.rows))
        return vote_narrow_edge(gray, initial, delta, normal)
                .line(initial, delta, normal, 24.F, line);
#endif
    Fit fit;
    for (int i = 0; i < kNarrowSamples; ++i) {
        const float t = (i + 1.0F) / (kNarrowSamples + 1.0F);
        const Point point = initial + t * delta;
        std::array<float, kNarrowBins> luma{};
        for (int k = 0; k < kNarrowBins; ++k) {
            const Point at = point + ((k - kNarrowBins / 2) * 0.5F) * normal;
            luma[k] = in_image ? visible_bilinear(gray, at) : bilinear(gray, at);
        }
        int best = -1;
        float strength = 0;
        std::array<float, kNarrowBins> gradient{};
        for (int k = 1; k < kNarrowBins - 1; ++k) {
            if (!in_image && (luma[k - 1] < 0 || luma[k + 1] < 0)) {
                continue;
            }
            gradient[k] = std::max(0.0F, luma[k + 1] - luma[k - 1]);
            const float candidate = gradient[k] * (1.0F - 0.06F * std::abs(k - 4));
            if (candidate > strength) {
                strength = candidate;
                best = k;
            }
        }
        if (strength < 7.0F) {
            continue;
        }
        const float sum = gradient[best - 1] + gradient[best] + gradient[best + 1];
        const float position = 0.5F * (best - 4 + (gradient[best + 1] - gradient[best - 1]) / sum);
        fit.add({t, position, strength}, strength);
    }
    return fit.line(initial, delta, normal, 24.0F, line);
}

template <typename FitEdge>
bool fit_quad(const cv::Mat& gray, Quad& corners, bool uniform_surround, FitEdge fit_edge) {
    std::array<Line, 4> lines{};
    std::array<Point, 4> deltas;
    std::array<float, 4> lengths;
    for (int side = 0; side < 4; ++side) {
        deltas[side] = corners[(side + 1) % 4] - corners[side];
        lengths[side] = length(deltas[side]);
        if (!std::isfinite(lengths[side]) || lengths[side] < (uniform_surround ? 6.F : 8.F))
            return false;
    }
    Quad fitted;
    // A failing adjacent intersection disqualifies this entire quad.
    const auto intersect = [&](int corner) {
        const Line& a = lines[(corner + 3) % 4];
        const Line& b = lines[corner];
        const float denominator = cross(a.direction, b.direction);
        if (std::abs(denominator) < (uniform_surround ? 0.2F : 0.12F)) {
            return false;
        }
        const float t = cross(b.point - a.point, b.direction) / denominator;
        fitted[corner] = a.point + t * a.direction;
        const float max_shift_px = uniform_surround ? 3.0F : 0.2F * lengths[corner];
        if (length(fitted[corner] - corners[corner]) > max_shift_px) {
            return false;
        }
        return true;
    };
    for (int side = 0; side < 4; ++side) {
        const Point initial = corners[side], delta = deltas[side];
        const auto side_px = lengths[side];
        if (uniform_surround) {
            const bool in_image = inside_for_narrow_fit(gray, initial) &&
                                  inside_for_narrow_fit(gray, corners[(side + 1) % 4]);
            const bool edge_fitted =
                    in_image ? narrow_edge<true>(gray, initial, delta, side_px, lines[side])
                             : narrow_edge<false>(gray, initial, delta, side_px, lines[side]);
            if (!edge_fitted) {
                return false;
            }
        } else {
            lines[side] = fit_edge(initial, delta, side_px);
        }
        if (side && !intersect(side))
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
            gray, corners, uniform_surround, [&](Point initial, Point delta, float side_px) {
                return coarse_stride
                               ? robust_edge<8>(gray, initial, delta, side_px, 2 * coarse_stride)
                               : robust_edge<24>(gray, initial, delta, side_px, kMaxRobustRadius);
            });
}

bool refine_current_guide_quad(const cv::Mat& gray, Quad& corners, int maximum_radius_px) {
    if (maximum_radius_px < 2 || maximum_radius_px > kMaxRobustRadius)
        return false;
    return fit_quad(gray, corners, false, [&](Point initial, Point delta, float side_px) {
        return robust_edge<16>(gray, initial, delta, side_px, maximum_radius_px);
    });
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
