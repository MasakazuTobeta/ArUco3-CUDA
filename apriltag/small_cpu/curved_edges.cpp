// SPDX-License-Identifier: Apache-2.0
#include "curved_edges.hpp"
#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "edge_intervals.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
using Grid = cv::Matx<std::uint8_t, 8, 8>;
constexpr int kCapacity = 640;

struct Crossing {
    float t, y;
};

template <class Coefficients, class Value>
Value polynomial_value(const Coefficients& coefficients, Value t) {
    Value value{};
    for (auto i = coefficients.rbegin(); i != coefficients.rend(); ++i)
        value = value * t + *i;
    return value;
}

template <class Value, int Terms>
struct NormalEquations {
    Value moments[2 * Terms - 1]{};
    Value rhs[Terms]{};

    void add(Value t, Value y, Value weight) {
        for (int i = 0; i < 2 * Terms - 1; ++i) {
            moments[i] += weight;
            if (i < Terms)
                rhs[i] += weight * y;
            weight *= t;
        }
    }
};
template <class Value>
bool fit_line(const NormalEquations<Value, 2>& fit, Value min_determinant, Value& intercept,
              Value& slope) {
    const auto& [weight, t, squared] = fit.moments;
    const auto& [y, cross_sum] = fit.rhs;
    const Value determinant = weight * squared - t * t;
    if (determinant < min_determinant)
        return false;
    slope = (weight * cross_sum - t * y) / determinant;
    intercept = (y - slope * t) / weight;
    return true;
}

using Samples = std::array<Crossing, kCapacity>;
struct Curve {
    bool horizontal;
    float mid, inv_radius, height, existing_slope;
    std::array<double, 4> c{};
    std::pair<double, double> value_and_slope(float coordinate) const {
        const double x = static_cast<double>(coordinate);
        const double t = (x - double(mid)) * double(inv_radius);
        return {double(height) + (double(existing_slope) * (x - double(mid))) +
                        polynomial_value(c, t),
                double(existing_slope) +
                        ((3 * c[3] * t + 2 * c[2]) * t + c[1]) * double(inv_radius)};
    }
};

Point image_point(const Projection& p, float u, float v) {
    return (p.initial + u * p.x + v * p.y) / (1 + u * p.z_x + v * p.z_y);
}

Point normal_displacement(const Curve& edge, Point flat) {
    const auto [value, slope] = edge.value_and_slope(edge.horizontal ? flat.x : flat.y);
    const double delta = (value - double(edge.horizontal ? flat.y : flat.x)) / (1 + slope * slope);
    return edge.horizontal ? Point(-slope * delta, delta) : Point(delta, -slope * delta);
}

bool collect_cell_levels(const cv::Mat& gray, const Grid& cells, const Projection& p,
                         const std::array<Curve, 4>* edges, std::uint8_t (&groups)[2][64],
                         int (&count)[2]) {
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const float u = (x + .5F) / 8, v = (y + .5F) / 8;
            Point center = image_point(p, u, v);
            if (edges) {
                center += (1 - v) * normal_displacement((*edges)[0], image_point(p, u, 0)) +
                          u * normal_displacement((*edges)[1], image_point(p, 1, v)) +
                          v * normal_displacement((*edges)[2], image_point(p, u, 1)) +
                          (1 - u) * normal_displacement((*edges)[3], image_point(p, 0, v));
            }
            if (!(center.x >= 0 && center.x <= gray.cols - 1 && center.y >= 0 &&
                  center.y <= gray.rows - 1))
                return false;
            const int bit = cells(y, x);
            groups[bit][count[bit]++] =
                    gray.ptr<std::uint8_t>(cvRound(center.y))[cvRound(center.x)];
        }
    }
    return true;
}

bool verify_cell_levels(const std::uint8_t (&groups)[2][64], const int (&count)[2],
                        const std::array<int, 2>& levels, bool final) {
    int ambiguous = 0, errors = 0;
    const int mid = (levels[0] + levels[1]) / 2;
    for (int bit = 0; bit < 2; ++bit) {
        for (int i = 0; i < count[bit]; ++i) {
            const int v = groups[bit][i];
            ambiguous += std::min(std::abs(v - levels[0]), std::abs(v - levels[1])) > 6;
            errors += (v > mid) != bit;
        }
    }
    return ambiguous <= (final ? 6 : 12) && errors <= (final ? 2 : 8);
}

bool read_levels(const cv::Mat& gray, const Grid& cells, const Quad& corners,
                 std::array<int, 2>& levels, bool final,
                 const std::array<Curve, 4>* edges = nullptr) {
    Projection p;
    if (!project(corners, p))
        return false;
    std::uint8_t groups[2][64];
    int count[2]{};
    if (!collect_cell_levels(gray, cells, p, edges, groups, count))
        return false;
    if (!count[0] || !count[1])
        return false;
    if (!final) {
        for (int bit = 0; bit < 2; ++bit) {
            auto* group = groups[bit];
            std::nth_element(group, group + count[bit] / 2, group + count[bit]);
            levels[bit] = group[count[bit] / 2];
        }
        if (levels[1] - levels[0] < 28)
            return false;
    }
    return verify_cell_levels(groups, count, levels, final);
}

bool factor_curve_row(const double (&moments)[7], int i, double (&factor)[4][4]) {
    for (int j = 0; j <= i; ++j) {
        double value = moments[i + j];
        for (int k = 0; k < j; ++k)
            value -= factor[i][k] * factor[j][k];
        if (i == j) {
            if (!(value > 1e-10))
                return false;
            factor[i][i] = std::sqrt(value);
        } else {
            factor[i][j] = value / factor[j][j];
        }
    }
    return true;
}

bool factor_curve_fit(const NormalEquations<double, 4>& fit, double sum_squared, int n, bool robust,
                      double (&factor)[4][4], double (&z)[4], int& terms) {
    // Leading blocks of the same Cholesky factor solve nested linear, quadratic and cubic fits.
    double best = std::numeric_limits<double>::infinity();
    const double penalty = 3 * std::log(n);
    for (int i = 0; i < 4; ++i) {
        if (!factor_curve_row(fit.moments, i, factor))
            return false;
        double residual = fit.rhs[i];
        for (int k = 0; k < i; ++k)
            residual -= factor[i][k] * z[k];
        z[i] = residual / factor[i][i];
        sum_squared -= z[i] * z[i];
        if (robust && i >= 1) {
            const double criterion =
                    n * std::log(std::max(.00015, sum_squared / n)) + (i + 1) * penalty;
            if (criterion < best) {
                best = criterion;
                terms = i + 1;
            }
        }
    }
    return true;
}

bool least_squares(const Samples& data, int n, const std::array<double, 4>* estimate,
                   std::array<double, 4>& solution) {
    NormalEquations<double, 4> fit;
    double sum_squared = 0;
    for (int i = 0; i < n; ++i) {
        const double t = double(data[i].t), y = double(data[i].y);
        double weight = 1;
        if (estimate) {
            const double residual = y - polynomial_value(*estimate, t);
            const double ratio = .4 / std::max(.4, std::abs(residual));
            weight = ratio * ratio;
        }
        sum_squared += weight * y * y;
        fit.add(t, y, weight);
    }
    double factor[4][4]{}, z[4]{};
    int terms = 4;
    if (!factor_curve_fit(fit, sum_squared, n, estimate != nullptr, factor, z, terms))
        return false;
    solution = {};
    for (int i = terms - 1; i >= 0; --i) {
        double value = z[i];
        for (int j = i + 1; j < terms; ++j)
            value -= factor[j][i] * solution[j];
        solution[i] = value / factor[i][i];
    }
    return true;
}

bool interval_line(const Samples& data, int n, bool binary, std::array<double, 4>& c) {
    // Offsets at the first and last samples parameterize all admissible lines.
    // Each additional pixel clips this convex parameter polygon by its measured interval.
    const double half = binary ? .50001 : .18;
    std::array<cv::Point2d, 40> polygon;
    const auto first = data[0], last = data[n - 1];
    const double span = double(last.t - first.t), rise = double(last.y - first.y);
    const int count = fit_offset_intervals(
            n, half, 1e-7,
            [&](int i) {
                const double phase = double(data[i].t - first.t) / span;
                return std::pair{phase, double(data[i].y - first.y) - rise * phase};
            },
            polygon);
    if (count < 3)
        return false;
    if (binary) {
        cv::Point2d centroid{};
        const double area2 = polygon_centroid<double>(polygon, count, centroid);
        if (!(area2 > 1e-10))
            return false;
        centroid *= 1 / (3 * area2);
        c[1] = (rise + centroid.y - centroid.x) / span;
        c[0] = double(first.y) + centroid.x - c[1] * double(first.t);
    } else {
        NormalEquations<double, 2> fit;
        for (int i = 0; i < n; ++i)
            fit.add(static_cast<double>(data[i].t), static_cast<double>(data[i].y), 1);
        if (!fit_line(fit, 1e-10, c[0], c[1]))
            return false;
    }
    c[2] = c[3] = 0;
    return true;
}

enum class EdgePass { proposal, measurement, initial, refinement };

void edge_sample_interval(const Quad& quad, int side, Point a, Point b, const Curve& curve,
                          EdgePass pass, float dx, float span, int& begin, int& last) {
    const auto inset = [&](Point endpoint, Point neighbour) {
        if (!curve.horizontal)
            std::swap(neighbour.x, neighbour.y);
        const Point tangent = neighbour - endpoint;
        const float determinant = std::abs(dx * tangent.y - (b.y - a.y) * tangent.x);
        // Keep the six-pixel normal profile clear of the adjacent edge at this corner.
        const float clearance = 3.F * std::abs(dx * tangent.x) / std::max(.0001F, determinant);
        return std::min(.12F * span, .25F + clearance);
    };
    if (pass == EdgePass::measurement) {
        const float enter = inset(a, quad[(side + 3) % 4]);
        const float leave = inset(b, quad[(side + 2) % 4]);
        begin = cvCeil(dx > 0 ? a.x + enter : b.x + leave);
        last = cvFloor(dx > 0 ? b.x - leave : a.x - enter);
    } else {
        const float inner =
                pass == EdgePass::refinement ? std::max(1.75F, .012F * span) : .0425F * span;
        begin = cvCeil(curve.mid - span * .5F + inner);
        last = cvFloor(curve.mid + span * .5F - inner);
    }
}

bool matches_curve_profile(const std::uint8_t* z, std::size_t minor, int direction, int left,
                           int right, int mid) {
    const int v0 = z[2 * minor], v1 = z[3 * minor];
    return !((2 * v0 - mid) * direction < 0 || (2 * v1 - mid) * direction > 0 ||
             (v0 - v1) * direction <= 0 || std::abs(z[0] - left) > 8 ||
             std::abs(z[5 * minor] - right) > 8);
}

bool measure_curve_sample(const cv::Mat& gray, int x, float predicted, int rows, std::size_t major,
                          std::size_t minor, int search, const std::array<int, 2>& levels,
                          int direction, int& intermediate, float& shift) {
    const int left = levels[direction > 0], right = levels[direction < 0];
    const int mid = levels[0] + levels[1];
    const int center = cvFloor(predicted);
    for (int step = 0; step <= 2 * search; ++step) {
        const int dy = (step & 1) ? -(step + 1) / 2 : step / 2;
        const int y = center + dy;
        if (y < 2 || y + 3 >= rows)
            continue;
        const auto* z = gray.data + x * major + (y - 2) * minor;
        if (!matches_curve_profile(z, minor, direction, left, right, mid))
            continue;
        int sum = 0;
        for (int k = 0; k < 6; ++k) {
            const int v = z[k * minor];
            sum += v;
            intermediate += std::min(std::abs(v - levels[0]), std::abs(v - levels[1])) > 2;
        }
        const float edge = y - 2.5F + (sum - 6 * right) / static_cast<float>(left - right);
        shift = edge - predicted;
        return true;
    }
    return false;
}

int collect_curve_samples(const cv::Mat& gray, const Curve& curve, float dx, float span, int begin,
                          int last, int rows, const std::array<int, 2>& levels, bool proposal,
                          Samples& data, int& count, int& intermediate) {
    const int stride = std::max(1, (last - begin + kCapacity) / kCapacity);
    const auto major = curve.horizontal ? 1U : gray.step[0],
               minor = curve.horizontal ? gray.step[0] : 1U;
    const int direction = ((dx > 0) == curve.horizontal) ? 1 : -1;
    const int search = std::clamp(cvRound(.09F * span), 4, 72);
    int n = 0;
    const int possible = (last - begin) / stride + 1;
    count = proposal ? std::min(possible, 16) : possible;
    for (int i = 0; i < count; ++i) {
        const int x = begin + (proposal ? i * (last - begin) / std::max(1, count - 1) : i * stride);
        const float predicted = curve.height + (x - curve.mid) * curve.existing_slope;
        float shift;
        if (measure_curve_sample(gray, x, predicted, rows, major, minor, search, levels, direction,
                                 intermediate, shift))
            data[n++] = {(x - curve.mid) * curve.inv_radius, shift};
    }
    return n;
}

bool solve_edge_curve(const Samples& data, int n, bool proposal, bool binary, Curve& curve) {
    if (proposal)
        return least_squares(data, n, nullptr, curve.c);
    if (interval_line(data, n, binary, curve.c))
        return true;
    std::array<double, 4> seed;
    return least_squares(data, n, nullptr, seed) && least_squares(data, n, &seed, curve.c);
}

bool edge_curve_has_support(const Samples& data, int n, const Curve& curve) {
    int good = 0;
    for (int i = 0; i < n; ++i)
        good += std::abs(polynomial_value(curve.c, double(data[i].t)) - double(data[i].y)) < .62;
    return good * 4 >= 3 * n;
}

bool initialize_edge_curve(cv::Size image, const Quad& quad, int side, EdgePass pass, Curve& curve,
                           float& dx, float& span, int& begin, int& last) {
    Point a = quad[side], b = quad[(side + 1) % 4];
    curve.horizontal = std::abs(b.x - a.x) >= std::abs(b.y - a.y);
    if (!curve.horizontal) {
        std::swap(a.x, a.y);
        std::swap(b.x, b.y);
    }
    dx = b.x - a.x;
    span = std::abs(dx);
    if (!(span >= 26 && span < 3000))
        return false;
    curve.mid = (a.x + b.x) * .5F;
    curve.height = (a.y + b.y) * .5F;
    curve.existing_slope = (b.y - a.y) / dx;
    curve.inv_radius = 2 / span;
    edge_sample_interval(quad, side, a, b, curve, pass, dx, span, begin, last);
    return begin >= 0 && last >= begin && last < (curve.horizontal ? image.width : image.height);
}

bool fit_edge(const cv::Mat& gray, const Quad& quad, int side, const std::array<int, 2>& levels,
              EdgePass pass, Curve& curve) {
    float dx, span;
    int begin, last;
    if (!initialize_edge_curve(gray.size(), quad, side, pass, curve, dx, span, begin, last))
        return false;
    const int rows = curve.horizontal ? gray.rows : gray.cols;
    Samples data;
    int count = 0, intermediate = 0;
    const bool proposal = pass == EdgePass::proposal;
    const int n = collect_curve_samples(gray, curve, dx, span, begin, last, rows, levels, proposal,
                                        data, count, intermediate);
    if (n < (proposal ? 7 : 14) || n * 3 < count * 2)
        return false;
    if (!solve_edge_curve(data, n, proposal, intermediate == 0, curve))
        return false;
    return edge_curve_has_support(data, n, curve);
}

bool intersection_step(const Curve& a, const Curve& b, Point q, Point& move) {
    const auto [ya, sa] = a.value_and_slope(a.horizontal ? q.x : q.y);
    const auto [yb, sb] = b.value_and_slope(b.horizontal ? q.x : q.y);
    const double ax = a.horizontal ? -sa : 1, ay = a.horizontal ? 1 : -sa,
                 bx = b.horizontal ? -sb : 1, by = b.horizontal ? 1 : -sb;
    const double da = ya - double(a.horizontal ? q.y : q.x),
                 db = yb - double(b.horizontal ? q.y : q.x);
    const double det = ax * by - ay * bx;
    if (std::abs(det) < .2)
        return false;
    move = Point((da * by - db * ay) / det, (ax * db - bx * da) / det);
    return true;
}

bool intersect(const Curve& a, const Curve& b, Point start, float limit, Point& q) {
    q = start;
    for (int i = 0; i < 5; ++i) {
        Point move;
        if (!intersection_step(a, b, q, move))
            return false;
        q += move;
        if (!(length(q - start) < limit))
            return false;
        if (length(move) < .001F)
            return true;
    }
    return false;
}
bool fit_pass(const cv::Mat& gray, const Grid& cells, std::array<int, 2>& levels, float span,
              EdgePass pass, Quad& corners, bool& repeat) {
    std::array<Curve, 4> edges;
    bool nonlinear = false;
    for (int i = 0; i < 4; ++i) {
        if (!fit_edge(gray, corners, i, levels, pass, edges[i]))
            return false;
        nonlinear |= edges[i].c[2] != 0 || edges[i].c[3] != 0;
    }
    Quad trial;
    float move = 0;
    for (int i = 0; i < 4; ++i) {
        if (!intersect(edges[(i + 3) % 4], edges[i], corners[i], std::max(4.F, .12F * span),
                       trial[i]))
            return false;
        move = std::max(move, length(trial[i] - corners[i]));
    }
    // Strong distortion can move straight-homography sample centers across a bit transition.
    // Check all 64 oriented cells, using the measured edge offsets if needed.
    if (pass != EdgePass::proposal && !read_levels(gray, cells, trial, levels, true) &&
        !read_levels(gray, cells, trial, levels, true, &edges))
        return false;
    corners = trial;
    repeat = move >= (nonlinear ? .5F : 1.5F);
    return true;
}
}  // namespace

bool fit_curved_edges(const cv::Mat& gray, const Grid& cells, Quad& corners) {
    const float span = length(corners[1] - corners[0]);
    std::array<int, 2> levels{};
    if (!(span >= 58 && span < 2800) || !read_levels(gray, cells, corners, levels, false))
        return false;

    // A sparse cubic estimates the search location only. Publish the corners from the
    // full native profile fit after the oriented cell check succeeds.
    Quad trial = corners;
    bool repeat = false;
    if (fit_pass(gray, cells, levels, span, EdgePass::proposal, trial, repeat) &&
        fit_pass(gray, cells, levels, span, EdgePass::measurement, trial, repeat)) {
        corners = trial;
        return true;
    }
    if (!fit_pass(gray, cells, levels, span, EdgePass::initial, corners, repeat))
        return false;
    if (repeat)
        fit_pass(gray, cells, levels, span, EdgePass::refinement, corners, repeat);
    return true;
}

namespace {
constexpr int kRailSamples = 24;
constexpr int kMaximumRailSamples = 64;
constexpr int kMaximumSearchRadiusPx = 16;

using RailSamples = std::array<Crossing, kMaximumRailSamples>;

struct RailTangents {
    Point start;
    Point start_tangent;
    Point end;
    Point end_tangent;
};

bool visible_rail_center(const cv::Mat& gray, Point center, int radius_px) {
    // This margin covers every bilinear tap along the rotated search line, including on ROIs.
    return !(center.x < radius_px + 3 || center.y < radius_px + 3 ||
             center.x >= gray.cols - radius_px - 4 || center.y >= gray.rows - radius_px - 4);
}

template <class Gradient>
bool gradient_centroid(int extent, Gradient gradient, float& offset, float& peak) {
    float energy = 0, moment = 0;
    peak = 0;
    for (int i = -extent; i <= extent; ++i) {
        const float g = std::max(0.F, gradient(i));
        const float weight = g * g;
        peak = std::max(peak, g);
        energy += weight;
        moment += weight * i;
    }
    if (!(peak >= 9 && energy >= 50))
        return false;
    offset = moment / energy;
    return true;
}

bool measure_rail(const cv::Mat& gray, Point start, Point delta, Point normal, int radius_px,
                  RailSamples& samples, int& count, float& spread, int& spread_count) {
    constexpr float kSampleSpan = .92F;
    const int bins = 2 * radius_px + 3;
    const int middle = bins / 2;
    count = 0;
    for (int i = 0; i < kRailSamples; ++i) {
        const float fraction = .5F + kSampleSpan * ((i + .5F) / kRailSamples - .5F);
        const Point center = start + fraction * delta;
        if (!visible_rail_center(gray, center, radius_px))
            continue;
        std::array<float, 2 * kMaximumSearchRadiusPx + 3> profile;
        for (int j = 0; j < bins; ++j)
            profile[j] = bilinear(gray, center + static_cast<float>(j - middle) * normal);

        float offset, peak;
        const auto gradient = [&](int offset_bin) {
            return profile[middle + offset_bin + 1] - profile[middle + offset_bin - 1];
        };
        if (!gradient_centroid(middle - 1, gradient, offset, peak))
            continue;
        const float amplitude =
                .5F * (profile[bins - 1] + profile[bins - 2] - profile[0] - profile[1]);
        if (amplitude > 15) {
            spread += amplitude / peak;
            ++spread_count;
        }
        samples[count++] = {fraction, offset};
    }
    return count >= kRailSamples / 3;
}

// On a straight edge, each integer row or column gives an independent native
// intensity profile. Project its measured crossing back onto the edge and normal.
bool measure_scanline_rail(const cv::Mat& gray, Point start, Point delta, Point normal,
                           int radius_px, int spacing_px, RailSamples& samples, int& count) {
    const bool horizontal = std::abs(delta.x) >= std::abs(delta.y);
    const float delta_squared = delta.dot(delta);
    if (!horizontal) {
        std::swap(start.x, start.y);
        std::swap(delta.x, delta.y);
        std::swap(normal.x, normal.y);
    }
    const float major = start.x, minor = start.y, run = delta.x, rise = delta.y;
    const float normal_minor = normal.y;
    int columns = gray.cols, rows = gray.rows;
    std::ptrdiff_t column_step = 1, row_step = gray.step[0];
    if (!horizontal) {
        std::swap(columns, rows);
        std::swap(column_step, row_step);
    }
    const int extent = cvCeil(radius_px / std::abs(normal_minor));
    const int polarity = normal_minor > 0 ? 1 : -1;
    const float along_edge = rise / delta_squared;
    const int probes = std::clamp(cvRound(std::abs(run) / spacing_px), 12, kMaximumRailSamples);
    const float end_margin = std::clamp((extent + 1) * std::abs(along_edge), .025F, .25F);
    count = 0;
    for (int i = 0; i < probes; ++i) {
        // Keep the transverse scan away from the two adjoining edges.
        const float fraction = end_margin + (1.F - 2.F * end_margin) * (i + .5F) / probes;
        const int x = cvRound(major + fraction * run);
        if (x < 0 || x >= columns)
            continue;
        const float t = (x - major) / run;
        const float expected = minor + t * rise;
        const int center = cvRound(expected);
        if (center < extent + 1 || center >= rows - extent - 1)
            continue;
        const auto* pixel = gray.data + x * column_step + center * row_step;
        const auto gradient = [&](int offset_bin) {
            return static_cast<float>(polarity * (pixel[(offset_bin + 1) * row_step] -
                                                  pixel[(offset_bin - 1) * row_step]));
        };
        float offset, peak;
        if (gradient_centroid(extent, gradient, offset, peak)) {
            const float shift = center - expected + offset;
            samples[count++] = {t + shift * along_edge, shift * normal_minor};
        }
    }
    return count >= probes / 3;
}

bool fit_affine_offsets(const RailSamples& samples, int count, float& intercept, float& slope) {
    constexpr float kRobustResidualPx = 2.25F;
    intercept = slope = 0;
    for (int pass = 0; pass < 2; ++pass) {
        NormalEquations<float, 2> fit;
        for (int i = 0; i < count; ++i) {
            const auto [t, position] = samples[i];
            const float error = std::abs(position - intercept - slope * t);
            fit.add(t, position,
                    pass == 0 ? 1.F : kRobustResidualPx / std::max(kRobustResidualPx, error));
        }
        if (!fit_line(fit, 1.e-4F, intercept, slope))
            return false;
    }
    return true;
}

bool fit_quadratic_offsets(const RailSamples& samples, int count, float intercept, float slope,
                           float maximum_quadratic_px, std::array<float, 3>& coefficients) {
    NormalEquations<float, 3> fit;
    // Fit in centered coordinates. The affine estimate limits the effect of off-rail samples.
    for (int i = 0; i < count; ++i) {
        const auto [fraction, position] = samples[i];
        const float weight =
                1.F / std::max(1.F, std::abs(position - intercept - slope * fraction) * .35F);
        fit.add(fraction - .5F, position, weight);
    }
    const auto [a, b, c, d, e] = fit.moments;
    const auto [f, g, h] = fit.rhs;
    cv::Vec3f solution;
    if (!cv::solve(cv::Matx33f(a, b, c, b, c, d, c, d, e), cv::Vec3f(f, g, h), solution,
                   cv::DECOMP_CHOLESKY))
        return false;
    const std::array<float, 3> fit_coefficients{solution[0], solution[1], solution[2]};
    if (std::abs(fit_coefficients[2]) > maximum_quadratic_px)
        return false;

    float affine_error = 0, quadratic_error = 0;
    for (int i = 0; i < count; ++i) {
        const auto [fraction, position] = samples[i];
        const float t = fraction - .5F;
        const float fitted_error = position - polynomial_value(fit_coefficients, t);
        const float initial_error = position - (intercept + slope * fraction);
        quadratic_error += std::min(25.F, fitted_error * fitted_error);
        affine_error += std::min(25.F, initial_error * initial_error);
    }
    if (quadratic_error <= .85F * affine_error)
        coefficients = fit_coefficients;
    return true;
}
}  // namespace

static bool fit_rail_tangents(const cv::Mat& gray, const Quad& corners, int side,
                              const LargeTagRefinementConfig& config, bool straight_rails,
                              int scanline_spacing_px, RailTangents& rail, float& spread,
                              int& spread_count) {
    const Point start = corners[side];
    const Point delta = corners[(side + 1) % 4] - start;
    const float length_px = length(delta);
    if (!std::isfinite(length_px) || length_px < config.minimum_side_px_)
        return false;
    const Point normal(delta.y / length_px, -delta.x / length_px);
    RailSamples samples;
    int count;
    const bool measured =
            straight_rails && scanline_spacing_px > 0
                    ? measure_scanline_rail(gray, start, delta, normal, config.search_radius_px_,
                                            scanline_spacing_px, samples, count)
                    : measure_rail(gray, start, delta, normal, config.search_radius_px_, samples,
                                   count, spread, spread_count);
    if (!measured)
        return false;
    float intercept, slope;
    if (!fit_affine_offsets(samples, count, intercept, slope))
        return false;
    std::array<float, 3> coefficients{intercept, slope, 0};
    const float origin = straight_rails ? 0.F : -.5F;
    if (!straight_rails) {
        coefficients[0] += .5F * slope;
        if (!fit_quadratic_offsets(samples, count, intercept, slope, config.maximum_quadratic_px_,
                                   coefficients))
            return false;
    }
    const auto tangent = [&](float t) {
        return delta + normal * (coefficients[1] + (2 * t) * coefficients[2]);
    };
    rail = {start + normal * polynomial_value(coefficients, origin), tangent(origin),
            start + delta + normal * polynomial_value(coefficients, origin + 1),
            tangent(origin + 1)};
    return true;
}

bool fit_long_tag_edges(const cv::Mat& gray, const Quad& corners, Quad& fitted,
                        const LargeTagRefinementConfig& config, bool straight_rails,
                        int scanline_spacing_px) {
    std::array<RailTangents, 4> rails;
    float spread = 0;
    int spread_count = 0;
    for (int side = 0; side < 4; ++side) {
        if (!fit_rail_tangents(gray, corners, side, config, straight_rails, scanline_spacing_px,
                               rails[side], spread, spread_count))
            return false;
    }
    // Blurred outer transitions benefit from longer intensity profiles. The ordinary
    // geometry already fits sharp prints with a narrow edge.
    if (!straight_rails && (!spread_count || spread < spread_count * config.minimum_blur_ratio_))
        return false;
    Quad trial;
    for (int side = 0; side < 4; ++side) {
        const auto& previous = rails[(side + 3) % 4];
        const auto& current = rails[side];
        const float determinant = cross(previous.end_tangent, current.start_tangent);
        if (std::abs(determinant) < 10)
            return false;
        trial[side] = previous.end + cross(current.start - previous.end, current.start_tangent) /
                                             determinant * previous.end_tangent;
        if (!(length(trial[side] - corners[side]) <= config.maximum_corner_motion_px_))
            return false;
    }
    fitted = trial;
    return true;
}
static bool eligible_long_tag(const Quad& corners, const LargeTagRefinementConfig& config,
                              bool straight_rails) {
    float shortest_px = std::numeric_limits<float>::infinity(), longest_px = 0;
    for (int i = 0; i < 4; ++i) {
        const float edge_px = length(corners[(i + 1) % 4] - corners[i]);
        shortest_px = std::min(shortest_px, edge_px);
        longest_px = std::max(longest_px, edge_px);
    }
    if (shortest_px < config.minimum_side_px_ ||
        (!straight_rails && shortest_px < config.minimum_short_to_long_ratio_ * longest_px))
        return false;
    return true;
}

void refine_large_tags(const cv::Mat& gray, std::vector<Detection>& tags,
                       const LargeTagRefinementConfig& config, bool straight_rails,
                       int scanline_spacing_px) {
    if (!config.enabled_ || tags.empty() || tags.size() > config.maximum_tags_ ||
        (!straight_rails && gray.total() < config.minimum_frame_pixels_))
        return;

    for (auto& tag : tags) {
        const auto& corners = tag.corners_px_;
        if (!eligible_long_tag(corners, config, straight_rails))
            continue;
        Quad refined;
        if (!fit_long_tag_edges(gray, corners, refined, config, straight_rails,
                                scanline_spacing_px))
            continue;
        if (verify_payload(gray, refined, tag.id_, config.minimum_ring_matches_,
                           config.minimum_decode_contrast_, tag.corrected_bits_))
            tag.corners_px_ = refined;
    }
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
