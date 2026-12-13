// SPDX-License-Identifier: Apache-2.0
#include "cpu_grid_refine.hpp"
#include "square_tag_geometry.hpp"
#include "square_tag_line_fit.hpp"
#include "square_tag_projective_fit.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace aruco3cuda::cpu::detail {
namespace {
using square_tag::bilinear;
using square_tag::EdgeSample;
using square_tag::inside_bilinear;
using square_tag::length;
using square_tag::Point;
using square_tag::ProjectiveNormalEquations;
using square_tag::ProjectiveParameters;
using square_tag::ProjectiveWeightOrder;
using square_tag::visible_bilinear;
// CpuDetector supports payloads through 7×7 and up to 16 border cells per side.
constexpr int kMaximumGridSide = 39;
constexpr int kMaximumRadius = 32;
const std::array<Point, 4> kUnitSquare{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};

Point project(const cv::Mat& homography, double u, double v) {
    const double* m = homography.ptr<double>();
    const double inverse = 1.0 / (m[6] * u + m[7] * v + m[8]);
    return Point(static_cast<float>((m[0] * u + m[1] * v + m[2]) * inverse),
                 static_cast<float>((m[3] * u + m[4] * v + m[5]) * inverse));
}

int cell(const cv::Mat& cells, int x, int y) {
    if (x < 0 || x >= cells.cols || y < 0 || y >= cells.rows)
        return 255;
    return cells.at<unsigned char>(y, x);
}

void measure_transition(const cv::Mat& image, Point p, Point normal, int radius, Point center,
                        float span, ProjectiveNormalEquations& system) {
    // Omit a complete normal scan when any sample could reach outside the visible image.
    if (!(p.x >= radius + 2 && p.y >= radius + 2 && p.x < image.cols - radius - 2 &&
          p.y < image.rows - radius - 2))
        return;
    float mass = 0, moment = 0, peak = 0;
    // Dark and light probes are four half-pixel steps apart. The visibility check
    // above covers this whole interval. Buffer the scalar profile once so sampling
    // does not depend on the preceding weights or on a circular-buffer update.
    constexpr int kLag = 4;
    std::array<float, 4 * kMaximumRadius + kLag + 1> luminance;
    const int intervals = 4 * radius;
    for (int i = 0; i <= intervals + kLag; ++i) {
        const float offset = (i - 2 * radius - 2) * .5F;
        luminance[i] = visible_bilinear(image, p + offset * normal);
    }
    for (int i = 0; i <= intervals; ++i) {
        const float offset = (i - 2 * radius) * .5F;
        const float dark = luminance[i], light = luminance[i + kLag];
        const float gradient = std::max(0.0F, light - dark);
        const float weight = gradient * gradient;
        mass += weight;
        moment += weight * offset;
        peak = std::max(peak, gradient);
    }
    if (peak >= 8.0F) {
        const cv::Point2d relative = (p - center) * (1.0F / span);
        const auto jacobian = square_tag::projective_jacobian(relative, cv::Point2d(normal));
        // The original fit accumulated the upper triangle and mirrored it for the solve.
        system.add<ProjectiveWeightOrder::kColumn>(jacobian, double(std::min(peak, 100.0F)),
                                                   double(moment / mass));
    }
}

template <bool Visible>
EdgeSample locate_sample(const cv::Mat& gray, Point p, Point normal, int radius, float t) {
    const auto read = [&](Point q) {
        if constexpr (Visible)
            return visible_bilinear(gray, q);
        return bilinear(gray, q);
    };
    float best = 0;
    int offset = 0;
    // The coarse search and the half-pixel refinement share integer samples.
    std::array<float, 2 * kMaximumRadius + 3> coarse;
    for (int k = -radius - 1; k <= radius + 1; ++k)
        coarse[k + radius + 1] = read(p + static_cast<float>(k) * normal);
    for (int k = -radius; k <= radius; ++k) {
        const float inside = coarse[k + radius];
        const float outside = coarse[k + radius + 2];
        const float gradient = inside < 0 || outside < 0 ? 0.0F : std::max(0.0F, outside - inside);
        const float value = gradient * (1 - .32F * std::abs(k) / radius);
        if (value > best) {
            best = value;
            offset = k;
        }
    }
    float mass = 0, moment = 0;
    // Nine two-pixel gradients span thirteen half-pixel samples.
    std::array<float, 13> local;
    for (int j = 0; j < 13; ++j) {
        const float sample_offset = offset + .5F * (j - 6);
        const int k = offset + j / 2 - 3 + radius + 1;
        local[j] = j % 2 == 0 && k >= 0 && k < 2 * radius + 3 ? coarse[k]
                                                              : read(p + sample_offset * normal);
    }
    for (int j = 0; j < 9; ++j) {
        const float d = offset + .5F * (j - 4);
        const float lower = local[j], upper = local[j + 4];
        const float gradient = lower < 0 || upper < 0 ? 0.F : std::max(0.F, upper - lower);
        mass += gradient * gradient;
        moment += d * gradient * gradient;
    }
    return {t, mass > 0 ? moment / mass : offset, best};
}

square_tag::Line locate_outer_edge(const cv::Mat& gray, Point start, Point end, int limit_px) {
    const Point delta = end - start;
    const float span = length(delta);
    const square_tag::Line initial{start, delta * (1.0F / span)};
    const Point normal(initial.direction.y, -initial.direction.x);
    const int radius = std::clamp(static_cast<int>(std::ceil(span / 16)), 2, limit_px);
    constexpr int kCount = 24;
    std::array<EdgeSample, kCount> samples{};
    for (int i = 0; i < kCount; ++i) {
        const float t = .07F + i * (.86F / (kCount - 1));
        const Point p = start + t * delta;
        // The subpixel search can extend three pixels past the coarse scan.
        const int bound = radius + 4;
        const bool visible =
                p.x >= bound && p.y >= bound && p.x < gray.cols - bound && p.y < gray.rows - bound;
        samples[i] = visible ? locate_sample<true>(gray, p, normal, radius, t)
                             : locate_sample<false>(gray, p, normal, radius, t);
    }
    square_tag::EdgeFit fit;
    if (!square_tag::fit_robust_edge(samples, fit))
        return initial;
    const auto direction = delta + fit.slope_px_ * normal;
    return {start + fit.offset_px_ * normal, direction * (1.0F / length(direction))};
}

void align_outer_edges(const cv::Mat& gray, int limit_px, std::vector<Point>& quad) {
    std::array<square_tag::Line, 4> lines{};
    std::array<Point, 4> next{};
    for (int i = 0; i < 4; ++i) {
        const float span = length(quad[(i + 1) % 4] - quad[i]);
        if (!(span >= 8 && span <= 4.0F * std::max(gray.cols, gray.rows)))
            return;
        lines[i] = locate_outer_edge(gray, quad[i], quad[(i + 1) % 4], limit_px);
    }
    if (square_tag::intersect_quad_edges(lines, .12F, next, [&](int i, Point corner) {
            return length(corner - quad[i]) <= .2F * length(quad[(i + 1) % 4] - quad[i]);
        }))
        std::copy(next.begin(), next.end(), quad.begin());
}

enum class TransitionSamples { kTwoPerCell, kMidpoint, kSixPerCell };

struct TransitionFit {
    const cv::Mat& image_;
    Point center_;
    float span_;
    int radius_;
    TransitionSamples sampling_;
    ProjectiveNormalEquations system_;

    void add(Point start, Point end, bool reverse) {
        const Point edge = end - start;
        const float width = length(edge);
        if (!(width >= 2.25F && std::isfinite(width)))
            return;
        Point normal = Point(edge.y, -edge.x) * (1.0F / width);
        if (reverse)
            normal = -normal;
        const int radius = std::max(
                1, static_cast<int>(std::min(static_cast<float>(this->radius_), width * .3F)));
        const auto vote = [&](float fraction) {
            measure_transition(this->image_, start + fraction * edge, normal, radius, this->center_,
                               this->span_, this->system_);
        };
        switch (this->sampling_) {
            case TransitionSamples::kMidpoint:
                vote(.50F);
                break;
            case TransitionSamples::kSixPerCell:
                for (float fraction : {.22F, .33F, .44F, .56F, .67F, .78F})
                    vote(fraction);
                break;
            case TransitionSamples::kTwoPerCell:
                vote(.30F);
                vote(.70F);
                break;
        }
    }
};

struct GridVertex {
    float x_, y_;
    Point point() const { return {this->x_, this->y_}; }
};
using Vertices = std::array<std::array<GridVertex, kMaximumGridSide + 1>, kMaximumGridSide + 1>;

template <bool kHorizontal>
void add_grid_transitions(const cv::Mat& cells, const Vertices& vertices, TransitionFit& fit) {
    const int side = cells.cols;
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i <= side; ++i) {
            const int first = kHorizontal ? cell(cells, j, i - 1) : cell(cells, i - 1, j);
            const int second = kHorizontal ? cell(cells, j, i) : cell(cells, i, j);
            if (first == second)
                continue;
            const auto& start = kHorizontal ? vertices[i][j] : vertices[j][i];
            const auto& end = kHorizontal ? vertices[i][j + 1] : vertices[j + 1][i];
            fit.add(start.point(), end.point(), kHorizontal != (second < first));
        }
    }
}

bool apply_grid_fit(ProjectiveNormalEquations& system, Point center, float span,
                    std::vector<Point>& quad) {
    ProjectiveParameters solution;
    return system.count() >= 16 && system.solve(solution) &&
           square_tag::apply_projective_fit(quad, center, span, solution,
                                            std::min(span * .13F, 9.0F)) &&
           cv::isContourConvex(quad) && cv::contourArea(quad, true) > 0;
}

bool fit_payload(const cv::Mat& image, const cv::Mat& cells, int radius_limit_px,
                 TransitionSamples sampling, std::vector<Point>& quad) {
    float span = 0;
    for (int i = 0; i < 4; ++i)
        span += .25F * length(quad[(i + 1) % 4] - quad[i]);
    if (!(span >= 18 && span <= 4.0F * std::max(image.cols, image.rows)))
        return false;
    const auto transform = cv::getPerspectiveTransform(kUnitSquare.data(), quad.data());
    const Point center = project(transform, .5, .5);
    const int radius = std::clamp(static_cast<int>(span / 32), 2, radius_limit_px);
    // Horizontal and vertical transitions share their projected endpoints.
    const int side = cells.cols;
    Vertices vertices;
    for (int y = 0; y <= side; ++y) {
        for (int x = 0; x <= side; ++x) {
            const Point vertex = project(transform, double(x) / side, double(y) / side);
            vertices[y][x] = {vertex.x, vertex.y};
        }
    }
    TransitionFit fit{image, center, span, radius, sampling, {}};
    add_grid_transitions<false>(cells, vertices, fit);
    add_grid_transitions<true>(cells, vertices, fit);
    return apply_grid_fit(fit.system_, center, span, quad);
}

bool valid_grid(const cv::Mat& cells) {
    return cells.type() == CV_8UC1 && cells.cols == cells.rows && cells.cols >= 3 &&
           cells.cols <= kMaximumGridSide;
}

bool validate_fit(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                  const std::vector<Point>& corners) {
    return gray.type() == CV_8UC1 && valid_grid(cells) && corners.size() == 4 &&
           radius_limit_px >= 2 && radius_limit_px <= kMaximumRadius &&
           cv::isContourConvex(corners) && cv::contourArea(corners, true) > 0.0;
}

bool has_visible_cells(const cv::Mat& gray, int side, const std::vector<Point>& quad) {
    // A successful fit has positive area and is convex. Its interior grid stays
    // inside the projected quadrilateral when all four corners have a visible margin.
    if (std::all_of(quad.begin(), quad.end(), [&](Point p) {
            return p.x >= 1 && p.y >= 1 && p.x < gray.cols - 2 && p.y < gray.rows - 2;
        }))
        return true;
    // A decoded patch may come from a warp that pads the frame. Check the source pixels.
    const auto transform = cv::getPerspectiveTransform(kUnitSquare.data(), quad.data());
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            if (!inside_bilinear(gray, project(transform, (x + .5) / side, (y + .5) / side)))
                return false;
    return true;
}
bool fit_outer_and_grid(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                        TransitionSamples sampling, std::vector<cv::Point2f>& corners) {
    if (!validate_fit(gray, cells, radius_limit_px, corners))
        return false;
    auto fitted = corners;
    align_outer_edges(gray, std::min(32, 6 * radius_limit_px), fitted);
    if (!fit_payload(gray, cells, radius_limit_px, sampling, fitted) ||
        !has_visible_cells(gray, cells.cols, fitted))
        return false;
    if (sampling == TransitionSamples::kSixPerCell) {
        auto next = fitted;
        if (fit_payload(gray, cells, radius_limit_px, sampling, next) &&
            has_visible_cells(gray, cells.cols, next))
            fitted.swap(next);
    }
    corners.swap(fitted);
    return true;
}
}  // namespace

bool fit_decoded_grid(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                      std::vector<cv::Point2f>& corners) {
    return fit_outer_and_grid(gray, cells, radius_limit_px, TransitionSamples::kTwoPerCell,
                              corners);
}

bool fit_dense_decoded_grid(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                            std::vector<cv::Point2f>& corners) {
    return fit_outer_and_grid(gray, cells, radius_limit_px, TransitionSamples::kSixPerCell,
                              corners);
}

bool fit_decoded_payload_grid(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                              std::vector<cv::Point2f>& corners) {
    if (!validate_fit(gray, cells, radius_limit_px, corners))
        return false;
    auto fitted = corners;
    if (!fit_payload(gray, cells, radius_limit_px, TransitionSamples::kMidpoint, fitted) ||
        !has_visible_cells(gray, cells.cols, fitted))
        return false;
    corners.swap(fitted);
    return true;
}

bool fit_visible_payload_grid(const cv::Mat& gray, const cv::Mat& cells, int radius_limit_px,
                              std::vector<cv::Point2f>& corners) {
    if (!validate_fit(gray, cells, radius_limit_px, corners))
        return false;
    auto fitted = corners;
    if (!fit_payload(gray, cells, radius_limit_px, TransitionSamples::kMidpoint, fitted))
        return false;
    corners.swap(fitted);
    return true;
}

namespace {
using GridLuminance = std::array<float, kMaximumGridSide * kMaximumGridSide>;

std::optional<float> measure_grid_luminance(const cv::Mat& gray, const cv::Mat& cells,
                                            const std::vector<Point>& corners,
                                            GridLuminance& samples) {
    const int side = cells.cols;
    const auto transform = cv::getPerspectiveTransform(kUnitSquare.data(), corners.data());
    std::array<float, 2> sums{};
    std::array<int, 2> counts{};
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const auto at = project(transform, (x + .5) / side, (y + .5) / side);
            const auto luminance = bilinear(gray, at);
            if (luminance < 0)
                return std::nullopt;
            const int color = cell(cells, x, y) != 0;
            sums[color] += luminance;
            ++counts[color];
            samples[y * side + x] = luminance;
        }
    }
    if (counts[0] == 0 || counts[1] == 0)
        return std::nullopt;
    const float black = sums[0] / counts[0], white = sums[1] / counts[1];
    if (white - black < 8)
        return std::nullopt;
    return (black + white) * .5F;
}

std::pair<int, int> count_grid_errors(const cv::Mat& cells, const GridLuminance& samples,
                                      float threshold, int border_cells) {
    const int side = cells.cols;
    const int payload_side = side - 2 * border_cells;
    const cv::Rect payload(border_cells, border_cells, payload_side, payload_side);
    int border_errors = 0, payload_errors = 0;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            if ((samples[y * side + x] > threshold) == (cell(cells, x, y) != 0))
                continue;
            if (!payload.contains(cv::Point(x, y)))
                ++border_errors;
            else
                ++payload_errors;
        }
    return {border_errors, payload_errors};
}
}  // namespace

bool visible_grid_matches(const cv::Mat& gray, const cv::Mat& cells,
                          const std::vector<Point>& corners, int correction_budget,
                          int border_budget, int border_cells) {
    if (gray.type() != CV_8UC1 || !valid_grid(cells) || corners.size() != 4 || border_cells < 1 ||
        border_cells > (cells.cols - 1) / 2)
        return false;
    GridLuminance samples;
    const auto threshold = measure_grid_luminance(gray, cells, corners, samples);
    if (!threshold)
        return false;
    const auto [border_errors, payload_errors] =
            count_grid_errors(cells, samples, *threshold, border_cells);
    return border_errors <= border_budget && payload_errors <= correction_budget;
}

}  // namespace aruco3cuda::cpu::detail
