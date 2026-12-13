// SPDX-License-Identifier: Apache-2.0
#include "grid_alignment.hpp"
#include "curved_edges.hpp"
#include "diffuse_edge_profile.hpp"
#include "edge_intervals.hpp"

#include "cpu_grid_refine.hpp"
#include "tag_codebook.hpp"
#include "tag_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace aruco3cuda::generated {
extern const DictionaryTable kDictApriltag36h11Table;
}

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

constexpr int kGridSide = 8;
constexpr float kCellWidth = 1.0F / kGridSide;
constexpr int kSearchLimit = 18;

// Each transition supplies a scalar displacement along its normal in source pixels.
// Positions are centered and scaled by the tag side for the projective least-squares solve.
struct EdgeOffset {
    Point position;
    Point normal;
    float offset;
    float weight;
};
using Offsets = std::array<EdgeOffset, 2 * kGridSide*(kGridSide + 1)>;
using Grid = cv::Matx<std::uint8_t, kGridSide, kGridSide>;
using Parameters = cv::Vec<double, 8>;

Point coordinate(const Projection& p, float u, float v) {
    return (p.initial + u * p.x + v * p.y) / (1 + u * p.z_x + v * p.z_y);
}

int color(const Grid& cells, int x, int y) {
    // A tag36h11 outer black border meets a white quiet zone.
    return x < 0 || x >= kGridSide || y < 0 || y >= kGridSide ? 1 : cells(y, x);
}

bool measure_offset(const cv::Mat& gray, Point center, Point normal, int radius, float& offset,
                    float& strength) {
    if (!(center.x > radius + 3 && center.x < gray.cols - radius - 3 && center.y > radius + 3 &&
          center.y < gray.rows - radius - 3))
        return false;
    std::array<float, 2 * kSearchLimit + 3> gradients;
    int best = 0;
    strength = 0;
    for (int i = -radius - 1; i <= radius + 1; ++i) {
        const float gradient = bilinear(gray, center + (i + 0.65F) * normal) -
                               bilinear(gray, center + (i - 0.65F) * normal);
        gradients[i + radius + 1] = std::max(gradient, 0.0F);
        if (std::abs(i) <= radius && gradient > strength) {
            strength = gradient;
            best = i;
        }
    }
    if (strength < 5.0F)
        return false;
    const int index = best + radius + 1;
    const float left = gradients[index - 1], right = gradients[index + 1];
    const float curvature = std::max(0.001F, 2 * strength - left - right);
    offset = best + std::clamp(0.5F * (right - left) / curvature, -0.65F, 0.65F);
    return true;
}

int axis_color(const Grid& cells, int axis, int i, int j) {
    return axis ? color(cells, j, i) : color(cells, i, j);
}

Point axis_coordinate(const Projection& projection, int axis, float u, float v) {
    return axis ? coordinate(projection, v, u) : coordinate(projection, u, v);
}

bool observe_transition(const cv::Mat& gray, const Grid& cells, const Projection& p, Point center,
                        float side, float radius_ratio, int axis, int i, int j,
                        EdgeOffset& result) {
    const int before = axis_color(cells, axis, i - 1, j);
    const int after = axis_color(cells, axis, i, j);
    if (before == after)
        return false;
    const float u = i * kCellWidth, v = j * kCellWidth;
    const Point start = axis_coordinate(p, axis, u, v);
    const Point end = axis_coordinate(p, axis, u, v + kCellWidth);
    const Point delta = end - start;
    const float span = length(delta);
    if (!(span >= 1.25F && std::isfinite(span)))
        return false;
    const Point midpoint = (start + end) * 0.5F;
    Point normal = Point(delta.y, -delta.x) * (1 / span);
    if ((before > after) != static_cast<bool>(axis))
        normal = -normal;
    const int radius = std::clamp(cvRound(span * radius_ratio), 1, kSearchLimit);
    float offset, strength;
    if (!measure_offset(gray, midpoint, normal, radius, offset, strength))
        return false;
    // Outside edges also respond to texture around the tag. Favor interior evidence.
    const float weight = i == 0 || i == kGridSide ? 0.32F : 1.0F;
    result = {(midpoint - center) * (1 / side), normal, offset, std::min(strength, 90.0F) * weight};
    return true;
}

int observe(const cv::Mat& gray, const Grid& cells, const Projection& p, Point center, float side,
            float radius_ratio, Offsets& offsets) {
    int count = 0;
    for (int axis = 0; axis < 2; ++axis) {
        for (int i = 0; i <= kGridSide; ++i) {
            for (int j = 0; j < kGridSide; ++j) {
                if (observe_transition(gray, cells, p, center, side, radius_ratio, axis, i, j,
                                       offsets[count]))
                    ++count;
            }
        }
    }
    return count;
}

Parameters edge_jacobian(const EdgeOffset& edge) {
    const auto p = edge.position;
    const auto n = edge.normal;
    const double projection = static_cast<double>(n.dot(p));
    return {double(n.x * p.x),
            double(n.x * p.y),
            double(n.x),
            double(n.y * p.x),
            double(n.y * p.y),
            double(n.y),
            -static_cast<double>(p.x) * projection,
            -static_cast<double>(p.y) * projection};
}

bool solve_offsets(const Offsets& offsets, int count, Parameters& solution, int passes) {
    // Reweight once to limit the influence of gradients belonging to a neighboring edge.
    for (int pass = 0; pass < passes; ++pass) {
        auto system = cv::Matx<double, 8, 8>::zeros();
        auto rhs = Parameters::all(0);
        for (int i = 0; i < count; ++i) {
            const auto& m = offsets[i];
            const Parameters jacobian = edge_jacobian(m);
            const double error = std::abs(double(m.offset) - jacobian.dot(solution));
            const double weight = double(m.weight) / (pass ? std::max(1.0, error / 0.65) : 1.0);
            const auto weighted = weight * jacobian;
            rhs += weighted * double(m.offset);
            system += weighted * jacobian.t();
        }
        if (!cv::solve(system, rhs, solution, cv::DECOMP_CHOLESKY))
            return false;
    }
    return true;
}

bool apply_solution(Quad& quad, Point center, float side, const Parameters& solution, float limit) {
    auto trial = quad;
    for (Point& corner : trial) {
        const cv::Point2d p = (corner - center) * (1 / side);
        const double scale = solution[6] * p.x + solution[7] * p.y;
        const Point move(solution[0] * p.x + solution[1] * p.y + solution[2] - p.x * scale,
                         solution[3] * p.x + solution[4] * p.y + solution[5] - p.y * scale);
        if (!(length(move) < limit))
            return false;
        corner += move;
    }
    quad = trial;
    return true;
}

bool fit(const cv::Mat& gray, const Grid& cells, float radius_ratio, Quad& quad) {
    Projection projection;
    const float side = length(quad[1] - quad[0]);
    if (!(side >= 13 && std::isfinite(side)) || !project(quad, projection))
        return false;
    const Point center = coordinate(projection, 0.5F, 0.5F);
    Offsets measurements;
    const int count = observe(gray, cells, projection, center, side, radius_ratio, measurements);
    auto solution = Parameters::all(0);
    if (count < 16 || !solve_offsets(measurements, count, solution, 2))
        return false;
    return apply_solution(quad, center, side, solution, std::max(2.0F, 0.14F * side));
}

bool verify(const cv::Mat& gray, const Grid& cells, const Quad& quad, int payload_budget,
            int border_budget) {
    return cpu::detail::visible_grid_matches(
            gray, cv::Mat(cells, false), {quad.begin(), quad.end()}, payload_budget, border_budget);
}

float border_midpoint_error(const cv::Mat& gray, const Projection& projection, int axis, int side,
                            float position, float minimum_contrast) {
    const auto sample = [&](float inset_cells) {
        const float inset = inset_cells * kCellWidth;
        const float coordinate = side == 0 ? inset : 1.0F - inset;
        return axis == 0 ? projection.sample(gray, coordinate, position)
                         : projection.sample(gray, position, coordinate);
    };
    const float dark = sample(0.41F), light = sample(-0.41F), edge = sample(0.0F);
    if (dark < 0 || edge < 0 || light - dark < minimum_contrast)
        return -1.0F;
    const float residual = (edge - 0.5F * (dark + light)) / (light - dark);
    return std::min(1.0F, residual * residual);
}

bool border_comparison_needed(const Quad& original, const Quad& fitted,
                              const GridBorderConfig& config) {
    float max_move_squared = 0;
    for (int k = 0; k < 4; ++k) {
        const Point move = fitted[k] - original[k];
        max_move_squared = std::max(max_move_squared, move.dot(move));
    }
    return !(max_move_squared < config.minimum_displacement_px_ * config.minimum_displacement_px_ ||
             length(original[0] - original[1]) < config.minimum_side_px_);
}

template <typename Sample>
void for_each_border_sample(Sample sample) {
    for (int axis = 0; axis < 2; ++axis)
        for (int side = 0; side < 2; ++side)
            for (float position : {0.21F, 0.47F, 0.79F})
                sample(axis, side, position);
}

bool compare_border_samples(const cv::Mat& gray, const Projection& before, const Projection& after,
                            const GridBorderConfig& config) {
    int support = 0;
    float original_error = 0, fitted_error = 0;
    // Sample the same visible quiet-zone transitions in both hypotheses. Internal edges
    // can be displaced by toner, blur, or a nonuniform print without moving the outer border.
    for_each_border_sample([&](int axis, int side, float position) {
        const float a =
                border_midpoint_error(gray, before, axis, side, position, config.minimum_contrast_);
        const float b =
                border_midpoint_error(gray, after, axis, side, position, config.minimum_contrast_);
        if (a >= 0 && b >= 0) {
            ++support;
            original_error += a;
            fitted_error += b;
        }
    });
    return support >= config.minimum_shared_samples_ &&
           original_error < config.maximum_original_mean_square_ * support &&
           fitted_error > original_error * config.minimum_error_ratio_ +
                                  config.minimum_mean_square_increase_ * support;
}

bool original_border_fits_better(const cv::Mat& gray, const Quad& original, const Quad& fitted,
                                 const GridBorderConfig& config) {
    if (!border_comparison_needed(original, fitted, config))
        return false;

    Projection before, after;
    if (!project(original, before) || !project(fitted, after))
        return false;
    return compare_border_samples(gray, before, after, config);
}

bool fit_transition_pair(const cv::Mat& gray, const Grid& cells, Quad& quad) {
    if (!fit(gray, cells, 0.47F, quad))
        return false;
    fit(gray, cells, 0.32F, quad);
    return true;
}

bool fit_verified(const cv::Mat& gray, const Grid& cells, int budget, Quad& seed) {
    return fit_transition_pair(gray, cells, seed) && verify(gray, cells, seed, budget, 4);
}

struct StripCounts {
    int accepted = 0;
    int quiet = 0;
    int broad = 0;
};

// Integrate the central pixels of an already localized step. The two
// local plateaus provide the intensity scale even on a tilted light field.
bool measure_faint_crossing(const std::uint8_t* at, std::ptrdiff_t stride, float normal_minor,
                            int minimum_contrast, float& displacement, StripCounts& counts,
                            bool room_for_wide) {
    const auto pixel = [&](int i) { return int(at[i * stride]); };
    float before = (pixel(-4) + pixel(-3) + pixel(-2)) / 3.F;
    float after = (pixel(2) + pixel(3) + pixel(4)) / 3.F;
    // Include the shoulders of a visibly blurred edge in the area integral.
    // Keep the narrow interval for a sharp step and for cells close to the frame edge.
    const bool broad =
            room_for_wide && std::abs(pixel(1) - pixel(-1)) < .8F * std::abs(before - after);
    int total = pixel(-1) + pixel(0) + pixel(1);
    if (broad) {
        before = (pixel(-6) + pixel(-5) + pixel(-4)) / 3.F;
        after = (pixel(4) + pixel(5) + pixel(6)) / 3.F;
        total += pixel(-2) + pixel(2);
    }
    const float contrast = before - after;
    if (-normal_minor * contrast < .55F * minimum_contrast)
        return false;
    const int width = broad ? 5 : 3;
    displacement += (total - width * after) / contrast - .5F * width;
    if (std::abs(displacement) > .65F)
        return false;
    ++counts.accepted;
    const int inner = broad ? 4 : 2;
    const int outer = inner + 2;
    counts.quiet +=
            std::abs(pixel(-outer) - pixel(-inner)) + std::abs(pixel(inner) - pixel(outer)) <=
            std::max(3.F, .05F * std::abs(contrast));
    return true;
}

// Across a sharp transition, the sum of normalized pixel intensities measures the
// area of the light side. Subtract the local plateau slope to account for lighting.
bool measure_sharp_crossing(const std::uint8_t* pixels, std::size_t minor, int radius,
                            float normal_minor, float& displacement, StripCounts& counts) {
    const int width = 2 * radius + 1;
    const int left = pixels[0], right = pixels[(width - 1) * minor];
    if (-normal_minor * (left - right) < 36)
        return false;
    const int left_slope = pixels[minor] - left;
    const int right_slope = right - pixels[(width - 2) * minor];
    const int roughness = std::abs(left_slope) + std::abs(right_slope);
    if (roughness > 5)
        return false;
    ++counts.accepted;
    counts.quiet += roughness <= 2;
    int total = 0;
    for (int j = 0; j < width; ++j)
        total += pixels[j * minor];
    const float drift = 0.5F * (left_slope + right_slope);
    const float right_level = right - drift * 2 * radius;
    const float area =
            (total - drift * width * radius - width * right_level) / (left - right_level);
    displacement = displacement - radius - 0.5F + area;
    if (std::abs(displacement) > 1.15F)
        return false;
    return true;
}

struct ScanAxes {
    int major_limit, minor_limit;
    std::size_t major, minor;

    ScanAxes(const cv::Mat& gray, bool horizontal)
        : major_limit(horizontal ? gray.cols : gray.rows),
          minor_limit(horizontal ? gray.rows : gray.cols),
          major(horizontal ? 1UL : gray.step[0]),
          minor(horizontal ? gray.step[0] : 1UL) {}
};

bool axis_point(Point& start, Point& end) {
    const Point delta = end - start;
    const bool horizontal = std::abs(delta.x) >= std::abs(delta.y);
    if (!horizontal) {
        std::swap(start.x, start.y);
        std::swap(end.x, end.y);
    }
    return horizontal;
}

bool measure_smooth_crossing(const std::uint8_t* at, std::ptrdiff_t minor, float normal_minor,
                             int minimum_contrast, float center_offset, float& displacement,
                             StripCounts& counts) {
    const int a = at[-6 * minor], b = at[-5 * minor], c = at[-4 * minor];
    const int x = at[4 * minor], y = at[5 * minor], z = at[6 * minor];
    const int left = a + b + c, right = x + y + z, contrast = left - right;
    if (-normal_minor * contrast < 2.25F * minimum_contrast)
        return false;
    const float limit = std::max(4.F, .025F * std::abs(contrast));
    if (std::max({a, b, c}) - std::min({a, b, c}) >= limit ||
        std::max({x, y, z}) - std::min({x, y, z}) >= limit)
        return false;
    const int area = at[-2 * minor] + at[-minor] + at[0] + at[minor] + at[2 * minor];
    displacement = center_offset + static_cast<float>(3 * area - 5 * right) / contrast - 2.5F;
    if (std::abs(displacement) > .98F)
        return false;
    ++counts.accepted;
    // An optical transition extends beyond the central pair of neighboring pixels.
    // Crisp raster steps retain their previous localization.
    counts.broad += 3 * std::abs(at[-minor] - at[minor]) < .85F * std::abs(contrast);
    return true;
}

enum class EdgeProfile { local, diffuse, smooth };

struct StripScan {
    const cv::Mat& gray;
    Point start;
    ScanAxes axes;
    float slope, normal_minor;
    int radius, contrast;
    bool smooth;

    int margin() const { return this->smooth ? 6 : (this->contrast ? 4 : this->radius); }

    bool sample(int pos, float& displacement, StripCounts& counts) const {
        const float predicted = this->start.y + (pos - this->start.x) * this->slope;
        const int middle = cvRound(predicted);
        const int margin = this->margin();
        if (middle < margin || middle >= this->axes.minor_limit - margin)
            return false;
        const auto* at = this->gray.data + pos * this->axes.major + middle * this->axes.minor;
        displacement = middle - predicted;
        if (this->smooth)
            return measure_smooth_crossing(at, this->axes.minor, this->normal_minor, this->contrast,
                                           displacement, displacement, counts);
        if (this->contrast)
            return measure_faint_crossing(at, this->axes.minor, this->normal_minor, this->contrast,
                                          displacement, counts,
                                          middle >= 6 && middle < this->axes.minor_limit - 6);
        return measure_sharp_crossing(at - this->radius * this->axes.minor, this->axes.minor,
                                      this->radius, this->normal_minor, displacement, counts);
    }
};

struct StripWindow {
    int first, last, step;
    bool fractional_positions;

    int position(Point start, float extent, int index) const {
        static constexpr auto phases = [] {
            std::array<float, 18> positions{};
            for (std::size_t i = 0; i < positions.size(); ++i)
                positions[i] = .14F + .72F * static_cast<float>(i) / (positions.size() - 1);
            return positions;
        }();
        return fractional_positions ? cvRound(start.x + extent * phases[index])
                                    : first + index * step;
    }

    int sample_count() const { return fractional_positions ? 18 : (last - first) / step + 1; }
};

bool average_strip(const StripScan& scan, float extent, const StripWindow& window,
                   StripCounts& counts, EdgeOffset& measurement) {
    int samples = 0;
    float sum_position = 0, sum_displacement = 0;
    const int sample_count = window.sample_count();
    int previous = window.first - 2;
    for (int index = 0; index < sample_count; ++index) {
        const int pos = window.position(scan.start, extent, index);
        if (pos == previous || pos < window.first || pos > window.last)
            continue;
        previous = pos;
        float displacement;
        if (!scan.sample(pos, displacement, counts))
            continue;
        sum_position += pos;
        sum_displacement += displacement;
        ++samples;
    }
    if (!samples)
        return false;
    const float mid = sum_position / samples;
    measurement.position = {mid, scan.start.y + (mid - scan.start.x) * scan.slope};
    measurement.offset = scan.smooth ? scan.normal_minor * sum_displacement / samples
                                     : sum_displacement / samples * scan.normal_minor;
    measurement.weight = static_cast<float>(samples);
    return true;
}

StripWindow strip_window(Point start, Point end, int limit, bool smooth, bool faint) {
    const float margin = smooth ? .14F * std::abs(end.x - start.x) : .45F;
    const int first = cvCeil(std::min(start.x, end.x) + margin);
    const int last = cvFloor(std::max(start.x, end.x) - margin);
    if (!smooth)
        return {first, last, 1, faint};
    const int begin = std::max(0, first), stop = std::min(limit - 1, last);
    return {begin, stop, std::max(1, (stop - begin) / 32), false};
}

bool measure_strip(const cv::Mat& gray, Point start, Point end, Point normal, Point center,
                   float side, EdgeOffset& measurement, StripCounts& counts, int contrast,
                   bool smooth) {
    const Point delta = end - start;
    const bool horizontal = axis_point(start, end);
    const float extent = end.x - start.x;
    if (!(std::abs(extent) >= (smooth ? 6.F : 1.F)))
        return false;
    const ScanAxes axes(gray, horizontal);
    const auto window = strip_window(start, end, axes.major_limit, smooth, contrast != 0);
    if (window.first < 0 || window.last >= axes.major_limit)
        return false;
    const StripScan scan{gray,
                         start,
                         axes,
                         (end.y - start.y) / extent,
                         horizontal ? normal.y : normal.x,
                         length(delta) < 6.F ? 2 : 3,
                         contrast,
                         smooth};
    if (!average_strip(scan, extent, window, counts, measurement))
        return false;
    if (!horizontal)
        std::swap(measurement.position.x, measurement.position.y);
    measurement.position = (measurement.position - center) * (1 / side);
    measurement.normal = normal;
    if (smooth) {
        // A shallow rail spanning less than two phases weakly constrains its normal.
        const float phase = std::clamp(.5F * std::abs(end.y - start.y), .05F, 1.F);
        measurement.weight *= phase * phase;
    }
    return true;
}

void accumulate_diffuse_strip(const cv::Mat& gray, const ScanAxes& axes, Point scan_start,
                              Point scan_end, float extent, float sign, int first, int last,
                              float n, int contrast, StripCounts& counts, float& weight,
                              float& position, float& displacement) {
    const float origin = scan_start.x;
    const int stride = std::max(2, (last - first + 17) / 16);
    for (int j = first; j <= last; j += stride) {
        const int pos = sign * j;
        const float t = (pos - origin) / extent;
        if (t < .15F || pos < 0 || pos >= axes.major_limit)
            continue;
        const float predicted = scan_start.y + t * (scan_end.y - scan_start.y);
        const int mid = cvRound(predicted);
        if (mid < 4 || mid >= axes.minor_limit - 4)
            continue;
        float offset, w;
        const auto* pixels = gray.data + pos * axes.major + mid * axes.minor;
        if (!diffuse_crossing(pixels, axes.minor, mid - predicted, n, contrast, offset, w))
            continue;
        const float step = std::abs(int(pixels[axes.minor]) - int(*(pixels - axes.minor)));
        const float plateaus =
                std::abs(int(pixels[3 * axes.minor]) - int(*(pixels - 3 * axes.minor)));
        ++counts.accepted;
        // Count transitions whose shoulders extend beyond the central two pixels.
        counts.broad += step < .9F * plateaus;
        weight += w;
        position += t * w;
        displacement += offset * w;
    }
}

bool measure_diffuse_strip(const cv::Mat& gray, Point start, Point end, Point normal, Point center,
                           float side, int contrast, EdgeOffset& result, StripCounts& counts) {
    const Point delta = end - start;
    Point scan_start = start, scan_end = end;
    const bool horizontal = axis_point(scan_start, scan_end);
    const float extent = scan_end.x - scan_start.x, origin = scan_start.x;
    if (std::abs(extent) < 5)
        return false;
    const float sign = extent > 0 ? 1.F : -1.F;
    const auto n = horizontal ? normal.y : normal.x;
    const ScanAxes axes(gray, horizontal);
    const int first = cvCeil(sign * origin + 1.45F),
              last = cvFloor(sign * (origin + .85F * extent));
    float weight = 0, position = 0, displacement = 0;
    accumulate_diffuse_strip(gray, axes, scan_start, scan_end, extent, sign, first, last, n,
                             contrast, counts, weight, position, displacement);
    if (!(weight > 0))
        return false;
    result = {(start + (position / weight) * delta - center) * (1 / side), normal,
              n * displacement / weight, weight};
    return true;
}

// A hard binary raster brackets the geometric edge between adjacent pixel centers.
// Fit this interval directly. Area integration assumes a pixel averages intensities
// over its footprint and discards these subpixel constraints on a point-sampled grid.
bool visible_cell_center(const cv::Mat& gray, Point center) {
    return center.x >= 0 && center.x <= gray.cols - 1 && center.y >= 0 && center.y <= gray.rows - 1;
}

bool collect_binary_votes(const cv::Mat& gray, const Projection& p, const Grid& cells,
                          std::array<int, 2>& levels, int (&votes)[2][2]) {
    levels = {-1, -1};
    for (int y = 0; y < kGridSide; ++y) {
        for (int x = 0; x < kGridSide; ++x) {
            const Point center = coordinate(p, (x + 0.5F) * kCellWidth, (y + 0.5F) * kCellWidth);
            if (!visible_cell_center(gray, center))
                return false;
            const int value = gray.ptr<std::uint8_t>(cvRound(center.y))[cvRound(center.x)];
            if (levels[0] < 0)
                levels[0] = value;
            const int second = value != levels[0];
            if (second && levels[1] < 0)
                levels[1] = value;
            if (value != levels[second])
                return false;
            ++votes[second][cells(y, x)];
        }
    }
    return true;
}

int binary_levels(const cv::Mat& gray, const Projection& p, const Grid& cells,
                  std::array<int, 2>& levels, int maximum_errors) {
    int votes[2][2]{};
    if (!collect_binary_votes(gray, p, cells, levels, votes))
        return -1;
    const bool reversed = levels[0] > levels[1];
    if (reversed)
        std::swap(levels[0], levels[1]);
    const int errors = votes[reversed][1] + votes[!reversed][0];
    return levels[0] >= 0 && levels[1] - levels[0] >= 15 && errors <= maximum_errors ? errors : -1;
}

struct BorderLine {
    Point point;
    Point direction;
};

bool intersect_borders(const std::array<BorderLine, 4>& edges, const Quad& corners, float limit,
                       Quad& trial) {
    for (int i = 0; i < 4; ++i) {
        const auto& a = edges[(i + 3) % 4];
        const auto& b = edges[i];
        const float det = cross(a.direction, b.direction);
        if (std::abs(det) < 0.3F)
            return false;
        const float t = cross(b.point - a.point, b.direction) / det;
        trial[i] = a.point + t * a.direction;
        if (!(length(trial[i] - corners[i]) < limit))
            return false;
    }
    return true;
}

// For an edge spanning at most 96 scanlines, the feasible polygon starts with
// four vertices and gains at most one vertex per intermediate sample.
constexpr int kBinaryMaxSpan = 96;
using FeasiblePolygon = std::array<Point, kBinaryMaxSpan + 8>;

bool fit_binary_offsets(const std::array<Point, kBinaryMaxSpan>& samples, int count,
                        bool rough_seed, float& offset, float& fitted_slope) {
    const Point first = samples[0], delta = samples[count - 1] - first;
    const float inv_x = 1 / delta.x;
    FeasiblePolygon polygon;
    const int vertices = fit_offset_intervals(
            count, .5F, 1e-6F,
            [&](int i) {
                const float phase = (samples[i].x - first.x) * inv_x;
                return std::pair{phase, (samples[i].y - first.y) - phase * delta.y};
            },
            polygon);
    if (vertices < 3)
        return false;
    Point centroid{};
    Point low = polygon[0], high = polygon[0];
    const float area2 = polygon_centroid<float>(polygon, vertices, centroid);
    for (int i = 1; i < vertices; ++i) {
        const Point v = polygon[i];
        low = {std::min(low.x, v.x), std::min(low.y, v.y)};
        high = {std::max(high.x, v.x), std::max(high.y, v.y)};
    }
    // Broad intervals give little localization information. Use the decoded payload fit
    // when the available border samples leave either endpoint uncertain by over half a pixel.
    if (!(area2 > 1e-7F) || (!rough_seed && (high.x - low.x > 0.5F || high.y - low.y > 0.5F)))
        return false;
    centroid *= 1 / (3 * area2);
    offset = first.y + centroid.x;
    fitted_slope = (delta.y + centroid.y - centroid.x) * inv_x;
    return true;
}

int collect_binary_samples(const cv::Mat& gray, Point start, float slope, int begin, int last,
                           const ScanAxes& axes, const std::array<int, 2>& levels,
                           bool bright_first, bool rough_seed,
                           std::array<Point, kBinaryMaxSpan>& samples) {
    int count = 0;
    for (int x = begin; x <= last; ++x) {
        const int guess = cvRound(start.y + (x - start.x) * slope);
        constexpr int offsets[] = {-1, 0, -2, 1, -3, 2, -4, 3, -5, 4};
        for (int i = 0; i < (rough_seed ? 10 : 6); ++i) {
            const int offset = offsets[i];
            const int y = guess + offset;
            if (y < 0 || y + 1 >= axes.minor_limit)
                continue;
            const auto* pixel = gray.data + x * axes.major + y * axes.minor;
            if (*pixel == levels[bright_first] && pixel[axes.minor] == levels[!bright_first]) {
                samples[count++] = Point(x, y + 0.5F);
                break;
            }
        }
    }
    return count;
}

bool binary_line(const cv::Mat& gray, Point start, Point end, const std::array<int, 2>& levels,
                 bool rough_seed, BorderLine& line) {
    const bool horizontal = axis_point(start, end);
    const ScanAxes axes(gray, horizontal);
    const float dx = end.x - start.x, length = std::abs(dx);
    // Flat steps provide no subpixel phase information for this fit.
    if (!(length >= 9 && length <= kBinaryMaxSpan && std::abs(start.y - end.y) >= 2))
        return false;
    const float slope = (end.y - start.y) / dx;
    const float inset = (rough_seed ? 0.10F : 0.035F) * length;
    const int begin = std::max(0, cvCeil(std::min(start.x, end.x) + inset));
    const int last = std::min(axes.major_limit - 1, cvFloor(std::max(start.x, end.x) - inset));
    const bool bright_first = (dx > 0) == horizontal;
    std::array<Point, kBinaryMaxSpan> samples;
    const int count = collect_binary_samples(gray, start, slope, begin, last, axes, levels,
                                             bright_first, rough_seed, samples);
    if (count < 6 || count * 5 < (last - begin + 1) * 4)
        return false;
    float offset, fitted_slope;
    if (!fit_binary_offsets(samples, count, rough_seed, offset, fitted_slope))
        return false;
    const Point first = samples[0];
    line = horizontal ? BorderLine{{first.x, offset}, {1, fitted_slope}}
                      : BorderLine{{offset, first.x}, {fitted_slope, 1}};
    return true;
}

template <typename FitLine>
bool fit_border_edges(const Quad& corners, float limit, Quad& trial, FitLine fit_line) {
    std::array<BorderLine, 4> edges;
    for (int i = 0; i < 4; ++i)
        if (!fit_line(corners[i], corners[(i + 1) % 4], edges[i]))
            return false;
    return intersect_borders(edges, corners, limit, trial);
}

bool preserves_binary_levels(const cv::Mat& gray, const Grid& cells, const Quad& trial,
                             const std::array<int, 2>& levels) {
    Projection current;
    std::array<int, 2> check;
    return project(trial, current) && binary_levels(gray, current, cells, check, 0) == 0 &&
           check == levels;
}

bool fit_binary_raster(const cv::Mat& gray, const Grid& cells, const Projection& p, Quad& corners) {
    std::array<int, 2> levels;
    // A coarse seed may displace a few cell centers. The final fit must reproduce
    // every bit, including the black border, at the original two intensities.
    const int errors = binary_levels(gray, p, cells, levels, kGridSide);
    if (errors < 0)
        return false;
    Quad trial;
    auto fit_edges = [&](bool rough) {
        return fit_border_edges(corners, rough ? 5.F : 2.5F, trial,
                                [&](Point start, Point end, BorderLine& line) {
                                    return binary_line(gray, start, end, levels, rough, line);
                                });
    };
    if (errors || !fit_edges(false)) {
        if (!fit_edges(true))
            return false;
        // Ignore a weakly constrained outer edge when the code is aligned already.
        float movement = 0;
        for (int i = 0; i < 4; ++i)
            movement = std::max(movement, length(trial[i] - corners[i]));
        if (!errors && movement < 1.25F)
            return false;
    }
    if (!preserves_binary_levels(gray, cells, trial, levels))
        return false;
    corners = trial;
    return true;
}

// Estimate the area of the light side across a native five-pixel transition.
// Samples near a corner or another cell edge can put a non-uniform patch in
// either plateau. Exclude them before fitting the marker's projective grid.
struct GridStrips {
    const cv::Mat& gray;
    float side;
    int faint_contrast;
    EdgeProfile profile;
    StripCounts counts;
    std::array<std::array<Point, kGridSide + 1>, kGridSide + 1> nodes;
    Point center;

    GridStrips(const cv::Mat& image, const Projection& projection, float span, int contrast,
               EdgeProfile mode)
        : gray(image), side(span), faint_contrast(contrast), profile(mode) {
        for (int y = 0; y <= kGridSide; ++y)
            for (int x = 0; x <= kGridSide; ++x)
                nodes[y][x] = coordinate(projection, x * kCellWidth, y * kCellWidth);
        center = nodes[kGridSide / 2][kGridSide / 2];
    }

    bool measure_strip_edge(Point start, Point end, Point normal, int edge, EdgeOffset& offset) {
        if (profile == EdgeProfile::diffuse)
            return measure_diffuse_strip(gray, start, end, normal, center, side, faint_contrast,
                                         offset, counts);
        const bool smooth = profile == EdgeProfile::smooth;
        if (!measure_strip(gray, start, end, normal, center, side, offset, counts, faint_contrast,
                           smooth))
            return false;
        // The continuous outer rail supplies strong corner constraints.
        if (smooth && (edge == 0 || edge == kGridSide))
            offset.weight *= 4;
        return true;
    }

    bool valid_span(float span) const { return span >= 1.F && (faint_contrast || span <= 64.F); }

    bool measure(int axis, int i, int j, bool reverse, EdgeOffset& offset) {
        const Point start = axis ? nodes[i][j] : nodes[j][i];
        const Point end = axis ? nodes[i][j + 1] : nodes[j + 1][i];
        const Point delta = end - start;
        const float span = length(delta);
        if (!valid_span(span))
            return false;
        Point normal(delta.y / span, -delta.x / span);
        return measure_strip_edge(start, end, reverse ? -normal : normal, i, offset);
    }

    bool supported() const {
        if (profile == EdgeProfile::local)
            return 4 * counts.quiet >= 3 * counts.accepted;
        return counts.accepted > 0 && 3 * counts.broad >= counts.accepted;
    }

    bool fit(const Grid& cells, Quad& trial) {
        Offsets offsets;
        int count = 0;
        for (int axis = 0; axis < 2; ++axis)
            for (int i = 0; i <= kGridSide; ++i)
                for (int j = 0; j < kGridSide; ++j) {
                    const int before = axis_color(cells, axis, i - 1, j);
                    const int after = axis_color(cells, axis, i, j);
                    if (before != after &&
                        measure(axis, i, j, (before > after) != bool(axis), offsets[count]))
                        ++count;
                }
        auto solution = Parameters::all(0);
        return count >= 14 && supported() && solve_offsets(offsets, count, solution, 1) &&
               apply_solution(trial, center, side, solution, faint_contrast ? .5F : 1.5F);
    }
};

void limit_grid_shear(const Quad& quad, Quad& trial, EdgeProfile profile) {
    if (profile == EdgeProfile::smooth)
        return;
    // Nearly axis-aligned rails can span one pixel phase along their full
    // length. Their fractional intensity does not constrain a new projective shear.
    int limited_edges = 0;
    Point shift{};
    for (int i = 0; i < 4; ++i) {
        const auto edge = quad[(i + 1) % 4] - quad[i];
        limited_edges += std::min(std::abs(edge.x), std::abs(edge.y)) < .5F;
        shift += trial[i] - quad[i];
    }
    if (limited_edges >= 2) {
        for (int i = 0; i < 4; ++i)
            trial[i] = quad[i] + .25F * shift;
    }
}

bool strip_side_supported(float side, int contrast) {
    return side >= 13 && (contrast || side <= 240);
}

bool fit_strip_grid(const cv::Mat& gray, const Grid& cells, int contrast, EdgeProfile profile,
                    Quad& quad, std::optional<int> budget = {}) {
    const float side = length(quad[1] - quad[0]);
    Projection projection;
    if (!strip_side_supported(side, contrast) || !project(quad, projection))
        return false;
    if (budget && side <= kBinaryMaxSpan + 1 && fit_binary_raster(gray, cells, projection, quad))
        return true;
    GridStrips strips(gray, projection, side, contrast, profile);
    Quad trial = quad;
    if (!strips.fit(cells, trial) || (budget && !verify(gray, cells, trial, *budget, 4)))
        return false;
    if (contrast)
        limit_grid_shear(quad, trial, profile);
    quad = trial;
    return true;
}

bool measure_sharp_border_crossing(const std::uint8_t* window, std::size_t minor, int sign,
                                   int guess, float expected, float& displacement) {
    int peak = 0, shift = 0;
    for (int k = -4; k <= 4; ++k) {
        const int gradient = window[(k + 5) * minor] - window[(k + 7) * minor];
        const int strength = sign * gradient - 3 * std::abs(k);
        if (strength > peak) {
            peak = strength;
            shift = k;
        }
    }
    if (peak < 50)
        return false;
    const auto* pixels = window + (shift + 4) * minor;
    const int first = pixels[0], last = pixels[4 * minor];
    const int contrast = first - last;
    if (sign * contrast < 50 || std::abs(first - pixels[minor]) > 3 ||
        std::abs(last - pixels[3 * minor]) > 3)
        return false;

    int sum = first;
    bool monotone = true;
    for (int j = 1; j <= 4; ++j) {
        const int sample = pixels[j * minor];
        sum += sample;
        monotone &= sign * (sample - pixels[(j - 1) * minor]) <= 7;
    }
    if (!monotone)
        return false;
    displacement =
            guess + shift - expected - 2.5F + (sum - 5 * last) / static_cast<float>(contrast);
    return true;
}

bool fit_sharp_border_samples(const cv::Mat& gray, const ScanAxes& axes, Point start, float slope,
                              float span, float mid, int begin, int stop, int stride, int possible,
                              int sign, float& correction, float& offset) {
    const auto major = axes.major, minor = axes.minor;
    int count = 0;
    float x_sum = 0, d_sum = 0, xx_sum = 0, xd_sum = 0, dd_sum = 0;
    for (int pos = begin; pos < stop; pos += stride) {
        const float expected = start.y + (pos - start.x) * slope;
        const int guess = cvRound(expected);
        if (guess < 6 || guess >= axes.minor_limit - 6)
            continue;
        const auto* window = gray.data + pos * major + (guess - 6) * minor;
        float displacement;
        if (!measure_sharp_border_crossing(window, minor, sign, guess, expected, displacement))
            continue;
        const float x = pos - mid;
        x_sum += x;
        d_sum += displacement;
        xx_sum += x * x;
        xd_sum += x * displacement;
        dd_sum += displacement * displacement;
        ++count;
    }
    if (count < 7 || count * 2 < possible)
        return false;
    const float variance = xx_sum - x_sum * x_sum / count;
    if (variance < 0.022F * span * span * count)
        return false;
    correction = (xd_sum - x_sum * d_sum / count) / variance;
    offset = (d_sum - correction * x_sum) / count;
    const float error = (dd_sum - correction * xd_sum - offset * d_sum) / count;
    if (!(error < 0.032F))
        return false;
    return true;
}

bool sharp_border_line(const cv::Mat& gray, Point start, Point end, BorderLine& line) {
    const bool horizontal = axis_point(start, end);
    const ScanAxes axes(gray, horizontal);
    const float extent = end.x - start.x;
    const float span = std::abs(extent);
    if (!(span > 9 && span < 240))
        return false;
    const float slope = (end.y - start.y) / extent;
    const float mid = 0.5F * (start.x + end.x);
    const int begin = std::max(0, cvCeil(std::min(start.x, end.x) + 0.09F * span));
    const int stop =
            std::min(axes.major_limit, cvFloor(std::max(start.x, end.x) - 0.09F * span) + 1);
    const int stride = std::max(1, (stop - begin) / 60);
    const int possible = (stop - begin + stride - 1) / stride;
    if (possible < 7)
        return false;
    const int sign = ((extent > 0) == horizontal) ? 1 : -1;
    float correction, offset;
    if (!fit_sharp_border_samples(gray, axes, start, slope, span, mid, begin, stop, stride,
                                  possible, sign, correction, offset))
        return false;
    const float height = start.y + (mid - start.x) * slope + offset;
    line = horizontal ? BorderLine{{mid, height}, {1, slope + correction}}
                      : BorderLine{{height, mid}, {slope + correction, 1}};
    return true;
}

bool canonical_grid(int id, Grid& grid) {
    const auto& table = generated::kDictApriltag36h11Table;
    if (id < 0 || id >= table.code_count_)
        return false;
    const auto code = table.codes_[4 * id];
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x)
            grid(y + 1, x + 1) = (code >> (6 * y + x)) & 1U;
    return true;
}

// Compare signed contrast across the visible internal transitions. A silhouette
// cut off by the image border can still have three well-localized corners.
void accumulate_transition(const cv::Mat& gray, const Grid& cells, const Projection& p, int x,
                           int y, float u, float v, int axis, float& sum, int& count) {
    const int next = axis ? cells(y + 1, x) : cells(y, x + 1);
    const int sign = next - cells(y, x);
    if (sign == 0)
        return;
    const auto a = axis ? p.sample(gray, u, v + 0.042F) : p.sample(gray, u + 0.042F, v);
    const auto b = axis ? p.sample(gray, u, v + 0.083F) : p.sample(gray, u + 0.083F, v);
    if (a >= 0 && b >= 0) {
        sum += (b - a) * sign;
        ++count;
    }
}

float transition_contrast(const cv::Mat& gray, const Grid& cells, const Quad& quad) {
    Projection p;
    if (!project(quad, p))
        return -1;
    float sum = 0;
    int count = 0;
    for (int y = 1; y < 7; ++y) {
        for (int x = 1; x < 7; ++x) {
            const float u = (x + 0.5F) / 8, v = (y + 0.5F) / 8;
            for (int axis = 0; axis < 2; ++axis) {
                accumulate_transition(gray, cells, p, x, y, u, v, axis, sum, count);
            }
        }
    }
    return count >= 12 ? sum / count : -1;
}

}  // namespace

bool accepts_grid_border_residual(const cv::Mat& gray, const Quad& quad, float minimum_contrast,
                                  float maximum_residual) {
    Projection projection;
    if (!project(quad, projection))
        return false;
    int support = 0;
    float squared_error = 0;
    for_each_border_sample([&](int axis, int side, float position) {
        const float error =
                border_midpoint_error(gray, projection, axis, side, position, minimum_contrast);
        if (error >= 0) {
            ++support;
            squared_error += error;
        }
    });
    return support >= 9 && squared_error <= maximum_residual * maximum_residual * support;
}

bool prefers_grid_transition_fit(const cv::Mat& gray, const Detection& candidate,
                                 const Detection& incumbent) {
    Grid cells{};
    if (candidate.id_ != incumbent.id_ || !canonical_grid(candidate.id_, cells))
        return false;
    const float trial = transition_contrast(gray, cells, candidate.corners_px_);
    const float baseline = transition_contrast(gray, cells, incumbent.corners_px_);
    return trial > baseline;
}

bool try_fit_sharp_border(const cv::Mat& gray, Quad& corners) {
    Quad trial;
    if (!fit_border_edges(corners, 4.5F, trial, [&](Point start, Point end, BorderLine& line) {
            return sharp_border_line(gray, start, end, line);
        }))
        return false;
    corners = trial;
    return true;
}

bool align_smooth_grid(const cv::Mat& gray, Detection& tag, int contrast, int minimum_side_px) {
    if (minimum_side_px <= 0)
        return false;
    for (int i = 0; i < 4; ++i)
        if (length(tag.corners_px_[i] - tag.corners_px_[(i + 1) % 4]) < minimum_side_px)
            return false;
    Grid cells{};
    auto trial = tag.corners_px_;
    if (!canonical_grid(tag.id_, cells) ||
        !fit_strip_grid(gray, cells, contrast, EdgeProfile::smooth, trial))
        return false;
    return commit_verified_refit(gray, trial, contrast, tag);
}

bool propose_diffuse_grid(const cv::Mat& gray, int id, int contrast, Quad& quad) {
    Grid cells = Grid::zeros();
    return canonical_grid(id, cells) &&
           fit_strip_grid(gray, cells, contrast, EdgeProfile::diffuse, quad);
}

bool propose_faint_grid(const cv::Mat& gray, int id, int contrast, Quad& quad) {
    Grid cells{};
    return canonical_grid(id, cells) &&
           fit_strip_grid(gray, cells, contrast, EdgeProfile::local, quad);
}

static Quad affine_corner(Quad quad, int i) {
    quad[i] = quad[(i + 1) % 4] + quad[(i + 3) % 4] - quad[(i + 2) % 4];
    return quad;
}

static bool affine_clipped_candidate(const cv::Mat& gray, const Quad& q, float maximum_side_ratio) {
    if (std::none_of(q.begin(), q.end(), [&](Point p) {
            return p.x < 0 || p.y < 0 || p.x > gray.cols - 1 || p.y > gray.rows - 1;
        }))
        return false;
    std::array<float, 4> lengths;
    for (int i = 0; i < 4; ++i)
        lengths[i] = length(q[i] - q[(i + 1) % 4]);
    const auto [lo, hi] = std::minmax_element(lengths.begin(), lengths.end());
    return !(*lo < 12 || *hi <= maximum_side_ratio * *lo);
}

bool propose_affine_clipped_grid(const cv::Mat& gray, const Detection& tag, Quad& hypothesis,
                                 float maximum_side_ratio) {
    const auto& q = tag.corners_px_;
    if (!affine_clipped_candidate(gray, q, maximum_side_ratio))
        return false;
    Grid cells{};
    if (!canonical_grid(tag.id_, cells))
        return false;
    const float original = transition_contrast(gray, cells, q);
    float best = original;
    for (int i = 0; i < 4; ++i) {
        const auto trial = affine_corner(q, i);
        const float score = transition_contrast(gray, cells, trial);
        if (score > best) {
            best = score;
            hypothesis = trial;
        }
    }
    if (best <= original)
        return false;
    auto trial = tag;
    trial.corners_px_ = hypothesis;
    propose_visible_grid(gray, trial, hypothesis);
    return transition_contrast(gray, cells, hypothesis) > original;
}

static void search_clipped_grid_corner(const cv::Mat& gray, const Grid& cells, const Quad& q,
                                       Quad& hypothesis) {
    const float side = std::min(length(q[1] - q[0]), length(q[2] - q[1]));
    if (side < 16)
        return;
    float best_score = transition_contrast(gray, cells, q);
    for (int i = 0; i < 4; ++i) {
        const Point pt = q[i];
        const bool horizontal = std::min(std::abs(pt.y), std::abs(pt.y - gray.rows + 1)) < 2.5F;
        const bool vertical = std::min(std::abs(pt.x), std::abs(pt.x - gray.cols + 1)) < 2.5F;
        if (horizontal == vertical)
            continue;
        const Point normal = horizontal ? Point(0, pt.y < gray.rows * .5F ? -1 : 1)
                                        : Point(pt.x < gray.cols * .5F ? -1 : 1, 0);
        const Point tangent(-normal.y, normal.x);
        const float step = std::max(1.F, std::min(4.F, side / 20));
        for (int outward = 0; outward <= 7; ++outward) {
            for (int lateral = -4; lateral <= 4; ++lateral) {
                auto trial = q;
                trial[i] += step * (outward * normal + lateral * tangent);
                const float score = transition_contrast(gray, cells, trial);
                if (score > best_score) {
                    best_score = score;
                    hypothesis = trial;
                }
            }
        }
    }
}

bool propose_visible_grid(const cv::Mat& gray, const Detection& tag, Quad& hypothesis) {
    Grid cells{};
    if (!canonical_grid(tag.id_, cells))
        return false;
    hypothesis = tag.corners_px_;
    if (fit_strip_grid(gray, cells, 0, EdgeProfile::local, hypothesis))
        return true;
    if (!fit_transition_pair(gray, cells, hypothesis)) {
        // A clipped contour can end at the image boundary. Search for the missing
        // corner using the visible payload while holding the other corners fixed.
        const auto& initial = tag.corners_px_;
        search_clipped_grid_corner(gray, cells, initial, hypothesis);
        if (hypothesis == initial || !fit_transition_pair(gray, cells, hypothesis))
            return false;
    }
    fit_strip_grid(gray, cells, 0, EdgeProfile::local, hypothesis);
    return true;
}

bool try_align_curved_grid(const cv::Mat& gray, Detection& detection) {
    Grid cells{};
    return canonical_grid(detection.id_, cells) &&
           fit_curved_edges(gray, cells, detection.corners_px_);
}

bool try_align_sharp_grid(const cv::Mat& gray, Detection& detection) {
    Grid cells{};
    return canonical_grid(detection.id_, cells) &&
           fit_strip_grid(gray, cells, 0, EdgeProfile::local, detection.corners_px_,
                          std::max(2, detection.corrected_bits_));
}

static bool align_affine_seed(const cv::Mat& gray, const Grid& cells, Detection& detection,
                              const Quad& initial, int budget) {
    const float discrepancy = length(initial[0] + initial[2] - initial[1] - initial[3]);
    const float cell =
            std::min(length(initial[1] - initial[0]), length(initial[2] - initial[1])) * kCellWidth;
    if (!(discrepancy > 0.5F * cell && discrepancy < 3 * cell))
        return false;
    for (int i = 0; i < 4; ++i) {
        auto refined = affine_corner(initial, i);
        if (verify(gray, cells, refined, detection.corrected_bits_, 1) &&
            fit_verified(gray, cells, budget, refined)) {
            detection.corners_px_ = refined;
            return true;
        }
    }
    return false;
}

bool align_decoded_grid(const cv::Mat& gray, Detection& detection, const GridBorderConfig& border) {
    Grid cells{};
    if (!canonical_grid(detection.id_, cells))
        return false;
    const Quad& initial = detection.corners_px_;
    const int budget = std::max(2, detection.corrected_bits_);
    Quad refined = initial;
    if (fit_strip_grid(gray, cells, 0, EdgeProfile::local, refined, budget) ||
        fit_verified(gray, cells, budget, refined)) {
        if (original_border_fits_better(gray, initial, refined, border) &&
            verify(gray, cells, initial, budget, 1))
            return true;
        detection.corners_px_ = refined;
        return true;
    }

    // With a truncated edge the remaining three corners can still locate the decoded grid.
    // Gate the affine seed by its cell-scale displacement and the observed, oriented code;
    // the final fit can represent perspective again.
    return align_affine_seed(gray, cells, detection, initial, budget);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
