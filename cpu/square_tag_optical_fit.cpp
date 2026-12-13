// SPDX-License-Identifier: Apache-2.0
#include "square_tag_optical_fit.hpp"
#include "square_tag_projective_fit.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace aruco3cuda::square_tag {
namespace {

using Quad = std::array<Point, 4>;
constexpr int kMaxSide = 64;
constexpr int kMaxCells = 12;
constexpr int kMaxEdges = 2 * kMaxCells * (kMaxCells + 1);
constexpr float kInvalidError = std::numeric_limits<float>::infinity();
constexpr int kMaxVertices = (kMaxCells + 1) * (kMaxCells + 1);
constexpr float kMinimumSigma = .15F;
constexpr float kMaximumSigma = 1.F;

struct GridEdge {
    int begin;
    int end;
};

struct Grid {
    explicit Grid(const cv::Mat& cells);
    int side_;
    int num_edges_ = 0;
    std::array<GridEdge, kMaxEdges> edges_;
};

Grid::Grid(const cv::Mat& cells) : side_(cells.rows) {
    const auto black = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < cells.cols && y < cells.rows && !cells.ptr(y)[x];
    };
    const int stride = this->side_ + 1;
    const std::array<cv::Point, 4> neighbors{{{0, -1}, {1, 0}, {0, 1}, {-1, 0}}};
    const std::array<int, 4> vertex_offsets{0, 1, stride + 1, stride};
    for (int y = 0; y < this->side_; ++y) {
        for (int x = 0; x < this->side_; ++x) {
            if (!black(x, y))
                continue;
            const int start = stride * y + x;
            for (int k = 0; k < 4; ++k) {
                if (!black(x + neighbors[k].x, y + neighbors[k].y)) {
                    this->edges_[this->num_edges_++] = {start + vertex_offsets[k],
                                                        start + vertex_offsets[(k + 1) % 4]};
                }
            }
        }
    }
}

struct Vertices {
    std::array<Point, kMaxVertices> points_;
    float min_y_ = kInvalidError;
    float max_y_ = -kInvalidError;
};

bool valid_location(Point p, cv::Size size) {
    // Keep the padding and inclusive integer bounding rectangle representable.
    constexpr int kSafeCoordinate = std::numeric_limits<int>::max() - 4 * kMaxSide;
    return p.x >= -kMaxSide && p.y >= -kMaxSide &&
           p.x <= std::min(size.width, kSafeCoordinate) + kMaxSide &&
           p.y <= std::min(size.height, kSafeCoordinate) + kMaxSide;
}

bool project_vertices(const Quad& q, int side, Point offset, cv::Size size, Vertices& vertices) {
    Projection h;
    if (!project(q, h))
        return false;
    for (int y = 0; y <= side; ++y) {
        for (int x = 0; x <= side; ++x) {
            const float u = x / float(side), v = y / float(side);
            const float z = 1 + h.z_x * u + h.z_y * v;
            if (!(z > 1e-5F))
                return false;
            const Point p = (h.initial + h.x * u + h.y * v) / z - offset;
            if (!valid_location(p, size))
                return false;
            vertices.points_[y * (side + 1) + x] = p;
            vertices.min_y_ = std::min(vertices.min_y_, p.y);
            vertices.max_y_ = std::max(vertices.max_y_, p.y);
        }
    }
    return true;
}

struct EdgeProfile {
    Point normal;
    float variance;
};

std::optional<EdgeProfile> measure_profile(const cv::Mat& gray, Point a, Point b) {
    const Point tangent = b - a;
    const float span = length(tangent);
    if (span < 1.2F)
        return {};
    const Point normal{tangent.y / span, -tangent.x / span};
    const Point middle = .5F * (a + b);
    constexpr int kHalfWindow = 4;
    std::array<float, 2 * kHalfWindow + 1> samples;
    for (int j = 0; j < static_cast<int>(samples.size()); ++j) {
        samples[j] = bilinear(gray, middle + (.5F * (j - kHalfWindow)) * normal);
        if (samples[j] < 0)
            return {};
    }
    const float contrast = samples.back() - samples.front();
    if (contrast < 20.F)
        return {};
    float mass = 0, negative = 0, mean = 0, moment = 0;
    for (int j = 0; j < static_cast<int>(samples.size()) - 1; ++j) {
        const float diff = samples[j + 1] - samples[j];
        negative += std::max(0.F, -diff);
        const float d = .5F * (j - kHalfWindow) + .25F;
        const float gradient = std::max(0.F, diff);
        mass += gradient;
        mean += gradient * d;
        moment += gradient * d * d;
    }
    // Reject profiles clipped by a neighboring transition or centered on a different edge.
    const float offset = mean / mass;
    if (negative > .10F * contrast || std::abs(offset) > .75F ||
        std::max(samples[1] - samples[0], samples.back() - samples[samples.size() - 2]) >
                .14F * contrast)
        return {};
    return EdgeProfile{normal, moment / mass - offset * offset};
}

float optical_sigma(float target_variance) {
    // Invert the second moment of the discrete Gaussian rather than using sqrt(variance).
    float lo = kMinimumSigma, hi = kMaximumSigma;
    for (int i = 0; i < 9; ++i) {
        const float sigma = .5F * (lo + hi);
        const float inverse = -.5F / (sigma * sigma);
        float mass = 1, moment = 0;
        for (int tap = 1; tap <= 4; ++tap) {
            const float r2 = float(tap * tap);
            const float weight = 2 * std::exp(inverse * r2);
            mass += weight;
            moment += weight * r2;
        }
        if (moment / mass < target_variance)
            lo = sigma;
        else
            hi = sigma;
    }
    return .5F * (lo + hi);
}

struct Blur {
    float sigma;
    float axis_difference_px2;
};

Blur measure_blur(const cv::Mat& gray, const Grid& grid, const Vertices& vertices) {
    std::array<float, kMaxEdges> variances;
    int count = 0;
    double axis_sum = 0, axis_squared = 0, covariance = 0, variance_sum = 0;
    for (int i = 0; i < grid.num_edges_; ++i) {
        const auto edge = grid.edges_[i];
        const auto profile =
                measure_profile(gray, vertices.points_[edge.begin], vertices.points_[edge.end]);
        if (!profile)
            continue;
        const auto [n, variance] = *profile;
        variances[count++] = variance;
        const double axis = double(n.x * n.x - n.y * n.y);
        axis_sum += axis;
        axis_squared += axis * axis;
        variance_sum += double(variance);
        covariance += axis * double(variance);
    }
    // The fallback is the discrete variance of a subpixel Gaussian with sigma 0.60.
    float isotropic = .3516F, half_difference = 0;
    if (count >= 6) {
        const auto middle = variances.begin() + count / 2;
        std::nth_element(variances.begin(), middle, variances.begin() + count);
        // Remove the moments of the pixel aperture, bilinear reconstruction and finite difference.
        constexpr float kSamplingVariance = 1.F / 12 + 1.F / 6 + .25F / 12;
        isotropic = std::clamp(*middle - kSamplingVariance, 0.F, 1.F);
        // Directional spread is the axis variance difference, projected onto each edge normal.
        const double energy = axis_squared - axis_sum * axis_sum / count;
        if (energy >= 1) {
            const float slope = float((covariance - axis_sum * variance_sum / count) / energy);
            half_difference = std::clamp(slope, -isotropic, isotropic);
        }
    }
    const float x = optical_sigma(isotropic + half_difference);
    const float y = optical_sigma(isotropic - half_difference);
    return {std::sqrt(.5F * (x * x + y * y)), .5F * (x * x - y * y)};
}

struct Pixel {
    float dark;
    float gx;
    float gy;
    float drop;
};

struct PixelCrossing {
    PixelCrossing(double origin, double delta)
        : step_(delta < 0 ? -1 : 1),
          pixel_(this->step_ < 0 ? cvCeil(origin) - 1 : cvFloor(origin)),
          stride_(delta == 0 ? 0. : 1. / delta),
          time_(delta == 0 ? 2. : (this->pixel_ + (this->step_ > 0) - origin) * this->stride_) {}

    void advance(double time) {
        if (this->time_ <= time) {
            this->time_ += std::abs(this->stride_);
            this->pixel_ += this->step_;
        }
    }

    int step_;
    int pixel_;
    double stride_;
    double time_;
};

void add_coverage(cv::Point pixel, cv::Size size, Pixel* pixels, float* row_bias, double offset,
                  double horizontal, double vertical) {
    if (pixel.y < 0 || pixel.y >= size.height || pixel.x < 0)
        return;
    const float rise = float(vertical);
    row_bias[pixel.y] += rise;
    if (pixel.x < size.width) {
        auto& p = pixels[pixel.y * size.width + pixel.x];
        p.dark += rise * float(offset);
        p.drop -= rise;
        p.gx += rise;
        p.gy -= float(horizontal);
    }
}

// A signed boundary integral gives the black area of each pixel. Split edges at
// pixel crossings and use a row prefix sum for pixels strictly left of the edge.
void integrate(Point first, Point last, cv::Size size, Pixel* pixels, float* row_bias) {
    const cv::Point2d a(first), b(last);
    const double x0 = a.x + .5, y0 = a.y + .5;
    const double dx = b.x - a.x, dy = b.y - a.y;
    PixelCrossing x(x0, dx), y(y0, dy);
    double t = 0., x_first = x0;
    while (t < 1.) {
        const double next = std::min({x.time_, y.time_, 1.});
        const double x_last = x0 + dx * next;
        if (next > t) {
            add_coverage({x.pixel_, y.pixel_}, size, pixels, row_bias,
                         .5 * (x_first + x_last) - x.pixel_, dx * (next - t), dy * (next - t));
        }
        x.advance(next);
        y.advance(next);
        t = next;
        x_first = x_last;
    }
}

struct Kernel {
    int radius;
    std::array<float, 5> weight{};
    std::array<float, 5> slope{};
};

// The slope is d(normalized weight)/d(sigma squared).
Kernel gaussian(float sigma) {
    const double sigma_px = double(sigma);
    const double variance = sigma_px * sigma_px;
    Kernel kernel;
    kernel.radius = cvRound(8 * sigma + 1) / 2;
    std::array<double, 5> g;
    double sum = 0, moment = 0;
    for (int k = 0; k <= kernel.radius; ++k) {
        const double x = double(k);
        g[k] = std::exp(-.5 * x * x / variance);
        const int copies = k == 0 ? 1 : 2;
        sum += copies * g[k];
        moment += copies * g[k] * x * x;
    }
    const double mean = moment / sum;
    for (int k = 0; k <= kernel.radius; ++k) {
        const double x = double(k);
        kernel.weight[k] = float(g[k] / sum);
        kernel.slope[k] = float(g[k] * (x * x - mean) / (2 * variance * variance * sum));
    }
    return kernel;
}

template <typename Get>
float convolve_dark(const Kernel& kernel, int first, int last, Get intensity) {
    float value = 0;
    for (int k = first; k < last; ++k)
        value += intensity(k) * kernel.weight[std::abs(k)];
    return value;
}

#if CV_SIMD128
using BlurVector = cv::v_float32x4;
inline BlurVector accumulate(BlurVector value, BlurVector input, BlurVector weight) {
    return cv::v_fma(input, weight, value);
}
#else
using BlurVector = cv::Vec4f;
inline BlurVector accumulate(BlurVector value, BlurVector input, BlurVector weight) {
    return value + input.mul(weight);
}
#endif

void store_vector(BlurVector value, cv::Vec4f& out) {
#if CV_SIMD128
    cv::v_store(out.val, value);
#else
    out = value;
#endif
}

template <typename Sample, typename Add>
BlurVector convolve(const Kernel& kernel, int first, int last, Sample sample, Add add) {
#if CV_SIMD128
    auto result = cv::v_setzero_f32();
    if (first == -kernel.radius && last == kernel.radius + 1) {
        for (int k = first; k < 0; ++k)
            result = add(result, cv::v_add(sample(k), sample(-k)), -k);
        return add(result, sample(0), 0);
    }
#else
    BlurVector result{};
#endif
    for (int k = first; k < last; ++k)
        result = add(result, sample(k), std::abs(k));
    return result;
}

using Pixels = std::array<Pixel, kMaxSide * kMaxSide>;
using Intensity = std::array<cv::Vec4f, kMaxSide * kMaxSide>;

void blur_row(const Kernel& kernel, bool only_dark, Pixel* row, int row_width, int left, int right,
              cv::Vec4f* output) {
    for (int x = left; x < right; ++x) {
        const int first = std::max(-kernel.radius, -x);
        const int last = std::min(kernel.radius + 1, row_width - x);
        if (only_dark) {
            output[x][0] =
                    convolve_dark(kernel, first, last, [&](int k) { return row[x + k].dark; });
            continue;
        }
        const auto sample = [&](int k) {
            const auto& p = row[x + k];
            return BlurVector{p.dark, p.gx, p.gy, p.dark};
        };
        const auto add = [&](BlurVector result, BlurVector input, int k) {
            const float w = kernel.weight[k], d = kernel.slope[k];
            return accumulate(result, input, BlurVector{w, w, w, d});
        };
        store_vector(convolve(kernel, first, last, sample, add), output[x]);
    }
}

void blur_column(const Kernel& kernel, bool only_dark, const cv::Vec4f* row, int stride, int first,
                 int last, Pixel& output) {
    if (only_dark) {
        output.dark = convolve_dark(kernel, first, last, [&](int k) { return row[k * stride][0]; });
        return;
    }
    const auto sample = [&](int k) {
#if CV_SIMD128
        return cv::v_load(row[k * stride].val);
#else
        return row[k * stride];
#endif
    };
    float extra = 0;
    const auto add = [&](BlurVector result, BlurVector input, int k) {
        const float w = kernel.weight[k];
#if CV_SIMD128
        extra += cv::v_get0(input) * kernel.slope[k];
        return accumulate(result, input, cv::v_setall_f32(w));
#else
        extra += input[0] * kernel.slope[k];
        return accumulate(result, input, BlurVector{w, w, w, w});
#endif
    };
    cv::Vec4f values;
    store_vector(convolve(kernel, first, last, sample, add), values);
    output = {values[0], values[1], values[2], values[3] + extra};
}

void render_blurred(const Grid& grid, const Vertices& grid_points, cv::Size size, cv::Rect work,
                    Blur blur, bool only_dark, Pixels& output) {
    Pixels density;
    std::array<float, kMaxSide> bias;
    Intensity horizontal;
    std::fill_n(density.begin(), size.area(), Pixel{});
    std::fill_n(bias.begin(), size.height, 0.F);
    for (int i = 0; i < grid.num_edges_; ++i) {
        const auto edge = grid.edges_[i];
        integrate(grid_points.points_[edge.begin], grid_points.points_[edge.end], size,
                  density.data(), bias.data());
    }
    const auto variance = blur.sigma * blur.sigma;
    const auto kernel_x = gaussian(blur.axis_difference_px2 == 0
                                           ? blur.sigma
                                           : std::sqrt(variance + blur.axis_difference_px2));
    const auto kernel_y = blur.axis_difference_px2 == 0
                                  ? kernel_x
                                  : gaussian(std::sqrt(variance - blur.axis_difference_px2));
    const int begin_y = std::max(0, cvFloor(grid_points.min_y_ + .5F));
    const int end_y = std::min(size.height, cvFloor(grid_points.max_y_ + .5F) + 1);
    for (int y = begin_y; y < end_y; ++y) {
        auto* row = density.data() + y * size.width;
        float prefix = bias[y];
        for (int x = 0; x < size.width; ++x) {
            prefix += row[x].drop;
            row[x].dark += prefix;
        }
        blur_row(kernel_x, only_dark, row, size.width, work.x, work.br().x,
                 horizontal.data() + y * size.width);
    }
    for (int y = work.y; y < work.br().y; ++y) {
        const int first = std::max(-kernel_y.radius, begin_y - y);
        const int last = std::min(kernel_y.radius + 1, end_y - y);
        for (int x = work.x; x < work.br().x; ++x) {
            const int i = y * size.width + x;
            blur_column(kernel_y, only_dark, horizontal.data() + i, size.width, first, last,
                        output[i]);
        }
    }
}

template <int N>
struct LeastSquares {
    void add(const cv::Vec<double, N>& row, double value, double weight = 1.) {
        for (int i = 0; i < N; ++i) {
            this->rhs_[i] += value * row[i];
            for (int j = 0; j <= i; ++j)
                this->system_(i, j) += weight * (row[i] * row[j]);
        }
    }
    bool solve(cv::Vec<double, N>& solution) {
        return solve_symmetric(this->system_, this->rhs_, solution);
    }
    cv::Matx<double, N, N> system_{};
    cv::Vec<double, N> rhs_{};
};

struct InnerQuad {
    InnerQuad(const Quad& points, cv::Point origin);
    bool contains(int x, int y) const;
    void clip_span(int k, int y, int& first, int& last) const;
    std::pair<int, int> span(int y, int first, int last) const;

    const Quad& points_;
    cv::Point origin_;
    std::array<Point, 4> deltas_;
    std::array<float, 4> margins_;
    std::array<float, 4> reciprocal_y_;
};

InnerQuad::InnerQuad(const Quad& points, cv::Point origin) : points_(points), origin_(origin) {
    for (int k = 0; k < 4; ++k) {
        const Point delta = points[(k + 1) % 4] - points[k];
        this->deltas_[k] = delta;
        this->margins_[k] = .3F * length(delta);
        this->reciprocal_y_[k] = delta.y == 0.F ? 0.F : 1.F / delta.y;
    }
}

bool InnerQuad::contains(int x, int y) const {
    const Point p(x + this->origin_.x, y + this->origin_.y);
    for (int k = 0; k < 4; ++k) {
        if (cross(this->deltas_[k], p - this->points_[k]) < this->margins_[k])
            return false;
    }
    return true;
}

void InnerQuad::clip_span(int k, int y, int& first, int& last) const {
    const auto& corner = this->points_[k];
    const auto& delta = this->deltas_[k];
    const float offset = delta.x * (y + this->origin_.y - corner.y) - this->margins_[k];
    if (this->reciprocal_y_[k] == 0) {
        if (offset < 0)
            last = first;
        return;
    }
    const float bound = corner.x - this->origin_.x + offset * this->reciprocal_y_[k];
    // Retain a pixel of slack before applying the exact half-plane test.
    if (delta.y > 0 && bound < last)
        last = bound + 1 < first ? first : std::min(last, cvFloor(bound) + 2);
    else if (delta.y < 0 && bound > first)
        first = bound - 1 >= last ? last : std::max(first, cvCeil(bound) - 1);
}

std::pair<int, int> InnerQuad::span(int y, int first, int last) const {
    for (int k = 0; k < 4 && first < last; ++k)
        this->clip_span(k, y, first, last);
    while (first < last && !contains(first, y))
        ++first;
    while (last > first && !contains(last - 1, y))
        --last;
    return {first, last};
}

struct Patch {
    cv::Mat_<std::uint8_t> gray;
    std::array<float, kMaxSide> xs, ys;
};

Patch prepare_patch(const cv::Mat& gray, cv::Rect box, Point center, float scale) {
    Patch patch;
    patch.gray = gray(box);
    const float inverse = 1.F / scale;
    for (int x = 0; x < box.width; ++x)
        patch.xs[x] = (x + box.x - center.x) * inverse;
    for (int y = 0; y < box.height; ++y)
        patch.ys[y] = (y + box.y - center.y) * inverse;
    return patch;
}

using Update = cv::Vec<double, 9>;

void measure_update(LeastSquares<9>& system, const Pixel& p, float u, float v, float residual) {
    const float weight = 1 / std::max(1.F, std::abs(residual) * 12);
    const float projected = p.gx * u + p.gy * v;
    // The eight pose derivatives use single precision and translation-first order.
    // The ninth is the derivative with respect to the common optical variance.
    const Update row{double(p.gx),           double(p.gx * u),       double(p.gx * v),
                     double(p.gy),           double(p.gy * u),       double(p.gy * v),
                     double(-u * projected), double(-v * projected), double(p.drop)};
    system.add(row, double(weight * residual), double(weight));
}

float normalized_error(const Patch& patch, const Pixels& pixels, cv::Rect work,
                       const InnerQuad& interior, LeastSquares<9>* update) {
    std::array<std::pair<int, int>, kMaxSide> spans;
    LeastSquares<4> light;
    int n = 0;
    for (int y = work.y; y < work.br().y; ++y) {
        const auto [first, last] = interior.span(y, work.x, work.br().x);
        spans[y] = {first, last};
        n += last - first;
        const auto* row = pixels.data() + y * patch.gray.cols;
        for (int x = first; x < last; ++x)
            light.add(cv::Vec4d{1, double(row[x].dark), double(patch.xs[x]), double(patch.ys[y])},
                      patch.gray(y, x));
    }
    cv::Vec4d model;
    if (n == 0 || !light.solve(model) || model[1] > -10)
        return kInvalidError;
    float error = 0;
    for (int y = work.y; y < work.br().y; ++y) {
        const float v = patch.ys[y];
        const auto [first, last] = spans[y];
        const auto* row = pixels.data() + y * patch.gray.cols;
        for (int x = first; x < last; ++x) {
            const float u = patch.xs[x];
            const double luma =
                    patch.gray(y, x) - model[0] - model[2] * double(u) - model[3] * double(v);
            const float residual = float(luma / model[1] - double(row[x].dark));
            error += residual * residual;
            if (update)
                measure_update(*update, row[x], u, v, residual);
        }
    }
    return std::sqrt(error / n);
}

float evaluate(const Patch& patch, cv::Rect box, const Grid& grid, const Quad& q, Blur blur,
               LeastSquares<9>* update) {
    Vertices vertices;
    if (!project_vertices(q, grid.side_, Point(box.tl()), box.size(), vertices))
        return kInvalidError;
    const cv::Rect work = (cv::boundingRect(q) - box.tl()) & cv::Rect({}, box.size());
    if (work.empty())
        return kInvalidError;
    Pixels pixels;
    render_blurred(grid, vertices, box.size(), work, blur, !update, pixels);
    return normalized_error(patch, pixels, work, InnerQuad(q, box.tl()), update);
}

bool apply_update(Quad& q, Point center, float scale, const Update& step, Blur& blur) {
    const float inverse = 1.F / scale;
    for (auto& p : q) {
        const Point v = (p - center) * inverse;
        const cv::Point2d position(v);
        const float z = float(step[6] * position.x + step[7] * position.y);
        const Point change(
                float(step[0] + step[1] * position.x + step[2] * position.y - double(v.x * z)),
                float(step[3] + step[4] * position.x + step[5] * position.y - double(v.y * z)));
        if (!(change.dot(change) <= 2.25F))
            return false;
        p += change;
    }
    const double variance = double(blur.sigma * blur.sigma);
    const double axis = std::abs(double(blur.axis_difference_px2));
    blur.sigma = float(std::sqrt(
            std::clamp(variance + std::clamp(step[8], -.24, .24), .0225 + axis, 1. - axis)));
    return true;
}

bool is_gray8(const cv::Mat& image) {
    return !image.empty() && image.dims == 2 && image.type() == CV_8U;
}

bool valid_grid(const cv::Mat& cells) {
    return is_gray8(cells) && cells.rows == cells.cols && cells.rows >= 2 &&
           cells.rows <= kMaxCells;
}

cv::Rect fit_region(const cv::Mat& gray, const cv::Mat& cells, const Quad& q, float scale) {
    if (!is_gray8(gray) || !valid_grid(cells))
        return {};
    if (!(scale >= 4 && scale <= 18 && cross(q[1] - q[0], q[2] - q[0]) >= 0))
        return {};
    if (!std::all_of(q.begin(), q.end(), [&](Point p) { return valid_location(p, gray.size()); }))
        return {};
    const auto box = padded_region(cv::boundingRect(q), 3, cv::Rect({}, gray.size()));
    return box.width <= kMaxSide && box.height <= kMaxSide ? box : cv::Rect{};
}

}  // namespace

bool fit_optical_grid(const cv::Mat& gray, const cv::Mat& cells, Quad& corners) {
    Quad q = corners;
    const float scale = float(.5 * cv::norm(q[1] - q[0]));
    const auto box = fit_region(gray, cells, q, scale);
    if (box.empty())
        return false;
    const Grid grid(cells);
    Vertices initial;
    if (!project_vertices(q, grid.side_, {}, gray.size(), initial))
        return false;
    Blur blur = measure_blur(gray, grid, initial);
    const Point center = .25F * (q[0] + q[1] + q[2] + q[3]);
    const auto patch = prepare_patch(gray, box, center, scale);
    LeastSquares<9> update;
    const float before = evaluate(patch, box, grid, q, blur, &update);
    if (!std::isfinite(before))
        return false;
    Update step;
    if (!update.solve(step) || !apply_update(q, center, scale, step, blur))
        return false;
    const float after = evaluate(patch, box, grid, q, blur, nullptr);
    if (!(after < .12F && after < before))
        return false;
    corners = q;
    return true;
}

}  // namespace aruco3cuda::square_tag
