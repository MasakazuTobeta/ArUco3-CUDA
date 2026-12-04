// SPDX-License-Identifier: Apache-2.0
#include "optical_print_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
using P = cv::Point2f;
using Q = std::array<P, 4>;
namespace d = aruco3cuda::apriltag_small_cpu::detail;

struct Pixel {
    float dark, gx, gy, drop;
};

inline cv::Rect fit_box(const Q& corners, cv::Size size) {
    P low = corners.front(), high = low;
    for (auto p : corners) {
        low.x = std::min(low.x, p.x);
        low.y = std::min(low.y, p.y);
        high.x = std::max(high.x, p.x);
        high.y = std::max(high.y, p.y);
    }
    return cv::Rect(cv::Point(cvFloor(low.x) - 3, cvFloor(low.y) - 3),
                    cv::Point(cvFloor(high.x) + 4, cvFloor(high.y) + 4)) &
           cv::Rect({}, size);
}

// For a pixel, the signed boundary integral of clamp(x - left, 0, 1) dy
// equals the black area. Split edges only at pixel crossings. An edge piece
// gives a full signed contribution to pixels on its left and a trapezoid in
// its own pixel. The same piece gives both translation derivatives.
inline void integrate(P first, P last, cv::Size box, Pixel* pixels, float* row_bias) {
    const double x0 = first.x + .5, y0 = first.y + .5;
    const double dx = double(last.x) - first.x, dy = double(last.y) - first.y;
    if (dx == 0 && dy == 0)
        return;
    const int sx = dx < 0 ? -1 : 1, sy = dy < 0 ? -1 : 1;
    int x = dx < 0 ? cvCeil(x0) - 1 : cvFloor(x0);
    int y = dy < 0 ? cvCeil(y0) - 1 : cvFloor(y0);
    const double inv_x = dx == 0 ? 0. : 1. / dx, inv_y = dy == 0 ? 0. : 1. / dy;
    double tx = dx == 0 ? 2. : (x + (sx > 0) - x0) * inv_x;
    double ty = dy == 0 ? 2. : (y + (sy > 0) - y0) * inv_y;
    const double step_x = std::abs(inv_x), step_y = std::abs(inv_y);
    double t = 0.;
    double x_first = x0;
    while (t < 1.) {
        const double next = std::min({tx, ty, 1.});
        const double x_last = x0 + dx * next;
        if (next > t && y >= 0 && y < box.height && x >= 0) {
            const float vertical = float(dy * (next - t));
            row_bias[y] += vertical;
            if (x < box.width) {
                auto& p = pixels[y * box.width + x];
                p.dark += vertical * float(.5 * (x_first + x_last) - x);
                p.drop -= vertical;
                p.gx += vertical;
                p.gy -= float(dx * (next - t));
            }
        }
        if (tx <= next) {
            tx += step_x;
            x += sx;
        }
        if (ty <= next) {
            ty += step_y;
            y += sy;
        }
        t = next;
        x_first = x_last;
    }
}

template <int N>
void add_normal(cv::Matx<double, N, N>& system, cv::Vec<double, N>& rhs,
                const cv::Vec<double, N>& row, double value, double weight = 1.) {
    for (int i = 0; i < N; ++i) {
        rhs[i] += value * row[i];
        for (int j = 0; j <= i; ++j)
            system(i, j) += weight * (row[i] * row[j]);
    }
}

template <int N>
bool solve_normal(cv::Matx<double, N, N>& system, const cv::Vec<double, N>& rhs,
                  cv::Vec<double, N>& result) {
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            system(i, j) = system(j, i);
    return cv::solve(system, rhs, result, cv::DECOMP_CHOLESKY);
}

constexpr int kSubgrid = 2;
constexpr int kCapacity = 64;

struct Kernel {
    int begin, end;
    std::array<float, 40> weight, slope;
};

// Combine discrete Gaussian weights with the native pixel's box integral.
// The slope is d(weight)/d(sigma squared), including normalization.
inline Kernel integrated_gaussian(float sigma) {
    const double variance = double(sigma) * sigma;
    const int radius = cvRound(8 * sigma * kSubgrid + 1) / 2;
    std::array<double, 19> g;
    double sum = 0, moment = 0;
    for (int k = 0; k <= radius; ++k) {
        const double x = double(k) / kSubgrid;
        const double w = std::exp(-.5 * x * x / variance);
        g[k] = w;
        const int copies = k == 0 ? 1 : 2;
        sum += copies * w;
        moment += copies * w * x * x;
    }
    const double mean = moment / sum;
    Kernel kernel;
    kernel.begin = -radius;
    kernel.end = radius + kSubgrid;
    for (int k = kernel.begin; k < kernel.end; ++k) {
        double w = 0, dw = 0;
        for (int sub = 0; sub < kSubgrid; ++sub) {
            const int offset = std::abs(k - sub);
            if (offset > radius)
                continue;
            const double x = double(offset) / kSubgrid;
            w += g[offset];
            dw += g[offset] * (x * x - mean);
        }
        kernel.weight[k - kernel.begin] = float(w / (sum * kSubgrid));
        kernel.slope[k - kernel.begin] = float(dw / (2 * variance * variance * sum * kSubgrid));
    }
    return kernel;
}

struct BlurWorkspace {
    std::array<Pixel, kCapacity * kCapacity * kSubgrid * kSubgrid> density;
    std::array<float, kCapacity * kSubgrid> bias;
    std::array<cv::Vec4f, kCapacity * kCapacity * kSubgrid> horizontal;
};

// Blur the subgrid and sample only the native pixel centers, without a
// separate fine-resolution blurred image, resize or Laplacian.
inline void downsample_blurred(BlurWorkspace& scratch, Pixel* output, cv::Size box, cv::Rect work,
                               float sigma, int first_source_row, int last_source_row,
                               bool only_dark) {
    const auto kernel = integrated_gaussian(sigma);
    const int w = box.width * kSubgrid, h = box.height * kSubgrid;
    const int left = work.x, right = work.br().x;
    const int midpoint = kSubgrid - 1;
    const int first_half_end = (kSubgrid + 1) / 2;
    const auto pair = [midpoint](int k) { return midpoint - k; };
    const int source_begin = std::max(0, first_source_row);
    const int source_end = std::min(h, last_source_row);
#if CV_SIMD128
    const auto zero = cv::v_setzero_f32();
    std::array<cv::v_float32x4, 40> x_kernel;
    for (int k = kernel.begin; k < kernel.end; ++k) {
        const auto w = kernel.weight[k - kernel.begin], d = kernel.slope[k - kernel.begin];
        x_kernel[k - kernel.begin] = cv::v_float32x4(w, w, w, d);
    }
#endif
    for (int y = source_begin; y < source_end; ++y) {
        auto prefix = scratch.bias[y];
        auto* fin = scratch.density.data() + y * w;
        auto* middle = scratch.horizontal.data() + y * box.width;
        for (int x = 0; x < w; ++x) {
            auto& p = fin[x];
            prefix += p.drop;
            p.dark += prefix;
            p.gx *= kSubgrid;
            p.gy *= kSubgrid;
            p.drop = p.dark;
        }
        for (int x = left; x < right; ++x) {
            const int center = x * kSubgrid;
            const int first = std::max(kernel.begin, -center),
                      last = std::min(kernel.end, w - center);
#if CV_SIMD128
            auto value = zero;
            const auto sample = [&](int k) {
                const auto& p = fin[center + k];
                return cv::v_float32x4(p.dark, p.gx, p.gy, p.drop);
            };
            if (only_dark) {
                float value = 0;
                for (int k = first; k < last; ++k)
                    value += fin[center + k].dark * kernel.weight[k - kernel.begin];
                middle[x][0] = value;
                continue;
            }
            if (first == kernel.begin && last == kernel.end) {
                for (int k = first; k < first_half_end; ++k) {
                    const auto fine =
                            k == pair(k) ? sample(k) : cv::v_add(sample(k), sample(pair(k)));
                    value = cv::v_fma(fine, x_kernel[k - kernel.begin], value);
                }
            } else {
                for (int k = first; k < last; ++k)
                    value = cv::v_fma(sample(k), x_kernel[k - kernel.begin], value);
            }
            cv::v_store(middle[x].val, value);
#else
            cv::Vec4f value{};
            for (int k = first; k < last; ++k) {
                const auto p = fin[center + k];
                const float w = kernel.weight[k - kernel.begin], d = kernel.slope[k - kernel.begin];
                value += cv::Vec4f{w * p.dark, w * p.gx, w * p.gy, d * p.dark};
            }
            middle[x] = value;
#endif
        }
    }
    for (int y = work.y; y < work.br().y; ++y) {
        const int center = y * kSubgrid;
        const int first = std::max(kernel.begin, source_begin - center);
        const int last = std::min(kernel.end, source_end - center);
        for (int x = left; x < right; ++x) {
            const auto at = [&](int k) -> const cv::Vec4f& {
                return scratch.horizontal[(center + k) * box.width + x];
            };
            if (only_dark) {
                float value = 0;
                for (int k = first; k < last; ++k)
                    value += at(k)[0] * kernel.weight[k - kernel.begin];
                output[y * box.width + x].dark = value;
                continue;
            }
            float extra = 0;
#if CV_SIMD128
            auto value = zero;
            if (first == kernel.begin && last == kernel.end) {
                for (int k = first; k < first_half_end; ++k) {
                    const auto v = cv::v_load(at(k).val);
                    const auto both = k == pair(k) ? v : cv::v_add(v, cv::v_load(at(pair(k)).val));
                    const float w = kernel.weight[k - kernel.begin],
                                d = kernel.slope[k - kernel.begin];
                    value = cv::v_fma(both, cv::v_setall_f32(w), value);
                    extra += cv::v_get0(both) * d;
                }
            } else {
                for (int k = first; k < last; ++k) {
                    const auto& middle = at(k);
                    const float w = kernel.weight[k - kernel.begin],
                                d = kernel.slope[k - kernel.begin];
                    value = cv::v_fma(cv::v_load(middle.val), cv::v_setall_f32(w), value);
                    extra += middle[0] * d;
                }
            }
            cv::Vec4f result;
            cv::v_store(result.val, value);
#else
            cv::Vec4f result{};
            for (int k = first; k < last; ++k) {
                const auto& middle = at(k);
                const float w = kernel.weight[k - kernel.begin], d = kernel.slope[k - kernel.begin];
                result += w * middle;
                extra += middle[0] * d;
            }
#endif
            output[y * box.width + x] = {result[0], result[1], result[2], result[3] + extra};
        }
    }
}

}  // namespace

bool fit_optical_print(const cv::Mat& image, aruco3cuda::apriltag_small_cpu::Detection& tag,
                       float sigma, float& residual_score) {
    const auto& dictionary = aruco3cuda::generated::kDictApriltag36h11Table;
    if (image.empty() || image.dims != 2 || image.type() != CV_8U || tag.id_ < 0 ||
        tag.id_ >= dictionary.code_count_ || !(sigma >= .15F && sigma <= 1.F))
        return false;
    Q q = tag.corners_px_;
    constexpr int capacity = kCapacity;
    for (const auto& point : q)
        if (!(point.x >= -capacity && point.y >= -capacity && point.x <= image.cols + capacity &&
              point.y <= image.rows + capacity))
            return false;
    const P center = .25F * (q[0] + q[1] + q[2] + q[3]);
    const float scale = .5F * cv::norm(q[1] - q[0]);
    if (scale < 4 || scale > 18 || d::cross(q[1] - q[0], q[2] - q[0]) < 0)
        return false;
    const auto box = fit_box(q, image.size());
    if (box.empty() || box.width > capacity || box.height > capacity)
        return false;

    const auto code = dictionary.codes_[4 * tag.id_];
    const auto dark = [&](int x, int y) {
        if (x < 0 || y < 0 || x >= 8 || y >= 8)
            return false;
        return x == 0 || x == 7 || y == 0 || y == 7 || ((code >> (6 * (y - 1) + x - 1)) & 1) == 0;
    };
    struct Edge {
        int first, last;
    };
    std::array<Edge, 144> edges;
    int n_edges = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            if (!dark(x, y))
                continue;
            const int start = 9 * y + x;
            if (!dark(x, y - 1))
                edges[n_edges++] = {start, start + 1};
            if (!dark(x + 1, y))
                edges[n_edges++] = {start + 1, start + 10};
            if (!dark(x, y + 1))
                edges[n_edges++] = {start + 10, start + 9};
            if (!dark(x - 1, y))
                edges[n_edges++] = {start + 9, start};
        }
    }

    std::array<Pixel, capacity * capacity> pixels;
    BlurWorkspace scratch;
    std::array<float, capacity> xs, ys, bias;
    std::array<std::pair<int, int>, capacity> spans;
    const float inverse = 1.F / scale;
    for (int x = 0; x < box.width; ++x)
        xs[x] = (x + box.x - center.x) * inverse;
    for (int y = 0; y < box.height; ++y)
        ys[y] = (y + box.y - center.y) * inverse;

    float initial_error = 0;
    for (int it = 0; it < 6; ++it) {
        d::Projection h;
        if (!d::project(q, h))
            return false;
        std::array<P, 81> vertices;
        for (int y = 0; y <= 8; ++y)
            for (int x = 0; x <= 8; ++x) {
                const float u = x / 8.F, v = y / 8.F;
                const float z = 1 + h.z_x * u + h.z_y * v;
                if (!(z > 1e-5F))
                    return false;
                const auto point = (h.initial + h.x * u + h.y * v) / z - P(box.tl());
                if (!(point.x >= -capacity && point.y >= -capacity &&
                      point.x <= box.width + capacity && point.y <= box.height + capacity))
                    return false;
                vertices[9 * y + x] = point;
            }
        constexpr int res = kSubgrid;
        const cv::Size fine(box.width * res, box.height * res);
        std::fill_n(scratch.density.begin(), fine.area(), Pixel{});
        std::fill_n(scratch.bias.begin(), fine.height, 0.F);
        float min_y = fine.height, max_y = -1.F;
        for (auto& p : vertices) {
            p = p * res + P(.5F * (res - 1), .5F * (res - 1));
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
        }
        for (int k = 0; k < n_edges; ++k)
            integrate(vertices[edges[k].first], vertices[edges[k].last], fine,
                      scratch.density.data(), scratch.bias.data());
        cv::Rect work = cv::boundingRect(q) - box.tl();
        work &= cv::Rect({}, box.size());
        if (work.empty())
            return false;
        downsample_blurred(scratch, pixels.data(), box.size(), work, sigma, cvFloor(min_y + .5F),
                           cvFloor(max_y + .5F) + 1, it == 5);
        std::array<P, 4> deltas;
        std::array<float, 4> margin;
        for (int k = 0; k < 4; ++k) {
            deltas[k] = q[(k + 1) % 4] - q[k];
            margin[k] = (.3F) * d::length(deltas[k]);
        }
        std::array<float, 4> reciprocal_y;
        for (int k = 0; k < 4; ++k)
            reciprocal_y[k] = deltas[k].y == 0.F ? 0.F : 1.F / deltas[k].y;
        const auto inside = [&](int x, int y) {
            const P point(x + box.x, y + box.y);
            for (int k = 0; k < 4; ++k)
                if (d::cross(deltas[k], point - q[k]) < margin[k])
                    return false;
            return true;
        };
        cv::Matx44d light{};
        cv::Vec4d light_rhs{};
        int n = 0;
        for (int y = work.y; y < work.br().y; ++y) {
            int first = work.x, last = work.br().x;
            for (int k = 0; k < 4 && first < last; ++k) {
                const float offset = deltas[k].x * (y + box.y - q[k].y) - margin[k];
                if (reciprocal_y[k] == 0) {
                    if (offset < 0)
                        last = first;
                    continue;
                }
                const float bound = q[k].x - box.x + offset * reciprocal_y[k];
                // Leave one pixel of slack before applying the exact half-plane test.
                if (deltas[k].y > 0 && bound < last) {
                    if (bound + 1 < first)
                        last = first;
                    else
                        last = std::min(last, cvFloor(bound) + 2);
                } else if (deltas[k].y < 0 && bound > first) {
                    if (bound - 1 >= last)
                        first = last;
                    else
                        first = std::max(first, cvCeil(bound) - 1);
                }
            }
            while (first < last && !inside(first, y))
                ++first;
            while (last > first && !inside(last - 1, y))
                --last;
            spans[y] = {first, last};
            n += last - first;
            const auto* source = image.ptr<std::uint8_t>(box.y + y) + box.x;
            const auto* row = pixels.data() + y * box.width;
            for (int x = first; x < last; ++x)
                add_normal(light, light_rhs, cv::Vec4d{1, row[x].dark, xs[x], ys[y]}, source[x]);
        }
        cv::Vec4d model;
        if (n == 0 || !solve_normal(light, light_rhs, model) || model[1] > -10)
            return false;
        cv::Matx<double, 9, 9> system{};
        cv::Vec<double, 9> rhs{}, step;
        float err = 0;
        for (int y = work.y; y < work.br().y; ++y) {
            const auto* source = image.ptr<std::uint8_t>(box.y + y) + box.x;
            const float v = ys[y];
            const auto [first, last] = spans[y];
            for (int x = first; x < last; ++x) {
                const int index = y * box.width + x;
                const auto& p = pixels[index];
                const float u = xs[x];
                const float residual =
                        (source[x] - model[0] - model[2] * u - model[3] * v) / model[1] - p.dark;
                err += residual * residual;
                if (it == 5)
                    continue;
                const float w = 1 / std::max(1.F, std::abs(residual) * 12);
                const float projected = p.gx * u + p.gy * v;
                const cv::Vec<double, 9> row{p.gx,           p.gx * u,       p.gx * v,
                                             p.gy,           p.gy * u,       p.gy * v,
                                             -u * projected, -v * projected, p.drop};
                add_normal(system, rhs, row, double(w * residual), w);
            }
        }
        err = std::sqrt(err / n);
        if (it == 0)
            initial_error = err;
        if (it == 5) {
            residual_score = err;
            if (err < .12F && err < initial_error) {
                tag.corners_px_ = q;
                return true;
            }
            return false;
        }
        if (!solve_normal(system, rhs, step))
            return false;
        const double variance = sigma * sigma;
        const double next_variance =
                std::clamp(variance + std::clamp(step[8], -.24, .24), .0225, 1.);
        Q next = q;
        float movement = 0;
        for (auto& p : next) {
            const auto v = (p - center) * inverse;
            const float z = step[6] * v.x + step[7] * v.y;
            const P change(step[0] + step[1] * v.x + step[2] * v.y - v.x * z,
                           step[3] + step[4] * v.x + step[5] * v.y - v.y * z);
            const float squared = change.dot(change);
            if (!(squared <= 2.25F))
                return false;
            movement = std::max(movement, squared);
            p += change;
        }
        if (it >= 2 && err < .12F && err < initial_error && movement < .012F * .012F &&
            std::abs(next_variance - variance) < .006) {
            // This is the checked current iterate, not the unevaluated proposed step.
            residual_score = err;
            tag.corners_px_ = q;
            return true;
        }
        q = next;
        sigma = float(std::sqrt(next_variance));
    }
    return false;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
