// SPDX-License-Identifier: Apache-2.0
#include "cpu_repeated_print_rim.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <opencv2/imgproc.hpp>
#ifdef __aarch64__
#include <arm_neon.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#endif

namespace aruco3cuda::cpu::detail {
namespace {
using Point = cv::Point2f;
using Quad = std::array<Point, 4>;

struct Edge {
    int x, y, direction;
};

using Sample = cv::Point2f;
struct Moments {
    double xx, xy, yy, x, y, w;
    Moments operator-(const Moments& b) const {
        return {xx - b.xx, xy - b.xy, yy - b.yy, x - b.x, y - b.y, w - b.w};
    }
};

struct FittedLine {
    double x, y, normal_x, normal_y, squared_error;
};

inline FittedLine fit(const Moments& s) {
    const double x = s.x / s.w, y = s.y / s.w;
    const double xx = s.xx / s.w - x * x, xy = s.xy / s.w - x * y, yy = s.yy / s.w - y * y;
    const float angle = (float(.5 * CV_PI / 180)) * cv::fastAtan2(float(-2 * xy), float(yy - xx));
    const double a = static_cast<double>(std::cos(angle)), b = static_cast<double>(std::sin(angle));
    return {x, y, a, b, a * a * xx + 2 * a * b * xy + b * b * yy};
}
}  // namespace

class RepeatedPrintRim::Impl {
public:
    explicit Impl(const CpuRepeatedPrintOptions& settings) : options(settings) {}
    const CpuRepeatedPrintOptions options;
    static constexpr int kMaxSamples = 640;
    std::array<Sample, kMaxSamples> samples_;
    std::array<Moments, kMaxSamples + 1> moments_;
    std::array<float, kMaxSamples> residuals_;
    struct Alternatives {
        std::array<int, 4> indices;
        std::array<float, 4> distance;
        int size;
    };

    int width_ = 0, height_ = 0, sample_count_ = 0;
    cv::Point origin_;

    cv::Mat mask_, tile_low_, tile_high_;
#ifdef __aarch64__
    // Vertical tile extrema with one replicated column of horizontal padding.
    std::vector<uchar> low_row_, high_row_;
#endif

    void prepare(const cv::Mat& gray, cv::Rect bounds) {
        int x0 = std::max(0, ((bounds.x - 10) / 4) * 4),
            y0 = std::max(0, ((bounds.y - 10) / 4) * 4);
        int x1 = std::min(gray.cols / 4 * 4, (bounds.br().x + 13) / 4 * 4),
            y1 = std::min(gray.rows / 4 * 4, (bounds.br().y + 13) / 4 * 4);
        origin_ = {x0, y0};
        width_ = x1 - x0;
        height_ = y1 - y0;
        if (width_ < 8 || height_ < 8 ||
            std::int64_t(width_) * height_ > options.maximum_rim_pixels_) {
            width_ = height_ = 0;
            return;
        }
        int tile_cols = width_ / 4, tile_rows = height_ / 4;
        tile_low_.create(tile_rows, tile_cols, CV_8U);
        tile_high_.create(tile_rows, tile_cols, CV_8U);
        for (int j = 0; j < tile_rows; j++) {
            auto lo_row = tile_low_.ptr<uchar>(j);
            auto hi_row = tile_high_.ptr<uchar>(j);
            const auto* r = gray.ptr<uchar>(y0 + 4 * j) + x0;
            int i = 0;
#ifdef __aarch64__
            auto row_min = [&](int x) {
                auto a = vld1q_u8(r + x), b = vld1q_u8(r + gray.step[0] + x),
                     c = vld1q_u8(r + 2 * gray.step[0] + x), e = vld1q_u8(r + 3 * gray.step[0] + x);
                return vminq_u8(vminq_u8(a, b), vminq_u8(c, e));
            };
            auto row_max = [&](int x) {
                auto a = vld1q_u8(r + x), b = vld1q_u8(r + gray.step[0] + x),
                     c = vld1q_u8(r + 2 * gray.step[0] + x), e = vld1q_u8(r + 3 * gray.step[0] + x);
                return vmaxq_u8(vmaxq_u8(a, b), vmaxq_u8(c, e));
            };
            for (; i + 16 <= tile_cols; i += 16) {
                int x = 4 * i;
                vst1q_u8(lo_row + i, vpminq_u8(vpminq_u8(row_min(x), row_min(x + 16)),
                                               vpminq_u8(row_min(x + 32), row_min(x + 48))));
                vst1q_u8(hi_row + i, vpmaxq_u8(vpmaxq_u8(row_max(x), row_max(x + 16)),
                                               vpmaxq_u8(row_max(x + 32), row_max(x + 48))));
            }
#elif defined(__SSSE3__)
            const auto pick =
                    _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            auto load = [](const uchar* p) {
                return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            };
            for (; i + 4 <= tile_cols; i += 4) {
                const auto* p = r + 4 * i;
                const auto a = load(p), b = load(p + gray.step[0]), c = load(p + 2 * gray.step[0]),
                           d = load(p + 3 * gray.step[0]);
                auto low = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(c, d));
                auto high = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(c, d));
                low = _mm_min_epu8(low, _mm_srli_si128(low, 1));
                high = _mm_max_epu8(high, _mm_srli_si128(high, 1));
                low = _mm_min_epu8(low, _mm_srli_si128(low, 2));
                high = _mm_max_epu8(high, _mm_srli_si128(high, 2));
                const auto lo = _mm_cvtsi128_si32(_mm_shuffle_epi8(low, pick));
                const auto hi = _mm_cvtsi128_si32(_mm_shuffle_epi8(high, pick));
                std::memcpy(lo_row + i, &lo, 4);
                std::memcpy(hi_row + i, &hi, 4);
            }
#endif
            for (; i < tile_cols; i++) {
                uchar a = 255, b = 0;
                for (int y = 0; y < 4; y++) {
                    auto arow = r + y * gray.step[0] + 4 * i;
                    for (int x = 0; x < 4; x++) {
                        a = std::min(a, arow[x]);
                        b = std::max(b, arow[x]);
                    }
                }
                lo_row[i] = a;
                hi_row[i] = b;
            }
        }
#ifdef __aarch64__
        low_row_.resize(tile_cols + 2);
        high_row_.resize(tile_cols + 2);
#else
        cv::erode(tile_low_, tile_low_, cv::Mat());
        cv::dilate(tile_high_, tile_high_, cv::Mat());
#endif
        mask_.create(height_, width_, CV_8U);
        for (int j = 0; j < tile_rows; j++) {
            auto a = tile_low_.ptr<uchar>(j), b = tile_high_.ptr<uchar>(j);
#ifdef __aarch64__
            auto up = tile_low_.ptr<uchar>(std::max(0, j - 1)),
                 down = tile_low_.ptr<uchar>(std::min(tile_rows - 1, j + 1));
            auto high_up = tile_high_.ptr<uchar>(std::max(0, j - 1)),
                 high_down = tile_high_.ptr<uchar>(std::min(tile_rows - 1, j + 1));
            int col = 0;
            for (; col + 16 <= tile_cols; col += 16) {
                vst1q_u8(low_row_.data() + col + 1,
                         vminq_u8(vld1q_u8(a + col),
                                  vminq_u8(vld1q_u8(up + col), vld1q_u8(down + col))));
                vst1q_u8(high_row_.data() + col + 1,
                         vmaxq_u8(vld1q_u8(b + col),
                                  vmaxq_u8(vld1q_u8(high_up + col), vld1q_u8(high_down + col))));
            }
            for (; col < tile_cols; col++) {
                low_row_[col + 1] = std::min({a[col], up[col], down[col]});
                high_row_[col + 1] = std::max({b[col], high_up[col], high_down[col]});
            }
            low_row_.front() = low_row_[1];
            low_row_.back() = low_row_[tile_cols];
            high_row_.front() = high_row_[1];
            high_row_.back() = high_row_[tile_cols];
            a = low_row_.data() + 1;
            b = high_row_.data() + 1;
#endif
            int i = 0;
#ifdef __aarch64__
            for (; i + 16 <= tile_cols; i += 16) {
                auto t = vhaddq_u8(vminq_u8(vld1q_u8(a + i),
                                            vminq_u8(vld1q_u8(a + i - 1), vld1q_u8(a + i + 1))),
                                   vmaxq_u8(vld1q_u8(b + i),
                                            vmaxq_u8(vld1q_u8(b + i - 1), vld1q_u8(b + i + 1)))),
                     l = vzip1q_u8(t, t), h = vzip2q_u8(t, t);
                auto t0 = vzip1q_u8(l, l), t1 = vzip2q_u8(l, l), t2 = vzip1q_u8(h, h),
                     t3 = vzip2q_u8(h, h);
                for (int y = 4 * j; y < 4 * j + 4; y++) {
                    auto r = gray.ptr<uchar>(y + y0) + x0 + 4 * i;
                    auto dst = mask_.ptr<uchar>(y) + 4 * i;
                    vst1q_u8(dst, vcleq_u8(vld1q_u8(r), t0));
                    vst1q_u8(dst + 16, vcleq_u8(vld1q_u8(r + 16), t1));
                    vst1q_u8(dst + 32, vcleq_u8(vld1q_u8(r + 32), t2));
                    vst1q_u8(dst + 48, vcleq_u8(vld1q_u8(r + 48), t3));
                }
            }
#elif defined(__SSSE3__)
            const auto broadcast = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            for (; i + 16 <= tile_cols; i += 16) {
                const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
                const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
                const auto cuts =
                        _mm_sub_epi8(_mm_avg_epu8(lo, hi),
                                     _mm_and_si128(_mm_xor_si128(lo, hi), _mm_set1_epi8(1)));
                const __m128i thresholds[]{_mm_shuffle_epi8(cuts, broadcast),
                                           _mm_shuffle_epi8(_mm_srli_si128(cuts, 4), broadcast),
                                           _mm_shuffle_epi8(_mm_srli_si128(cuts, 8), broadcast),
                                           _mm_shuffle_epi8(_mm_srli_si128(cuts, 12), broadcast)};
                for (int y = j * 4; y < j * 4 + 4; y++) {
                    const auto* input = gray.ptr<uchar>(y + y0) + x0 + 4 * i;
                    auto* out = mask_.ptr<uchar>(y) + 4 * i;
                    for (int x = 0; x < 4; x++) {
                        const auto pixels =
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + 16 * x));
                        const auto dark =
                                _mm_cmpeq_epi8(_mm_min_epu8(pixels, thresholds[x]), pixels);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16 * x), dark);
                    }
                }
            }
#endif
            for (; i < tile_cols; i++) {
#ifdef __aarch64__
                int cut = (int(std::min({a[i - 1], a[i], a[i + 1]})) +
                           std::max({b[i - 1], b[i], b[i + 1]})) /
                          2;
#else
                int cut = (int(a[i]) + b[i]) / 2;
#endif
                for (int y = 4 * j; y < 4 * j + 4; y++) {
                    auto r = gray.ptr<uchar>(y + y0) + x0 + 4 * i;
                    auto dst = mask_.ptr<uchar>(y) + 4 * i;
                    for (int k = 0; k < 4; k++)
                        dst[k] = r[k] <= cut ? 255 : 0;
                }
            }
        }
    }

    bool trace(const Quad& local, bool oblique) {
        static constexpr int step_x[4]{1, 0, -1, 0}, step_y[4]{0, 1, 0, -1};
        const int right_offsets[4]{0, -1, -width_ - 1, -width_},
                left_offsets[4]{-width_, 0, -1, -width_ - 1};
        auto is_boundary = [&](int x, int y, int direction) {
            const int k = y * width_ + x;
            return mask_.data[k + right_offsets[direction]] &&
                   !mask_.data[k + left_offsets[direction]];
        };
        float min_x = local[0].x, max_x = min_x, min_y = local[0].y, max_y = min_y;
        for (auto p : local) {
            min_x = std::min(min_x, p.x);
            max_x = std::max(max_x, p.x);
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
        }
        int left = std::max(1, cvFloor(min_x) - (oblique ? 12 : 3)),
            right = std::min(width_ - 2, cvCeil(max_x) + (oblique ? 12 : 4));
        int top = std::max(1, cvFloor(min_y) - (oblique ? 8 : 3)),
            bottom = std::min(height_ - 2, cvCeil(max_y) + (oblique ? 8 : 4));
        // Follow the black side of a bright-to-dark boundary. A diagonal pixel
        // contact contributes its own midpoint but cannot join two black
        // components.
        Edge start{};
        float best = 1e6F;
        int longest = 0;
        for (int k = 1; k < 4; k++)
            if (cv::norm(local[(k + 1) % 4] - local[k]) >
                cv::norm(local[(longest + 1) % 4] - local[longest]))
                longest = k;
        for (int attempt = 0; attempt < 4; attempt++) {
            int k = (longest + attempt) % 4;
            Point v = local[(k + 1) % 4] - local[k],
                  mid = (local[k] + local[(k + 1) % 4]) * .5F + Point(.5F, .5F);
            for (int y = int(mid.y) - 2; y <= int(mid.y) + 3; y++)
                for (int x = int(mid.x) - 2; x <= int(mid.x) + 3; x++) {
                    if (x < 1 || y < 1 || x >= width_ - 1 || y >= height_ - 1)
                        continue;
                    for (int dir = 0; dir < 4; dir++) {
                        if (v.x * step_x[dir] + v.y * step_y[dir] <= 0 || !is_boundary(x, y, dir))
                            continue;
                        Point delta =
                                Point(float(x) + .5F * step_x[dir], float(y) + .5F * step_y[dir]) -
                                mid;
                        float distance_squared = delta.dot(delta);
                        if (distance_squared < best) {
                            start = {x, y, dir};
                            best = distance_squared;
                        }
                    }
                }
            if (best < 4)
                break;
        }
        if (best >= 4)
            return false;
        int x = start.x, y = start.y, direction = start.direction;
        sample_count_ = 0;
        do {
            if (sample_count_ + 2 >= kMaxSamples)
                return false;
            samples_[sample_count_++] = {x + .5F * step_x[direction] - .5F,
                                         y + .5F * step_y[direction] - .5F};
            x += step_x[direction];
            y += step_y[direction];
            if (x < left || y < top || x > right || y > bottom)
                return false;
            auto ptr = mask_.data + y * width_ + x;
            if (ptr[-width_ - 1] != ptr[0] || ptr[-width_] != ptr[-1])
                samples_[sample_count_++] = {x - .5F, y - .5F};
            int r = (direction + 1) & 3;
            if (is_boundary(x, y, r))
                direction = r;
            else if (!is_boundary(x, y, direction)) {
                direction = (direction + 3) & 3;
                if (!is_boundary(x, y, direction))
                    return false;
            }
        } while (x != start.x || y != start.y || direction != start.direction);
        return sample_count_ >= 24;
    }

    // Concave pixel steps occasionally reverse angular order, even on a straight
    // physical edge.
    void sort_by_angle() {
        Point centroid{};
        for (int i = 0; i < sample_count_; i++) {
            centroid.x += samples_[i].x;
            centroid.y += samples_[i].y;
        }
        centroid *= 1.F / sample_count_;
        auto half = [](float x, float y) { return y < 0 || (y == 0 && x < 0); };
        const auto polar = [&](Sample a, Sample b) {
            float x = a.x - centroid.x, y = a.y - centroid.y, u = b.x - centroid.x,
                  v = b.y - centroid.y;
            if (half(x, y) != half(u, v)) {
                return half(x, y) < half(u, v);
            }
            return x * v - y * u > 0;
        };
        auto begin = samples_.begin(), end = begin + sample_count_;
        std::rotate(begin, std::min_element(begin, end, polar), end);
        for (int i = 1; i < sample_count_; i++) {
            int j = i;
            auto p = samples_[i];
            while (j > 0 && polar(p, samples_[j - 1])) {
                samples_[j] = samples_[j - 1];
                --j;
            }
            samples_[j] = p;
        }
    }

    // Each prefix can be subtracted to fit an arc in constant time.
    void accumulate_edge_moments(const cv::Mat& gray) {
        Moments s{};
        moments_[0] = s;
        const auto stride = std::ptrdiff_t(gray.step[0]);
        const auto* base = gray.ptr<uchar>(origin_.y) + origin_.x;
        for (int i = 0; i < sample_count_; i++) {
            const auto p = samples_[i];
            // The traced grid vertices are at least one pixel inside all four mask_
            // edges.
            const auto* r = base + std::ptrdiff_t(int(p.y + .5F)) * stride + int(p.x + .5F);
            const int dx = r[1] - r[-1], dy = r[stride] - r[-stride];
            const double w = 1 + std::sqrt(double(dx * dx + dy * dy)), x = static_cast<double>(p.x),
                         y = static_cast<double>(p.y), wx = x * w, wy = y * w;
            s.x += wx;
            s.y += wy;
            s.xx += x * wx;
            s.xy += x * wy;
            s.yy += y * wy;
            s.w += w;
            moments_[i + 1] = s;
        }
    }

    bool align(const cv::Mat& gray, Quad& q, bool oblique) {
        if (width_ < 8 || height_ < 8)
            return false;
        Quad local = q;
        for (auto& p : local)
            p -= Point(origin_);
        if (!trace(local, oblique))
            return false;
        sort_by_angle();
        accumulate_edge_moments(gray);
        const auto interval = [&](int a, int stop) {
            if (stop <= sample_count_)
                return moments_[stop] - moments_[a];
            auto tail = moments_[sample_count_] - moments_[a],
                 head = moments_[stop - sample_count_];
            return Moments{head.xx + tail.xx, head.xy + tail.xy, head.yy + tail.yy,
                           head.x + tail.x,   head.y + tail.y,   head.w + tail.w};
        };
        const int radius = std::min(20, sample_count_ / 12);
        // Only curvature near the four seed corners needs smoothing. Cache the raw
        // and Gaussian-smoothed residuals separately as adjacent candidates
        // overlap.
        std::array<unsigned char, kMaxSamples> ready{};
        std::array<float, kMaxSamples> rounded;
        auto error = [&](int i) {
            if (i < 0)
                i += sample_count_;
            else if (i >= sample_count_)
                i -= sample_count_;
            if (ready[i] >= 1)
                return residuals_[i];
            int a = i - radius;
            if (a < 0)
                a += sample_count_;
            const auto v = interval(a, a + 2 * radius + 1);
            double xx = v.xx * v.w - v.x * v.x, yy = v.yy * v.w - v.y * v.y,
                   xy = v.xy * v.w - v.x * v.y;
            ready[i] = 1;
            return residuals_[i] =
                           float((xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)) /
                                 (2 * v.w * v.w));
        };
        auto smooth = [&](int i) {
            if (i < 0)
                i += sample_count_;
            else if (i >= sample_count_)
                i -= sample_count_;
            if (ready[i] == 2)
                return rounded[i];
            float sum = 0;
            static constexpr float weights[]{.0111089965F, .135335283F, .60653066F,  1,
                                             .60653066F,   .135335283F, .0111089965F};
            for (int k = 0; k < 7; k++) {
                sum += error(i + k - 3) * weights[k];
            }
            ready[i] = 2;
            return rounded[i] = sum;
        };
        const float corner_radius =
                oblique ? options.oblique_corner_radius_px_ : options.rim_corner_radius_px_;
        std::array<Alternatives, 4> alternatives{};
        for (int j = 0; j < 4; j++) {
            auto& o = alternatives[j];
            for (int i = 0; i < sample_count_; i++) {
                Point off = Point(samples_[i].x, samples_[i].y) - local[j];
                float distance_squared = off.dot(off);
                if (distance_squared > (corner_radius * corner_radius))
                    continue;
                auto mid = smooth(i);
                if (mid <= smooth(i - 1) || mid <= smooth(i + 1))
                    continue;
                int pos = o.size;
                while (pos > 0 && distance_squared < o.distance[pos - 1]) {
                    if (pos < 4) {
                        o.indices[pos] = o.indices[pos - 1];
                        o.distance[pos] = o.distance[pos - 1];
                    }
                    --pos;
                }
                if (pos < 4) {
                    o.indices[pos] = i;
                    o.distance[pos] = distance_squared;
                    o.size = std::min(4, o.size + 1);
                }
            }
        }
        for (auto& o : alternatives)
            if (!o.size)
                return false;

        // Adjacent corner candidates delimit a contour arc. Fit each arc once
        // so the four-corner search can compare sums of cached residuals.
        struct Side {
            FittedLine l;
            double cost;
        };
        Side sides[4][4][4];
        for (int k = 0; k < 4; k++) {
            auto& a = alternatives[k];
            auto& b = alternatives[(k + 1) % 4];
            for (int i = 0; i < a.size; i++)
                for (int j = 0; j < b.size; j++) {
                    int dx = b.indices[j] - a.indices[i];
                    if (dx < 0)
                        dx += sample_count_;
                    auto& e = sides[k][i][j];
                    if (dx < 2 || dx > sample_count_ / 2) {
                        e.cost = 1e20;
                        continue;
                    }
                    e.l = fit(interval(a.indices[i], a.indices[i] + dx + 1));
                    e.cost = e.l.squared_error * (dx + 1);
                }
        }

        int best_indices[4]{};
        double best = 1e19;
        for (int a = 0; a < alternatives[0].size; a++)
            for (int b = 0; b < alternatives[1].size; b++)
                for (int c = 0; c < alternatives[2].size; c++)
                    for (int direction = 0; direction < alternatives[3].size; direction++) {
                        double cost = sides[0][a][b].cost + sides[1][b][c].cost +
                                      sides[2][c][direction].cost + sides[3][direction][a].cost;
                        if (cost < best) {
                            best = cost;
                            best_indices[0] = a;
                            best_indices[1] = b;
                            best_indices[2] = c;
                            best_indices[3] = direction;
                        }
                    }
        if (best >= 1e19)
            return false;

        Quad fitted;
        for (int i = 0; i < 4; i++) {
            const auto a = sides[(i + 3) % 4][best_indices[(i + 3) % 4]][best_indices[i]].l;
            const auto b = sides[i][best_indices[i]][best_indices[(i + 1) % 4]].l;
            double den = a.normal_x * b.normal_y - b.normal_x * a.normal_y;
            if (std::abs(den) < (oblique ? .04 : .12))
                return false;
            double u = a.normal_x * a.x + a.normal_y * a.y, v = b.normal_x * b.x + b.normal_y * b.y;
            Point p{float((u * b.normal_y - v * a.normal_y) / den),
                    float((a.normal_x * v - b.normal_x * u) / den)};
            if (cv::norm(p - local[i]) > double(oblique ? options.oblique_maximum_shift_px_
                                                        : options.rim_maximum_shift_px_)) {
                return false;
            }
            fitted[i] = p + Point(origin_);
        }
        q = fitted;
        return true;
    }
};

RepeatedPrintRim::RepeatedPrintRim(const CpuRepeatedPrintOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

RepeatedPrintRim::~RepeatedPrintRim() = default;

void RepeatedPrintRim::prepare(const cv::Mat& gray, cv::Rect bounds) {
    impl_->prepare(gray, bounds);
}

cv::Mat RepeatedPrintRim::mask(cv::Point& origin) const {
    origin = this->impl_->origin_;
    if (this->impl_->width_ == 0)
        return {};
    return this->impl_->mask_;
}

bool RepeatedPrintRim::align(const cv::Mat& gray, std::array<cv::Point2f, 4>& quad, bool oblique) {
    return impl_->align(gray, quad, oblique);
}

}  // namespace aruco3cuda::cpu::detail
