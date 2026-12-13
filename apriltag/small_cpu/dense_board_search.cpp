// SPDX-License-Identifier: Apache-2.0
#include "dense_board_search.hpp"
#include "cpu_gray_bits.hpp"
#include "edge_curvature.hpp"
#include "gray_view.hpp"
#include "planar_lattice.hpp"
#include "planar_tag_shapes.hpp"
#include "square_tag_sampling.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

bool has_candidate_rim(const cv::Mat& gray, const Quad& quad) {
    Projection p;
    if (!project(quad, p))
        return false;
    int positive = 0;
    float contrast = 0;
    for (int j = 0; j < 4; ++j) {
        const float t = (j + .5F) / 4;
        for (auto [outside, inside] :
             {std::pair(p.sample(gray, -.125F, t), p.sample(gray, .07F, t)),
              std::pair(p.sample(gray, 1.125F, t), p.sample(gray, .93F, t)),
              std::pair(p.sample(gray, t, -.125F), p.sample(gray, t, .07F)),
              std::pair(p.sample(gray, t, 1.125F), p.sample(gray, t, .93F))}) {
            if (outside < 0 || inside < 0)
                continue;
            positive += outside > inside + 7;
            contrast += outside - inside;
        }
    }
    return positive >= 8 && contrast >= 128;
}

constexpr float kMinimumEdgeLengthPx = 6.5F;
constexpr int kMinimumEdgeSupport = 3;
constexpr int kEdgeSearchRadiusPx = 2;

struct CrossingProfile {
    float exterior, midpoint;
    int below_midpoint, above_midpoint, minimum_step;

    bool brackets(int first, int second) const {
        if (this->exterior < 0)
            std::swap(first, second);
        return !(first > this->below_midpoint || second < this->above_midpoint ||
                 second - first < this->minimum_step);
    }
};

struct NativeCrossing {
    float strength, position;
};

// Find the half-intensity crossing between two adjacent *native* pixel centers.
// Scanning along the major axis of the line keeps each measurement on original pixels.
NativeCrossing strongest_crossing(const std::uint8_t* row, int lower, int upper,
                                  std::size_t line_step, const CrossingProfile& profile,
                                  float expected) {
    if (lower > upper)
        return {};
    float best = 0, crossing = 0;
    const auto* pixel = row + std::size_t(lower) * line_step;
    int first = *pixel;
    for (int minor = lower; minor <= upper; ++minor) {
        pixel += line_step;
        const int second = *pixel;
        if (profile.brackets(first, second)) {
            const float step = (second - first) * profile.exterior;
            const float position = minor + (profile.midpoint - first) / (second - first) - expected;
            const float strength = step * (1.F - .30F * std::abs(position) / kEdgeSearchRadiusPx);
            if (strength > best) {
                best = strength;
                crossing = position;
            }
        }
        first = second;
    }
    return {best, crossing};
}

struct EdgeFitMoments {
    float weight = 0, time = 0, time2 = 0, offset = 0, time_offset = 0;
    float bend_sum = 0, bend_squared = 0, time_bend = 0, offset_bend = 0, offset_squared = 0;
};

void refine_edge_curvature(const cv::Mat& image, Point a, Point b, Point delta, bool transpose,
                           const EdgeFitMoments& moments, float determinant,
                           EdgeCurvatureEvidence* evidence, float& slope, float& intercept) {
    const auto axes = [transpose](Point p) { return transpose ? Point(p.y, p.x) : p; };
    // The quadratic basis t*(1-t) vanishes at both endpoints. Orthogonalize
    // it against the straight fit before using native crossings to estimate sag.
    const float beta =
            (moments.weight * moments.time_bend - moments.time * moments.bend_sum) / determinant;
    const float alpha = (moments.bend_sum - beta * moments.time) / moments.weight;
    const float spread = moments.bend_squared - alpha * moments.bend_sum - beta * moments.time_bend;
    if (moments.weight >= 8 && spread > .0006F * moments.weight) {
        float bend = (moments.offset_bend - alpha * moments.offset - beta * moments.time_offset) /
                     spread;
        const float rss =
                std::max(.0001F, moments.offset_squared - intercept * moments.offset -
                                         slope * moments.time_offset - bend * bend * spread);
        const float variance = rss / (moments.weight - 3);
        const float span = float(std::max(image.cols, image.rows));
        const float squared_length = delta.dot(delta);
        if (evidence && squared_length >= 14 * 14 && moments.weight >= 10 && std::abs(bend) < 5) {
            Point normal = axes({-delta.y / delta.x, 1});
            normal *= 1.F / length(normal);
            const Point midpoint = axes(.5F * (a + b)) - Point(.5F * image.cols, .5F * image.rows);
            const float sag = .25F * bend * normal.dot(axes({0, 1}));
            evidence->add(midpoint.dot(normal) / span, normal, sag * span / squared_length,
                          std::min(4.F, squared_length / 900));
        }
        // Suppress noisy fits on short edges and limit extrapolation from a clipped rim.
        const float gain = std::max(0.F, 1 - 3 * variance / (1e-7F + bend * bend * spread));
        const float limit = std::min(4.F, 1.6F * squared_length / span);
        bend = std::clamp(gain * bend, -limit, limit);
        slope -= bend * beta;
        intercept -= bend * alpha;
    }
}

struct BorderScan {
    int major_limit, minor_limit;
    std::size_t row_step, line_step;

    BorderScan(const cv::Mat& image, bool transpose)
        : major_limit(transpose ? image.rows : image.cols),
          minor_limit(transpose ? image.cols : image.rows),
          row_step(transpose ? image.step[0] : std::size_t(1)),
          line_step(transpose ? std::size_t(1) : image.step[0]) {}
};

template <bool Curved>
bool fit_edge(const cv::Mat& image, Point a, Point b, float dark, float white,
              square_tag::Line& line, EdgeCurvatureEvidence* evidence) {
    const bool transpose = std::abs(b.y - a.y) > std::abs(b.x - a.x);
    const auto axes = [transpose](Point p) { return transpose ? Point(p.y, p.x) : p; };
    a = axes(a);
    b = axes(b);
    const Point delta = b - a;
    if (length(delta) < kMinimumEdgeLengthPx)
        return false;
    const float exterior = std::copysign(1.F, transpose ? delta.x : -delta.x);
    const float range = white - dark;
    const float midpoint = .5F * (white + dark);
    const float inset = std::min(2.F, .16F * std::abs(delta.x));
    const int begin = cvCeil(std::min(a.x, b.x) + inset);
    const int end = cvFloor(std::max(a.x, b.x) - inset);
    const int stride = std::max(1, (end - begin) / 30);
    EdgeFitMoments moments;
    // A Gray8 edge crosses the midpoint exactly when its integer endpoints
    // bracket the rounded-down and rounded-up midpoint.
    const int minimum_step = cvCeil(.07F * range);
    const CrossingProfile profile{exterior, midpoint, cvFloor(midpoint), cvCeil(midpoint),
                                  minimum_step};
    const BorderScan scan(image, transpose);
    const int first = begin < 0 ? begin + ((-begin + stride - 1) / stride) * stride : begin;
    const int last = std::min(end, scan.major_limit - 1);
    for (int major = first; major <= last; major += stride) {
        const float t = (major - a.x) / delta.x;
        const float expected = a.y + t * delta.y;
        const int floor = cvFloor(expected);
        const int lower = std::max(0, floor - kEdgeSearchRadiusPx),
                  upper = std::min(scan.minor_limit - 2, floor + kEdgeSearchRadiusPx);
        const auto [best, crossing] =
                strongest_crossing(image.data + std::size_t(major) * scan.row_step, lower, upper,
                                   scan.line_step, profile, expected);
        const float w = std::min(1.F, best / (.37F * range));
        moments.weight += w;
        moments.time += w * t;
        moments.time2 += w * t * t;
        moments.offset += w * crossing;
        moments.time_offset += w * t * crossing;
        if constexpr (Curved) {
            const float bend = t * (1 - t);
            moments.bend_sum += w * bend;
            moments.bend_squared += w * bend * bend;
            moments.time_bend += w * t * bend;
            moments.offset_bend += w * crossing * bend;
            moments.offset_squared += w * crossing * crossing;
        }
    }
    const float determinant = moments.weight * moments.time2 - moments.time * moments.time;
    if (moments.weight < kMinimumEdgeSupport || determinant < .25F)
        return false;
    float slope =
            (moments.weight * moments.time_offset - moments.time * moments.offset) / determinant;
    float intercept = (moments.offset - slope * moments.time) / moments.weight;
    if constexpr (Curved) {
        refine_edge_curvature(image, a, b, delta, transpose, moments, determinant, evidence, slope,
                              intercept);
    }
    line = {axes(a + Point(0, intercept)), axes(delta + Point(0, slope))};
    return true;
}

template <std::size_t Size>
float sample_rank(std::array<float, Size>& samples, int rank) {
    std::nth_element(samples.begin(), samples.begin() + rank, samples.end());
    return samples[rank];
}

bool read_border_levels(const cv::Mat& gray, const Quad& quad, float& dark, float& white) {
    Projection homography;
    if (!project(quad, homography))
        return false;
    std::array<float, 64> interior;
    std::array<float, 32> exterior;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x)
            interior[y * 8 + x] = homography.sample(gray, (x + .5F) / 8, (y + .5F) / 8);
        const float t = (y + .5F) / 8;
        exterior[4 * y] = homography.sample(gray, t, -.085F);
        exterior[4 * y + 1] = homography.sample(gray, t, 1.085F);
        exterior[4 * y + 2] = homography.sample(gray, -.085F, t);
        exterior[4 * y + 3] = homography.sample(gray, 1.085F, t);
    }
    dark = sample_rank(interior, 5);
    white = sample_rank(exterior, 17);
    return !(dark < 0 || white - dark < 18);
}

template <bool Curved = false>
bool fit_outer_border(const cv::Mat& gray, Quad& quad, EdgeCurvatureEvidence* evidence = nullptr) {
    float dark, white;
    if (!read_border_levels(gray, quad, dark, white))
        return false;
    std::array<square_tag::Line, 4> lines;
    for (int j = 0; j < 4; ++j)
        if (!fit_edge<Curved>(gray, quad[j], quad[(j + 1) % 4], dark, white, lines[j], evidence))
            return false;
    Quad fitted;
    if (!square_tag::intersect_quad_edges(lines, 1e-3F, fitted, [&](int i, Point corner) {
            return !(length(corner - quad[i]) > 1.8F);
        }))
        return false;
    quad = fitted;
    return true;
}
}  // namespace

namespace {

template <typename T>
bool in_dense_range(T value, T minimum, T maximum) {
    return value >= minimum && value <= maximum;
}

bool valid_dense_decode(const DenseBoardConfig& config) {
    return in_dense_range(config.minimum_ring_matches_, 16, 32) &&
           config.minimum_decode_contrast_ > 0 && config.minimum_decode_contrast_ <= 255 &&
           in_dense_range(config.maximum_corrected_bits_, 0, 2);
}

bool valid_dense_geometry(const DenseBoardConfig& config) {
    return in_dense_range(config.maximum_component_side_px_, 5, 32767) &&
           config.minimum_planar_tags_ >= 8 &&
           in_dense_range(config.minimum_normalized_bow_, 0.F, 1.F) &&
           in_dense_range(config.minimum_curvature_r_squared_, 0.F, 1.F) &&
           in_dense_range(config.maximum_lattice_center_shift_px_, 0.F, 2.F) &&
           in_dense_range(config.maximum_planar_correction_px_, 0.F, 2.F);
}

}  // namespace

DenseBoardSearch::DenseBoardSearch(DenseBoardConfig config) : config_(config) {
    if (!in_dense_range(config.minimum_island_contrast_, 1, 255) ||
        !in_dense_range(config.minimum_tile_contrast_, 1, 255) || config.minimum_candidates_ == 0 ||
        !valid_dense_decode(config) || !valid_dense_geometry(config))
        throw std::invalid_argument("Invalid dense AprilTag board settings");
    components_.minimum_quad_side_samples_ = 5;
    components_.maximum_quad_side_samples_ = config.maximum_component_side_px_;
    components_.maximum_aspect_ratio_ = 10;
    components_.minimum_fill_ratio_ = .28;
    components_.maximum_fill_ratio_ = 1;
    components_.minimum_quad_hull_ratio_ = .5;
}

namespace {

void make_dense_threshold(cv::Mat& low, const cv::Mat& high, const cv::Mat& tiles,
                          int minimum_contrast) {
    for (int y = 0; y < low.rows; ++y) {
        auto* levels = low.ptr<std::uint8_t>(y);
        const auto* upper = high.ptr<std::uint8_t>(y);
        const auto* enabled = tiles.ptr<std::uint8_t>(y / 4);
        for (int x = 0; x < low.cols; ++x) {
            const int lo = levels[x], hi = upper[x];
            levels[x] = enabled[x / 4] && hi - lo > minimum_contrast ? (lo + hi + 1) / 2 : 0;
        }
    }
}

cv::Mat expanded_dense_mask(const cv::Mat& gray, const cv::Mat& thresholds, cv::Mat& storage) {
    // Expand by exactly four before cropping the final partial cells.
    cv::resize(thresholds, storage, {}, 4, 4, cv::INTER_NEAREST);
    auto native = storage(cv::Rect({}, gray.size()));
    cv::compare(gray, native, native, cv::CMP_LT);
    return native;
}

int isolated_contrast(int center, int left, int right) {
    return std::max(std::min(left, right) - center, center - std::max(left, right));
}

void mark_print_tiles(const cv::Mat& guide, cv::Mat& tiles, int minimum_contrast) {
    tiles.create((guide.rows + 3) / 4, (guide.cols + 3) / 4, CV_8U);
    tiles.setTo(0);
    // A two-sided change identifies ink or paper on the sheet.
    for (int y = 2; y < guide.rows - 2; y += 2) {
        const auto* row = guide.ptr<std::uint8_t>(y);
        const auto* up = guide.ptr<std::uint8_t>(y - 2);
        const auto* down = guide.ptr<std::uint8_t>(y + 2);
        auto* keep = tiles.ptr<std::uint8_t>(y / 4);
        int x = 2;
#if CV_SIMD128
        if (x < guide.cols - 2) {
            const int across = isolated_contrast(row[x], row[x - 2], row[x + 2]);
            const int along = isolated_contrast(row[x], up[x], down[x]);
            keep[0] |= std::max(across, along) > minimum_contrast ? 255 : 0;
            x += 2;
        }
        const auto threshold = cv::v_setall_u8(static_cast<std::uint8_t>(minimum_contrast));
        // The deinterleave also reads the odd pixel after the last right neighbor.
        for (; x + 34 <= guide.cols; x += 32) {
            const auto even = [](const std::uint8_t* source) {
                cv::v_uint8x16 pixels, unused;
                cv::v_load_deinterleave(source, pixels, unused);
                return pixels;
            };
            const auto center = even(row + x);
            const auto compare = [&](auto a, auto b) {
                const auto dark = cv::v_sub(cv::v_min(a, b), center);
                const auto light = cv::v_sub(center, cv::v_max(a, b));
                return cv::v_lt(threshold, cv::v_max(dark, light));
            };
            const auto across = compare(even(row + x - 2), even(row + x + 2));
            const auto along = compare(even(up + x), even(down + x));
            std::uint8_t selected[16];
            cv::v_store(selected, cv::v_or(across, along));
            for (int cell = 0; cell < 8; ++cell)
                keep[x / 4 + cell] |= selected[2 * cell] | selected[2 * cell + 1];
        }
#endif
        for (; x < guide.cols - 2; x += 2) {
            const int across = isolated_contrast(row[x], row[x - 2], row[x + 2]);
            const int along = isolated_contrast(row[x], up[x], down[x]);
            if (std::max(across, along) > minimum_contrast)
                keep[x / 4] = 255;
        }
    }
}

#if CV_SIMD128
class DenseThresholdWord {
public:
    std::uint64_t operator()(const std::uint8_t* pixels, const std::uint8_t* levels) const {
        const auto midpoints = cv::v_load(levels);
        // Two interleaves broadcast each midpoint to its four native columns.
        cv::v_uint8x16 lo, hi;
        cv::v_zip(midpoints, midpoints, lo, hi);
        cv::v_uint16x8 a, b, c, d;
        const auto left = cv::v_reinterpret_as_u16(lo), right = cv::v_reinterpret_as_u16(hi);
        cv::v_zip(left, left, a, b);
        cv::v_zip(right, right, c, d);
        const auto first = below(pixels, a), second = below(pixels + 16, b);
        const auto third = below(pixels + 32, c), fourth = below(pixels + 48, d);
#if defined(__aarch64__) && defined(__AARCH64EL__)
        return this->bits_.pack(first.val, second.val, third.val, fourth.val);
#else
        return std::uint64_t(cv::v_signmask(first)) |
               (std::uint64_t(cv::v_signmask(second)) << 16) |
               (std::uint64_t(cv::v_signmask(third)) << 32) |
               (std::uint64_t(cv::v_signmask(fourth)) << 48);
#endif
    }

private:
    static cv::v_uint8x16 below(const std::uint8_t* pixels, cv::v_uint16x8 levels) {
        return cv::v_lt(cv::v_load(pixels), cv::v_reinterpret_as_u8(levels));
    }

#if defined(__aarch64__) && defined(__AARCH64EL__)
    cpu::detail::GrayComparisonBits bits_;
#endif
};
#endif

}  // namespace

void dense_midrange_mask(const cv::Mat& gray, cv::Mat& low, const cv::Mat& high,
                         const cv::Mat& tiles, int minimum_contrast, cv::Mat& mask) {
    make_dense_threshold(low, high, tiles, minimum_contrast);
    cv::Mat storage;
    expanded_dense_mask(gray, low, storage).copyTo(mask);
}

void pack_dense_mask(const cv::Mat& gray, const cv::Mat& thresholds,
                     std::vector<std::uint64_t>& packed) {
    const int words = (gray.cols + 63) / 64;
    packed.resize(static_cast<std::size_t>(words) * gray.rows);
#if CV_SIMD128
    const int full_words = gray.cols / 64;
    const DenseThresholdWord pack;
#endif
    for (int y = 0; y < gray.rows; ++y) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* levels = thresholds.ptr<std::uint8_t>(y / 4);
        auto* bits = packed.data() + static_cast<std::size_t>(y) * words;
        int j = 0;
#if CV_SIMD128
        for (; j < full_words; ++j)
            bits[j] = pack(row + 64 * j, levels + 16 * j);
#endif
        for (; j < words; ++j) {
            const int start = 64 * j;
            const int width = std::min(64, gray.cols - start);
            const auto* tail = levels + start / 4;
            std::uint64_t word = 0;
            for (int x = 0; x < width; ++x)
                word |= std::uint64_t(row[start + x] < tail[x / 4]) << x;
            bits[j] = word;
        }
    }
}

void DenseBoardSearch::make_mask(const cv::Mat& gray) {
    const cv::Size size((gray.cols + 3) / 4, (gray.rows + 3) / 4);
    if (gray.cols % 4 == 0 && gray.rows % 4 == 0)
        square_tag::sample_motion_plane(gray, {}, this->sampled_);
    else
        cv::resize(gray, this->sampled_, size, 0, 0, cv::INTER_NEAREST);
    const auto window = cv::getStructuringElement(cv::MORPH_RECT, {9, 9});
    cv::dilate(this->sampled_, this->high_, window);
    cv::erode(this->sampled_, this->low_, window);
    mark_print_tiles(this->sampled_, this->tiles_, this->config_.minimum_island_contrast_);
    cv::dilate(this->tiles_, this->tiles_, window);
    make_dense_threshold(this->low_, this->high_, this->tiles_,
                         this->config_.minimum_tile_contrast_);
    pack_dense_mask(gray, this->low_, this->packed_mask_);
}

namespace {
struct SoftSamples {
    std::array<std::array<float, 10>, 10> values_;
    float white_ = 0, black_ = 0;

    float sample(const cv::Mat& gray, const Projection& p, int x, int y) {
        return this->values_[y][x] = p.sample(gray, (x - .5F) / 8, (y - .5F) / 8);
    }

    bool read_pair(const cv::Mat& gray, const Projection& p, cv::Point outer, cv::Point inner,
                   int& missed, int allowed_misses) {
        const float outside = this->sample(gray, p, outer.x, outer.y);
        if (outside < 0)
            return false;
        const float inside = this->sample(gray, p, inner.x, inner.y);
        if (inside < 0)
            return false;
        missed += outside - inside < 9;
        this->white_ += outside;
        this->black_ += inside;
        return missed <= allowed_misses;
    }

    bool read_ring(const cv::Mat& gray, const Projection& p, const DenseBoardConfig& config) {
        const int allowed_misses = 32 - std::max(24, config.minimum_ring_matches_);
        int missed = 0;
        const auto ring_pair = [&](int outer_x, int outer_y, int inner_x, int inner_y) {
            return this->read_pair(gray, p, {outer_x, outer_y}, {inner_x, inner_y}, missed,
                                   allowed_misses);
        };
        for (int j = 1; j <= 8; ++j) {
            if (!ring_pair(j, 0, j, 1) || !ring_pair(j, 9, j, 8) || !ring_pair(0, j, 1, j) ||
                !ring_pair(9, j, 8, j))
                return false;
        }
        this->white_ /= 32;
        this->black_ /= 32;
        if (this->white_ - this->black_ < std::max(20.F, config.minimum_decode_contrast_))
            return false;
        return true;
    }

    bool read(const cv::Mat& gray, const Quad& quad, const DenseBoardConfig& config) {
        Projection p;
        if (!project(quad, p) || !this->read_ring(gray, p, config))
            return false;
        // The four unused outer corners still belong to the required sampling footprint.
        for (int y : {0, 9})
            for (int x : {0, 9})
                if (this->sample(gray, p, x, y) < 0)
                    return false;
        for (int y = 2; y < 8; ++y)
            for (int x = 2; x < 8; ++x)
                if (this->sample(gray, p, x, y) < 0)
                    return false;
        return true;
    }
};

std::array<MarkerCode, 4> soft_codes(const SoftSamples& input) {
    const auto& samples = input.values_;
    const float black = input.black_, white = input.white_;
    // Correct sensor blur in cell coordinates.
    std::array<MarkerCode, 4> codes{};
    const float thresholds[]{black + .46F * (white - black), black + .34F * (white - black)};
    for (int y = 2; y < 8; ++y) {
        for (int x = 2; x < 8; ++x) {
            const float v = samples[y][x];
            const float lap = 4 * v - samples[y - 1][x] - samples[y + 1][x] - samples[y][x - 1] -
                              samples[y][x + 1];
            const float a = v + .15F * lap, b = v + .40F * lap;
            const int bit = (y - 2) * 6 + x - 2;
            codes[0] |= MarkerCode(a > thresholds[0]) << bit;
            codes[1] |= MarkerCode(a > thresholds[1]) << bit;
            codes[2] |= MarkerCode(b > thresholds[0]) << bit;
            codes[3] |= MarkerCode(b > thresholds[1]) << bit;
        }
    }
    return codes;
}

Decode match_soft_codes(const std::array<MarkerCode, 4>& codes, int corrected) {
    Decode best;
    for (auto at = codes.begin(); at != codes.end(); ++at) {
        if (std::find(codes.begin(), at, *at) != at)
            continue;
        const auto [word, distance] = CodeIndex::match(*at, corrected);
        if (word < 0)
            continue;
        if (best.id >= 0 && word != 4 * best.id + best.rotation)
            return {};
        if (distance < best.distance)
            best = {word / 4, word % 4, distance, true};
    }
    return best;
}

}  // namespace

Decode DenseBoardSearch::read_soft(const cv::Mat& gray, const Quad& quad) const {
    SoftSamples samples;
    if (!samples.read(gray, quad, this->config_))
        return {};
    return match_soft_codes(soft_codes(samples), this->config_.maximum_corrected_bits_);
}

Decode DenseBoardSearch::read_word(const cv::Mat& gray, const Quad& quad) const {
    const auto match =
            decode(gray, quad, this->config_.minimum_ring_matches_,
                   this->config_.minimum_decode_contrast_, this->config_.maximum_corrected_bits_);
    return match.id >= 0 ? match : this->read_soft(gray, quad);
}

namespace {
std::pair<float, float> side_range(const Quad& quad) {
    float shortest = std::numeric_limits<float>::max(), longest = 0;
    for (int j = 0; j < 4; ++j) {
        const float side = length(quad[(j + 1) % 4] - quad[j]);
        shortest = std::min(shortest, side);
        longest = std::max(longest, side);
    }
    return {shortest, longest};
}

bool same_word(const Decode& a, const Decode& b) {
    return a.id == b.id && a.rotation == b.rotation;
}
}  // namespace

Decode DenseBoardSearch::read_candidate(const cv::Mat& gray, Quad& quad, float side) const {
    if (!refine_quad(gray, quad, true)) {
        const auto mid = center(quad);
        for (auto& point : quad)
            point = mid + (point - mid) * (1.F + 1.F / side);
    }
    const auto match = this->read_word(gray, quad);
    const bool have_word = match.id >= 0;
    if (have_word ? this->config_.independent_rim_fit_ : side >= 100)
        return match;

    auto fitted = quad;
    if (!fit_outer_border(gray, fitted))
        return match;

    const auto checked = have_word ? this->read_word(gray, fitted) : this->read_soft(gray, fitted);
    if (checked.id < 0 || (have_word && !same_word(checked, match)))
        return match;
    quad = fitted;
    return checked;
}

bool DenseBoardSearch::verify_refitted(const cv::Mat& gray, Quad quad, int id, int matches,
                                       float contrast, int corrected) {
    return fit_outer_border(gray, quad) &&
           verify_payload(gray, quad, id, matches, contrast, corrected).has_value();
}
void DenseBoardSearch::refine_curved_board(const cv::Mat& gray) {
    EdgeCurvatureEvidence evidence;
    const auto stride =
            std::max<std::size_t>(1, independently_decoded_.size() / config_.curvature_probe_tags_);
    for (std::size_t i = 0; i < independently_decoded_.size(); i += stride) {
        auto quad = independently_decoded_[i].corners_px_;
        fit_outer_border<true>(gray, quad, &evidence);
    }
    if (evidence.coherent(config_.minimum_normalized_bow_, config_.minimum_curvature_r_squared_)) {
        detections_ = independently_decoded_;
        for (auto& tag : detections_)
            fit_outer_border<true>(gray, tag.corners_px_);
    }
}

void DenseBoardSearch::refine_board(const cv::Mat& gray) {
    independently_decoded_ = detections_;
    refine_planar_tag_shapes(detections_, config_.minimum_planar_tags_,
                             config_.maximum_planar_correction_px_);
    const bool regular = refine_regular_tag_centers(detections_, config_.minimum_planar_tags_,
                                                    config_.maximum_lattice_center_shift_px_);
    if (!regular && this->config_.curvature_probe_tags_ > 0)
        this->refine_curved_board(gray);
    // Neighbour agreement can still move a sampling point across an ambiguous cell.
    // Keep the independent measurement unless the adjusted canonical grid reads identically.
    for (std::size_t i = 0; i < detections_.size(); ++i) {
        auto& tag = detections_[i];
        const auto& original = independently_decoded_[i];
        if (tag.corners_px_ == original.corners_px_)
            continue;
        const auto verified = this->read_word(gray, tag.corners_px_);
        if (verified.id == tag.id_ && verified.rotation == 0)
            tag.corrected_bits_ = verified.distance;
        else
            tag = original;
    }
}

std::size_t DenseBoardSearch::read_polygons(const cv::Mat& gray, bool verify_seeds,
                                            std::size_t ordinary, const std::vector<Quad>* known) {
    std::size_t skipped = 0;
    for (std::size_t i = 0; i < this->polygons_.size(); ++i) {
        const auto& polygon = this->polygons_[i];
        const float area = static_cast<float>(cv::contourArea(polygon));
        Quad quad;
        float shortest;
        if (!this->candidate_geometry(gray, polygon, area, verify_seeds || i >= ordinary, quad,
                                      shortest))
            continue;
        if (known && std::any_of(known->begin(), known->end(), [&](const Quad& seed) {
                return close_quad(quad, seed, .12F * shortest, .20F * shortest, false);
            })) {
            ++skipped;
            continue;
        }
        this->append_candidate(gray, quad, std::sqrt(area));
    }
    return skipped;
}

bool DenseBoardSearch::candidate_geometry(const cv::Mat& gray,
                                          const std::vector<cv::Point>& polygon, float area,
                                          bool require_rim, Quad& quad, float& shortest) const {
    if (area < 38)
        return false;
    std::copy_n(polygon.begin(), quad.size(), quad.begin());
    if (cross(quad[1] - quad[0], quad[2] - quad[1]) < 0)
        std::swap(quad[1], quad[3]);
    const auto sides = side_range(quad);
    shortest = sides.first;
    const auto longest = sides.second;
    return shortest >= 4.8F && longest <= this->config_.maximum_component_side_px_ &&
           shortest * 12 >= longest && (!require_rim || has_candidate_rim(gray, quad));
}

void DenseBoardSearch::append_candidate(const cv::Mat& gray, Quad quad, float side) {
    const auto match = this->read_candidate(gray, quad, side);
    if (match.id < 0)
        return;
    const auto mid = center(quad);
    if (std::any_of(this->detections_.begin(), this->detections_.end(), [&](const auto& tag) {
            return length(center(tag.corners_px_) - mid) < .36F * side;
        }))
        return;
    this->detections_.push_back(ordered_detection(quad, match));
}

std::size_t DenseBoardSearch::extract_polygons(const cv::Mat& gray) {
    make_mask(gray);
    this->search_.extract_packed(gray.size(), this->packed_mask_, this->components_,
                                 this->polygons_, &this->supplemental_);
    const std::size_t ordinary = polygons_.size();
    for (auto& quad : supplemental_.polygons_)
        polygons_.push_back(std::move(quad));
    return ordinary;
}

const std::vector<Detection>& DenseBoardSearch::detect(const cv::Mat& gray, bool verify_seeds,
                                                       int minimum_box_area_px2,
                                                       const std::vector<Quad>* known) {
    validate_image(gray);
    detections_.clear();
    if (std::min(gray.cols, gray.rows) < 8)
        return detections_;
    this->supplemental_.minimum_box_area_samples_ = minimum_box_area_px2;
    const auto ordinary = this->extract_polygons(gray);
    if (polygons_.size() < config_.minimum_candidates_)
        return detections_;
    const auto skipped = this->read_polygons(gray, verify_seeds, ordinary, known);
    // Planar refinement uses all independent observations, including current seed duplicates.
    if (config_.independent_rim_fit_)
        return detections_;
    if (skipped && detections_.size() + skipped >= config_.minimum_planar_tags_) {
        detections_.clear();
        this->read_polygons(gray, verify_seeds, ordinary, nullptr);
    }
    if (detections_.size() < config_.minimum_planar_tags_ ||
        (config_.maximum_planar_correction_px_ == 0 &&
         config_.maximum_lattice_center_shift_px_ == 0))
        return detections_;
    this->refine_board(gray);
    return detections_;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
