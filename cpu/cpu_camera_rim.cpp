// SPDX-License-Identifier: Apache-2.0
#include "cpu_camera_rim.hpp"
#include <opencv2/imgproc.hpp>
#include "geometry.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace aruco3cuda::cpu::detail {
namespace {
namespace tag = apriltag_small_cpu::detail;
using tag::Quad;

// Use the positive normal gradient of the dark-to-light border. The weighted
// displacement at each sample retains subpixel evidence on defocused prints.
bool weighted_rim(const cv::Mat& gray, const Quad& seed, Quad& out, bool wide) {
    std::array<cv::Point2f, 4> origins, directions;
    const int radius = wide ? 5 : 2;
    for (int j = 0; j < 4; ++j) {
        auto start = seed[j], side = seed[(j + 1) % 4] - start;
        float length = tag::length(side);
        if (length < 8)
            return false;
        const cv::Point2f normal(side.y / length, -side.x / length);
        int count = 0;
        float sum_offset = 0, sum_position_offset = 0, sum_position = 0, sum_position_squared = 0;
        for (int i = 1; i <= 12; ++i) {
            const float t = i / 13.F;
            const auto p = start + t * side;
            std::array<float, 15> intensity{};
            for (int k = -radius - 1; k <= radius + 1; ++k)
                intensity[k + radius + 1] = tag::bilinear(gray, p + float(k) * normal);
            float w = 0, v = 0;
            for (int k = -radius; k <= radius; ++k) {
                float g = std::max(0.F, intensity[k + radius + 2] - intensity[k + radius]);
                g *= g;
                w += g;
                v += g * k;
            }
            if (w < 4)
                continue;
            const float offset = v / w;
            sum_offset += offset;
            sum_position_offset += t * offset;
            sum_position += t;
            sum_position_squared += t * t;
            ++count;
        }
        if (count < 6)
            return false;
        const float slope = (count * sum_position_offset - sum_position * sum_offset) /
                            (count * sum_position_squared - sum_position * sum_position);
        origins[j] = start + (sum_offset - slope * sum_position) / count * normal;
        directions[j] = side + slope * normal;
    }
    for (int j = 0; j < 4; ++j) {
        int i = (j + 3) % 4;
        const float denominator = tag::cross(directions[i], directions[j]);
        if (std::abs(denominator) < 1.F)
            return false;
        out[j] = origins[i] +
                 directions[i] * (tag::cross(origins[j] - origins[i], directions[j]) / denominator);
        if (tag::length(out[j] - seed[j]) > 12.F)
            return false;
    }
    return true;
}

// The small eigenvalue of the weighted scatter matrix is the squared
// perpendicular residual of a line. Prefix differences score any contour arc.
struct BoundaryMoments {
    double w = 0, x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    BoundaryMoments operator-(const BoundaryMoments& b) const {
        return {w - b.w, x - b.x, y - b.y, xx - b.xx, xy - b.xy, yy - b.yy};
    }
    double error() const {
        if (w <= 0)
            return 1e12;
        const double a = xx - x * x / w, b = xy - x * y / w, c = yy - y * y / w;
        return .5 * (a + c - std::sqrt((a - c) * (a - c) + 4 * b * b));
    }
};
constexpr int kInk = 1;
constexpr int kPaper = 2;
constexpr std::size_t kMaximumBoundarySamples = 8192;

cv::Mat classify_surround(const cv::Mat& crop) {
    // Tile extrema followed by a neighboring-tile range let a shaded paper
    // backing and the dark rim keep their identities across an illumination gradient.

    cv::Mat low, hi;
    static const cv::Mat support = cv::getStructuringElement(cv::MORPH_RECT, {12, 12});
    cv::erode(crop, low, support, {4, 4}, 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::dilate(crop, hi, support, {4, 4}, 1, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::Mat classes(crop.size(), CV_8U);
    for (int y = 0; y < crop.rows; ++y) {
        const auto source = crop.ptr<uchar>(y);
        const auto minimum = low.ptr<uchar>(y & ~3), maximum = hi.ptr<uchar>(y & ~3);
        auto output = classes.ptr<uchar>(y);
        for (int start = 0; start < crop.cols; start += 4) {
            const int cut = (maximum[start] + minimum[start]) / 2;
            const bool contrasted = maximum[start] - minimum[start] > 5;
            for (int x = start; x < std::min(start + 4, crop.cols); ++x)
                output[x] = contrasted ? (source[x] <= cut ? kInk : kPaper) : 0;
        }
    }
    return classes;
}

struct ComponentPair {
    int ink_ = 0, paper_ = 0;
    bool operator==(const ComponentPair& other) const {
        return this->ink_ == other.ink_ && this->paper_ == other.paper_;
    }
};

ComponentPair component_pair(cv::Mat& labels, const Quad& seed, cv::Point2f offset,
                             cv::Rect& ink_bounds) {
    std::array<cv::Rect, 128> ink_regions;
    // Only components reached by the side probes need labels. Odd labels are ink,
    // even labels are paper. Each color receives at most 80 probes.
    std::array<int, 2> next_label{3, 4};
    const auto label_at = [&](cv::Point pos, int color) {
        const int value = labels.at<uchar>(pos);
        if (value != color)
            return value >= 3 && value % 2 == color % 2 ? value : 0;
        const int id = next_label[color - 1];
        next_label[color - 1] += 2;
        cv::floodFill(labels, pos, cv::Scalar(id), color == kInk ? &ink_regions[id / 2] : nullptr,
                      {}, {}, color == kInk ? 4 : 8);
        return id;
    };
    std::vector<ComponentPair> pairs;
    std::vector<int> votes;
    // Votes on four sides identify the adjacent ink and surround components.
    for (int i = 0; i < 4; ++i) {
        auto a = seed[i] - offset, d = seed[(i + 1) % 4] - seed[i];
        auto n = cv::Point2f(d.y, -d.x) / tag::length(d);
        for (int j = 1; j <= 10; ++j) {
            auto p = a + d * (j / 11.F);
            for (float off : {1.5F, 3.F}) {
                const cv::Point inner = p - n * off, outer = p + n * off;
                const ComponentPair pair{label_at(inner, kInk), label_at(outer, kPaper)};
                if (!pair.ink_ || !pair.paper_)
                    continue;
                const auto match = std::find(pairs.begin(), pairs.end(), pair);
                if (match == pairs.end()) {
                    pairs.push_back(pair);
                    votes.push_back(1);
                } else {
                    ++votes[match - pairs.begin()];
                }
            }
        }
    }
    if (pairs.empty())
        return {};
    const auto winner = pairs[std::max_element(votes.begin(), votes.end()) - votes.begin()];
    ink_bounds = ink_regions[winner.ink_ / 2];
    return winner;
}

struct BoundaryPoint {
    cv::Point2f xy_;
    float angle_;
    double weight_;
};

std::vector<BoundaryPoint> shared_boundary(const cv::Mat& crop, const cv::Mat& labels,
                                           ComponentPair pair, cv::Point2f center,
                                           cv::Rect ink_bounds) {
    // Scan each horizontal and vertical pixel interface once. The selected ink
    // component is already bounded by the flood fill used to identify it.
    const cv::Rect interior(1, 1, crop.cols - 2, crop.rows - 2);
    const auto scan = (ink_bounds + cv::Size(1, 1) - cv::Point(1, 1)) & interior;
    std::vector<BoundaryPoint> points;
    points.reserve(4 * (scan.width + scan.height));
    const auto append = [&](int x, int y, cv::Point2f midpoint) {
        const auto row = crop.ptr<uchar>(y);
        const int gx = row[x + 1] - row[x - 1],
                  gy = crop.ptr<uchar>(y + 1)[x] - crop.ptr<uchar>(y - 1)[x];
        const auto delta = midpoint - center;
        const float scale = std::abs(delta.x) + std::abs(delta.y);
        // Angular order on the unit diamond is monotone within each half-plane.
        const float angle = scale ? std::copysign(1.F - delta.x / scale, delta.y) : 0.F;
        points.push_back(
                {midpoint, angle, std::sqrt(static_cast<double>(std::max(1, gx * gx + gy * gy)))});
    };
    for (int y = scan.y; y < scan.y + scan.height; ++y) {
        const auto* row = labels.ptr<uchar>(y);
        const auto* below = labels.ptr<uchar>(y + 1);
        for (int x = scan.x; x < scan.x + scan.width; ++x) {
            const int label = row[x];
            if (label != pair.ink_ && label != pair.paper_)
                continue;
            const int opposite = label == pair.ink_ ? pair.paper_ : pair.ink_;
            // An unpadded border ink pixel has no complete gradient stencil.
            if (row[x + 1] == opposite && (x + 2 < crop.cols || opposite != pair.ink_))
                append(x, y, {x + .5F, static_cast<float>(y)});
            if (below[x] == opposite && (y + 2 < crop.rows || opposite != pair.ink_))
                append(x, y, {static_cast<float>(x), y + .5F});
        }
        if (points.size() > kMaximumBoundarySamples)
            return {};
    }
    return points;
}

int nearest_sample(const std::vector<BoundaryPoint>& points, cv::Point2f corner) {
    const auto distance = [corner](const BoundaryPoint& point) {
        const auto delta = point.xy_ - corner;
        return delta.dot(delta);
    };
    const auto closest = std::min_element(
            points.begin(), points.end(),
            [&](const auto& a, const auto& b) { return distance(a) < distance(b); });
    return static_cast<int>(closest - points.begin());
}

bool boundary_quad(const cv::Mat& image, const Quad& seed, Quad& out) {
    const auto bounds = cv::boundingRect(seed);
    // Keep the threshold lattice aligned to the source even on a cropped frame.
    const int x = std::max(0, bounds.x - 24) & ~3, y = std::max(0, bounds.y - 24) & ~3;
    const cv::Rect roi(x, y, std::min(image.cols, bounds.br().x + 24) - x,
                       std::min(image.rows, bounds.br().y + 24) - y);
    const auto crop = image(roi);
    auto labels = classify_surround(crop);
    const cv::Point2f offset(roi.tl());
    cv::Rect ink_bounds;
    const auto pair = component_pair(labels, seed, offset, ink_bounds);
    if (!pair.ink_)
        return false;
    const auto center = (seed[0] + seed[1] + seed[2] + seed[3]) * .25F - offset;
    auto points = shared_boundary(crop, labels, pair, center, ink_bounds);
    if (points.size() < 24)
        return false;
    std::sort(points.begin(), points.end(),
              [](const auto& a, const auto& b) { return a.angle_ < b.angle_; });
    const int size = static_cast<int>(points.size());
    std::rotate(points.begin(), points.begin() + nearest_sample(points, seed[0] - offset),
                points.end());
    std::array<int, 4> centers{};
    for (int i = 1; i < 4; ++i)
        centers[i] = nearest_sample(points, seed[i] - offset);
    if (!(0 < centers[1] && centers[1] < centers[2] && centers[2] < centers[3]))
        return false;
    // Three circular copies let the first and fourth corners move across the
    // ordering seam. Alternate the four cuts while holding their neighbors fixed.
    std::vector<BoundaryMoments> prefix(3 * size + 1);
    for (int i = 0; i < size; ++i) {
        const auto& p = points[i];
        const auto px = static_cast<double>(p.xy_.x), py = static_cast<double>(p.xy_.y);
        const double w = p.weight_;
        auto v = prefix[i];
        v.w += w;
        v.x += w * px;
        v.y += w * py;
        v.xx += w * px * px;
        v.xy += w * px * py;
        v.yy += w * py * py;
        prefix[i + 1] = v;
    }
    for (int i = 0; i < 2 * size; ++i) {
        const auto m = prefix[i + 1], t = prefix[size];
        prefix[i + size + 1] = {t.w + m.w,   t.x + m.x,   t.y + m.y,
                                t.xx + m.xx, t.xy + m.xy, t.yy + m.yy};
    }
    std::array<int, 4> cuts;
    for (int i = 0; i < 4; ++i)
        cuts[i] = size + centers[i];
    const int radius = std::clamp(int(size * .065), 3, 55);
    std::array<int, 4> previous_left = {-1, -1, -1, -1}, previous_right = previous_left;
    for (int pass = 0; pass < 3; ++pass)
        for (int i = 0; i < 4; ++i) {
            int l = cuts[(i + 3) % 4] - (i == 0 ? size : 0),
                r = cuts[(i + 1) % 4] + (i == 3 ? size : 0);
            if (previous_left[i] == l && previous_right[i] == r)
                continue;
            previous_left[i] = l;
            previous_right[i] = r;
            double best = std::numeric_limits<double>::infinity();
            for (int k = std::max(l + 4, centers[i] + size - radius);
                 k <= std::min(r - 4, centers[i] + size + radius); ++k) {
                const double cost =
                        (prefix[k + 1] - prefix[l]).error() + (prefix[r + 1] - prefix[k]).error();
                if (cost < best) {
                    best = cost;
                    cuts[i] = k;
                }
            }
        }
    Quad origins, directions;
    for (int i = 0; i < 4; ++i) {
        auto v = prefix[cuts[(i + 1) % 4] + (i == 3 ? size : 0) + 1] - prefix[cuts[i]];
        if (v.w < 1)
            return false;
        const double a = v.xx - v.x * v.x / v.w, b = v.xy - v.x * v.y / v.w,
                     c = v.yy - v.y * v.y / v.w, theta = .5 * std::atan2(2 * b, a - c);
        directions[i] = {float(std::cos(theta)), float(std::sin(theta))};
        origins[i] = offset + cv::Point2f(v.x / v.w, v.y / v.w);
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 3) % 4;
        const auto den = tag::cross(directions[j], directions[i]);
        if (std::abs(den) < .1F)
            return false;
        out[i] = origins[j] +
                 directions[j] * (tag::cross(origins[i] - origins[j], directions[i]) / den);
        if (tag::length(out[i] - seed[i]) > .25F * std::max(bounds.width, bounds.height))
            return false;
    }
    return true;
}

float corner_shift(const Quad& first, const Quad& second) {
    float maximum = 0;
    for (std::size_t i = 0; i < first.size(); ++i)
        maximum = std::max(maximum, tag::length(first[i] - second[i]));
    return maximum;
}
}  // namespace
void refine_camera_rim(const cv::Mat& gray, int id, std::vector<cv::Point2f>& corners,
                       const CpuDistantPrintOptions& search) {
    if (!search.oblique_ || corners.size() != 4 || !cv::isContourConvex(corners))
        return;
    const auto& options = *search.oblique_;
    const auto accept = [&](const Quad& trial) {
        // The decoded corner order fixes rotation zero. A neighboring print,
        // or another orientation of the same ID, cannot update this observation.
        if (tag::verify_payload(gray, trial, id, search.minimum_ring_matches_,
                                static_cast<float>(search.minimum_decode_contrast_),
                                search.maximum_code_errors_))
            std::copy(trial.begin(), trial.end(), corners.begin());
    };
    Quad q, wide, narrow;
    std::copy_n(corners.begin(), 4, q.begin());
    auto bounds = cv::boundingRect(corners);
    if (bounds.x < 8 || bounds.y < 8 || bounds.br().x + 8 > gray.cols ||
        bounds.br().y + 8 > gray.rows ||
        std::max(bounds.width, bounds.height) > options.maximum_rim_side_px_)
        return;
    if (std::min(bounds.width, bounds.height) < options.minimum_rim_side_px_)
        return;
    if (!weighted_rim(gray, q, wide, true))
        return;
    const float shift = corner_shift(wide, q);
    if (shift <= options.minimum_rim_shift_px_)
        return;
    if (shift > options.boundary_shift_ratio_ * std::max(bounds.width, bounds.height)) {
        Quad alternate;
        if (boundary_quad(gray, q, alternate)) {
            // A larger correction comes from the shared ink/paper boundary.
            // A second gradient fit can pull it back toward the occluding edge.
            if (corner_shift(alternate, q) > 1.5F) {
                accept(alternate);
                return;
            }
            q = alternate;
        }
    }
    if (weighted_rim(gray, q, narrow, false))
        accept(narrow);
}
}  // namespace aruco3cuda::cpu::detail
