// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/imgproc.hpp>
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "cpu_stationary_field_options.hpp"
#include "geometry.hpp"
#include "guide_average.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail::edge_geometry {
namespace family = apriltag_small_cpu;
using family::detail::Quad;

/// Convert an eight-pixel-aligned native region to the stationary guide grid.
/// @param native Native-pixel rectangle.
/// @return Rectangle in eight-pixel cells.
/// Ownership: value in and out. Synchronization: synchronous.
/// Example input: (16,8,32,24). Example output: (2,1,4,3).
inline cv::Rect guide_box(cv::Rect native) {
    return {native.x / 8, native.y / 8, native.width / 8, native.height / 8};
}

/// Test whether a local contour and its native crop meet the same physical image edge.
/// @param region Native crop.
/// @param frame Native image size.
/// @param box Contour bounds within the guide crop.
/// @param plane Local guide size.
/// @return True if at least one edge coincides in both coordinate systems.
/// Ownership: value arguments. Synchronization: synchronous.
/// Example input: both bounds start at x=0. Example output: true.
inline bool touches_frame(cv::Rect region, cv::Size frame, cv::Rect box, cv::Size plane) {
    return (region.x == 0 && box.x == 0) || (region.y == 0 && box.y == 0) ||
           (region.br().x == frame.width && box.br().x == plane.width) ||
           (region.br().y == frame.height && box.br().y == plane.height);
}

// Two separated ink runs across the physical frame edge reveal exposed payload.
inline bool crosses_ink(const cv::Mat& gray, const cv::Mat& background, cv::Point start,
                        cv::Point step, int length, const CpuStationaryNoiseOptions& options) {
    int dark_run = 0, light_gap = 0;
    bool previous_run = false;
    for (int offset = 1; offset + 1 < length; ++offset) {
        const auto pixel = start + offset * step;
        const int native = (gray.at<uchar>(pixel - step) + gray.at<uchar>(pixel) +
                            gray.at<uchar>(pixel + step) + 1) /
                           3;
        const int original = background.at<uchar>(pixel.y / 8, pixel.x / 8);
        if (original - native >= options.edge_darkening_levels_) {
            if (!dark_run && light_gap < 2)
                previous_run = false;
            if (++dark_run >= options.edge_minimum_run_px_ && previous_run)
                return true;
            light_gap = 0;
        } else {
            previous_run |= dark_run >= options.edge_minimum_run_px_;
            dark_run = 0;
            ++light_gap;
        }
    }
    return false;
}

// A separate enclosed dark contour beside a clipped print may be a new, complete tag.
inline bool ink_stays_inside_clipped_hull(const cv::Mat& gray, const cv::Mat& background,
                                          cv::Rect region,
                                          const CpuStationaryNoiseOptions& options) {
    cv::Mat current, surround, residual;
    family::detail::average_gray4x4(gray(region), current);
    cv::resize(background(guide_box(region)), surround, current.size(), 0, 0, cv::INTER_LINEAR);
    cv::subtract(surround, current, residual);
    double peak = 0;
    cv::minMaxLoc(residual, nullptr, &peak);
    cv::threshold(residual, residual, std::max(options.edge_darkening_levels_ * .5, .4 * peak), 255,
                  cv::THRESH_BINARY);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(residual, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<std::vector<cv::Point>> boundary_hulls;
    for (const auto& path : contours) {
        if (path.size() >= 3 &&
            touches_frame(region, gray.size(), cv::boundingRect(path), current.size())) {
            auto& hull = boundary_hulls.emplace_back();
            cv::convexHull(path, hull);
        }
    }
    if (boundary_hulls.empty())
        return false;
    for (const auto& path : contours) {
        const bool enclosed =
                std::any_of(boundary_hulls.begin(), boundary_hulls.end(), [&](const auto& hull) {
                    return std::all_of(path.begin(), path.end(), [&](const auto point) {
                        return cv::pointPolygonTest(hull, point, false) >= 0;
                    });
                });
        if (!enclosed)
            return false;
    }
    return true;
}

inline bool is_truncated(const cv::Mat& gray, const cv::Mat& background, const cv::Mat& changed,
                         cv::Rect region, const CpuStationaryNoiseOptions& options) {
    if (region.x && region.y && region.br().x != gray.cols && region.br().y != gray.rows)
        return false;
    const auto mask = changed(guide_box(region));
    const auto bounds = cv::boundingRect(mask);
    if (bounds.empty() || bounds.area() > options.maximum_edge_area_cells_)
        return false;
    const auto left = region.tl();
    const auto right = region.br() - cv::Point(1, 1);
    bool crossing = false;
    if (bounds.width <= bounds.height) {
        crossing =
                (left.x == 0 && bounds.x == 0 && cv::countNonZero(mask.col(0)) >= 2 &&
                 crosses_ink(gray, background, left, {0, 1}, region.height, options)) ||
                (right.x == gray.cols - 1 && bounds.br().x == mask.cols &&
                 cv::countNonZero(mask.col(mask.cols - 1)) >= 2 &&
                 crosses_ink(gray, background, {right.x, left.y}, {0, 1}, region.height, options));
    }
    if (!crossing && bounds.height <= bounds.width) {
        crossing =
                (left.y == 0 && bounds.y == 0 && cv::countNonZero(mask.row(0)) >= 2 &&
                 crosses_ink(gray, background, left, {1, 0}, region.width, options)) ||
                (right.y == gray.rows - 1 && bounds.br().y == mask.rows &&
                 cv::countNonZero(mask.row(mask.rows - 1)) >= 2 &&
                 crosses_ink(gray, background, {left.x, right.y}, {1, 0}, region.width, options));
    }
    return crossing && ink_stays_inside_clipped_hull(gray, background, region, options);
}

/// Read the expected color of a cell in the oriented 36h11 marker.
/// @param word Six-by-six payload bits.
/// @param x Cell column.
/// @param y Cell row.
/// @return True for a white payload cell. The outer rail is black.
/// Ownership: value arguments. Synchronization: synchronous.
/// Example input: x=0, y=3. Example output: false.
inline bool white_cell(aruco3cuda::MarkerCode word, int x, int y) {
    return x > 0 && x < 7 && y > 0 && y < 7 && ((word >> (6 * (y - 1) + x - 1)) & 1);
}

inline float word_contrast(const cv::Mat& image, const Quad& corners, aruco3cuda::MarkerCode word,
                           bool verify_word) {
    family::detail::Projection projection;
    if (!family::detail::project(corners, projection))
        return -1;
    std::array<float, 64> luma{};
    float ink = 0, paper = 0;
    int whites = 0;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            const float level = projection.sample(image, (x + .5F) / 8, (y + .5F) / 8);
            if (level < 0)
                return -1;
            luma[8 * y + x] = level;
            if (white_cell(word, x, y)) {
                paper += level;
                ++whites;
            } else {
                ink += level;
            }
        }
    if (!whites)
        return -1;
    paper /= whites;
    ink /= (64 - whites);
    if (verify_word) {
        const float middle = .5F * (ink + paper);
        int rail_errors = 0, payload_errors = 0;
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) {
                if ((luma[8 * y + x] > middle) == white_cell(word, x, y))
                    continue;
                if (x == 0 || y == 0 || x == 7 || y == 7)
                    ++rail_errors;
                else
                    ++payload_errors;
            }
        if (rail_errors > 4 || payload_errors > 3)
            return -1;
    }
    return paper - ink;
}

// Recover weak interior ink when the boundary is active. The old word supplies a seed.
// Both the denoised current frame and current-minus-background must support the oriented word.
inline std::optional<family::Detection> recover_known(const cv::Mat& gray, const cv::Mat& residual,
                                                      family::Detection previous, int contrast) {
    const auto& dictionary = aruco3cuda::generated::kDictApriltag36h11Table;
    if (previous.id_ < 0 || previous.id_ >= dictionary.code_count_)
        return {};
    const auto word = dictionary.codes_[4 * previous.id_];
    const auto original = previous.corners_px_;
    float best = 0;
    const auto try_seed = [&](const Quad& trial) {
        const auto score = word_contrast(residual, trial, word, false);
        if (score > best) {
            best = score;
            previous.corners_px_ = trial;
        }
    };
    for (int y = -4; y <= 4; y += 2)
        for (int x = -4; x <= 4; x += 2) {
            auto trial = original;
            for (auto& point : trial)
                point += cv::Point2f(x, y);
            try_seed(trial);
        }
    if (best < 2 * contrast)
        return {};
    for (float step : {1.5F, .75F})
        for (int corner = 0; corner < 4; ++corner) {
            const auto seed = previous.corners_px_;
            for (auto delta :
                 std::array<cv::Point2f, 4>{{{step, 0}, {-step, 0}, {0, step}, {0, -step}}}) {
                auto trial = seed;
                trial[corner] += delta;
                try_seed(trial);
            }
        }
    if (word_contrast(residual, previous.corners_px_, word, true) < 3 * contrast ||
        word_contrast(gray, previous.corners_px_, word, true) < contrast)
        return {};
    return previous;
}

inline std::optional<Quad> contour_seed(const std::vector<cv::Point>& path, cv::Rect region,
                                        cv::Size frame, const CpuStationaryNoiseOptions& options) {
    const auto bounds = cv::boundingRect(path);
    if (bounds.width < options.edge_minimum_print_side_px_ ||
        bounds.height < options.edge_minimum_print_side_px_ ||
        touches_frame(region, frame, bounds, region.size()))
        return {};
    std::vector<cv::Point> hull, polygon;
    cv::convexHull(path, hull);
    cv::approxPolyDP(hull, polygon, .05 * cv::arcLength(hull, true), true);
    if (polygon.size() != 4 ||
        cv::contourArea(polygon) <
                .8 * options.edge_minimum_print_side_px_ * options.edge_minimum_print_side_px_)
        return {};
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    Quad corners;
    std::copy(polygon.begin(), polygon.end(), corners.begin());
    return corners;
}

template <typename Verify>
inline std::optional<family::Detection> read_seed(const cv::Mat& gray, const cv::Mat& filtered,
                                                  const Quad& seed, int contrast, Verify verify) {
    const auto center = .25F * (seed[0] + seed[1] + seed[2] + seed[3]);
    for (float scale : {1.F, 1.06F, 1.12F, .95F}) {
        auto corners = seed;
        for (auto& pt : corners)
            pt = center + scale * (pt - center);
        family::detail::refine_quad(filtered, corners, false);
        const auto code = family::detail::decode<true>(gray, corners, 26, contrast, 2);
        if (code.id < 0)
            continue;
        std::rotate(corners.begin(), corners.begin() + (4 - code.rotation) % 4, corners.end());
        family::Detection tag{code.id, corners, code.distance};
        if (verify(tag))
            return tag;
    }
    return {};
}

template <typename Verify>
inline bool find_dark_prints(const cv::Mat& gray, const cv::Mat& filtered,
                             const cv::Mat& background, cv::Size frame, cv::Rect region,
                             int contrast, const CpuStationaryNoiseOptions& options, Verify verify,
                             std::vector<family::Detection>& edges) {
    cv::Mat resized, dark, mask;
    cv::resize(background(guide_box(region)), resized, region.size(), 0, 0, cv::INTER_LINEAR);
    cv::subtract(resized, filtered, dark);
    double peak = 0;
    cv::minMaxLoc(dark, nullptr, &peak);
    if (peak <= options.edge_darkening_levels_)
        return false;
    const auto previous = edges.size();
    for (double fraction : {.55, .38, .68}) {
        cv::threshold(dark, mask, std::max(options.edge_darkening_levels_ * .625, peak * fraction),
                      255, cv::THRESH_BINARY);
        std::vector<std::vector<cv::Point>> paths;
        cv::findContours(mask, paths, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& path : paths) {
            const auto corners = contour_seed(path, region, frame, options);
            if (!corners)
                continue;
            if (auto tag = read_seed(gray, filtered, *corners, contrast, verify)) {
                for (auto& pt : tag->corners_px_)
                    pt += cv::Point2f(region.tl());
                edges.push_back(*tag);
            }
        }
        if (edges.size() != previous)
            return true;
    }
    return false;
}

template <typename Verify>
inline std::optional<family::Detection> track_print(const cv::Mat& filtered, cv::Rect region,
                                                    cv::Point2f center,
                                                    const family::Detection& previous,
                                                    int maximum_side, Verify verify) {
    const auto& q = previous.corners_px_;
    const auto middle = .25F * (q[0] + q[1] + q[2] + q[3]);
    const auto side = family::detail::length(q[1] - q[0]);
    if (side < 12 || side > maximum_side ||
        family::detail::length(middle - cv::Point2f(region.tl()) - center) > 2 * side)
        return {};
    const auto previous_box = cv::boundingRect(q);
    const cv::Point2f previous_center(previous_box.x + .5F * previous_box.width,
                                      previous_box.y + .5F * previous_box.height);
    for (auto shift : std::array<cv::Point2f, 5>{{{0, 0}, {-2, 0}, {2, 0}, {0, -2}, {0, 2}}}) {
        auto tag = previous;
        for (auto& point : tag.corners_px_)
            point += center - previous_center + shift;
        family::detail::refine_quad(filtered, tag.corners_px_, false);
        if (verify(tag))
            return tag;
    }
    return {};
}
}  // namespace aruco3cuda::cpu::detail::edge_geometry
