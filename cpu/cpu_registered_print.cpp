// SPDX-License-Identifier: Apache-2.0
#include "cpu_registered_print.hpp"
#include "grid_alignment.hpp"
#include "isolated_ink.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace {
namespace tag = apriltag_small_cpu::detail;

struct Line {
    cv::Point2d point;
    cv::Point2d direction;
};

bool measure_edge(const cv::Mat& gray, cv::Point2f a, cv::Point2f b, Line& edge) {
    const bool vertical = std::abs(b.y - a.y) > std::abs(b.x - a.x);
    const float start = vertical ? a.y : a.x, end = vertical ? b.y : b.x;
    const float span = std::abs(end - start);
    if (span < 50)
        return false;
    const float first_ordinate = vertical ? a.x : a.y;
    const float slope = ((vertical ? b.x : b.y) - first_ordinate) / (end - start);
    const int first = cvCeil(std::min(start, end) + .08F * span);
    const int last = cvFloor(std::max(start, end) - .08F * span);
    if (first < 0 || last >= (vertical ? gray.rows : gray.cols))
        return false;

    const double center = .5 * (first + last);
    double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
    int count = 0;
    for (int x = first; x <= last; ++x) {
        const float predicted = first_ordinate + (x - start) * slope;
        const int y = cvRound(predicted);
        if (y < 5 || y + 5 >= (vertical ? gray.cols : gray.rows))
            continue;
        const auto pixel = [&](int offset) {
            return vertical ? gray.ptr<uchar>(x)[y + offset] : gray.ptr<uchar>(y + offset)[x];
        };
        const double left = .5 * (pixel(-5) + pixel(-4));
        const double right = .5 * (pixel(4) + pixel(5));
        if (std::abs(right - left) < 28)
            continue;
        int integral = 0;
        for (int offset = -3; offset <= 3; ++offset)
            integral += pixel(offset);
        // The seven central pixels integrate the signed step between its two plateaus.
        const double crossing = y + (3.5 * (right + left) - integral) / (right - left);
        if (std::abs(crossing - static_cast<double>(predicted)) > 2.5)
            continue;
        const double dx = x - center;
        sum_x += dx;
        sum_y += crossing;
        sum_xx += dx * dx;
        sum_xy += dx * crossing;
        ++count;
    }
    if (count < (last - first) / 2 || count < 8)
        return false;
    const double fitted_slope = (sum_xy - sum_x * sum_y / count) / (sum_xx - sum_x * sum_x / count);
    const double level = (sum_y - fitted_slope * sum_x) / count;
    edge.point = vertical ? cv::Point2d(level, center) : cv::Point2d(center, level);
    edge.direction = vertical ? cv::Point2d(fitted_slope, 1) : cv::Point2d(1, fitted_slope);
    return true;
}

bool fit_print_edges(const cv::Mat& gray, apriltag_small_cpu::Detection& found) {
    auto next = found.corners_px_;
    std::array<Line, 4> edges;
    for (int i = 0; i < 4; ++i)
        if (!measure_edge(gray, next[i], next[(i + 1) % 4], edges[i]))
            return false;
    for (int i = 0; i < 4; ++i) {
        const Line& before = edges[(i + 3) % 4];
        const Line& after = edges[i];
        const double det = before.direction.cross(after.direction);
        if (std::abs(det) < .01)
            return false;
        const double distance = (after.point - before.point).cross(after.direction) / det;
        next[i] = cv::Point2f(before.point + before.direction * distance);
        if (cv::norm(next[i] - found.corners_px_[i]) > 4)
            return false;
    }
    if (!tag::verify_payload(gray, next, found.id_, 26, 10, 2))
        return false;
    found.corners_px_ = next;
    return true;
}
}  // namespace

void read_registered_prints(const cv::Mat& crop, CpuResult& result) {
    if (std::min(crop.cols, crop.rows) < 8)
        return;
    cv::Mat plane = crop, mask, sample;
    const int step = crop.total() > 15000 ? 2 : 1;
    if (step == 2)
        cv::resize(crop, plane, {}, .5, .5, cv::INTER_AREA);
    const cv::Rect center(plane.cols / 4, plane.rows / 4, (plane.cols + 1) / 2,
                          (plane.rows + 1) / 2);
    const double level =
            cv::threshold(plane(center), sample, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::threshold(plane, mask, level, 255, cv::THRESH_BINARY_INV);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> polygon;
    for (const auto& contour : contours) {
        tag::CandidateQuad candidate;
        if (!tag::sampled_quad(contour, 7, .035F, polygon, candidate))
            continue;
        ++result.candidate_count_;
        tag::Quad quad;
        for (int j = 0; j < 4; ++j)
            quad[j] = cv::Point2f(candidate.corners_[j]) * static_cast<float>(step) +
                      cv::Point2f(.5F * (step - 1), .5F * (step - 1));
        const auto match = tag::decode(crop, quad, 25, 10, 2);
        if (match.id < 0) {
            ++result.rejected_count_;
            continue;
        }
        apriltag_small_cpu::Detection found{match.id, {}, match.distance};
        for (int j = 0; j < 4; ++j)
            found.corners_px_[j] = quad[(j + 4 - match.rotation) % 4];
        if (fit_print_edges(crop, found))
            fit_print_edges(crop, found);
        else
            tag::align_decoded_grid(crop, found);
        result.ids_.push_back(found.id_);
        result.corners_.emplace_back(found.corners_px_.begin(), found.corners_px_.end());
    }
}
bool recover_registered_print(const cv::Mat& image, const std::vector<cv::Point2f>& previous,
                              CpuResult& result) {
    tag::Quad seed;
    std::copy_n(previous.begin(), 4, seed.begin());
    apriltag_small_cpu::Detection found;
    if (!tag::verify_stationary_print(image, seed, 12, {}, found)) {
        constexpr std::array<int, 3> offsets = {0, -2, 2};
        bool recovered = false;
        for (const int y : offsets) {
            for (const int x : offsets) {
                tag::Quad trial = seed;
                for (auto& corner : trial)
                    corner += cv::Point2f(x, y);
                const auto match = tag::decode(image, trial, 26, 12, 1);
                if (match.id < 0)
                    continue;
                std::rotate(trial.begin(), trial.begin() + (4 - match.rotation) % 4, trial.end());
                found = {match.id, trial, match.distance};
                if (tag::align_decoded_grid(image, found)) {
                    recovered = true;
                    break;
                }
            }
            if (recovered)
                break;
        }
        if (!recovered)
            return false;
    } else {
        tag::align_decoded_grid(image, found);
    }
    result.ids_.push_back(found.id_);
    result.corners_.emplace_back(found.corners_px_.begin(), found.corners_px_.end());
    return true;
}

void refine_registered_print(const cv::Mat& image, int id, std::vector<cv::Point2f>& corners) {
    apriltag_small_cpu::Detection found{id, {}, 2};
    std::copy_n(corners.begin(), 4, found.corners_px_.begin());
    if (fit_print_edges(image, found)) {
        fit_print_edges(image, found);
    } else if (!tag::try_fit_sharp_border(image, found.corners_px_) ||
               !tag::verify_payload(image, found.corners_px_, id, 26, 10, 2) ||
               !tag::align_decoded_grid(image, found)) {
        return;
    }
    std::copy_n(found.corners_px_.begin(), 4, corners.begin());
}
}  // namespace aruco3cuda::cpu::detail
