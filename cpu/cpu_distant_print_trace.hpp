// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../apriltag/small_cpu/geometry.hpp"

#include <opencv2/imgproc.hpp>

namespace aruco3cuda::cpu::detail {
/// Trace dark components in native windows and refine their quadrilateral outlines.
/// Ownership: owns reusable contour and polygon storage.
/// Synchronization: calls the consumer synchronously on the host.
/// Example input: a closed dark square. Example output: its four source-image corners.
class DistantPrintTrace {
public:
    template <class Consume>
    /// Follow the dark components crossing the window's middle row.
    /// Ownership: the caller retains the image and callback.
    /// Synchronization: callbacks finish before the method returns.
    /// @param image Current Gray8 frame.
    /// @param window In-image rectangle to inspect.
    /// @param dark_threshold Largest luma value classified as dark.
    /// @param consume Callback receiving each refined quadrilateral in source coordinates.
    /// Example input: a blank window. Example output: no callbacks.
    void trace(const cv::Mat& image, cv::Rect window, int dark_threshold, Consume consume) {
        if (window.width > 72 || window.height > 72 || window.width < 6 || window.height < 6)
            return;
        const auto local = image(window);
        const int mid = window.height / 2;
        const auto* row = local.ptr<std::uint8_t>(mid);
        constexpr std::array<int, 8> dx = {1, 1, 0, -1, -1, -1, 0, 1},
                                     dy = {0, 1, 1, 1, 0, -1, -1, -1};
        std::array<cv::Rect, 24> traced;
        int count = 0;
        // Start on a white-to-black transition. Clockwise Moore-neighborhood
        // following only visits the outer boundary of the seeded dark component.
        for (int seed = 1; seed < window.width - 1; ++seed) {
            const cv::Point origin(seed, mid);
            if (row[seed] > dark_threshold || row[seed - 1] <= dark_threshold ||
                std::any_of(traced.begin(), traced.begin() + count,
                            [&](cv::Rect r) { return r.contains(origin); }))
                continue;
            auto p = origin, low = p, high = p;
            int back = 4, previous = -1;
            this->path_.clear();
            bool closed = false;
            for (int moves = 0; moves < 420; ++moves) {
                if (p.x == 0 || p.y == 0 || p.x == window.width - 1 || p.y == window.height - 1)
                    break;
                int shift = 0;
                for (; shift < 8; ++shift) {
                    const int k = (shift + back) & 7;
                    if (local.ptr<std::uint8_t>(p.y + dy[k])[p.x + dx[k]] <= dark_threshold)
                        break;
                }
                if (shift == 8)
                    break;
                const int direction = (shift + back) & 7;
                if (direction != previous)
                    this->path_.push_back(p);
                previous = direction;
                back = ((direction & ~1) + 6) & 7;
                p += cv::Point(dx[direction], dy[direction]);
                low.x = std::min(low.x, p.x);
                low.y = std::min(low.y, p.y);
                high.x = std::max(high.x, p.x);
                high.y = std::max(high.y, p.y);
                if (p == origin) {
                    closed = true;
                    break;
                }
            }
            const cv::Rect bounds(low, high + cv::Point(1, 1));
            if (!closed || bounds.width < 6 || bounds.height < 6 || this->path_.size() < 4)
                continue;
            if (count < static_cast<int>(traced.size()))
                traced[count++] = bounds;
            if (std::abs(bounds.x + bounds.width / 2 - window.width / 2) > 3 + bounds.width / 3 ||
                std::abs(bounds.y + bounds.height / 2 - mid) > 3 + bounds.height / 3)
                continue;
            cv::convexHull(this->path_, this->hull_);
            cv::approxPolyDP(this->hull_, this->polygon_, .035 * cv::arcLength(this->hull_, true),
                             true);
            if (this->polygon_.size() != 4)
                continue;
            if (cv::contourArea(this->polygon_, true) < 0)
                std::reverse(this->polygon_.begin(), this->polygon_.end());
            apriltag_small_cpu::detail::Quad quad;
            for (int k = 0; k < 4; ++k)
                quad[k] = cv::Point2f(this->polygon_[k] + window.tl());
            apriltag_small_cpu::detail::refine_quad(image, quad, false, 1);
            consume(quad);
        }
    }

private:
    std::vector<cv::Point> path_, hull_, polygon_;
};
}  // namespace aruco3cuda::cpu::detail
