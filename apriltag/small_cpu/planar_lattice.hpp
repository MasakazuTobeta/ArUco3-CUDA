// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace planar_lattice {
using XY = cv::Point2d;

struct Marker {
    XY center;
    cv::Vec3d location;
    XY local, index, predicted;
    std::array<XY, 2> axes;
    double area_scale;
    bool included = true;
};

inline double median(std::vector<double>& values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

// Fit an image homography to the inferred integer lattice sites using normalized
// coordinates. Input membership is based on independently decoded marker positions.
inline bool fit_grid(std::vector<Marker>& markers, XY origin, XY span) {
    XY mean{}, extent{};
    for (const auto& m : markers)
        mean += m.index;
    mean *= 1. / markers.size();
    for (const auto& m : markers) {
        extent.x = std::max(extent.x, std::abs(m.index.x - mean.x));
        extent.y = std::max(extent.y, std::abs(m.index.y - mean.y));
    }
    if (std::min(extent.x, extent.y) < 1)
        return false;
    cv::Mat design(int(2 * markers.size()), 8, CV_64F), target(design.rows, 1, CV_64F);
    int rows = 0;
    for (const auto& m : markers) {
        if (!m.included)
            continue;
        const double x = (m.index.x - mean.x) / extent.x, y = (m.index.y - mean.y) / extent.y;
        const double u = m.location[1], v = m.location[2];
        const std::array<double, 8> xrow{x, y, 1, 0, 0, 0, -u * x, -u * y};
        const std::array<double, 8> yrow{0, 0, 0, x, y, 1, -v * x, -v * y};
        std::copy(xrow.begin(), xrow.end(), design.ptr<double>(rows));
        target.at<double>(rows++) = u;
        std::copy(yrow.begin(), yrow.end(), design.ptr<double>(rows));
        target.at<double>(rows++) = v;
    }
    cv::Vec<double, 8> c;
    if (rows < 8 || !cv::solve(design.rowRange(0, rows), target.rowRange(0, rows), c,
                               cv::DECOMP_NORMAL | cv::DECOMP_CHOLESKY))
        return false;
    for (auto& m : markers) {
        const double x = (m.index.x - mean.x) / extent.x, y = (m.index.y - mean.y) / extent.y;
        const double w = 1 + c[6] * x + c[7] * y;
        if (!(w > .02))
            return false;
        m.predicted = origin + XY(span.x * (c[0] * x + c[1] * y + c[2]) / w,
                                  span.y * (c[3] * x + c[4] * y + c[5]) / w);
    }
    return true;
}
// Keep each fit stage separate while sharing the current frame geometry.
class Refinement {
    using Shape = std::array<XY, 4>;
    std::vector<Detection>& tags_;
    std::size_t minimum_;
    double max_shift_;
    std::vector<Marker> markers_;
    XY origin_{}, span_{};
    cv::Vec3d area_plane_;
    std::vector<std::size_t> indices_;
    std::array<std::vector<double>, 4> axes_;
    bool initialize() {
        XY low(this->tags_[0].corners_px_[0]), high = low;
        for (std::size_t i = 0; i < this->tags_.size(); ++i) {
            const auto& q = this->tags_[i].corners_px_;
            const auto d = q[2] - q[0], e = q[3] - q[1];
            const float determinant = cross(d, e);
            if (!(std::abs(determinant) > 1))
                return false;
            auto& m = this->markers_[i];
            m.center = XY(q[0]) + XY(d) * (double(cross(q[1] - q[0], e)) / determinant);
            m.area_scale = std::cbrt(std::abs(determinant));
            this->origin_ += m.center;
            low.x = std::min(low.x, m.center.x);
            low.y = std::min(low.y, m.center.y);
            high.x = std::max(high.x, m.center.x);
            high.y = std::max(high.y, m.center.y);
        }
        this->span_ = high - low;
        if (this->span_.x < 1 || this->span_.y < 1)
            return false;
        this->origin_ *= 1. / this->markers_.size();
        for (auto& m : this->markers_)
            m.location = {1, (m.center.x - this->origin_.x) / this->span_.x,
                          (m.center.y - this->origin_.y) / this->span_.y};
        return true;
    }
    bool supported() const {
        const std::size_t count = std::count_if(this->markers_.begin(), this->markers_.end(),
                                                [](const Marker& m) { return m.included; });
        return count >= this->minimum_ && count * 4 >= this->markers_.size() * 3;
    }
    // On one plane the cube root of projected area is linear in image
    // coordinates (the homography's differential area is proportional to 1/w^3).
    bool fit_area() {
        cv::Matx33d normal = cv::Matx33d::zeros();
        cv::Vec3d right{};
        for (const auto& m : this->markers_)
            if (m.included) {
                normal += m.location * m.location.t();
                right += m.area_scale * m.location;
            }
        return cv::solve(normal, right, this->area_plane_, cv::DECOMP_CHOLESKY);
    }
    bool filter_area() {
        for (double tolerance : {.06, .022}) {
            if (!this->fit_area())
                return false;
            for (auto& m : this->markers_)
                m.included &= std::abs(m.location.dot(this->area_plane_) - m.area_scale) <=
                              tolerance * m.area_scale;
            if (!this->supported())
                return false;
        }
        return this->fit_area();
    }
    XY rectify(XY p) const {
        const XY d = p - this->origin_;
        const double w = this->area_plane_[0] + d.x / this->span_.x * this->area_plane_[1] +
                         d.y / this->span_.y * this->area_plane_[2];
        return d / std::max(1e-6, w);
    }
    Shape shape_of(std::size_t i) const {
        Shape shape;
        for (int j = 0; j < 4; ++j)
            shape[j] = this->rectify(this->tags_[i].corners_px_[j]);
        const auto center = .25 * (shape[0] + shape[1] + shape[2] + shape[3]);
        for (auto& p : shape)
            p -= center;
        return shape;
    }
    static std::array<XY, 2> shape_axes(const Shape& shape) {
        return {.5 * (shape[1] - shape[0] + shape[2] - shape[3]),
                .5 * (shape[2] - shape[1] + shape[3] - shape[0])};
    }
    static int best_rotation(const Shape& shape, const Shape& anchor) {
        double best = std::numeric_limits<double>::max();
        int rotation = 0;
        for (int r = 0; r < 4; ++r) {
            double sum = 0;
            for (int j = 0; j < 4; ++j) {
                const XY e = shape[(j + r) % 4] - anchor[j];
                sum += e.dot(e);
            }
            if (sum < best) {
                best = sum;
                rotation = r;
            }
        }
        return rotation;
    }
    void align_shapes() {
        for (std::size_t i = 0; i < this->markers_.size(); ++i)
            if (this->markers_[i].included)
                this->indices_.push_back(i);
        const auto anchor = this->shape_of(this->indices_[this->indices_.size() / 2]);
        for (auto i : this->indices_) {
            const auto shape = this->shape_of(i);
            const int rotation = best_rotation(shape, anchor);
            Shape aligned;
            for (int j = 0; j < 4; ++j)
                aligned[j] = shape[(j + rotation) % 4];
            auto& axes = this->markers_[i].axes;
            axes = shape_axes(aligned);
            const auto& [x, y] = axes;
            this->axes_[0].push_back(x.x);
            this->axes_[1].push_back(x.y);
            this->axes_[2].push_back(y.x);
            this->axes_[3].push_back(y.y);
        }
    }
    bool locate_markers() {
        const XY xaxis{median(this->axes_[0]), median(this->axes_[1])},
                yaxis{median(this->axes_[2]), median(this->axes_[3])};
        const double det = xaxis.cross(yaxis);
        if (!(std::abs(det) > 1e-5))
            return false;
        for (auto i : this->indices_) {
            auto& m = this->markers_[i];
            const auto p = this->rectify(m.center);
            m.local = {p.cross(yaxis) / det, xaxis.cross(p) / det};
            const auto& [x, y] = m.axes;
            m.included = cv::norm(x - xaxis) < .09 * cv::norm(xaxis) &&
                         cv::norm(y - yaxis) < .09 * cv::norm(yaxis);
        }
        return this->supported();
    }
    XY nearest_steps(const Marker& m) const {
        double dx = 5, dy = 5;
        for (const auto& other : this->markers_)
            if (other.included) {
                const XY d = other.local - m.local;
                if (std::abs(d.y) < .2 && std::abs(d.x) > 1.03)
                    dx = std::min(dx, std::abs(d.x));
                if (std::abs(d.x) < .2 && std::abs(d.y) > 1.03)
                    dy = std::min(dy, std::abs(d.y));
            }
        return {dx, dy};
    }
    XY estimate_pitch() const {
        std::vector<double> xsteps, ysteps;
        // Independent axis pitches allow rectangular layouts, missing cells and arbitrary code
        // rotations.
        for (std::size_t n = 0; n < this->indices_.size();
             n += std::max<std::size_t>(1, this->indices_.size() / 20)) {
            const auto& m = this->markers_[this->indices_[n]];
            if (!m.included)
                continue;
            const XY step = this->nearest_steps(m);
            if (step.x < 5)
                xsteps.push_back(step.x);
            if (step.y < 5)
                ysteps.push_back(step.y);
        }
        if (std::min(xsteps.size(), ysteps.size()) < 3)
            return {};
        return {median(xsteps), median(ysteps)};
    }
    void assign_indices(XY pitch) {
        XY cosines{}, sines{};
        for (auto& m : this->markers_)
            if (m.included) {
                m.local.x /= pitch.x;
                m.local.y /= pitch.y;
                cosines += XY(std::cos(2 * CV_PI * m.local.x), std::cos(2 * CV_PI * m.local.y));
                sines += XY(std::sin(2 * CV_PI * m.local.x), std::sin(2 * CV_PI * m.local.y));
            }
        const XY phase =
                XY(std::atan2(sines.x, cosines.x), std::atan2(sines.y, cosines.y)) * (.5 / CV_PI);
        for (auto& m : this->markers_)
            if (m.included) {
                const XY relative = m.local - phase;
                m.index = {std::round(relative.x), std::round(relative.y)};
                m.included = std::max(std::abs(relative.x - m.index.x),
                                      std::abs(relative.y - m.index.y)) < .19;
            }
    }
    bool fit_predictions() {
        for (double tol : {3.2 * this->max_shift_, 1.5 * this->max_shift_}) {
            if (!this->supported() || !fit_grid(this->markers_, this->origin_, this->span_))
                return false;
            for (auto& m : this->markers_)
                m.included &= cv::norm(m.predicted - m.center) < tol;
        }
        return this->supported() && fit_grid(this->markers_, this->origin_, this->span_);
    }
    void apply() {
        for (std::size_t i = 0; i < this->tags_.size(); ++i) {
            const auto& m = this->markers_[i];
            const XY delta = m.predicted - m.center;
            if (m.included && cv::norm(delta) < this->max_shift_)
                for (auto& corner : this->tags_[i].corners_px_)
                    corner += Point(delta);
        }
    }

public:
    Refinement(std::vector<Detection>& tags_in, std::size_t minimum_in, double max_shift_in)
        : tags_(tags_in),
          minimum_(minimum_in),
          max_shift_(max_shift_in),
          markers_(tags_in.size()) {}
    bool run() {
        if (!this->initialize() || !this->filter_area())
            return false;
        this->align_shapes();
        if (!this->locate_markers())
            return false;
        const XY pitch = this->estimate_pitch();
        if (pitch == XY{})
            return false;
        this->assign_indices(pitch);
        if (!this->fit_predictions())
            return false;
        this->apply();
        return true;
    }
};
}  // namespace planar_lattice

// A regular array supplies an independent center estimate, including markers at
// the edge. Derive the integer sites from current image geometry without IDs,
// board dimensions, commanded pitch or history.
inline bool refine_regular_tag_centers(std::vector<Detection>& tags, std::size_t minimum,
                                       double max_shift) {
    if (tags.empty() || tags.size() < minimum || max_shift <= 0)
        return false;
    return planar_lattice::Refinement(tags, minimum, max_shift).run();
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
