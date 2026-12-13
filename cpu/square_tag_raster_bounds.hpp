// SPDX-License-Identifier: Apache-2.0
/// @file
/// @internal
/// Accumulates raster bounds for selected pixels visited in row order.
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>

namespace aruco3cuda::square_tag {

// Bounds of selected pixels visited in nondecreasing row order.
class RasterBounds {
public:
    explicit RasterBounds(cv::Size size) : left_(size.width), top_(size.height) {}

    void include(int x, int y) {
        this->left_ = std::min(this->left_, x);
        this->right_ = std::max(this->right_, x);
        this->top_ = std::min(this->top_, y);
        this->bottom_ = y;
    }

    cv::Rect rect() const {
        if (this->right_ < this->left_)
            return {};
        return {this->left_, this->top_, this->right_ - this->left_ + 1,
                this->bottom_ - this->top_ + 1};
    }

private:
    int left_, top_, right_ = -1, bottom_ = -1;
};

}  // namespace aruco3cuda::square_tag
