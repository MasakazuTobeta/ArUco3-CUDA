// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace aruco3cuda::cpu::prepared_test {
class PreparedMaskTest : public ::testing::Test {
protected:
    void SetUp() override {
        this->previous_threads_ = cv::getNumThreads();
        cv::setNumThreads(1);
    }
    void TearDown() override { cv::setNumThreads(this->previous_threads_); }

private:
    int previous_threads_ = 1;
};
inline void check(bool value, const std::string& message) {
    if (!value) {
        ADD_FAILURE() << message;
        throw std::runtime_error(message);
    }
}
template <class Function>
void expect_cv_error(Function function, const std::string& message) {
    bool threw = false;
    try {
        function();
    } catch (const cv::Exception&) {
        threw = true;
    }
    check(threw, message);
}
inline void same_image(const cv::Mat& first, const cv::Mat& second, const std::string& message) {
    check(first.size() == second.size() && first.type() == second.type(), message + " shape/type");
    check(cv::norm(first, second, cv::NORM_INF) == 0, message + " bytes");
}
struct Paths {
    std::vector<std::vector<cv::Point>> points_;
    std::vector<std::size_t> perimeters_;
};
inline void same_paths(const Paths& first, const Paths& second, const std::string& message) {
    check(first.points_ == second.points_, message + " ordered points");
    check(first.perimeters_ == second.perimeters_, message + " ordered perimeters");
}
inline cv::Mat random_roi(cv::Size size, unsigned seed) {
    cv::Mat parent(size.height + 9, size.width + 13, CV_8UC1);
    cv::RNG rng(seed);
    rng.fill(parent, cv::RNG::UNIFORM, 0, 256);
    return parent(cv::Rect(5, 3, size.width, size.height));
}
inline void zero_guard(const cv::Mat& center) {
    cv::Size whole;
    cv::Point offset;
    center.locateROI(whole, offset);
    check(whole == cv::Size(center.cols + 2, center.rows + 2) && offset == cv::Point(1, 1),
          "independent padded center shape");
    cv::Mat owner = center;
    owner.adjustROI(1, 1, 1, 1);
    check(cv::countNonZero(owner.row(0)) == 0 && cv::countNonZero(owner.row(owner.rows - 1)) == 0,
          "horizontal zero guards");
    check(cv::countNonZero(owner.col(0)) == 0 && cv::countNonZero(owner.col(owner.cols - 1)) == 0,
          "vertical zero guards");
}
}  // namespace aruco3cuda::cpu::prepared_test
