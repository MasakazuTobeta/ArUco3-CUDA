// SPDX-License-Identifier: Apache-2.0
#include "cpu_photo_print_search.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace aruco3cuda::cpu {
namespace {
TEST(PhotoPrintSearch, VerifiesCurrentPhotographAndDistinguishesRepeatedIds) {
    cv::Mat backing(249, 415, CV_8U, cv::Scalar(23));
    auto gray = backing(cv::Rect(7, 5, 389, 231));
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.ptr<uchar>(y)[x] =
                    static_cast<uchar>(121 + 84 * x / gray.cols + 7 * ((y / 7) % 2));
    const auto clean = gray.clone();
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(43, 56, marker);
    gray(cv::Rect(40, 48, 70, 70)).setTo(202);
    gray(cv::Rect(224, 109, 70, 70)).setTo(200);
    marker.copyTo(gray(cv::Rect(47, 55, 56, 56)));
    marker.copyTo(gray(cv::Rect(231, 116, 56, 56)));
    detail::CpuPhotoPrintSearch search({});
    CpuVideoResult result;
    search.supplement(gray, result);
    ASSERT_EQ(result.detections_.ids_, (std::vector<int>{43, 43}));
    EXPECT_TRUE(result.full_frame_);
    EXPECT_GT(cv::norm(result.detections_.corners_[0][0] - result.detections_.corners_[1][0]), 150);
    search.supplement(gray, result);
    EXPECT_EQ(result.detections_.ids_.size(), 2U);
    clean.copyTo(gray);
    result = {};
    search.supplement(gray, result);
    EXPECT_TRUE(result.detections_.ids_.empty());
    gray.setTo(255);
    result = {};
    search.supplement(gray, result);
    EXPECT_TRUE(result.detections_.ids_.empty());
    search.reset();
    CpuPhotoPrintOptions invalid;
    invalid.guide_stride_px_ = 0;
    EXPECT_THROW(detail::CpuPhotoPrintSearch{invalid}, std::invalid_argument);
}
TEST(PhotoPrintSearch, LocallyThresholdsWeakCurrentPrintOnTexturedField) {
    cv::Mat storage(269, 379, CV_8U);
    auto gray = storage(cv::Rect(3, 9, 369, 251));
    cv::RNG random(68124);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.at<uchar>(y, x) = static_cast<uchar>(117 + 70 * x / gray.cols +
                                                      12 * ((y / 6) % 2) + random.uniform(-5, 6));
    const auto empty = gray.clone();
    cv::Mat bits;
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    dictionary.generateImageMarker(19, 32, bits);
    gray(cv::Rect(97, 106, 40, 40)).setTo(171);
    const cv::Rect site(101, 110, 32, 32);
    for (int y = 0; y < bits.rows; ++y)
        for (int x = 0; x < bits.cols; ++x)
            gray.at<uchar>(site.y + y, site.x + x) =
                    static_cast<uchar>((bits.at<uchar>(y, x) ? 153 : 58) + x);
    cv::GaussianBlur(gray, gray, {3, 3}, .85);
    CpuPhotoPrintOptions options;
    options.minimum_high_ = 228;
    detail::CpuPhotoPrintSearch search(options);
    CpuVideoResult result;
    search.supplement(gray, result);
    ASSERT_EQ(result.detections_.ids_, (std::vector<int>{19}));
    EXPECT_NEAR(result.detections_.corners_[0][0].x, site.x - .5F, 1.F);
    result = {};
    search.supplement(empty, result);
    EXPECT_TRUE(result.detections_.ids_.empty());

    options.local_threshold_window_ = 8;
    EXPECT_THROW(detail::CpuPhotoPrintSearch{options}, std::invalid_argument);
}
}  // namespace
}  // namespace aruco3cuda::cpu
