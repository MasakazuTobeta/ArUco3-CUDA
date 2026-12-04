// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include "cpu_repeated_print_rim.hpp"
#include "cpu_tag36h11_video.hpp"

namespace aruco3cuda::cpu {
namespace {
using Quad = std::array<cv::Point2f, 4>;

TEST(RepeatedPrintRim, FitsNativePixelCentersOnAnOffsetStridedImage) {
    cv::Mat storage(96, 158, CV_8UC1, cv::Scalar(37));
    auto view = storage(cv::Rect(7, 5, 140, 82));
    view.setTo(211);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(117, 32, marker);
    marker.copyTo(view(cv::Rect(43, 25, 32, 32)));
    const Quad expected = {
            cv::Point2f(42.5F, 24.5F), {74.5F, 24.5F}, {74.5F, 56.5F}, {42.5F, 56.5F}};
    Quad fit = expected;
    for (auto& p : fit)
        p += cv::Point2f(.6F, -.45F);
    detail::RepeatedPrintRim rim({});
    rim.prepare(view, cv::boundingRect(fit));
    ASSERT_TRUE(rim.align(view, fit));
    for (std::size_t i = 0; i < fit.size(); ++i)
        EXPECT_LT(cv::norm(fit[i] - expected[i]), .06);
    view.setTo(217);
    rim.prepare(view, cv::boundingRect(fit));
    const auto before = fit;
    EXPECT_FALSE(rim.align(view, fit));
    EXPECT_EQ(fit, before);
}

TEST(RepeatedPrintRim, BlankAndOversizedRegionsLeaveCornersAlone) {
    CpuRepeatedPrintOptions options;
    options.maximum_rim_pixels_ = 64;
    detail::RepeatedPrintRim rim(options);
    cv::Mat input(80, 80, CV_8U, cv::Scalar(100));
    Quad quad = {cv::Point2f(20.F, 20.F), {40.F, 20.F}, {40.F, 40.F}, {20.F, 40.F}};
    const auto initial = quad;
    rim.prepare(input, cv::boundingRect(quad));
    EXPECT_FALSE(rim.align(input, quad, true));
    EXPECT_EQ(initial, quad);
}

TEST(RepeatedPrintRim, FullFrameScoutRetainsNewIdsOutsideAnOccupiedBand) {
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize({}), Status::kOk);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat original(320, 640, CV_8U, cv::Scalar(205)), tag;
    dictionary.generateImageMarker(73, 40, tag);
    for (int x : {30, 125, 220, 315, 410, 505})
        tag.copyTo(original(cv::Rect(x, 130, 40, 40)));
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(original, &result), Status::kOk);
    ASSERT_EQ(std::count(result.detections_.ids_.begin(), result.detections_.ids_.end(), 73), 6);
    auto changed = original.clone();
    dictionary.generateImageMarker(194, 48, tag);
    tag.copyTo(changed(cv::Rect(375, 242, 48, 48)));
    ASSERT_EQ(detector.detect(changed, &result), Status::kOk);
    EXPECT_EQ(std::count(result.detections_.ids_.begin(), result.detections_.ids_.end(), 194), 1);
    EXPECT_EQ(std::count(result.detections_.ids_.begin(), result.detections_.ids_.end(), 73), 6);
    // A cut to a different print scale must reacquire the whole view even when
    // six large prints share the previous ID.
    ASSERT_EQ(detector.detect(original, &result), Status::kOk);
    changed.setTo(205);
    dictionary.generateImageMarker(73, 72, tag);
    for (int y : {24, 200})
        for (int x : {45, 250, 455})
            tag.copyTo(changed(cv::Rect(x, y, 72, 72)));
    dictionary.generateImageMarker(194, 24, tag);
    tag.copyTo(changed(cv::Rect(576, 278, 24, 24)));
    ASSERT_EQ(detector.detect(changed, &result), Status::kOk);
    EXPECT_EQ(std::count(result.detections_.ids_.begin(), result.detections_.ids_.end(), 194), 1);
    EXPECT_EQ(std::count(result.detections_.ids_.begin(), result.detections_.ids_.end(), 73), 6);
    changed.setTo(180);
    ASSERT_EQ(detector.detect(changed, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}
}  // namespace
}  // namespace aruco3cuda::cpu
