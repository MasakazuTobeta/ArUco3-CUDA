// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <opencv2/objdetect/aruco_detector.hpp>
#include "cpu_camera_rim.hpp"
#include "cpu_distant_print_search.hpp"
#include "cpu_tag36h11_video.hpp"

namespace aruco3cuda::cpu {
namespace {
CpuDistantPrintOptions small_fixture() {
    CpuDistantPrintOptions options;
    options.minimum_frame_pixels_ = 1;
    options.search_texture_.minimum_span_ = 10;
    options.search_texture_.minimum_edges_per_mille_ = 0;
    options.row_stride_px_ = 4;
    return options;
}

TEST(CpuDistantPrint, RetainsIndependentSameIdPositionsAndClearsNativeBounds) {
    auto options = small_fixture();
    detail::CpuDistantPrintSearch search(options);
    cv::Mat storage(158, 311, CV_8UC1);
    cv::RNG rng(0x9041);
    rng.fill(storage, cv::RNG::UNIFORM, 170, 220);
    auto frame = storage(cv::Rect(7, 3, 288, 144));
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(13, 24, marker);
    const cv::Rect first(40, 62, 24, 24), second(151, 62, 24, 24);
    marker.copyTo(frame(first));
    marker.copyTo(frame(second));
    CpuVideoResult result;
    result.full_frame_ = true;
    auto* bounds = search.native_regions(frame);
    ASSERT_NE(bounds, nullptr);
    bounds->add(first);
    bounds->add(second);
    bounds->add(second);
    search.supplement(frame, result);
    ASSERT_EQ(result.detections_.ids_, (std::vector<int>{13, 13}));
    EXPECT_NEAR(result.detections_.corners_[0][0].x, first.x, 2.0);
    EXPECT_NEAR(result.detections_.corners_[1][0].x, second.x, 2.0);
    search.begin_frame();
    ASSERT_TRUE(bounds->boxes_.empty());
    CpuVideoResult next;
    next.full_frame_ = true;
    search.supplement(frame, next);
    EXPECT_TRUE(next.detections_.ids_.empty());
    // A known tag supplies a row band even without a native component proposal.
    result.detections_.ids_.resize(1);
    result.detections_.corners_.resize(1);
    result.full_frame_ = false;
    search.supplement(frame, result);
    EXPECT_EQ(result.detections_.ids_.size(), 1U);
    result.full_frame_ = true;
    search.supplement(frame, result);
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{13, 13}));
}

TEST(CpuDistantPrint, ShadowRetryRequiresCurrentCameraEvidence) {
    const auto options = small_fixture();
    detail::CpuDistantPrintSearch search(options);
    cv::Mat storage(149, 235, CV_8U, cv::Scalar(80));
    const auto image = storage(cv::Rect(7, 3, 216, 140));
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(42, 48, marker);
    marker.convertTo(marker, CV_8U, 68. / 255., 12.);
    marker.copyTo(image(cv::Rect(96, 44, 48, 48)));
    CpuVideoResult current;
    current.full_frame_ = true;
    search.observe_camera({12, 85, 115});
    search.supplement(image, current);
    ASSERT_EQ(current.detections_.ids_, std::vector<int>{42});
    search.supplement(image, current);
    EXPECT_EQ(current.detections_.ids_, std::vector<int>{42});
    search.begin_frame();
    current.detections_ = {};
    search.supplement(image, current);
    EXPECT_TRUE(current.detections_.ids_.empty());
    auto invalid = options;
    invalid.oblique_->shadow_threshold_ = 253;
    invalid.oblique_->maximum_shadow_luma_ = 255;
    EXPECT_TRUE(detail::valid_distant_print_options(invalid));
    EXPECT_NO_THROW({ detail::CpuDistantPrintSearch upper(invalid); });
    invalid.oblique_->shadow_threshold_ = 254;
    EXPECT_FALSE(detail::valid_distant_print_options(invalid));
}

TEST(CpuDistantPrint, RimRefinementUsesVisibleGrayEdgesAndSupportsStridedInput) {
    const CpuDistantPrintOptions options;
    cv::Mat storage(173, 241, CV_8U, cv::Scalar(190));
    auto image = storage(cv::Rect(7, 4, 220, 160));
    const std::vector<cv::Point2f> seed = {{68, 48}, {135, 50}, {132, 116}, {69, 113}};
    auto corners = seed;
    detail::refine_camera_rim(image, 34, corners, options);
    EXPECT_EQ(corners, seed);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(34, 64, marker);
    marker.convertTo(marker, CV_8U, 150. / 255., 40.);
    marker.copyTo(image(cv::Rect(70, 50, 64, 64)));
    detail::refine_camera_rim(image, 34, corners, options);
    const std::vector<cv::Point2f> truth = {
            {69.5F, 49.5F}, {133.5F, 49.5F}, {133.5F, 113.5F}, {69.5F, 113.5F}};
    for (std::size_t i = 0; i < 4; ++i)
        EXPECT_LT(cv::norm(corners[i] - truth[i]), 1.);
    cv::Mat neighbor;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(35, 64, neighbor);
    neighbor.copyTo(image(cv::Rect(141, 50, 64, 64)));
    auto wrong_id = seed;
    detail::refine_camera_rim(image, 35, wrong_id, options);
    EXPECT_EQ(wrong_id, seed);
    auto rotated = seed;
    std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end());
    const auto wrong_rotation = rotated;
    detail::refine_camera_rim(image, 34, rotated, options);
    EXPECT_EQ(rotated, wrong_rotation);
    auto clipped = std::vector<cv::Point2f>{{2, 2}, {50, 2}, {50, 50}, {2, 50}};
    const auto original = clipped;
    detail::refine_camera_rim(image, 34, clipped, options);
    EXPECT_EQ(clipped, original);
}

TEST(CpuDistantPrint, ChecksConfigurationAndNativeBounds) {
    auto options = small_fixture();
    detail::DistantPrintRegions regions{options, {}};
    regions.add({2, 3, 6, 10});
    regions.add({2, 3, 8, 25});
    regions.add({2, 3, 47, 32});
    regions.add({2, 3, 7, 21});
    EXPECT_EQ(regions.boxes_, (std::vector<cv::Rect>{{2, 3, 7, 21}}));
    EXPECT_TRUE(detail::valid_distant_print_options(options));
    options.maximum_border_span_px_ = 64;
    EXPECT_FALSE(detail::valid_distant_print_options(options));
    CpuTag36h11VideoOptions video;
    video.distant_prints_ = options;
    CpuTag36h11VideoDetector detector;
    EXPECT_EQ(detector.initialize(video), Status::kInvalidConfig);
    video.distant_prints_.reset();
    EXPECT_EQ(detector.initialize(video), Status::kOk);
}
TEST(CpuDistantPrint, LowContrastPayloadsSurviveInEveryDictionaryRotation) {
    auto options = small_fixture();
    detail::DistantPrintRegions regions{options, {}};
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat storage(54, 71, CV_8U);
    auto image = storage(cv::Rect(6, 3, 48, 48));
    const std::array<cv::Point2f, 4> corners = {cv::Point2f(0, 0), {47, 0}, {47, 47}, {0, 47}};
    image.setTo(130);
    EXPECT_FALSE(regions.supports_payload(image, corners, 48));
    for (int id = 0; id < dictionary.bytesList.rows; ++id) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, 48, marker);
        marker.convertTo(marker, CV_8U, 7.0 / 255, 130);
        for (int rotation = 0; rotation < 4; ++rotation) {
            marker.copyTo(image);
            ASSERT_TRUE(regions.supports_payload(image, corners, 48)) << id << " " << rotation;
            cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
        }
    }
    regions.options_.payload_.reset();
    image.setTo(130);
    EXPECT_TRUE(regions.supports_payload(image, corners, 48));
    options.payload_->peak_luma_divisor_ = 0;
    EXPECT_FALSE(detail::valid_distant_print_options(options));
    options.payload_.emplace();
    options.payload_->large_transitions_ = 31;
    EXPECT_FALSE(detail::valid_distant_print_options(options));
}
}  // namespace
}  // namespace aruco3cuda::cpu
