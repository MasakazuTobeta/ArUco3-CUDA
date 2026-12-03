// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <opencv2/objdetect/aruco_detector.hpp>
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
