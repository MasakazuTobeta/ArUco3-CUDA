// SPDX-License-Identifier: Apache-2.0
#include "cpu_video_detector.hpp"
#include "cpu_video_sampling.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include "../../reference/triorb_dictionary.hpp"
#include "cpu_test_support.hpp"

namespace aruco3cuda::cpu {
namespace {

constexpr char kDictionaryName[] = "DICT_ARUCO_MIP_36h12";
constexpr auto kDictionary = cv::aruco::DICT_ARUCO_MIP_36h12;
constexpr int kMarkerSidePx = 128;

class CpuVideoDetectorTest : public testing::Test {
protected:
    void SetUp() override {
        this->previous_threads_ = cv::getNumThreads();
        cv::setNumThreads(1);
    }

    void TearDown() override { cv::setNumThreads(this->previous_threads_); }

private:
    int previous_threads_ = 1;
};

void draw_marker(cv::Mat& frame, int id, const cv::Point& location, bool rotate = false,
                 int black = 0, int white = 255, int side_px = kMarkerSidePx) {
    cv::Mat marker;
    cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(kDictionary), id, side_px,
                                   marker);
    if (rotate)
        cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
    if (black != 0 || white != 255)
        marker.convertTo(marker, CV_8U, (white - black) / 255.0, black);
    marker.copyTo(frame(cv::Rect(location, marker.size())));
}

void expect_marker_geometry(const CpuResult& expected, const CpuResult& actual,
                            double tolerance_px) {
    ASSERT_EQ(expected.ids_.size(), expected.corners_.size());
    ASSERT_EQ(actual.ids_.size(), actual.corners_.size());
    ASSERT_EQ(expected.ids_.size(), actual.ids_.size());
    for (std::size_t i = 0; i < expected.ids_.size(); ++i) {
        ASSERT_EQ(expected.corners_[i].size(), 4U);
        ASSERT_EQ(actual.corners_[i].size(), 4U);
    }
    const auto baseline_order = test_support::detection_order(expected);
    const auto video_order = test_support::detection_order(actual);
    for (std::size_t i = 0; i < expected.ids_.size(); ++i) {
        const std::size_t baseline = baseline_order[i];
        const std::size_t video = video_order[i];
        EXPECT_EQ(expected.ids_[baseline], actual.ids_[video]);
        for (std::size_t corner = 0; corner < 4U; ++corner) {
            const double delta_px =
                    cv::norm(expected.corners_[baseline][corner] - actual.corners_[video][corner]);
            EXPECT_LE(delta_px, tolerance_px) << "ordered corner " << corner;
        }
    }
}

TEST_F(CpuVideoDetectorTest, TriOrbArcRedecodesMovingAndReplacedMarkers) {
    for (int stride : {0, 2}) {
        SCOPED_TRACE(stride);
        for (const auto& family : triorb::kFamilies) {
            SCOPED_TRACE(family.name_);
            CpuVideoDetector video;
            CpuVideoOptions options;
            options.detector_options_.sampled_square_stride_px_ = stride;
            ASSERT_EQ(video.initialize(family.name_, {}, nullptr, options), Status::kOk);
            cv::Mat storage(725, 1291, CV_8UC1, cv::Scalar(255));
            auto frame = storage(cv::Rect(5, 3, 1280, 720));
            CpuVideoResult result;
            const auto dictionary = triorb::opencv_dictionary(family);
            for (int step = 0; step < 3; ++step) {
                const int id = step == 2 ? family.count_ - 1 : 0;
                auto marker = triorb::render(id, kMarkerSidePx, family);
                if (step == 2)
                    cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
                frame.setTo(255);
                marker.copyTo(frame(cv::Rect({320 + step * 8, 224}, marker.size())));
                ASSERT_EQ(video.detect(frame, &result), Status::kOk);
                // A default regional crop can miss the marker and request a full search.
                // The sampled path also retries at the original image resolution.
                if (step != 1 || stride != 0 || family.bits_ == 6) {
                    EXPECT_EQ(result.full_frame_, step != 1);
                }
                ASSERT_EQ(result.detections_.ids_, std::vector<int>{id});
                expect_marker_geometry(test_support::reference_detect(frame, {}, dictionary),
                                       result.detections_, 2.);
            }
            frame.setTo(255);
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            EXPECT_TRUE(result.detections_.ids_.empty());
        }
    }
}

TEST_F(CpuVideoDetectorTest, SampledSquareSearchTracksSmallMarkersInSourceCoordinates) {
    CpuVideoOptions options;
    options.detector_options_.sampled_square_stride_px_ = 2;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    cv::Mat image(720, 1280, CV_8UC1);
    CpuVideoResult result;
    for (int step = 0; step < 2; ++step) {
        const cv::Point origin(421 + 8 * step, 272);
        image.setTo(255);
        draw_marker(image, 17, origin, true, 0, 255, 80);
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        EXPECT_EQ(result.full_frame_, step == 0);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});
        ASSERT_EQ(result.detections_.corners_.size(), 1U);
        ASSERT_EQ(result.detections_.corners_[0].size(), 4U);
        const cv::Point2f top_right = origin + cv::Point(79, 0);
        EXPECT_LT(cv::norm(result.detections_.corners_[0][0] - top_right), 2.);
    }
}

TEST_F(CpuVideoDetectorTest, FitsNewRegionalInkCornersOnStridedFrames) {
    const cv::Point origin(873, 543);
    const int end = kMarkerSidePx - 1;
    const std::array<cv::Point2f, 4> expected = {origin, origin + cv::Point(end, 0),
                                                 origin + cv::Point(end, end),
                                                 origin + cv::Point(0, end)};
    for (const bool refine : {false, true}) {
        CpuVideoOptions options;
        options.refine_regional_edges_ = refine;
        CpuVideoDetector video;
        ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
        cv::Mat storage(727, 1291, CV_8UC1, cv::Scalar(220));
        auto image = storage(cv::Rect(5, 3, 1280, 720));
        CpuVideoResult result;
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        draw_marker(image, 17, origin, false, 180, 220);
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        ASSERT_FALSE(result.full_frame_);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});
        for (int i = 0; i < 4; ++i) {
            const double error = cv::norm(result.detections_.corners_[0][i] - expected[i]);
            EXPECT_LT(error, refine ? .01 : 2.);
        }
    }
}

TEST_F(CpuVideoDetectorTest, RedecodesTranslatedLowContrastMarkerAfterRegionalFit) {
    constexpr int side = 84;
    constexpr int id = 85;
    cv::Mat marker;
    cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_100), id,
                                   side, marker);
    marker.convertTo(marker, CV_8U, 16.0 / 255, 136);
    const cv::Point origin{184, 376};
    cv::Mat blank(540, 960, CV_8UC1, cv::Scalar(96));
    cv::rectangle(blank, cv::Rect(origin - cv::Point(12, 12), cv::Size(side + 26, side + 26)), 152,
                  cv::FILLED);
    CpuVideoDetector detector;
    CpuVideoResult result;
    ASSERT_EQ(detector.initialize("DICT_5X5_100", {}), Status::kOk);
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    const float u = side - 1;
    const std::vector<cv::Point2f> source{{0, 0}, {u, 0}, {u, u}, {0, u}};
    for (int shift : {0, 4}) {
        cv::Mat frame = blank.clone();
        const cv::Rect crop(origin - cv::Point(8, 8), cv::Size(side + 22, side + 20));
        cv::Mat roi = frame(crop);
        std::vector<cv::Point2f> corners{{.07F * u, .04F * u},
                                         {.98F * u, .13F * u},
                                         {.92F * u, .97F * u},
                                         {.02F * u, .90F * u}};
        for (auto& p : corners)
            p += cv::Point2f(8 + shift, 8);
        cv::warpPerspective(marker, roi, cv::getPerspectiveTransform(source, corners), roi.size(),
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, 152);
        cv::GaussianBlur(roi, roi, {3, 3}, .55);
        ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{id});
        for (int k = 0; k < 4; ++k)
            EXPECT_LT(cv::norm(result.detections_.corners_[0][k] -
                               (corners[k] + cv::Point2f(crop.tl()))),
                      2.);
    }
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, TracksFaintDiagonalMotionAcrossSamplingPhases) {
    constexpr int side_px = 56, paper = 152, id = 240;
    const cv::Point origin(683, 55);
    cv::Mat marker;
    cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_250), id,
                                   side_px, marker);
    marker.convertTo(marker, CV_8U, 14. / 255, paper - 14);
    cv::Mat blank(540, 960, CV_8U, cv::Scalar(48));
    const cv::Rect board(origin - cv::Point(12, 12), cv::Size(side_px + 26, side_px + 26));
    blank(board).setTo(paper);
    const cv::Rect crop(origin - cv::Point(8, 8), cv::Size(side_px + 22, side_px + 20));
    CpuVideoDetector detector;
    CpuVideoResult result;
    ASSERT_EQ(detector.initialize("DICT_4X4_250", {}), Status::kOk);
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
    const float side = static_cast<float>(side_px - 1);
    const std::array<cv::Point2f, 4> square{{{0, 0}, {side, 0}, {side, side}, {0, side}}};
    for (float shift : {0.F, 6.25F}) {
        cv::Mat image = blank.clone();
        cv::Mat pixels = image(crop);
        std::array<cv::Point2f, 4> corners{{{.07F * side, .12F * side},
                                            {.98F * side, .03F * side},
                                            {.92F * side, .91F * side},
                                            {.02F * side, .98F * side}}};
        for (auto& corner : corners)
            corner += cv::Point2f(8.F + shift, 8.F + shift * .4F);
        cv::warpPerspective(marker, pixels, cv::getPerspectiveTransform(square, corners),
                            pixels.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, paper);
        cv::GaussianBlur(pixels, pixels, {3, 3}, .7);
        ASSERT_EQ(detector.detect(image, &result), Status::kOk);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{id});
        for (std::size_t k = 0; k < corners.size(); ++k)
            EXPECT_LT(cv::norm(result.detections_.corners_[0][k] -
                               (corners[k] + cv::Point2f(crop.tl()))),
                      .5);
    }
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, RechecksPayloadWhenMotionSamplesAreUnchanged) {
    CpuVideoDetector detector;
    ASSERT_EQ(detector.initialize(kDictionaryName, {}), Status::kOk);
    cv::Mat frame(720, 1280, CV_8U, cv::Scalar(230));
    const cv::Point origin(410, 263);
    draw_marker(frame, 17, origin);
    CpuVideoResult result;
    for (int call = 0; call < 5; ++call) {
        ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});
    }
    // Replace the payload but preserve every nearest-neighbor motion sample.
    cv::Mat updated = frame.clone();
    draw_marker(updated, 51, origin);
    for (int y = 0; y < frame.rows; y += 8)
        for (int x = 0; x < frame.cols; x += 8)
            updated.at<uchar>(y, x) = frame.at<uchar>(y, x);
    ASSERT_EQ(detector.detect(updated, &result), Status::kOk);
    EXPECT_EQ(result.detections_.ids_, std::vector<int>{51});
}

TEST_F(CpuVideoDetectorTest, IntegerGuideRimMatchesExactResizeOnStridedViews) {
    for (const auto size : {cv::Size(7, 9), cv::Size(38, 19), cv::Size(65, 41)}) {
        for (const int scale : {2, 3, 6, 7}) {
            cv::Mat parent(size.height * scale + 5, size.width * scale + 9, CV_8U);
            cv::Mat image = parent(cv::Rect(3, 2, size.width * scale, size.height * scale));
            for (int y = 1; y < size.height; y += 3) {
                for (int x = 1; x < size.width; x += 3) {
                    image.setTo(255);
                    image(cv::Rect((x - 1) * scale, (y - 1) * scale, 2 * scale, 2 * scale))
                            .setTo(64);
                    cv::Mat guide;
                    cv::resize(image, guide, size, 0, 0, cv::INTER_NEAREST_EXACT);
                    bool dark = false;
                    for (int j = 2; j < size.height - 2; j += 6)
                        for (int i = 2; i < size.width - 2; i += 6)
                            if (i < 12 || j < 12 || i + 12 >= size.width || j + 12 >= size.height)
                                dark = dark || guide.at<uchar>(j, i) < 65;
                    EXPECT_EQ(detail::may_have_dark_guide_rim(image, size, 65), dark);
                }
            }
            EXPECT_TRUE(
                    detail::may_have_dark_guide_rim(image, {size.width + 2, size.height + 2}, 0));
        }
    }
}

TEST_F(CpuVideoDetectorTest, IntegerMotionSampleMatchesNearestResizeOnStridedViews) {
    for (const int stride : {4, 6, 8}) {
        for (const int width : {1, 15, 16, 18, 65}) {
            const cv::Size size(width, 11);
            cv::Mat parent(size.height * stride + 3, size.width * stride + 7, CV_8U);
            cv::RNG(73).fill(parent, cv::RNG::UNIFORM, 0, 256);
            const auto image = parent(cv::Rect(4, 2, size.width * stride, size.height * stride));
            cv::Mat sampled, expected;
            cv::resize(image, expected, size, 0, 0, cv::INTER_NEAREST);
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__SSSE3__)
            ASSERT_TRUE(detail::sample_integer_motion_plane(image, size, sampled));
            EXPECT_EQ(cv::countNonZero(sampled != expected), 0);
#else
            EXPECT_FALSE(detail::sample_integer_motion_plane(image, size, sampled));
#endif
            EXPECT_FALSE(detail::sample_integer_motion_plane(image, {width, 10}, sampled));
        }
    }
}

TEST_F(CpuVideoDetectorTest, BoundaryGuideKeepsClippedAndInteriorMarkers) {
    CpuVideoDetector detector;
    CpuVideoOptions options;
    options.boundary_guide_side_px_ = 360;
    DetectorConfig config;
    config.min_distance_to_border_px_ = 0;
    options.detector_options_.decode_at_source_resolution_ = true;
    options.detector_options_.decoded_grid_radius_px_ = 6;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    cv::Mat storage(489, 673, CV_8UC1, cv::Scalar(240));
    cv::Mat frame = storage(cv::Rect(7, 3, 640, 480));
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    cv::aruco::generateImageMarker(dict, 15, 80, marker);
    marker.rowRange(6, 80).copyTo(frame(cv::Rect(160, 0, 80, 74)));
    cv::aruco::generateImageMarker(dict, 75, 64, marker);
    marker.copyTo(frame(cv::Rect(364, 244, 64, 64)));
    CpuVideoResult out;
    ASSERT_EQ(detector.detect(frame, &out), Status::kOk);
    ASSERT_EQ(out.detections_.ids_.size(), 2U);
    EXPECT_NE(std::find(out.detections_.ids_.begin(), out.detections_.ids_.end(), 15),
              out.detections_.ids_.end());
    EXPECT_NE(std::find(out.detections_.ids_.begin(), out.detections_.ids_.end(), 75),
              out.detections_.ids_.end());
    options.boundary_field_.packed_contours_ = false;
    CpuVideoDetector reference;
    ASSERT_EQ(reference.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    CpuVideoResult expected;
    ASSERT_EQ(reference.detect(frame, &expected), Status::kOk);
    EXPECT_EQ(expected.detections_.ids_, out.detections_.ids_);
    EXPECT_EQ(expected.detections_.corners_, out.detections_.corners_);
    frame.setTo(240);
    ASSERT_EQ(detector.detect(frame, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, UnresolvedBoundaryGuideChecksTheSourceFrame) {
    CpuVideoDetector detector;
    CpuVideoOptions options;
    options.boundary_guide_side_px_ = 72;
    DetectorConfig config;
    config.min_marker_length_ratio_original_img_ = 0;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(240));
    // The edge patch triggers boundary search. The centered tag is only eight
    // guide pixels across, but its payload is clearly visible at source scale.
    frame(cv::Rect(0, 0, 110, 44)).setTo(35);
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 281, 80, marker);
    marker.copyTo(frame(cv::Rect(600, 320, 80, 80)));
    CpuVideoResult out;
    ASSERT_EQ(detector.detect(frame, &out), Status::kOk);
    EXPECT_EQ(out.detections_.ids_, std::vector<int>{281});
}

TEST_F(CpuVideoDetectorTest, EnlargedRegionDetectsSmallMarkerInPitchedInput) {
    CpuVideoOptions options;
    options.tile_side_px_ = 24;
    options.padding_px_ = 16;
    options.small_region_max_pixels_ = 40000;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    cv::Mat storage(725, 1311, CV_8UC1, cv::Scalar(255));
    cv::Mat frame = storage(cv::Rect(6, 3, 1280, 720));
    CpuVideoResult result;
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);
    draw_marker(frame, 7, {400, 200}, false, 0, 255, 32);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_FALSE(result.full_frame_);
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{7});
    const std::array<cv::Point2f, 4> expected = {{{400, 200}, {431, 200}, {431, 231}, {400, 231}}};
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_LE(cv::norm(result.detections_.corners_[0][i] - expected[i]), 1.5);
    frame.setTo(255);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, ValidatesSmallRegionOptions) {
    CpuVideoDetector video;
    CpuVideoOptions options;
    options.refine_small_tag36h11_ = true;
    EXPECT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kInvalidConfig);
    options.refine_small_tag36h11_ = false;
    options.small_region_scale_ = 0;
    EXPECT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kInvalidConfig);
}

TEST_F(CpuVideoDetectorTest, PropagatesSourceGridOptionsAndDictionaryValidation) {
    DetectorConfig config;
    config.min_distance_to_border_px_ = 0;
    CpuVideoOptions options;
    options.detector_options_.decode_at_source_resolution_ = true;
    options.detector_options_.decoded_grid_radius_px_ = 6;
    options.detector_options_.search_frame_edges_ = true;
    CpuVideoDetector video;
    EXPECT_EQ(video.initialize(kDictionaryName, config, nullptr, options), Status::kInvalidConfig);
    ASSERT_EQ(video.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    CpuDetector baseline;
    ASSERT_EQ(
            baseline.initialize("DICT_APRILTAG_36h11", config, nullptr, options.detector_options_),
            Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 17, kMarkerSidePx,
            marker);
    marker.copyTo(frame(cv::Rect({416, 256}, marker.size())));
    CpuResult expected;
    ASSERT_EQ(baseline.detect(frame, &expected), Status::kOk);
    ASSERT_EQ(expected.ids_, std::vector<int>({17}));
    CpuVideoResult result;
    for (const bool full : {true, false}) {
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        EXPECT_EQ(result.full_frame_, full);
        expect_marker_geometry(expected, result.detections_, full ? 0.0 : 0.5);
    }
}

TEST_F(CpuVideoDetectorTest, DetectsNewAndExistingMarkersFromCurrentPixels) {
    for (const bool use_aruco3 : {false, true}) {
        SCOPED_TRACE(use_aruco3);
        DetectorConfig config;
        config.use_aruco3_detection_ = use_aruco3;
        CpuVideoDetector video;
        CpuDetector baseline;
        ASSERT_EQ(video.initialize(kDictionaryName, config), Status::kOk);
        ASSERT_EQ(baseline.initialize(kDictionaryName, config), Status::kOk);

        // Overwrite the same borrowed buffer on each frame. Its parent has unrelated pixels.
        cv::Mat parent(749, 1313, CV_8UC1, cv::Scalar(51));
        cv::Mat frame = parent(cv::Rect(15, 9, 1280, 720));
        CpuVideoResult result;
        const auto compare_frame = [&](const char* step, bool full, std::size_t count) {
            SCOPED_TRACE(step);
            CpuResult expected;
            ASSERT_EQ(baseline.detect(frame, &expected), Status::kOk);
            ASSERT_EQ(expected.ids_.size(), count);
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            EXPECT_EQ(result.full_frame_, full);
            EXPECT_EQ(result.roi_count_ == 0U, full);
            expect_marker_geometry(expected, result.detections_, full ? 0.0 : 2.5);
        };

        frame.setTo(255);
        draw_marker(frame, 63, {374, 157});
        compare_frame("first frame", true, 1U);
        compare_frame("stationary", false, 1U);
        frame.setTo(255);
        draw_marker(frame, 63, {385, 165}, true);
        draw_marker(frame, 171, {892, 543});
        compare_frame("rotation, movement and distant new ID", false, 2U);
        frame.setTo(255);
        draw_marker(frame, 63, {385, 165}, true);
        draw_marker(frame, 63, {892, 543});
        compare_frame("replacing a prior ID forces full search", true, 2U);
        compare_frame("two instances with the same ID use regional search", false, 2U);
        frame.setTo(255);
        draw_marker(frame, 63, {892, 543});
        compare_frame("losing one of two instances forces full search", true, 1U);
        compare_frame("unchanged remaining instance uses regional search again", false, 1U);
    }
}

TEST_F(CpuVideoDetectorTest, RefreshRevalidatesSmallTrackAlongsideNewInstanceOfSameId) {
    CpuVideoOptions options;
    options.refresh_interval_ = 2;
    CpuVideoDetector video;
    CpuDetector baseline;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    ASSERT_EQ(baseline.initialize(kDictionaryName, {}), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    CpuVideoResult result;
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);

    const auto draw_small = [&](int x, int y, bool rotated) {
        draw_marker(frame, 17, {x, y}, rotated, 0, 255, 64);
    };
    draw_small(891, 527, false);
    CpuResult full;
    ASSERT_EQ(baseline.detect(frame, &full), Status::kOk);
    ASSERT_TRUE(full.ids_.empty());
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_FALSE(result.full_frame_);
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});

    frame.setTo(255);
    draw_marker(frame, 17, {374, 157});
    draw_small(899, 535, true);
    ASSERT_EQ(baseline.detect(frame, &full), Status::kOk);
    ASSERT_EQ(full.ids_, std::vector<int>{17});
    CpuResult expected = full;
    expected.ids_.push_back(17);
    // Clockwise rotation maps the dictionary's top-left corner to the image's top-right.
    expected.corners_.push_back({{962, 535}, {962, 598}, {899, 598}, {899, 535}});
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        if (i == 0) {
            EXPECT_TRUE(result.full_frame_);
        }
        expect_marker_geometry(expected, result.detections_, 2.5);
    }

    // Remove only the small instance. The distant same-ID instance remains valid.
    frame.setTo(255);
    draw_marker(frame, 17, {374, 157});
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        expect_marker_geometry(full, result.detections_, 2.5);
    }
    frame.setTo(255);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, FullRetryPreservesCurrentSmallDetectionWhenAnotherIdLeaves) {
    CpuVideoOptions options;
    options.refresh_interval_ = 10;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    draw_marker(frame, 63, {374, 157});
    CpuVideoResult out;
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    ASSERT_EQ(out.detections_.ids_, std::vector<int>{63});
    draw_marker(frame, 17, {891, 527}, false, 0, 255, 64);
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    ASSERT_FALSE(out.full_frame_);
    ASSERT_EQ(out.detections_.ids_.size(), 2U);

    frame.setTo(255);
    draw_marker(frame, 17, {895, 531}, false, 0, 255, 64);
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    ASSERT_TRUE(out.full_frame_);
    CpuResult expected;
    expected.ids_ = {17};
    expected.corners_ = {{{895, 531}, {958, 531}, {958, 594}, {895, 594}}};
    expect_marker_geometry(expected, out.detections_, 2.5);
    frame.setTo(255);
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, SceneWideChangeRevalidatesSmallTrackFromCurrentPixels) {
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    CpuVideoResult result;
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    draw_marker(frame, 17, {891, 527}, false, 0, 255, 64);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_FALSE(result.full_frame_);
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});
    frame.setTo(200);
    draw_marker(frame, 17, {897, 531}, true, 0, 200, 64);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);
    CpuResult expected;
    expected.ids_ = {17};
    expected.corners_ = {{{960, 531}, {960, 594}, {897, 594}, {897, 531}}};
    expect_marker_geometry(expected, result.detections_, 2.5);
    frame.setTo(255);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, StationaryMarkerRecoversFromRepeatedCropScaleMiss) {
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    draw_marker(frame, 17, {200, 100});
    CpuVideoResult result;
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{17});
    const CpuResult expected = result.detections_;

    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    expect_marker_geometry(expected, result.detections_, 2.5);
    // The original padded crop misses this stationary marker at its ArUco3 scale.
    // Once confirmed again, identical frames should stay on the regional route.
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        EXPECT_FALSE(result.full_frame_);
        expect_marker_geometry(expected, result.detections_, 2.5);
    }
}

TEST_F(CpuVideoDetectorTest, SingleSampleChangeAtThresholdProposesOneRegion) {
    // A four-pixel tile samples every pixel. Odd dimensions leave a partial tile
    // on each axis, and a borrowed ROI gives the input a non-contiguous stride.
    cv::Mat parent(139, 271, CV_8UC1, cv::Scalar(173));
    cv::Mat frame = parent(cv::Rect(5, 3, 259, 131));
    for (const int threshold : {1, 16, 128, 255}) {
        SCOPED_TRACE(threshold);
        CpuVideoOptions options;
        options.tile_side_px_ = 4;
        options.change_threshold_ = threshold;
        CpuVideoDetector video;
        ASSERT_EQ(video.initialize(kDictionaryName, DetectorConfig{}, nullptr, options),
                  Status::kOk);
        const auto check_frame = [&](bool full, std::size_t regions) {
            CpuVideoResult result;
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            EXPECT_EQ(result.full_frame_, full);
            EXPECT_EQ(result.roi_count_, regions);
            EXPECT_TRUE(result.detections_.ids_.empty());
        };
        for (const cv::Point location : {cv::Point(32, 48), cv::Point(47, 51), cv::Point(258, 49),
                                         cv::Point(46, 130), cv::Point(258, 130)}) {
            SCOPED_TRACE(location);
            video.reset();
            frame.setTo(0);
            check_frame(true, 0U);
            auto& sample = frame.at<std::uint8_t>(location);
            sample = static_cast<std::uint8_t>(threshold - 1);
            check_frame(false, 0U);
            sample = 0;
            check_frame(false, 0U);
            sample = static_cast<std::uint8_t>(threshold);
            check_frame(false, 1U);
            check_frame(false, 0U);
            sample = 0;
            check_frame(false, 1U);
        }
    }
}

TEST_F(CpuVideoDetectorTest, AppliesRegionBudgetInTileScanOrder) {
    CpuVideoOptions options;
    options.max_rois_ = 1;
    options.tile_side_px_ = 8;
    options.padding_px_ = 10;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, DetectorConfig{}, nullptr, options), Status::kOk);
    cv::Mat frame(168, 224, CV_8UC1, cv::Scalar(200));
    CpuVideoResult result;
    for (const bool bridge_first : {false, true}) {
        SCOPED_TRACE(bridge_first);
        video.reset();
        frame.setTo(200);
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        ASSERT_TRUE(result.full_frame_);

        // The same two tile rows either exceed the budget at the second isolated
        // tile or stay connected throughout, depending on which row is seen first.
        const int ends_y = bridge_first ? 64 : 56;
        const int bridge_y = bridge_first ? 56 : 64;
        frame.at<std::uint8_t>(ends_y, 48) = 216;
        frame.at<std::uint8_t>(ends_y, 144) = 216;
        for (int x = 48; x <= 144; x += options.tile_side_px_)
            frame.at<std::uint8_t>(bridge_y, x) = 216;
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        EXPECT_EQ(result.full_frame_, !bridge_first);
        EXPECT_EQ(result.roi_count_, bridge_first ? 1U : 0U);
        EXPECT_TRUE(result.detections_.ids_.empty());
    }
}

TEST_F(CpuVideoDetectorTest, CoherentWeakEntryArrivesOnFirstFrameOrAtConfiguredRefresh) {
    for (const bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        CpuVideoOptions options;
        options.refresh_interval_ = 4;
        options.change_threshold_ = 160;
        if (!enabled)
            options.weak_change_threshold_ = 0;
        CpuVideoDetector video;
        ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
        cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(220));
        CpuVideoResult result;
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        ASSERT_TRUE(result.full_frame_);
        ASSERT_TRUE(result.detections_.ids_.empty());

        // All changed samples fall below the strong cutoff.
        draw_marker(frame, 51, {873, 543}, false, 100, 220);
        CpuDetector baseline;
        ASSERT_EQ(baseline.initialize(kDictionaryName, {}), Status::kOk);
        CpuResult reference;
        ASSERT_EQ(baseline.detect(frame, &reference), Status::kOk);
        ASSERT_EQ(reference.ids_, std::vector<int>{51});
        for (int i = 1; i <= options.refresh_interval_; ++i) {
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            EXPECT_EQ(result.full_frame_, i == options.refresh_interval_);
            if (enabled || result.full_frame_)
                expect_marker_geometry(reference, result.detections_, 2.5);
            else
                EXPECT_TRUE(result.detections_.ids_.empty());
        }
    }
}

TEST_F(CpuVideoDetectorTest, DefaultWeakEntryRecoversMarkerVisibleOnlyInFullFrame) {
    for (const auto& placement : {cv::Point(873, 543), cv::Point(560, 282)}) {
        for (const int scale : {1, 3}) {
            SCOPED_TRACE(placement);
            SCOPED_TRACE(scale);
            CpuVideoDetector video;
            CpuDetector baseline;
            ASSERT_EQ(video.initialize(kDictionaryName, {}), Status::kOk);
            ASSERT_EQ(baseline.initialize(kDictionaryName, {}), Status::kOk);
            cv::Mat frame(720 * scale, 1280 * scale, CV_8UC1, cv::Scalar(220));
            // A bright instance of the same ID can occupy a separate or merged crop.
            draw_marker(frame, 51, {320 * scale, 280 * scale}, false, 0, 220, 160 * scale);
            CpuVideoResult result;
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            ASSERT_EQ(result.detections_.ids_, std::vector<int>{51});
            draw_marker(frame, 51, placement * scale, false, 206, 220, kMarkerSidePx * scale);
            CpuResult expected;
            ASSERT_EQ(baseline.detect(frame, &expected), Status::kOk);
            ASSERT_EQ(expected.ids_, (std::vector<int>{51, 51}));
            ASSERT_EQ(video.detect(frame, &result), Status::kOk);
            expect_marker_geometry(expected, result.detections_, 2.5);
        }
    }
}

TEST_F(CpuVideoDetectorTest, WeakEntryOnSampleTileBoundary) {
    CpuVideoDetector video;
    CpuDetector baseline;
    ASSERT_EQ(video.initialize(kDictionaryName, {}), Status::kOk);
    ASSERT_EQ(baseline.initialize(kDictionaryName, {}), Status::kOk);
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(220));
    CpuVideoResult result;
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    draw_marker(frame, 51, {644, 312}, false, 205, 220);
    CpuResult expected;
    ASSERT_EQ(baseline.detect(frame, &expected), Status::kOk);
    ASSERT_EQ(expected.ids_, std::vector<int>{51});
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    expect_marker_geometry(expected, result.detections_, 2.5);
}

TEST_F(CpuVideoDetectorTest, WeakEntryWithCellEdgesBetweenSampleTiles) {
    CpuVideoDetector video;
    CpuDetector full;
    ASSERT_EQ(video.initialize("DICT_4X4_50", {}), Status::kOk);
    ASSERT_EQ(full.initialize("DICT_4X4_50", {}), Status::kOk);
    cv::Mat frame(2160, 3840, CV_8UC1, cv::Scalar(220));
    CpuVideoResult detected;
    ASSERT_EQ(video.detect(frame, &detected), Status::kOk);

    // The 64 px cells span complete 32 px motion tiles on this sampling phase.
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50).generateImageMarker(17, 384, marker);
    marker.convertTo(frame(cv::Rect(2619, 1629, 384, 384)), CV_8U, 15.0 / 255.0, 205.0);
    CpuResult expected;
    ASSERT_EQ(full.detect(frame, &expected), Status::kOk);
    ASSERT_EQ(expected.ids_, std::vector<int>{17});
    ASSERT_EQ(video.detect(frame, &detected), Status::kOk);
    expect_marker_geometry(expected, detected.detections_, 0.0);
}

TEST_F(CpuVideoDetectorTest, RechecksWeakMotionOnTheStrongSampleCutoff) {
    CpuVideoDetector video;
    CpuDetector full;
    ASSERT_EQ(video.initialize("DICT_4X4_50", {}), Status::kOk);
    ASSERT_EQ(full.initialize("DICT_4X4_50", {}), Status::kOk);

    const cv::Rect patch(734, 268, 166, 164);
    cv::Mat background(540, 960, CV_8U, cv::Scalar(140));
    background(cv::Rect(730, 264, 170, 170)).setTo(145);
    CpuVideoResult result;
    ASSERT_EQ(video.detect(background, &result), Status::kOk);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50).generateImageMarker(1, 144, marker);
    marker.convertTo(marker, CV_8U, 16.0 / 255.0, 129.0);
    const float side = static_cast<float>(marker.rows - 1);
    const std::array<cv::Point2f, 4> square = {{{0, 0}, {side, 0}, {side, side}, {0, side}}};
    for (int shift : {0, 4}) {
        std::array<cv::Point2f, 4> corners = {{{.07F * side, .04F * side},
                                               {.98F * side, .13F * side},
                                               {.92F * side, .97F * side},
                                               {.02F * side, .90F * side}}};
        for (auto& point : corners)
            point += cv::Point2f(static_cast<float>(8 + shift), 8.F);
        auto frame = background.clone();
        cv::Mat region = frame(patch);
        cv::warpPerspective(marker, region, cv::getPerspectiveTransform(square, corners),
                            region.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(145));
        cv::GaussianBlur(region, region, {3, 3}, .55);
        ASSERT_EQ(video.detect(frame, &result), Status::kOk);
        if (shift != 0) {
            CpuResult expected;
            ASSERT_EQ(full.detect(frame, &expected), Status::kOk);
            ASSERT_EQ(expected.ids_, std::vector<int>{1});
            expect_marker_geometry(expected, result.detections_, 1.0);
        }
    }
}

TEST_F(CpuVideoDetectorTest, WeakEntryIsFoundAtEachAgeOfTheRefreshCycle) {
    CpuVideoOptions options;
    options.refresh_interval_ = 4;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    for (int age = 1; age <= options.refresh_interval_ + 1; ++age) {
        SCOPED_TRACE(age);
        video.reset();
        cv::Mat image(720, 1280, CV_8UC1, cv::Scalar(220));
        CpuVideoResult result;
        for (int frame = 0; frame < age; ++frame) {
            ASSERT_EQ(video.detect(image, &result), Status::kOk);
            ASSERT_TRUE(result.detections_.ids_.empty());
        }
        draw_marker(image, 51, {873, 543}, false, 205, 220);
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        ASSERT_EQ(result.detections_.ids_, std::vector<int>{51});
    }
}

TEST_F(CpuVideoDetectorTest, WeakTileInChangingBackgroundRequiresTwoNearbySupportingTiles) {
    CpuVideoOptions options;
    options.tile_side_px_ = 4;
    CpuVideoDetector video;
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    for (const int third_offset_px : {-1, 8, 20}) {
        SCOPED_TRACE(third_offset_px);
        video.reset();
        cv::Mat image(196, 256, CV_8UC1, cv::Scalar(127));
        CpuVideoResult result;
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        // All samples vary by one gray level, so changes must meet the dense-background rule.
        image.setTo(128);
        for (const int offset_px : {0, 4, third_offset_px}) {
            if (offset_px >= 0)
                image(cv::Rect(40 + offset_px, 40, 2, 2)).setTo(139);
        }
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        EXPECT_EQ(result.full_frame_ || result.roi_count_ != 0U, third_offset_px == 8);
        EXPECT_TRUE(result.detections_.ids_.empty());
    }
}

TEST_F(CpuVideoDetectorTest, WeakChangeIgnoresUniformExposureAndIsolatedSampleNoise) {
    CpuVideoOptions options;
    options.tile_side_px_ = 4;
    CpuVideoDetector video;
    for (const int invalid : {-1, 256}) {
        CpuVideoOptions bad = options;
        bad.weak_change_threshold_ = invalid;
        EXPECT_EQ(video.initialize(kDictionaryName, {}, nullptr, bad), Status::kInvalidConfig);
    }
    ASSERT_EQ(video.initialize(kDictionaryName, {}, nullptr, options), Status::kOk);
    cv::Mat image(197, 259, CV_8UC1, cv::Scalar(128));
    CpuVideoResult result;
    ASSERT_EQ(video.detect(image, &result), Status::kOk);
    for (const int level : {138, 128}) {
        image.setTo(level);
        ASSERT_EQ(video.detect(image, &result), Status::kOk);
        EXPECT_FALSE(result.full_frame_);
        EXPECT_EQ(result.roi_count_, 0U);
        EXPECT_TRUE(result.detections_.ids_.empty());
    }
    for (const int x : {1, 41, 129, 257})
        image.at<std::uint8_t>(10, x) = 137;
    ASSERT_EQ(video.detect(image, &result), Status::kOk);
    EXPECT_FALSE(result.full_frame_);
    EXPECT_EQ(result.roi_count_, 0U);
    EXPECT_TRUE(result.detections_.ids_.empty());

    // Both quiet and changed sample blocks can occur under one clipped exposure shift.
    video.reset();
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x)
            image.at<std::uint8_t>(y, x) = x % 4 < 2 ? 220 : 254;
    }
    ASSERT_EQ(video.detect(image, &result), Status::kOk);
    cv::add(image, cv::Scalar(10), image);
    ASSERT_EQ(video.detect(image, &result), Status::kOk);
    EXPECT_FALSE(result.full_frame_);
    EXPECT_EQ(result.roi_count_, 0U);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST_F(CpuVideoDetectorTest, RefreshesAfterCutResizeResetAndInvalidFrame) {
    CpuVideoDetector video;
    CpuVideoResult result;
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(255));
    draw_marker(frame, 63, {374, 157});
    EXPECT_EQ(video.detect(frame, &result), Status::kNotInitialized);
    ASSERT_EQ(video.initialize(kDictionaryName, DetectorConfig{}), Status::kOk);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.full_frame_);

    CpuVideoOptions invalid;
    invalid.max_region_fraction_ = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(video.initialize(kDictionaryName, DetectorConfig{}, nullptr, invalid),
              Status::kInvalidConfig);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_FALSE(result.full_frame_);
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{63});

    const CpuResult saved = result.detections_;
    const cv::Mat color(64, 64, CV_8UC3, cv::Scalar(1, 2, 3));
    std::string message;
    EXPECT_EQ(video.detect(color, &result, &message), Status::kInvalidImage);
    EXPECT_FALSE(message.empty());
    expect_marker_geometry(saved, result.detections_, 0.0);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.full_frame_);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_FALSE(result.full_frame_);
    frame.setTo(24);
    ASSERT_EQ(video.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.full_frame_);
    EXPECT_TRUE(result.detections_.ids_.empty());

    cv::Mat resized(480, 640, CV_8UC1, cv::Scalar(255));
    draw_marker(resized, 51, {219, 187});
    ASSERT_EQ(video.detect(resized, &result), Status::kOk);
    EXPECT_TRUE(result.full_frame_);
    EXPECT_EQ(result.detections_.ids_, std::vector<int>{51});
    video.reset();
    ASSERT_EQ(video.detect(resized, &result), Status::kOk);
    EXPECT_TRUE(result.full_frame_);
    EXPECT_EQ(video.detect(resized, nullptr), Status::kInvalidArgument);
}

}  // namespace
}  // namespace aruco3cuda::cpu
