// SPDX-License-Identifier: Apache-2.0
#include "cpu_camera_reacquisition.hpp"
#include "cpu_contrast_region_search.hpp"
#include "cpu_dense_field_search.hpp"
#include "cpu_periodic_field.hpp"
#include "cpu_registered_print.hpp"
#include "cpu_registered_region_search.hpp"
#include "cpu_sparse_board_search.hpp"
#include "cpu_tag36h11_video.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace aruco3cuda::cpu {

namespace {
void paint_camera_print(cv::Mat& gray, int id, int x) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(id, 80, marker);
    gray(cv::Rect(x - 8, 192, 96, 96)).setTo(240);
    marker.copyTo(gray(cv::Rect(x, 200, 80, 80)));
}

CpuResult camera_print_observation(int id, int x) {
    CpuResult result;
    result.ids_.push_back(id);
    const float left = static_cast<float>(x) - .5F;
    result.corners_ = {
            {{left, 199.5F}, {left + 80.F, 199.5F}, {left + 80.F, 279.5F}, {left, 279.5F}}};
    return result;
}

void observe_camera_cut(detail::CpuCameraReacquisition& search, cv::Mat& image) {
    search.reset();
    image.setTo(172);
    paint_camera_print(image, 73, 300);
    EXPECT_FALSE(search.find(image, camera_print_observation(73, 300)));
    image.setTo(125);
    EXPECT_FALSE(search.find(image, {}));
    image.setTo(172);
}
}  // namespace

TEST(Tag36h11Video, ReturningViewGuardNeedsVerifiedWordsAndRecentStrongReturns) {
    using Guard = detail::CpuReturningViewGuard;
    Guard guard({});
    cv::Mat backing(728, 1297, CV_8U);
    auto image = backing(cv::Rect(4, 3, 1280, 720));
    auto paint = [&](int view) {
        image.setTo(60 + 60 * view);
        paint_camera_print(image, 15 + view, 320);
        return camera_print_observation(15 + view, 320);
    };
    for (int i = 0; i < 12; ++i) {
        auto wrong = paint(i % 3);
        wrong.ids_.front() = 333;
        EXPECT_EQ(guard.observe(image), Guard::Decision::ordinary);
        guard.record(image, wrong, true);
    }
    guard.reset();
    for (int i = 0; i < 12; ++i) {
        const auto result = paint(i % 3);
        const auto decision = guard.observe(image);
        if (i < 5) {
            EXPECT_EQ(decision, Guard::Decision::ordinary);
        }
        if (i >= 6) {
            EXPECT_EQ(decision, Guard::Decision::known_view);
        }
        guard.record(image, result, decision == Guard::Decision::ordinary);
    }
    paint(3);
    EXPECT_EQ(guard.observe(image), Guard::Decision::new_view);
    // A fallback found a newly arrived small print. Allow ordinary search on
    // subsequent frames even when their background matches a prior view.
    auto small = camera_print_observation(18, 320);
    small.corners_[0][1] = small.corners_[0][0] + cv::Point2f(25, 0);
    guard.record(image, small, true);
    for (int i = 0; i < 20; ++i) {
        const auto result = paint(i % 3);
        EXPECT_EQ(guard.observe(image), Guard::Decision::ordinary);
        guard.record(image, result, true);
    }
    paint(2);
    EXPECT_EQ(guard.observe(image), Guard::Decision::known_view);
    guard.reset();
    EXPECT_EQ(guard.observe(image), Guard::Decision::ordinary);
}

TEST(Tag36h11Video, EarlyViewMergesVerifiedSmallArrivalAndClearsItOnTheNextView) {
    CpuTag36h11VideoOptions enabled, disabled;
    enabled.returning_views_.emplace();
    disabled.returning_views_.emplace().guard_.check_early_arrivals_ = false;
    CpuTag36h11VideoDetector detector, reference;
    ASSERT_EQ(detector.initialize(enabled), Status::kOk);
    ASSERT_EQ(reference.initialize(disabled), Status::kOk);
    cv::Mat printed(720, 1280, CV_8U, cv::Scalar(190)),
            empty(printed.size(), CV_8U, cv::Scalar(83));
    paint_camera_print(printed, 361, 320);
    CpuVideoResult actual, ordinary;
    const auto alternate_views = [&] {
        for (int i = 0; i < 6; ++i) {
            for (const auto& view : {printed, empty}) {
                ASSERT_EQ(detector.detect(view, &actual), Status::kOk);
                ASSERT_EQ(reference.detect(view, &ordinary), Status::kOk);
            }
        }
    };
    alternate_views();

    cv::Mat background(printed.size(), CV_8U);
    cv::RNG rng(37717 + 43 + 24);
    for (int y = 0; y < background.rows; ++y) {
        auto* row = background.ptr<uchar>(y);
        for (int x = 0; x < background.cols; ++x)
            row[x] =
                    static_cast<uchar>(98 + 9 * x / background.cols + y / 145 + rng.uniform(-2, 3));
    }
    cv::Mat marker, paper(96, 96, CV_8U, cv::Scalar(129));
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(493, 80, marker);
    marker.convertTo(paper(cv::Rect(8, 8, 80, 80)), CV_8U, 43. / 255., 86.);
    const std::array<cv::Point2f, 4> sheet{{{0, 0}, {95, 0}, {95, 95}, {0, 95}}};
    const std::array<cv::Point2f, 4> rotated{{{48.813674F, 39.617662F},
                                              {78.032338F, 32.163674F},
                                              {84.086326F, 59.982338F},
                                              {56.267662F, 68.536326F}}};
    auto arrived = background.clone();
    const auto map = cv::getPerspectiveTransform(sheet.data(), rotated.data());
    cv::warpPerspective(paper, arrived, map, arrived.size(), cv::INTER_LINEAR,
                        cv::BORDER_TRANSPARENT);
    ASSERT_EQ(reference.detect(arrived, &ordinary), Status::kOk);
    EXPECT_TRUE(ordinary.detections_.ids_.empty());
    ASSERT_EQ(detector.detect(arrived, &actual), Status::kOk);
    ASSERT_EQ(actual.detections_.ids_, (std::vector<int>{493}));
    const std::vector<cv::Point2f> inside{
            {7.5F, 7.5F}, {87.5F, 7.5F}, {87.5F, 87.5F}, {7.5F, 87.5F}};
    std::vector<cv::Point2f> corners;
    cv::perspectiveTransform(inside, corners, map);
    for (std::size_t i = 0; i < corners.size(); ++i)
        EXPECT_LT(cv::norm(actual.detections_.corners_[0][i] - corners[i]), 1.);
    ASSERT_EQ(detector.detect(background, &actual), Status::kOk);
    EXPECT_TRUE(actual.detections_.ids_.empty());

    // A fresh stream must take the ordinary acquisition path again.
    detector.reset();
    ASSERT_EQ(detector.detect(arrived, &actual), Status::kOk);
    EXPECT_EQ(actual.detections_.ids_, ordinary.detections_.ids_);

    reference.reset();
    detector.reset();
    alternate_views();
    auto distinct_view = background.clone();
    paint_camera_print(distinct_view, 41, 384);
    ASSERT_EQ(reference.detect(distinct_view, &ordinary), Status::kOk);
    ASSERT_EQ(detector.detect(distinct_view, &actual), Status::kOk);
    ASSERT_EQ(ordinary.detections_.ids_, (std::vector<int>{41}));
    EXPECT_EQ(actual.detections_.ids_, ordinary.detections_.ids_);
    EXPECT_EQ(actual.detections_.corners_, ordinary.detections_.corners_);
}

TEST(Tag36h11Video, DistributedWitnessRequiresTexturedCurrentViewDuringStrongReturns) {
    using Guard = detail::CpuReturningViewGuard;
    for (bool enabled : {false, true}) {
        for (bool texture : {false, true}) {
            CpuReturningViewGuardOptions options;
            options.use_distributed_witness_ = enabled;
            Guard guard(options);
            cv::Mat backing(725, 1290, CV_8U);
            auto image = backing(cv::Rect(3, 2, 1280, 720));
            auto paint = [&](int view) {
                image.setTo(50 + 60 * view);
                if (texture)
                    image.rowRange(0, 180).setTo(80 + 60 * view);
                paint_camera_print(image, 15 + view, 320);
            };
            std::uint64_t original_generation = 0;
            for (int i = 0; i < 18; ++i) {
                paint(i % 3);
                const auto decision = guard.observe(image);
                if (i == 15)
                    original_generation = guard.generation();
                guard.record(image, camera_print_observation(15 + i % 3, 320),
                             decision == Guard::Decision::ordinary);
            }
            paint(0);
            for (int y = 1; y <= 4; ++y)
                for (int x = 1; x <= 4; ++x)
                    image(cv::Rect(x * image.cols / 5, y * image.rows / 5, 4, 4)).setTo(245);
            guard.observe(image);
            EXPECT_EQ(guard.generation() == original_generation, enabled && texture);
        }
    }
    CpuReturningViewGuardOptions invalid;
    invalid.witness_minimum_close_ = 49;
    EXPECT_FALSE(detail::valid_returning_view_guard(invalid));
    invalid = {};
    invalid.witness_minimum_contrast_ = 0;
    EXPECT_FALSE(detail::valid_returning_view_guard(invalid));
}

TEST(Tag36h11Video, ReusingAnEvictedCameraSlotGetsANewGeneration) {
    detail::CpuReturningViewGuard guard({});
    cv::Mat image(720, 1280, CV_8U);
    auto visit = [&](int level) {
        image.setTo(level);
        guard.observe(image);
        return std::make_pair(guard.slot(), guard.generation());
    };
    const auto first = visit(30);
    visit(70);
    visit(110);
    visit(150);
    EXPECT_EQ(visit(30), first);
    const auto replacement = visit(190);
    EXPECT_NE(replacement.first, first.first);
    EXPECT_GT(replacement.second, first.second);
    const auto restored = visit(70);
    EXPECT_NE(restored, replacement);
    EXPECT_GT(restored.second, replacement.second);
    image.create(720, 1264, CV_8U);
    EXPECT_EQ(visit(70).second, 1U);
}

TEST(Tag36h11Video, ReturningViewGuardExpiresOnContinuousFootage) {
    using Guard = detail::CpuReturningViewGuard;
    Guard guard({});
    cv::Mat image(720, 1280, CV_8U);
    for (int i = 0; i < 51; ++i) {
        const int view = i < 12 ? i % 3 : 0;
        image.setTo(50 + 65 * view);
        paint_camera_print(image, 303, 320);
        const auto decision = guard.observe(image);
        if (i == 11) {
            EXPECT_EQ(decision, Guard::Decision::known_view);
        }
        if (i > 40) {
            EXPECT_EQ(decision, Guard::Decision::ordinary);
        }
        guard.record(image, camera_print_observation(303, 320),
                     decision == Guard::Decision::ordinary);
    }
    EXPECT_FALSE(detail::valid_returning_view_guard([] {
        CpuReturningViewGuardOptions bad;
        bad.minimum_strong_returns_ = 13;
        return bad;
    }()));
}

TEST(Tag36h11Video, CameraReacquisitionVerifiesOldPositionAlongsideDistantSameId) {
    cv::Mat backing(729, 1303, CV_8UC1, cv::Scalar(19));
    auto image = backing(cv::Rect(5, 5, 1280, 720));
    ASSERT_FALSE(image.isContinuous());
    detail::CpuCameraReacquisition search({});
    observe_camera_cut(search, image);
    paint_camera_print(image, 73, 302);
    paint_camera_print(image, 73, 870);
    const auto ordinary = camera_print_observation(73, 870);
    const auto repeat = search.find(image, ordinary);
    ASSERT_TRUE(repeat);
    EXPECT_EQ(repeat->id_, 73);
    EXPECT_LT(cv::norm(repeat->corners_[0] - cv::Point2f(301.5F, 199.5F)), .8);
    EXPECT_EQ(ordinary.ids_, (std::vector<int>{73}));
    EXPECT_EQ(ordinary.corners_[0][0], cv::Point2f(869.5F, 199.5F));

    observe_camera_cut(search, image);
    paint_camera_print(image, 73, 870);
    EXPECT_FALSE(search.find(image, ordinary));

    observe_camera_cut(search, image);
    paint_camera_print(image, 73, 300);
    EXPECT_FALSE(search.find(image, camera_print_observation(73, 300)));
}

TEST(Tag36h11Video, CameraReacquisitionRejectsReplacementsAndDoesNotRenewRecoveredHistory) {
    cv::Mat image(720, 1280, CV_8UC1);
    detail::CpuCameraReacquisition search({});
    observe_camera_cut(search, image);
    paint_camera_print(image, 241, 300);
    paint_camera_print(image, 146, 870);
    const auto entrant = camera_print_observation(146, 870);
    EXPECT_FALSE(search.find(image, entrant));
    EXPECT_EQ(entrant.ids_, (std::vector<int>{146}));
    EXPECT_EQ(entrant.corners_[0][0], cv::Point2f(869.5F, 199.5F));

    observe_camera_cut(search, image);
    for (int frame = 3; frame <= 9; ++frame) {
        image.setTo((frame % 2) ? 172 : 125);
        if (frame % 2) {
            paint_camera_print(image, 73, 300);
        }
        const auto recovered = search.find(image, {});
        EXPECT_EQ(recovered.has_value(), frame == 3 || frame == 5 || frame == 7) << frame;
    }
}

TEST(Tag36h11Video, CameraReacquisitionInvalidatesGeometryAndCanBeDisabled) {
    cv::Mat image(720, 1280, CV_8UC1);
    detail::CpuCameraReacquisition search({});
    observe_camera_cut(search, image);
    cv::Mat altered_size(720, 1024, CV_8UC1, cv::Scalar(125));
    EXPECT_FALSE(search.find(altered_size, {}));
    paint_camera_print(image, 73, 300);
    EXPECT_FALSE(search.find(image, {}));

    observe_camera_cut(search, image);
    cv::Mat altered_type(image.size(), CV_8UC3, cv::Scalar(125, 125, 125));
    EXPECT_FALSE(search.find(altered_type, {}));
    paint_camera_print(image, 73, 300);
    EXPECT_FALSE(search.find(image, {}));

    observe_camera_cut(search, image);
    search.reset();
    paint_camera_print(image, 73, 300);
    EXPECT_FALSE(search.find(image, {}));

    CpuTag36h11VideoDetector video;
    CpuTag36h11VideoOptions options;
    options.camera_reacquisition_.reset();
    ASSERT_EQ(video.initialize(options), Status::kOk);
    CpuVideoResult output;
    ASSERT_EQ(video.detect(image, &output), Status::kOk);
    EXPECT_EQ(output.detections_.ids_, (std::vector<int>{73}));

    options.camera_reacquisition_.emplace();
    options.camera_reacquisition_->maximum_lag_frames_ =
            CpuCameraReacquisitionOptions::kMaximumLagFrames + 1;
    EXPECT_EQ(video.initialize(options), Status::kInvalidConfig);
    ASSERT_EQ(video.detect(image, &output), Status::kOk);
    EXPECT_EQ(output.detections_.ids_, (std::vector<int>{73}));
}

TEST(Tag36h11Video, SmallPrintSearchUsesCurrentPitchedPixelsAcrossCuts) {
    auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat storage(365, 652, CV_8UC1);
    auto gray = storage(cv::Rect(3, 2, 640, 360));
    const auto paint = [&](int level, int id) {
        for (int y = 0; y < gray.rows; ++y)
            for (int x = 0; x < gray.cols; ++x)
                gray.at<uchar>(y, x) = static_cast<uchar>(level + x / 24);
        if (id >= 0) {
            cv::Mat marker;
            dictionary.generateImageMarker(id, 24, marker);
            gray(cv::Rect(170, 100, 36, 36)).setTo(219);
            marker.copyTo(gray(cv::Rect(176, 106, 24, 24)));
        }
    };
    DetectorConfig config;
    CpuOptions options;
    configure_native_tiles(config, options);
    CpuDetector detector;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    detail::CpuCutPrintSearch search({});
    CpuResult result;
    paint(138, 73);
    EXPECT_TRUE(search.detect(gray, detector, result));
    EXPECT_FALSE(search.replaces_full_search());
    paint(180, 146);
    EXPECT_TRUE(search.detect(gray, detector, result));
    EXPECT_FALSE(search.replaces_full_search());
    paint(138, 241);
    ASSERT_TRUE(search.detect(gray, detector, result));
    ASSERT_TRUE(search.replaces_full_search());
    ASSERT_EQ(result.ids_, (std::vector<int>{241}));
    EXPECT_LT(cv::norm(result.corners_[0][0] - cv::Point2f(175.5F, 105.5F)), .6);
    paint(180, -1);
    EXPECT_FALSE(search.detect(gray, detector, result));
    search.reset();
    paint(138, 146);
    EXPECT_TRUE(search.detect(gray, detector, result));
    EXPECT_FALSE(search.replaces_full_search());
    CpuTag36h11VideoOptions invalid;
    invalid.cut_prints_->cuts_per_eight_frames_ = 9;
    CpuTag36h11VideoDetector video;
    EXPECT_EQ(video.initialize(invalid), Status::kInvalidConfig);
}

TEST(Tag36h11Video, RepeatedPrintBandsDecodeCurrentWordsAcrossPitchedRows) {
    cv::Mat storage(333, 660, CV_8UC1, cv::Scalar(19));
    auto image = storage(cv::Rect(8, 4, 640, 320));
    image.setTo(205);
    auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat tag;
    dictionary.generateImageMarker(218, 24, tag);
    for (int x : {50, 200, 400})
        tag.copyTo(image(cv::Rect(x, 118, 24, 24)));
    dictionary.generateImageMarker(74, 24, tag);
    tag.copyTo(image(cv::Rect(350, 118, 24, 24)));
    CpuResult seeds;
    for (int x : {50, 200}) {
        seeds.ids_.push_back(218);
        const float l = static_cast<float>(x) - .5F;
        seeds.corners_.push_back({{l, 117.5F}, {l + 24, 117.5F}, {l + 24, 141.5F}, {l, 141.5F}});
    }
    detail::CpuRepeatedPrintSearch search({});
    CpuDetector native;
    auto extra = search.detect(image, seeds, native);
    EXPECT_EQ(extra.ids_, (std::vector<int>{218, 218, 218}));
    CpuRepeatedPrintOptions limited;
    limited.maximum_rim_pixels_ = 64;
    detail::CpuRepeatedPrintSearch limited_search(limited);
    EXPECT_EQ(limited_search.detect(image, seeds, native).ids_, extra.ids_);
    EXPECT_TRUE(limited_search.detect(image, seeds, native, true).ids_.empty());
    image(cv::Rect(400, 118, 24, 24)).setTo(205);
    extra = search.detect(image, seeds, native);
    EXPECT_EQ(extra.ids_, (std::vector<int>{218, 218}));
    seeds.ids_[1] = 74;
    EXPECT_TRUE(search.detect(image, seeds, native).ids_.empty());
    CpuTag36h11VideoOptions options;
    CpuTag36h11VideoDetector video;
    options.repeated_prints_->minimum_relative_box_area_ = 1.1F;
    EXPECT_EQ(video.initialize(options), Status::kInvalidConfig);
    options.repeated_prints_->minimum_relative_box_area_ = 0.F;
    options.repeated_prints_->minimum_ring_matches_ = 33;
    EXPECT_EQ(video.initialize(options), Status::kInvalidConfig);
}

TEST(Tag36h11Video, PeriodicFieldChecksNativeWeakAndOddEdgeInsertions) {
    cv::Mat padded(248, 376, CV_8U, cv::Scalar(214));
    cv::Mat gray = padded(cv::Rect(5, 3, 357, 239));
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.at<uchar>(y, x) = ((x / 18 + y / 18) % 2 == 0) ? 44 : 208;
    ASSERT_TRUE(detail::matches_periodic_background(gray, 72));
    EXPECT_FALSE(detail::matches_periodic_background(gray, 0));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(42, 14, marker);
    // Both gray levels fall on the dark side of the field threshold.
    marker.convertTo(marker, CV_8U, 60. / 255., 15.);
    const auto background = gray.clone();
    marker.copyTo(gray(cv::Rect(2, 2, 14, 14)));
    EXPECT_FALSE(detail::matches_periodic_background(gray, 72));
    background.copyTo(gray);
    marker.copyTo(gray(cv::Rect(gray.cols - 14, gray.rows - 14, 14, 14)));
    EXPECT_FALSE(detail::matches_periodic_background(gray, 72));
}

TEST(Tag36h11Video, NoisyPeriodicFieldChecksBothBrightnessPhases) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(103, 36, marker);
    for (const cv::Size size : {cv::Size(1280, 720), cv::Size(1920, 1080)}) {
        cv::Mat field(size, CV_16S);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x)
                field.at<short>(y, x) = ((x / 9 + y / 9) % 2 == 0) ? 55 : 215;
        cv::Mat noise(size, CV_16S), gray;
        cv::RNG rng(static_cast<unsigned>(size.width));
        rng.fill(noise, cv::RNG::NORMAL, 0, 27);
        cv::add(field, noise, gray, cv::noArray(), CV_8U);
        ASSERT_TRUE(detail::matches_periodic_background(gray, 72));
        marker.copyTo(gray(cv::Rect(size.width - marker.cols, size.height - marker.rows,
                                    marker.cols, marker.rows)));
        EXPECT_FALSE(detail::matches_periodic_background(gray, 72));
    }
}

TEST(Tag36h11Video, SparseBoardDecodesCurrentPixelsAndKeepsUnexplainedInk) {
    CpuSparseBoardOptions options;
    detail::CpuSparseBoardSearch detector(options);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat gray(511, 769, CV_8U, cv::Scalar(228)), marker;
    dictionary.generateImageMarker(113, 112, marker);
    marker.copyTo(gray(cv::Rect(55, 70, 112, 112)));
    CpuResult detected;
    ASSERT_TRUE(detector.detect(gray, detected));
    ASSERT_EQ(detected.ids_, (std::vector<int>{113}));
    EXPECT_LT(cv::norm(detected.corners_[0][0] - cv::Point2f(54.5F, 69.5F)), 1);
    gray(cv::Rect(521, 313, 54, 60)).setTo(42);
    CpuResult partial;
    EXPECT_FALSE(detector.detect(gray, partial));
    EXPECT_EQ(partial.ids_, (std::vector<int>{113}));
    gray.setTo(228);
    CpuResult empty;
    EXPECT_FALSE(detector.detect(gray, empty));
    EXPECT_TRUE(empty.ids_.empty());
    options.guide_stride_px_ = 0;
    EXPECT_THROW(detail::CpuSparseBoardSearch invalid(options), std::invalid_argument);
}

TEST(Tag36h11Video, SparsePlaneReadsDisjointPrintsAcrossPitchedFrameChanges) {
    cv::Mat storage(726, 1293, CV_8U, cv::Scalar(13));
    auto image = storage(cv::Rect(5, 2, 1280, 720));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto paint = [&](int large_id, int tiny_id) {
        image.setTo(230);
        cv::Mat marker;
        dictionary.generateImageMarker(large_id, 168, marker);
        marker.copyTo(image(cv::Rect(211, 153, 168, 168)));
        dictionary.generateImageMarker(tiny_id, 24, marker);
        marker.copyTo(image(cv::Rect(837, 417, 24, 24)));
    };
    DetectorConfig config;
    CpuOptions options;
    configure_native_tiles(config, options);
    CpuDetector native;
    ASSERT_EQ(native.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    detail::CpuSparseBoardSearch search({});
    for (int i : {0, 1}) {
        paint(80 + i, 17 + i);
        CpuResult result;
        ASSERT_TRUE(search.detect_plane(image, &native, result));
        std::sort(result.ids_.begin(), result.ids_.end());
        EXPECT_EQ(result.ids_, (std::vector<int>{17 + i, 80 + i}));
    }
    // A small isolated dark patch can require the full fine search, even after reading the board.
    image(cv::Rect(580, 421, 16, 16)).setTo(28);
    CpuResult partial;
    EXPECT_FALSE(search.detect_plane(image, &native, partial));
    EXPECT_NE(std::find(partial.ids_.begin(), partial.ids_.end(), 81), partial.ids_.end());
}

TEST(Tag36h11Video, SparsePlaneHonorsCoverageLimitsAndRejectsInvalidOptions) {
    CpuSparseBoardOptions options;
    options.fine_plane_->maximum_small_crops_ = 0;
    EXPECT_THROW(detail::CpuSparseBoardSearch search(options), std::invalid_argument);
    options.fine_plane_.reset();
    detail::CpuSparseBoardSearch disabled(options);
    cv::Mat field(720, 1280, CV_8U, cv::Scalar(219));
    CpuResult result;
    EXPECT_FALSE(disabled.detect_plane(field, nullptr, result));
    options.fine_plane_.emplace();
    options.fine_plane_->minimum_frame_pixels_ = field.total() + 1;
    detail::CpuSparseBoardSearch capped(options);
    EXPECT_FALSE(capped.detect_plane(field, nullptr, result));
}

TEST(Tag36h11Video, SparseBoardIsolatedRotatedCropUsesNativeCoordinates) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(77, 100, marker);
    cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
    cv::Mat backing(503, 785, CV_8U, cv::Scalar(19));
    cv::Mat image = backing(cv::Rect(7, 5, 767, 489));
    image.setTo(232);
    marker.copyTo(image(cv::Rect(473, 267, 100, 100)));
    for (const bool direct : {false, true}) {
        CpuSparseBoardOptions options;
        options.decode_single_crop_ = direct;
        detail::CpuSparseBoardSearch search(options);
        CpuResult result;
        ASSERT_TRUE(search.detect(image, result));
        ASSERT_EQ(result.ids_, (std::vector<int>{77}));
        ASSERT_EQ(result.corners_.front().size(), 4U);
        EXPECT_LT(cv::norm(result.corners_.front()[0] - cv::Point2f(572.5F, 266.5F)), 1.0);
    }
}

TEST(Tag36h11Video, SparseBoardChecksLocalNoiseAndWeakEdgeMaterial) {
    CpuSparseBoardOptions options;
    detail::CpuSparseBoardSearch detector(options);
    cv::RNG rng(4902021);
    cv::Mat storage(493, 667, CV_8U, cv::Scalar(19));
    cv::Mat gray = storage(cv::Rect(5, 4, 653, 481));
    rng.fill(gray, cv::RNG::NORMAL, 171, 16);
    CpuResult noisy;
    ASSERT_TRUE(detector.detect(gray, noisy));
    EXPECT_TRUE(noisy.ids_.empty());

    options.minimum_noise_span_ = 0;
    detail::CpuSparseBoardSearch disabled(options);
    EXPECT_FALSE(disabled.detect(gray, noisy));
    auto weak = gray(cv::Rect(gray.cols - 36, gray.rows - 36, 36, 36));
    cv::subtract(weak, 17, weak);
    EXPECT_FALSE(detector.detect(gray, noisy));
    EXPECT_TRUE(noisy.ids_.empty());
    options.minimum_noise_span_ = 256;
    EXPECT_THROW(detail::CpuSparseBoardSearch invalid(options), std::invalid_argument);
    options.minimum_noise_span_ = 10;
    options.noise_window_scale_ = -1.;
    EXPECT_THROW(detail::CpuSparseBoardSearch invalid(options), std::invalid_argument);
}

TEST(Tag36h11Video, SparseInkChecksUnseenPixelsAndReadsNewPitchedFrames) {
    cv::Mat storage(490, 663, CV_8UC1, cv::Scalar(17));
    auto image = storage(cv::Rect(6, 5, 640, 480));
    image.setTo(218);
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dict.generateImageMarker(90, 40, marker);
    marker.copyTo(image(cv::Rect(90, 120, 40, 40)));
    const auto crop = detail::sparse_ink_region(image, {});
    ASSERT_TRUE(crop.contains(cv::Point(90, 120)));
    image.at<unsigned char>(381, 419) = 0;
    EXPECT_TRUE(detail::sparse_ink_region(image, {}).empty());
    image.at<unsigned char>(381, 419) = 218;
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(), Status::kOk);
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(image, &result), Status::kOk);
    ASSERT_EQ(result.detections_.ids_, (std::vector<int>{90}));
    EXPECT_EQ(result.roi_count_, 1U);
    EXPECT_LT(cv::norm(result.detections_.corners_[0][0] - cv::Point2f(89.5F, 119.5F)), 1);
    image.setTo(218);
    dict.generateImageMarker(452, 72, marker);
    marker.copyTo(image(cv::Rect(312, 248, 72, 72)));
    ASSERT_EQ(detector.detect(image, &result), Status::kOk);
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{452}));
    CpuTag36h11VideoOptions invalid;
    invalid.sparse_ink_->sample_rows_ = 0;
    EXPECT_EQ(detector.initialize(invalid), Status::kInvalidConfig);
    image.setTo(218);
    ASSERT_EQ(detector.detect(image, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST(Tag36h11Video, SparseInkRetainsWeakPrintWithBrightQuietZoneOutsideCrop) {
    cv::Mat backing(491, 670, CV_8UC1, cv::Scalar(80));
    cv::Mat gray = backing(cv::Rect(4, 5, 640, 480));
    gray.setTo(218);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat strong, weak;
    dictionary.generateImageMarker(90, 40, strong);
    dictionary.generateImageMarker(237, 22, weak);
    weak.convertTo(weak, CV_8U, 106. / 255., 149.);
    strong.copyTo(gray(cv::Rect(92, 128, 40, 40)));
    gray(cv::Rect(410, 305, 28, 28)).setTo(255);
    weak.copyTo(gray(cv::Rect(413, 308, 22, 22)));

    EXPECT_TRUE(detail::sparse_ink_region(gray, {}).empty());
    CpuTag36h11VideoDetector detector;
    CpuTag36h11VideoOptions options;
    options.sparse_ink_.reset();
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    CpuVideoResult ordinary;
    ASSERT_EQ(detector.detect(gray, &ordinary), Status::kOk);
    auto ids = ordinary.detections_.ids_;
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int>{90, 237}));

    ASSERT_EQ(detector.initialize(), Status::kOk);
    CpuVideoResult observed;
    ASSERT_EQ(detector.detect(gray, &observed), Status::kOk);
    ASSERT_EQ(observed.detections_.ids_.size(), 2U);
    EXPECT_EQ(observed.roi_count_, 2U);
    auto observed_ids = observed.detections_.ids_;
    std::sort(observed_ids.begin(), observed_ids.end());
    EXPECT_EQ(observed_ids, ids);
    for (std::size_t i = 0; i < observed.detections_.ids_.size(); ++i) {
        const cv::Point2f expected = observed.detections_.ids_[i] == 90
                                             ? cv::Point2f(91.5F, 127.5F)
                                             : cv::Point2f(412.5F, 307.5F);
        EXPECT_LT(cv::norm(observed.detections_.corners_[i][0] - expected), 1.e-4);
    }

    options.sparse_ink_.emplace();
    options.sparse_ink_->regional_prints_ = false;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    CpuVideoResult single_crop;
    ASSERT_EQ(detector.detect(gray, &single_crop), Status::kOk);
    EXPECT_EQ(single_crop.detections_.ids_, ordinary.detections_.ids_);
    EXPECT_EQ(single_crop.detections_.corners_, ordinary.detections_.corners_);
}

TEST(Tag36h11Video, CompactBoardUsesCurrentPitchedPixelsAndOrderedNativeCorners) {
    CpuTag36h11VideoOptions options;
    options.max_local_plane_pixels_ = 0;
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    cv::Mat backing(729, 1043, CV_8UC1, cv::Scalar(12));
    cv::Mat gray = backing(cv::Rect(9, 3, 1024, 720));
    gray.setTo(218);
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    for (int i = 0; i < 20; ++i) {
        cv::Mat tag;
        dict.generateImageMarker(322 - i * 9, 24, tag);
        tag.copyTo(gray(cv::Rect(315 + (i % 5) * 32, 235 + (i / 5) * 32, 24, 24)));
    }
    CpuVideoResult out;
    ASSERT_EQ(detector.detect(gray, &out), Status::kOk);
    ASSERT_EQ(out.detections_.ids_.size(), 20U);
    for (std::size_t i = 0; i < out.detections_.ids_.size(); ++i) {
        const int index = (322 - out.detections_.ids_[i]) / 9;
        ASSERT_GE(index, 0);
        ASSERT_LT(index, 20);
        const cv::Point2f top_left(314.5F + (index % 5) * 32, 234.5F + (index / 5) * 32);
        EXPECT_LT(cv::norm(out.detections_.corners_[i][0] - top_left), 1);
    }
    cv::Mat isolated;
    dict.generateImageMarker(491, 144, isolated);
    isolated.copyTo(gray(cv::Rect(742, 440, 144, 144)));
    ASSERT_EQ(detector.detect(gray, &out), Status::kOk);
    EXPECT_EQ(out.detections_.ids_.size(), 21U);
    EXPECT_NE(std::find(out.detections_.ids_.begin(), out.detections_.ids_.end(), 491),
              out.detections_.ids_.end());
    gray.setTo(218);
    for (int y = 220; y < 380; y += 8)
        for (int x = 310; x < 470; x += 8)
            if (((x - 310) / 8 + (y - 220) / 8) % 2)
                gray(cv::Rect(x, y, 8, 8)).setTo(12);
    ASSERT_EQ(detector.detect(gray, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
    options.compact_board_->minimum_fill_ratio_ = 0;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    gray.setTo(235);
    ASSERT_EQ(detector.detect(gray, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
}

TEST(Tag36h11Video, TexturedBoundaryKeepsInteriorPrintsOnPitchedFrames) {
    cv::Mat storage(489, 667, CV_8UC1, cv::Scalar(125));
    auto view = storage(cv::Rect(4, 3, 640, 480));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat tag;
    dictionary.generateImageMarker(23, 72, tag);
    tag.convertTo(tag, CV_8U, .61, 19);
    tag(cv::Rect(4, 0, 68, 72)).copyTo(view(cv::Rect(0, 113, 68, 72)));
    dictionary.generateImageMarker(74, 64, tag);
    tag.convertTo(tag, CV_8U, .61, 19);
    tag.copyTo(view(cv::Rect(300, 201, 64, 64)));
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(), Status::kOk);
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(view, &result), Status::kOk);
    auto ids = result.detections_.ids_;
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int>{23, 74}));
    CpuTag36h11VideoOptions invalid;
    invalid.textured_boundary_->cell_radii_px_[0] = 0;
    EXPECT_EQ(detector.initialize(invalid), Status::kInvalidConfig);
    view.setTo(125);
    ASSERT_EQ(detector.detect(view, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST(Tag36h11Video, FineBoundaryRetainsAnInteriorPrintAndValidatesNewConfiguration) {
    auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat storage(490, 657, CV_8UC1, cv::Scalar(210));
    auto view = storage(cv::Rect(6, 5, 640, 480));
    cv::Mat tag;
    dictionary.generateImageMarker(23, 72, tag);
    tag(cv::Rect(4, 0, 68, 72)).copyTo(view(cv::Rect(0, 113, 68, 72)));
    dictionary.generateImageMarker(74, 40, tag);
    tag.copyTo(view(cv::Rect(314, 198, 40, 40)));
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(), Status::kOk);
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(view, &result), Status::kOk);
    auto ids = result.detections_.ids_;
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int>{23, 74}));
    CpuTag36h11VideoOptions invalid;
    invalid.fine_boundary_->minimum_bright_percent_ = 110;
    EXPECT_NE(detector.initialize(invalid), Status::kOk);
    view(cv::Rect(314, 198, 40, 40)).setTo(210);
    ASSERT_EQ(detector.detect(view, &result), Status::kOk);
    EXPECT_EQ(result.detections_.ids_, std::vector<int>{23});
}

TEST(Tag36h11Video, PanningViewDecodesCurrentCornersAndForgetsRemovedPrints) {
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(), Status::kOk);
    cv::Mat scene(230, 500, CV_8UC1);
    cv::RNG(2871).fill(scene, cv::RNG::UNIFORM, 80, 180);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(29, 48, marker);
    scene(cv::Rect(176, 66, 64, 64)).setTo(230);
    marker.copyTo(scene(cv::Rect(184, 74, 48, 48)));
    CpuVideoResult frame;
    for (int i = 0; i < 5; ++i) {
        const auto view = scene(cv::Rect(20 - 3 * i, 15 - i, 380, 200));
        ASSERT_EQ(detector.detect(view, &frame), Status::kOk);
        ASSERT_EQ(frame.detections_.ids_, std::vector<int>{29});
        const auto& q = frame.detections_.corners_.front();
        const auto center = (q[0] + q[1] + q[2] + q[3]) * .25F;
        EXPECT_NEAR(center.x, 187.5 + 3 * i, 1);
        EXPECT_NEAR(center.y, 82.5 + i, 1);
    }
    scene(cv::Rect(176, 66, 64, 64)).setTo(180);
    ASSERT_EQ(detector.detect(scene(cv::Rect(5, 10, 380, 200)), &frame), Status::kOk);
    EXPECT_TRUE(frame.detections_.ids_.empty());
    detector.reset();
    CpuTag36h11VideoOptions invalid;
    invalid.panning_field_->minimum_gain_percent_ = 0;
    EXPECT_NE(detector.initialize(invalid), Status::kOk);
    ASSERT_EQ(detector.detect(scene, &frame), Status::kOk);
    EXPECT_TRUE(frame.detections_.ids_.empty());
}

TEST(Tag36h11Video, DenseFieldVerifiesNewFramesOnPitchedInputAndRejectsInvalidOptions) {
    CpuTag36h11VideoOptions options;
    options.dense_field_->minimum_frame_pixels_ = 0;
    options.dense_field_->minimum_probe_frame_pixels_ = 0;
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    cv::Mat padded(260, 540, CV_8UC1, cv::Scalar(200));
    cv::Mat gray = padded(cv::Rect(7, 3, 512, 250));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    for (int i = 0; i < 15; ++i) {
        cv::Mat marker;
        dictionary.generateImageMarker(10 + i, 24, marker);
        marker.copyTo(gray(cv::Rect(20 + (i % 5) * 34, 15 + (i / 5) * 34, 24, 24)));
    }
    CpuVideoResult observed;
    ASSERT_EQ(detector.detect(gray, &observed), Status::kOk);
    EXPECT_EQ(observed.detections_.ids_.size(), 15U);
    ASSERT_EQ(detector.detect(gray, &observed), Status::kOk);
    EXPECT_EQ(observed.detections_.ids_.size(), 15U);
    gray.setTo(200);
    ASSERT_EQ(detector.detect(gray, &observed), Status::kOk);
    EXPECT_TRUE(observed.detections_.ids_.empty());
    detector.reset();
    options.dense_field_->minimum_tags_ = 1;
    EXPECT_NE(detector.initialize(options), Status::kOk);
}

TEST(Tag36h11Video, DenseCropPatchFindsFaintSmallPrintsAcrossSamplingPhases) {
    CpuDenseFieldOptions options;
    options.minimum_probe_frame_pixels_ = 0;
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    int acquired = 0;
    for (int shift = 0; shift < 16; ++shift) {
        cv::Mat storage(266, 410, CV_8UC1, cv::Scalar(210));
        auto gray = storage(cv::Rect(5, 3, 400, 256));
        for (int i = 0; i < 16; ++i) {
            cv::Mat marker, small;
            dictionary.generateImageMarker(64 + i, 64, marker);
            cv::resize(marker, small, {12, 12}, 0, 0, cv::INTER_AREA);
            const int left = 44 + 65 * (i % 5) + shift % 4;
            const int top = 44 + 49 * (i / 5) + shift / 4;
            small.convertTo(gray(cv::Rect(left, top, 12, 12)), CV_8U, 25.0 / 255, 185);
        }
        detail::CpuDenseFieldSearch ordinary_probe(options);
        detail::CpuDenseFieldSearch patch_probe(options, 11);
        CpuVideoResult ordinary, expected, observed;
        ordinary.full_frame_ = true;
        const bool found = ordinary_probe.discover(gray, ordinary, expected);
        EXPECT_EQ(patch_probe.discover(gray, ordinary, observed), found) << shift;
        acquired += found;
        EXPECT_EQ(observed.detections_.ids_, expected.detections_.ids_);
        EXPECT_EQ(observed.detections_.corners_, expected.detections_.corners_);
    }
    EXPECT_GE(acquired, 12);
    CpuTag36h11VideoOptions invalid;
    invalid.returning_views_.emplace();
    CpuTag36h11VideoDetector detector;
    for (const int contrast : {-1, 256}) {
        invalid.returning_views_->dense_probe_patch_contrast_ = contrast;
        EXPECT_EQ(detector.initialize(invalid), Status::kInvalidConfig);
    }
}

TEST(Tag36h11Video, EmptyBoundaryReferenceFindsFirstPrintOnNewTexturedPixels) {
    CpuRegisteredRegionOptions options;
    options.minimum_frame_pixels_ = 1;
    CpuVideoResult out;
    cv::Mat storage(289, 526, CV_8UC1);
    cv::RNG(49215).fill(storage, cv::RNG::UNIFORM, 30, 195);
    auto view = [&](int step) { return storage(cv::Rect(6 + 2 * step, 4 + step, 500, 276)); };
    detail::CpuRegisteredRegionSearch registered(options);
    registered.observe_empty(view(0));
    auto changed = view(1).clone();
    changed(cv::Rect(175, 89, 90, 90)).setTo(224);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(489, 64, marker);
    marker.copyTo(changed(cv::Rect(188, 102, 64, 64)));
    ASSERT_TRUE(registered.detect(changed, out));
    EXPECT_EQ(out.detections_.ids_, (std::vector<int>{489}));
    registered.record(out.detections_, changed.size());
    ASSERT_TRUE(registered.detect(view(2), out));
    EXPECT_TRUE(out.detections_.ids_.empty());
    options.use_large_empty_reference_ = false;
    detail::CpuRegisteredRegionSearch disabled(options);
    disabled.observe_empty(view(0));
    EXPECT_FALSE(disabled.detect(changed, out));
}

TEST(Tag36h11Video, RegisteredMotionRechecksEntryAndRemovalOnPitchedFrames) {
    CpuRegisteredRegionOptions options;
    options.minimum_frame_pixels_ = 0;
    options.anchor_interval_ = 2;
    detail::CpuRegisteredRegionSearch detector(options);
    cv::Mat backing(370, 683, CV_8UC1);
    cv::RNG(8721).fill(backing, cv::RNG::UNIFORM, 40, 210);
    cv::Mat frame = backing(cv::Rect(9, 5, 641, 351)).clone();
    CpuVideoResult result;
    EXPECT_FALSE(detector.detect(frame, result));
    frame.setTo(0);  // The detector owns the sampled reference after return.
    // Advance the camera over the same textured scene. Render on a separate
    // pitched view so the following frame genuinely removes the marker.
    cv::Mat storage(357, 658, CV_8UC1);
    cv::Mat changed = storage(cv::Rect(3, 2, 641, 351));
    backing(cv::Rect(7, 6, 641, 351)).copyTo(changed);
    changed(cv::Rect(278, 132, 66, 66)).setTo(235);
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 95, 48, marker);
    marker.copyTo(changed(cv::Rect(287, 141, 48, 48)));
    ASSERT_TRUE(detector.detect(changed, result));
    ASSERT_EQ(result.detections_.ids_, std::vector<int>{95});
    detector.record(result.detections_, changed.size());
    ASSERT_TRUE(detector.detect(backing(cv::Rect(5, 7, 641, 351)), result));
    EXPECT_TRUE(result.detections_.ids_.empty());
    EXPECT_TRUE(detector.needs_full_refresh());
    detector.reset();
    EXPECT_FALSE(detector.detect(changed, result));
    options.search_radius_px_ = options.maximum_shift_px_ + 1;
    EXPECT_THROW(detail::CpuRegisteredRegionSearch invalid(options), std::invalid_argument);
}

TEST(Tag36h11Video, TranslatedReferenceWithKnownTagsUsesOrdinaryAcquisition) {
    CpuRegisteredRegionOptions options;
    options.minimum_empty_reference_pixels_ = 1;
    detail::CpuRegisteredRegionSearch detector(options);
    cv::Mat backdrop(269, 454, CV_8U);
    cv::RNG(24187).fill(backdrop, cv::RNG::UNIFORM, 15, 238);
    const cv::Size size(410, 241);
    const auto view = [&](int x) { return backdrop(cv::Rect(cv::Point(x, 7), size)); };
    CpuVideoResult out;
    ASSERT_FALSE(detector.detect(view(1), out));
    EXPECT_FALSE(detector.detect(view(2), out));  // No ordinary empty result has been recorded yet.
    CpuResult ordinary;
    ordinary.ids_.push_back(17);
    ordinary.corners_ = {{{60, 80}, {110, 80}, {110, 130}, {60, 130}}};
    detector.record(ordinary, size);
    EXPECT_FALSE(detector.detect(view(4), out));
    detector.record({}, size);
    ASSERT_TRUE(detector.detect(view(6), out));
    EXPECT_TRUE(out.detections_.ids_.empty());
}

TEST(Tag36h11Video, RegisteredCropReadsTwoInstancesOfOneCode) {
    cv::Mat storage(207, 367, CV_8U, cv::Scalar(240));
    cv::Mat crop = storage(cv::Rect(7, 5, 333, 189));
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 213, 72, marker);
    marker.copyTo(crop(cv::Rect(31, 51, 72, 72)));
    marker.copyTo(crop(cv::Rect(206, 68, 72, 72)));
    CpuResult result;
    detail::read_registered_prints(crop, result);
    ASSERT_EQ(result.ids_, (std::vector<int>{213, 213}));
    EXPECT_GT(cv::norm(result.corners_[0][0] - result.corners_[1][0]), 150);
    CpuResult thin;
    detail::read_registered_prints(crop.col(0), thin);
    EXPECT_TRUE(thin.ids_.empty());
}

TEST(Tag36h11Video, RegisteredRetryReadsReplacementAndRejectsRemovedPrint) {
    cv::Mat padded(98, 153, CV_8U, cv::Scalar(230));
    cv::Mat frame = padded(cv::Rect(3, 4, 133, 81));
    const cv::Rect next(40, 24, 32, 32);
    const std::vector<cv::Point2f> previous = {
            {37.5F, 22.5F}, {69.5F, 22.5F}, {69.5F, 54.5F}, {37.5F, 54.5F}};
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 321, next.width,
            marker);
    marker.copyTo(frame(next));
    CpuResult result;
    ASSERT_TRUE(detail::recover_registered_print(frame, previous, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{321}));
    frame.setTo(230);
    CpuResult empty;
    EXPECT_FALSE(detail::recover_registered_print(frame, previous, empty));
    EXPECT_TRUE(empty.ids_.empty());
}

TEST(Tag36h11Video, IndependentNoiseDoesNotEstablishCameraMotion) {
    CpuRegisteredRegionOptions options;
    options.minimum_frame_pixels_ = 0;
    options.minimum_local_change_ = 1;
    detail::CpuRegisteredRegionSearch detector(options);
    options.minimum_frame_pixels_ = 6000000;
    options.minimum_empty_reference_pixels_ = 1;
    detail::CpuRegisteredRegionSearch empty_reference(options);
    cv::Mat frame(359, 645, CV_8U);
    CpuVideoResult result;
    cv::RNG rng(61983);
    for (int i = 0; i < 32; ++i) {
        rng.fill(frame, cv::RNG::NORMAL, 160, 2);
        EXPECT_FALSE(detector.detect(frame, result));
        EXPECT_FALSE(empty_reference.detect(frame, result));
        empty_reference.record({}, frame.size());
    }
}

namespace {
TEST(Tag36h11Video, PrintedBoardRetainsNeighborAndIsolatedCodesAcrossSceneChanges) {
    CpuTag36h11VideoOptions options;
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    cv::Mat storage(1090, 1632, CV_8U, cv::Scalar(23));
    cv::Mat frame = storage(cv::Rect(7, 5, 1600, 1080));
    frame.setTo(90);
    frame.colRange(0, 460).setTo(18);
    frame(cv::Rect(470, 130, 950, 760)).setTo(239);
    const auto empty = frame.clone();
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto put = [&](int id, int side, cv::Point origin) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, side, marker);
        marker.copyTo(frame(cv::Rect(origin, marker.size())));
    };
    put(91, 168, {530, 224});
    put(68, 168, {740, 224});
    put(357, 168, {530, 434});
    frame(cv::Rect(42, 40, 84, 84)).setTo(244);
    put(484, 40, {64, 62});
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    auto ids = result.detections_.ids_;
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int>{68, 91, 357, 484}));
    EXPECT_TRUE(result.full_frame_);
    empty.copyTo(frame);
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
    put(391, 168, {530, 224});
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{391}));
    options.printed_board_->rail_sample_spacing_px_ = -1;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    options.printed_board_->rail_sample_spacing_px_ = 0;
    EXPECT_EQ(detector.initialize(options), Status::kOk);
    options.printed_board_->minimum_light_luma_ = options.printed_board_->maximum_dark_luma_;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    detector.reset();
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{391}));
}

TEST(Tag36h11Video, ContrastCompanionScaleIsLocalToTheLargeProfileAndReconfigurationIsAtomic) {
    CpuTag36h11VideoOptions options;
    EXPECT_FLOAT_EQ(options.effective_large_marker_length_ratio(), .06F);
    EXPECT_FLOAT_EQ(tag36h11_search_config(Tag36h11Search::kBoundaryGuide)
                            .detector_.min_marker_length_ratio_original_img_,
                    .05F);
    EXPECT_FLOAT_EQ(tag36h11_search_config(Tag36h11Search::kSourceGrid)
                            .detector_.min_marker_length_ratio_original_img_,
                    .05F);
    options.contrast_regions_->default_marker_length_ratio_ = .05F;
    EXPECT_FLOAT_EQ(options.effective_large_marker_length_ratio(), .05F);
    options.contrast_regions_.emplace();
    options.large_.detector_.min_marker_length_ratio_original_img_ = .07F;
    EXPECT_FLOAT_EQ(options.effective_large_marker_length_ratio(), .07F);
    options.contrast_regions_.reset();
    EXPECT_FLOAT_EQ(options.effective_large_marker_length_ratio(), .07F);
    options.large_.detector_.min_marker_length_ratio_original_img_ = .05F;
    EXPECT_FLOAT_EQ(options.effective_large_marker_length_ratio(), .05F);

    CpuTag36h11VideoDetector detector;
    options.max_local_plane_pixels_ = 0;
    options.contrast_regions_.emplace();
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    const cv::Mat blank(128, 256, CV_8UC1, cv::Scalar(140));
    CpuVideoResult result;
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    ASSERT_TRUE(result.full_frame_);
    options.contrast_regions_->default_marker_length_ratio_ = -1;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_FALSE(result.full_frame_);
}

TEST(Tag36h11Video, ContrastRegionsVerifyEachPrintAndKeepAmbiguousCurrentCandidates) {
    CpuContrastRegionOptions options;
    options.sample_step_px_ = 8;
    detail::CpuContrastRegionSearch search(options);
    cv::Mat owner(736, 980, CV_8UC1, cv::Scalar(13));
    auto frame = owner(cv::Rect(9, 6, 960, 720));
    frame.setTo(140);
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 247, 128, marker);
    auto draw = [&](int x, int y) {
        frame(cv::Rect(x - 12, y - 12, 152, 152)).setTo(240);
        marker.copyTo(frame(cv::Rect(x, y, 128, 128)));
    };
    draw(83, 73);
    draw(591, 410);
    CpuVideoResult result;
    ASSERT_TRUE(search.detect(frame, result));
    EXPECT_EQ(result.detections_.ids_, std::vector<int>({247, 247}));
    EXPECT_TRUE(result.full_frame_);

    // One unexplained dark patch requires ordinary acquisition. The already verified
    // prints can still supplement its result, including separate instances of one ID.
    frame(cv::Rect(360, 230, 54, 88)).setTo(5);
    EXPECT_FALSE(search.detect(frame, result));
    CpuVideoResult fallback;
    search.supplement(frame, fallback);
    EXPECT_EQ(fallback.detections_.ids_, std::vector<int>({247, 247}));
    search.supplement(frame, fallback);
    EXPECT_EQ(fallback.detections_.ids_.size(), 2U);

    frame.setTo(140);
    EXPECT_FALSE(search.detect(frame, result));
    CpuVideoResult blank;
    search.supplement(frame, blank);
    EXPECT_TRUE(blank.detections_.ids_.empty());
    options.sample_step_px_ = 0;
    EXPECT_THROW(detail::CpuContrastRegionSearch invalid(options), std::invalid_argument);
}

TEST(Tag36h11Video, TranslationEvidenceUsesVisiblePitchedGrayPixelsAndResetsOnCuts) {
    detail::CpuVideoAlignment alignment;
    CpuVideoAlignmentOptions options;
    cv::RNG random(61117);
    cv::Mat pixels(240, 334, CV_8UC1);
    random.fill(pixels, cv::RNG::UNIFORM, 0, 256);
    const auto first = pixels(cv::Rect(8, 12, 300, 196));
    const auto shifted = pixels(cv::Rect(14, 16, 300, 196));
    EXPECT_FALSE(alignment.observe(first, options));
    EXPECT_TRUE(alignment.observe(first, options));
    EXPECT_TRUE(alignment.observe(shifted, options));
    EXPECT_TRUE(alignment.observe(first, options));
    cv::Mat cut(first.size(), CV_8UC1);
    random.fill(cut, cv::RNG::UNIFORM, 0, 256);
    EXPECT_FALSE(alignment.observe(cut, options));
    EXPECT_TRUE(alignment.observe(cut, options));
    alignment.reset();
    EXPECT_FALSE(alignment.observe(cut, options));
    EXPECT_FALSE(alignment.observe(cut(cv::Rect(0, 0, 8, 8)), options));
    EXPECT_FALSE(alignment.observe(cut, options));
}

TEST(Tag36h11Video, ReducedExposureRequiresCurrentContrastAndEdges) {
    CpuCameraTextureOptions options;
    detail::CameraTexture texture{40, 80, 25};
    EXPECT_FALSE(texture.supports(options));
    EXPECT_TRUE(texture.supports_exposure_drop(options));
    texture.low_ = 41;
    EXPECT_FALSE(texture.supports_exposure_drop(options));
    texture.low_ = 38;
    texture.edges_per_mille_ = 24;
    EXPECT_FALSE(texture.supports_exposure_drop(options));
    texture = {5, 16, 25};
    EXPECT_FALSE(texture.supports_exposure_drop(options));
    texture.low_ = 4;
    EXPECT_TRUE(texture.supports_exposure_drop(options));
}

TEST(Tag36h11Video, AlignedCameraRetriesCurrentSmallPrintAfterFirstCut) {
    CpuTag36h11VideoOptions options;
    options.max_local_plane_pixels_ = 320U * 180U / 9U + 100;
    options.stationary_field_.reset();
    options.dense_field_.reset();
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);

    cv::Mat scene(180, 320, CV_8U);
    cv::RNG(391).fill(scene, cv::RNG::UNIFORM, 4, 244);
    scene(cv::Rect(93, 55, 62, 64)).setTo(128);
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    CpuVideoResult result;
    for (int id : {27, 41}) {
        cv::Mat image = scene.clone(), marker;
        dict.generateImageMarker(id, 20, marker);
        marker.convertTo(image(cv::Rect(109, 73, 20, 20)), CV_8U, 128. / 255.);
        ASSERT_EQ(detector.detect(image, &result), Status::kOk);
        EXPECT_EQ(result.detections_.ids_, std::vector<int>{id});
    }
    ASSERT_EQ(detector.detect(scene, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST(Tag36h11Video, continues_small_print_acquisition_after_unaligned_frames) {
    CpuTag36h11VideoOptions options;
    options.max_local_plane_pixels_ = 320U * 180U / 9U + 100;
    options.stationary_field_.reset();
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    cv::aruco::generateImageMarker(dictionary, 27, 24, marker);
    CpuVideoResult result;
    for (const int background : {96, 208, 208}) {
        cv::Mat image(180, 320, CV_8U), print;
        cv::RNG noise(static_cast<std::uint64_t>(background));
        noise.fill(image, cv::RNG::UNIFORM, 4, 244);
        image(cv::Rect(93, 55, 54, 56)).setTo(background);
        marker.convertTo(print, CV_8U, background / 255.0);
        print.copyTo(image(cv::Rect(107, 71, 24, 24)));
        ASSERT_EQ(detector.detect(image, &result), Status::kOk);
        EXPECT_TRUE(result.full_frame_);
        EXPECT_EQ(result.detections_.ids_, std::vector<int>{27});
    }
    cv::Mat blank(180, 320, CV_8U, cv::Scalar(208));
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
    options.cut_small_exit_side_px_ = 20;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    detector.reset();
    ASSERT_EQ(detector.detect(blank, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}

TEST(Tag36h11Video, AppliesActualSamplePlaneBudgetAndResetsReturningStreams) {
    CpuTag36h11VideoDetector detector;
    CpuVideoResult result;
    const cv::Mat small(64, 64, CV_8UC1, cv::Scalar(255));
    const cv::Mat medium(64, 66, CV_8UC1, cv::Scalar(255));
    const cv::Mat large(100, 100, CV_8UC1, cv::Scalar(255));
    EXPECT_EQ(detector.detect(small, &result), Status::kNotInitialized);
    CpuTag36h11VideoOptions options;
    options.cut_exposure_.reset();
    options.stationary_field_.reset();
    options.max_local_plane_pixels_ = 32U * 32U;
    options.local_.video_.refresh_interval_ = 1;
    options.medium_.video_.refresh_interval_ = 2;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    auto check = [&](const cv::Mat& image, bool full) {
        ASSERT_EQ(detector.detect(image, &result), Status::kOk);
        EXPECT_TRUE(result.detections_.ids_.empty());
        EXPECT_EQ(result.full_frame_, full);
    };
    check(small, true);
    check(small, true);
    check(medium, true);
    check(medium, false);
    check(medium, true);
    check(large, true);
    check(large, false);
    check(small, true);
    check(large, true);
    check(large, false);
    EXPECT_EQ(detector.detect(cv::Mat{}, &result), Status::kInvalidImage);
    check(large, true);
    check(large, false);
    detector.reset();
    check(large, true);
    options.large_.video_.refresh_interval_ = 0;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    check(large, false);
    options.large_.video_.refresh_interval_ = 30;
    options.local_.video_.detector_options_.candidate_box_stride_px_ = 3;
    EXPECT_EQ(detector.initialize(options), Status::kInvalidConfig);
    options.local_.video_.detector_options_.candidate_box_stride_px_ = 2;
    options.max_local_plane_pixels_ = 0;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    check(small, true);
    check(small, false);
}
}  // namespace
}  // namespace aruco3cuda::cpu
