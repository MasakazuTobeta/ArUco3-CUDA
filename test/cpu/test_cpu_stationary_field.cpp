// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "cpu_directional_field.hpp"
#include "cpu_field_samples.hpp"
#include "cpu_small_field_reference.hpp"
#include "cpu_stationary_edge_geometry.hpp"
#include "cpu_stationary_field_search.hpp"
#include "cpu_stationary_noise_search.hpp"
#include "cpu_tag36h11_video.hpp"
#include "grid_alignment.hpp"
#include "stationary_print_search.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>

namespace aruco3cuda::cpu {
namespace {
TEST(CpuStationaryField, NoiseGuidePreservesPitchedCellsRoundingTiesAndOutputBorders) {
    cv::RNG random(919369);
    for (int cols : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
        SCOPED_TRACE(cols);
        constexpr int height = 5;
        cv::Mat source(8 * height + 12, 8 * cols + 19, CV_8UC1);
        auto frame = source(cv::Rect(3, 4, cols * 8 + 5, height * 8 + 3));
        for (int pattern = 0; pattern < 4; ++pattern) {
            random.fill(source, cv::RNG::UNIFORM, 0, 256);
            if (pattern == 0 || pattern == 1)
                frame.setTo(255 * pattern);
            if (pattern == 2)
                for (int y = 0; y < frame.rows; ++y)
                    for (int x = 0; x < frame.cols; ++x)
                        frame.at<uchar>(y, x) = 133 + (x % 8 < 4);
            for (int sampled_rows : {4, 8}) {
                cv::Mat storage(height + 4, cols + 9, CV_8UC1, cv::Scalar(215));
                auto guide = storage(cv::Rect(3, 2, cols, height));
                auto expected = storage.clone();
                if (sampled_rows == 4)
                    detail::noise_grid::sample_guide<4>(frame, guide);
                else
                    detail::noise_grid::sample_guide<8>(frame, guide);
                for (int y = 0; y < height; ++y) {
                    for (int x = 0; x < cols; ++x) {
                        int sum = 0;
                        for (int dy = 0; dy < 8; ++dy)
                            if (sampled_rows == 8 || dy % 2 == 1)
                                for (int dx = 0; dx < 8; ++dx)
                                    sum += frame.at<uchar>(8 * y + dy, 8 * x + dx);
                        expected.at<uchar>(y + 2, x + 3) =
                                (sum + 4 * sampled_rows) / (8 * sampled_rows);
                    }
                }
                EXPECT_EQ(cv::norm(storage, expected, cv::NORM_INF), 0.);
            }
        }
    }
}

TEST(CpuStationaryField, SamplesCentralPixelsExactlyAtVectorBoundaries) {
    cv::RNG random(96341251);
    for (int cols : {15, 16, 17, 31, 32, 33, 319, 320, 321}) {
        SCOPED_TRACE(cols);
        cv::Mat source(33, 4 * cols + 17, CV_8UC1);
        random.fill(source, cv::RNG::UNIFORM, 0, 256);
        const auto view = source(cv::Rect(5, 4, 4 * cols, 24));
        cv::Mat storage(10, cols + 9, CV_8UC1, cv::Scalar(218));
        auto guide = storage(cv::Rect(3, 2, cols, 6));
        square_tag::sample_area4(view, guide);
        auto expected = cv::Mat(storage.size(), CV_8UC1, cv::Scalar(218));
        for (int y = 0; y < guide.rows; ++y) {
            const auto* a = view.ptr<uchar>(4 * y + 1);
            const auto* b = view.ptr<uchar>(4 * y + 2);
            for (int x = 0; x < cols; ++x) {
                const int i = 4 * x + 1;
                expected.at<uchar>(y + 2, x + 3) = (a[i] + a[i + 1] + b[i] + b[i + 1] + 2) / 4;
            }
        }
        EXPECT_EQ(cv::norm(storage, expected, cv::NORM_INF), 0.);
    }
    cv::Mat guide(4, 4, CV_8UC1);
    square_tag::sample_area4(cv::Mat(9, 3, CV_8UC1), guide);
    EXPECT_TRUE(guide.empty());
}

TEST(CpuStationaryField, ResolvesPaperOverTextureAndPreservesIndependentInk) {
    namespace family = aruco3cuda::apriltag_small_cpu;
    family::VideoConfig config;
    family::StationaryPrintConfig settings;
    settings.regional_texture_search_ = true;
    settings.bright_surround_margin_ratio_ = .25F;

    cv::Mat background(376, 528, CV_8U);
    for (int y = 0; y < background.rows; ++y)
        for (int x = 0; x < background.cols; ++x)
            background.at<uchar>(y, x) = static_cast<uchar>(
                    135 + 32 * std::sin(.03 * x + .023 * y) + 17 * std::cos(.055 * y));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto attach = [&](cv::Mat& frame, int id, cv::Rect paper, cv::Rect print) {
        frame(paper).setTo(145);
        cv::Mat marker;
        dictionary.generateImageMarker(id, print.width, marker);
        marker.convertTo(frame(print), CV_8U, 25. / 255., 120.);
    };
    for (const double noise : {0., 1.4}) {
        SCOPED_TRACE(noise);
        cv::RNG rng(93072461);
        const auto observed = [&](const cv::Mat& image) {
            cv::Mat frame;
            cv::GaussianBlur(image, frame, {5, 5}, .9);
            if (noise > 0) {
                cv::Mat residual(frame.size(), CV_16S);
                rng.fill(residual, cv::RNG::NORMAL, 0, noise);
                cv::add(frame, residual, frame, cv::noArray(), CV_8U);
            }
            return frame;
        };
        const auto empty = observed(background);
        family::detail::StationaryPrintSearch search(settings);
        search.update(empty, true, true, config);
        ASSERT_TRUE(search.has_reference());
        auto ordinary = settings;
        ordinary.bright_surround_margin_ratio_ = 0;
        family::detail::StationaryPrintSearch disabled(ordinary);
        disabled.update(empty, true, true, config);
        for (int id : {381, 104}) {
            auto frame = background.clone();
            attach(frame, id, {190, 150, 120, 120}, {202, 162, 96, 96});
            const auto current = observed(frame);
            if (id == 381) {
                EXPECT_FALSE(disabled.detect(current, config));
            }
            const auto tags = search.detect(current, config);
            ASSERT_TRUE(tags);
            ASSERT_EQ(tags->size(), 1U);
            EXPECT_EQ(tags->front().id_, id);
        }
        auto frame = background.clone();
        attach(frame, 104, {190, 150, 120, 120}, {202, 162, 96, 96});
        frame(cv::Rect(299, 184, 26, 32)).setTo(80);
        EXPECT_FALSE(search.detect(observed(frame), config));
        const auto removed = search.detect(observed(background), config);
        ASSERT_TRUE(removed);
        EXPECT_TRUE(removed->empty());
    }
}

TEST(CpuStationaryField, RegionalEdgeChangesPreserveCurrentPrintAndInteriorAmbiguity) {
    namespace family = aruco3cuda::apriltag_small_cpu;
    family::VideoConfig config;
    family::StationaryPrintConfig options;
    options.regional_texture_search_ = true;
    family::detail::StationaryPrintSearch search(options);
    cv::Mat storage(368, 656, CV_8U, cv::Scalar(149));
    cv::Mat frame = storage(cv::Rect(3, 2, 640, 360));
    search.set_smooth_reference(frame);
    cv::Mat marker;
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    for (const int id : {12, 315}) {
        frame.setTo(149);
        dictionary.generateImageMarker(id, 64, marker);
        marker.convertTo(frame(cv::Rect(192, 124, 64, 64)), CV_8U, 35. / 255., 114.);
        frame(cv::Rect(0, 170, 8, 26)).setTo(115);
        const auto current = search.detect(frame, config);
        ASSERT_TRUE(current);
        ASSERT_EQ(current->size(), 1U);
        EXPECT_EQ(current->front().id_, id);
    }
    frame.setTo(149);
    const auto removed = search.detect(frame, config);
    ASSERT_TRUE(removed);
    EXPECT_TRUE(removed->empty());
    frame(cv::Rect(304, 184, 8, 28)).setTo(115);
    EXPECT_FALSE(search.detect(frame, config));
}

TEST(CpuStationaryField, CompactReferenceAcceptsAOneFramePrintAndRejectsACameraCut) {
    cv::Mat storage(489, 659, CV_8U, cv::Scalar(254));
    auto frame = storage(cv::Rect(7, 3, 639, 479));
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(125 + x / 32 + y / 64);
    const auto empty = frame.clone();
    detail::SmallFieldReference reference;
    ASSERT_TRUE(reference.capture(frame));
    EXPECT_TRUE(reference.matches(frame, 4));
    CpuTag36h11VideoDetector video;
    ASSERT_EQ(video.initialize({}), Status::kOk);
    CpuVideoResult out;
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(218, 32, marker);
    frame(cv::Rect(184, 103, 48, 48)).setTo(220);
    marker.copyTo(frame(cv::Rect(192, 111, 32, 32)));
    EXPECT_TRUE(reference.matches(frame, 4));
    EXPECT_FALSE(detail::SmallFieldReference().capture(frame));
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    EXPECT_EQ(out.detections_.ids_, (std::vector<int>{218}));
    empty.copyTo(frame);
    ASSERT_EQ(video.detect(frame, &out), Status::kOk);
    EXPECT_TRUE(out.detections_.ids_.empty());
    frame.setTo(65);
    EXPECT_FALSE(reference.matches(frame, 4));
    EXPECT_FALSE(reference.matches(frame(cv::Rect(0, 0, 240, 240)), 4));
    reference.reset();
    EXPECT_FALSE(reference.active());
}

TEST(CpuStationaryField, DirectionalWitnessRejectsSmallPrintAndExpires) {
    cv::Mat storage(739, 1305, CV_8U, cv::Scalar(0));
    auto gray = storage(cv::Rect(9, 7, 1280, 720));
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.ptr<uchar>(y)[x] = static_cast<uchar>(
                    103 + x / 16 + y / 96 - 10 * (y >= 137 && y < 141 && x >= 135 && x < 387));
    detail::DirectionalField witness;
    ASSERT_TRUE(witness.plausible(gray, {}));
    EXPECT_TRUE(witness.begins_view(gray, {}, true));
    const cv::Rect patch(834, 266, 12, 12);
    const auto old = gray(patch).clone();
    cv::Mat print;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(521, 12, print);
    print.convertTo(gray(patch), CV_8U, 60. / 255, 90);
    EXPECT_FALSE(witness.plausible(gray, {}));
    EXPECT_FALSE(witness.begins_view(gray, {}, false));
    const cv::Mat new_view = gray + cv::Scalar(4);
    EXPECT_TRUE(witness.begins_view(new_view, {}, false));
    old.copyTo(gray(patch));

    detail::CpuStationaryFieldSearch field;
    CpuVideoResult out;
    using Reference = detail::CpuStationaryFieldSearch::ReferenceResult;
    ASSERT_EQ(field.follow_reference(gray, out), Reference::verified);
    ASSERT_TRUE(out.detections_.ids_.empty());
    int verified = 1;
    while (verified < 100 && field.follow_reference(gray, out) == Reference::verified)
        ++verified;
    EXPECT_GT(verified, 1);
    EXPECT_LT(verified, 100);
}

TEST(CpuStationaryField, TexturedReferenceRequiresFinalEmptyAcquisition) {
    detail::CpuStationaryFieldSearch field;
    cv::Mat storage(736, 1299, CV_8U, cv::Scalar(28));
    auto frame = storage(cv::Rect(7, 9, 1280, 720));
    for (int y = 0; y < frame.rows; ++y) {
        auto* row = frame.ptr<uchar>(y);
        for (int x = 0; x < frame.cols; ++x)
            row[x] = static_cast<uchar>(135 + (x / 90) + 8 * ((x / 11 + y / 15) % 2));
    }
    using Reference = detail::CpuStationaryFieldSearch::ReferenceResult;
    CpuVideoResult out;
    field.detect(frame, out);
    out.detections_.ids_.push_back(19);
    field.finish_acquisition(frame, out);
    EXPECT_NE(field.follow_reference(frame, out), Reference::verified);

    field.reset();
    out = {};
    field.detect(frame, out);
    ASSERT_TRUE(out.detections_.ids_.empty());
    field.finish_acquisition(frame, out);
    ASSERT_EQ(field.follow_reference(frame, out), Reference::verified);
    EXPECT_TRUE(out.detections_.ids_.empty());
    const auto empty = frame.clone();
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(227, 80, marker);
    marker.convertTo(marker, CV_8U, 54.0 / 255, 94);
    marker.copyTo(frame(cv::Rect(224, 272, 80, 80)));
    ASSERT_EQ(field.follow_reference(frame, out), Reference::verified);
    EXPECT_EQ(out.detections_.ids_, (std::vector<int>{227}));
    empty.copyTo(frame);
    ASSERT_EQ(field.follow_reference(frame, out), Reference::verified);
    EXPECT_TRUE(out.detections_.ids_.empty());
    frame.setTo(35);
    EXPECT_NE(field.follow_reference(frame, out), Reference::verified);
}

TEST(CpuStationaryField, DetectsCurrentPixelsAndDiscardsSupersededHistory) {
    detail::CpuStationaryFieldSearch field;
    cv::Mat storage(309, 423, CV_8U, cv::Scalar(250));
    cv::Mat frame = storage(cv::Rect(7, 5, 400, 300));
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(123 + x / 16 + 3 * ((x / 12 + y / 12) % 2));
    const auto base = frame.clone();
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(57, 64, marker);
    marker.convertTo(marker, CV_8U, 34.0 / 255, 104);
    const cv::Rect insertion(72, 80, 64, 64);
    marker.copyTo(frame(insertion));

    CpuVideoResult existing;
    existing.detections_.ids_.push_back(32);
    existing.detections_.corners_ = {{{6, 6}, {18, 6}, {18, 18}, {6, 18}}};
    EXPECT_FALSE(field.detect(frame, existing));
    field.supplement(existing);
    ASSERT_EQ(existing.detections_.ids_, (std::vector<int>{32, 57}));
    field.supplement(existing);
    ASSERT_EQ(existing.detections_.ids_.size(), 2U);
    ASSERT_TRUE(field.detect(frame, existing));
    EXPECT_EQ(existing.detections_.ids_, (std::vector<int>{57}));
    base.copyTo(frame);
    ASSERT_TRUE(field.detect(frame, existing));
    EXPECT_TRUE(existing.detections_.ids_.empty());
    frame.setTo(249);
    EXPECT_FALSE(field.detect(frame, existing));
    field.supplement(existing);
    EXPECT_TRUE(existing.detections_.ids_.empty());
    field.reset();
    base.copyTo(frame);
    EXPECT_FALSE(field.detect(frame, existing));
    CpuStationaryFieldOptions invalid;
    invalid.maximum_changed_per_mille_ = 1001;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{invalid}, std::invalid_argument);
}
TEST(CpuStationaryField, SmoothReferenceDecodesNewPixelsAcrossSceneChanges) {
    detail::CpuStationaryFieldSearch field;
    cv::Mat storage(728, 1300, CV_8U, cv::Scalar(245));
    cv::Mat frame = storage({9, 4, 1276, 720});
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(108 + x / 32 + y / 48);
    const auto background = frame.clone();
    CpuVideoResult result;
    ASSERT_TRUE(field.detect(frame, result));
    EXPECT_TRUE(result.detections_.ids_.empty());

    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto print = [&](int id, cv::Rect region) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, region.width, marker);
        cv::subtract(background(region), cv::Scalar(32), frame(region), marker == 0);
    };
    const cv::Rect first(141, 252, 96, 96), second(1170, 475, 88, 88);
    print(73, first);
    ASSERT_TRUE(field.detect(frame, result));
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{73}));
    background.copyTo(frame);
    print(287, second);
    ASSERT_TRUE(field.detect(frame, result));
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{287}));
    background.copyTo(frame);
    ASSERT_TRUE(field.detect(frame, result));
    EXPECT_TRUE(result.detections_.ids_.empty());

    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(45 + 160 * ((x / 12 + y / 12) % 2));
    EXPECT_FALSE(field.detect(frame, result));
    field.supplement(result);
    EXPECT_TRUE(result.detections_.ids_.empty());
    // A stream starting on a print must run acquisition even with a smooth surround.
    field.reset();
    background.copyTo(frame);
    print(184, second);
    EXPECT_FALSE(field.detect(frame, result));
    field.supplement(result);
    EXPECT_EQ(result.detections_.ids_, (std::vector<int>{184}));
}
TEST(CpuStationaryField, SmoothGridRefinesCurrentOpticalRailsAndChecksOrientation) {
    namespace family = apriltag_small_cpu;
    cv::Mat storage(259, 303, CV_8U, cv::Scalar(128));
    cv::Mat frame = storage(cv::Rect(7, 5, 288, 248));
    const int id = 202;
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(id, 160, marker);
    marker.convertTo(frame(cv::Rect(53, 49, 160, 160)), CV_8U, 27. / 255., 101);
    cv::GaussianBlur(frame, frame, {7, 7}, 1.05, 1.05, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    const std::array<cv::Point2f, 4> rails = {
            {{52.5F, 48.5F}, {212.5F, 48.5F}, {212.5F, 208.5F}, {52.5F, 208.5F}}};
    family::Detection tag{id, rails, 0};
    for (auto& p : tag.corners_px_)
        p += cv::Point2f(.23F, -.19F);
    const auto original = tag.corners_px_;
    EXPECT_FALSE(family::detail::align_smooth_grid(frame, tag, 8, 0));
    EXPECT_FALSE(family::detail::align_smooth_grid(frame, tag, 8, 161));
    EXPECT_EQ(tag.corners_px_, original);
    ASSERT_TRUE(family::detail::align_smooth_grid(frame, tag, 8, 96));
    for (std::size_t i = 0; i < rails.size(); ++i)
        EXPECT_LT(cv::norm(tag.corners_px_[i] - rails[i]), .06);
    tag.corners_px_ = original;
    tag.id_ = 203;
    EXPECT_FALSE(family::detail::align_smooth_grid(frame, tag, 8, 96));
    EXPECT_EQ(tag.corners_px_, original);
    // A crisp native step has no optical shoulders beyond the central pair of pixels.
    frame.setTo(128);
    marker.convertTo(frame(cv::Rect(53, 49, 160, 160)), CV_8U, 27. / 255., 101);
    tag.id_ = id;
    EXPECT_FALSE(family::detail::align_smooth_grid(frame, tag, 8, 96));
    EXPECT_EQ(tag.corners_px_, original);
}

TEST(CpuStationaryField, MediumPlaneReadsNewAndReplacedPrintsOnPitchedInput) {
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize({}), Status::kOk);
    cv::Mat storage(1092, 1933, CV_8U, cv::Scalar(233));
    cv::Mat frame = storage(cv::Rect(7, 6, 1920, 1080));
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(105 + x / 48 + y / 90);
    const auto background = frame.clone();
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto print = [&](int id, cv::Rect box) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, box.width, marker);
        cv::subtract(background(box), cv::Scalar(23), frame(box), marker == 0);
    };
    CpuVideoResult result;
    const auto check = [&](std::vector<int> expected) {
        ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
        auto ids = result.detections_.ids_;
        std::sort(ids.begin(), ids.end());
        EXPECT_EQ(ids, expected);
    };
    check({});
    const cv::Rect left(216, 213, 112, 112), right(842, 650, 96, 96);
    print(31, left);
    print(56, right);
    check({31, 56});
    background.copyTo(frame);
    print(198, left);
    check({198});
    cv::RNG rng(46119);
    rng.fill(frame, cv::RNG::UNIFORM, 80, 160);
    detail::CpuStationaryFieldSearch field;
    EXPECT_FALSE(field.prepare_medium(frame));
    check({});
    background.copyTo(frame);
    check({});
    EXPECT_TRUE(field.prepare_medium(frame));
    CpuStationaryFieldOptions options;
    options.medium_smooth_background_ = false;
    EXPECT_FALSE(detail::CpuStationaryFieldSearch(options).prepare_medium(frame));
    EXPECT_TRUE(detail::CpuStationaryFieldSearch(options).prepare_medium(frame, true));
    options.medium_smooth_background_ = true;
    options.large_smooth_background_ = false;
    EXPECT_FALSE(detail::CpuStationaryFieldSearch(options).prepare_medium(frame, true));
    EXPECT_TRUE(detail::CpuStationaryFieldSearch(options).prepare_medium(frame));
    options.medium_edge_difference_ = 0;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{options}, std::invalid_argument);
}

TEST(CpuStationaryField, NoisyColdProofAndSmallEdgeReplacementUseCurrentPixels) {
    using Noise = detail::StationaryNoiseSearch;
    apriltag_small_cpu::VideoConfig config;
    cv::Mat storage(730, 1300, CV_8U, cv::Scalar(241));
    cv::Mat image = storage(cv::Rect(9, 5, 1280, 720));
    cv::Mat background(image.size(), CV_8U);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            background.at<uchar>(y, x) = static_cast<uchar>(124 + x / 64 + y / 95);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::RNG rng(7513209);
    const auto render = [&](int id) {
        background.copyTo(image);
        if (id >= 0) {
            const cv::Rect box(4, 219, 24, 24);
            cv::Mat marker;
            dictionary.generateImageMarker(id, box.width, marker);
            cv::subtract(background(box), cv::Scalar(80), image(box), marker == 0);
        }
        cv::GaussianBlur(image, image, {5, 5}, .75, .75,
                         cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
        cv::Mat signal, noise(image.size(), CV_16S);
        image.convertTo(signal, CV_16S);
        rng.fill(noise, cv::RNG::NORMAL, 0, 6);
        cv::add(signal, noise, signal);
        signal.convertTo(image, CV_8U);
    };
    Noise search(CpuStationaryNoiseOptions{});
    render(-1);
    EXPECT_EQ(search.cold(image, config), Noise::ColdResult::confirmed);
    CpuStationaryNoiseOptions disabled;
    disabled.confirm_quiet_cold_frame_ = false;
    Noise ordinary(disabled);
    EXPECT_EQ(ordinary.cold(image, config), Noise::ColdResult::tentative);
    for (int id : {113, 321, -1}) {
        render(id);
        std::vector<apriltag_small_cpu::Detection> found, edges;
        search.find(image, config, found, edges);
        if (id >= 0)
            EXPECT_TRUE(std::any_of(edges.begin(), edges.end(),
                                    [id](const auto& tag) { return tag.id_ == id; }));
        else
            EXPECT_TRUE(edges.empty());
    }
    render(113);
    Noise first(CpuStationaryNoiseOptions{});
    EXPECT_NE(first.cold(image, config), Noise::ColdResult::confirmed);
}

TEST(CpuStationaryField, AdaptiveReadNoiseReferenceExpiresAfterRepeatedQuietObservations) {
    CpuStationaryNoiseOptions options;
    options.maximum_reference_age_ = 2;
    options.maximum_adaptive_reference_age_ = 5;
    cv::Mat storage(256, 320, CV_8U);
    cv::Mat frame = storage(cv::Rect(3, 5, 296, 240));
    cv::RNG rng(923010);
    rng.fill(frame, cv::RNG::NORMAL, 140, 12);
    ASSERT_TRUE(
            detail::noise_grid::distributed_read_noise(frame, options.adaptive_minimum_residual_));
    detail::StationaryNoiseSearch adaptive(options);
    adaptive.set(frame);
    options.adaptive_minimum_residual_ = 0;
    detail::StationaryNoiseSearch ordinary(options);
    ordinary.set(frame);
    std::vector<apriltag_small_cpu::Detection> found, edges;
    for (int i = 0; i < options.maximum_adaptive_reference_age_; ++i) {
        EXPECT_TRUE(adaptive.find(frame, {}, found, edges));
        if (i <= options.maximum_reference_age_) {
            EXPECT_EQ(ordinary.find(frame, {}, found, edges), i < options.maximum_reference_age_);
        }
        EXPECT_TRUE(found.empty());
        EXPECT_TRUE(edges.empty());
    }
    EXPECT_FALSE(adaptive.find(frame, {}, found, edges));
    EXPECT_FALSE(adaptive.ready());
    frame.setTo(135);
    rng.fill(frame(cv::Rect(0, 0, frame.cols / 2, frame.rows / 2)), cv::RNG::NORMAL, 135, 24);
    EXPECT_FALSE(detail::noise_grid::distributed_read_noise(frame, 32));
    CpuStationaryFieldOptions invalid;
    invalid.noise_.adaptive_minimum_residual_ = -1;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{invalid}, std::invalid_argument);
}

TEST(CpuStationaryField, AdaptiveNoiseReferencePreservesGraduallyAppearingInk) {
    CpuStationaryNoiseOptions options;
    options.maximum_reference_age_ = 44;
    detail::StationaryNoiseSearch search(options);
    cv::Mat storage(490, 655, CV_8U, cv::Scalar(245));
    cv::Mat frame = storage(cv::Rect(6, 5, 640, 480));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(84, 88, marker);
    const cv::Rect location(121, 57, marker.cols, marker.rows);
    cv::RNG random(948103);
    std::vector<apriltag_small_cpu::Detection> found, edges;
    for (int contrast = 0; contrast <= 25; ++contrast) {
        cv::Mat signed_frame(frame.size(), CV_16S), noise(frame.size(), CV_16S);
        signed_frame.setTo(145);
        signed_frame(location).setTo(145 - contrast, marker == 0);
        random.fill(noise, cv::RNG::NORMAL, 0, 12);
        cv::add(signed_frame, noise, signed_frame);
        signed_frame.convertTo(frame, CV_8U);
        if (!contrast) {
            search.set(frame);
            continue;
        }
        found.clear();
        edges.clear();
        const bool verified = search.find(frame, {}, found, edges);
        if (contrast >= 18) {
            ASSERT_TRUE(verified) << contrast;
            ASSERT_EQ(found.size(), 1U) << contrast;
            EXPECT_EQ(found.front().id_, 84);
        }
    }
}

TEST(CpuStationaryField, StrongReferenceNeedsFinalEmptyAndVerifiesTheCurrentOrientedPrint) {
    CpuStationaryFieldOptions options;
    options.smooth_background_ = false;
    options.early_textured_reference_ = false;
    options.noise_.confirm_quiet_cold_frame_ = false;
    detail::CpuStationaryFieldSearch field(options);
    using Reference = detail::CpuStationaryFieldSearch::ReferenceResult;
    cv::Mat padded(730, 1300, CV_8U);
    auto gray = padded(cv::Rect(5, 3, 1280, 720));
    cv::RNG rng(993730);
    rng.fill(gray, cv::RNG::NORMAL, 172, 4);
    const auto empty = gray.clone();
    const auto place_print = [&](int id, cv::Rect area) {
        cv::Mat pattern;
        cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
                .generateImageMarker(id, area.width, pattern);
        gray(area + cv::Size(12, 12) - cv::Point(6, 6)).setTo(244);
        pattern.copyTo(gray(area));
    };

    CpuVideoResult out;
    out.detections_.ids_.push_back(27);
    field.finish_acquisition(gray, out);
    place_print(121, {280, 310, 112, 112});
    EXPECT_NE(field.follow_reference(gray, out), Reference::verified);
    empty.copyTo(gray);
    field.reset();
    out = {};
    field.finish_acquisition(gray, out);
    place_print(121, {280, 310, 112, 112});
    ASSERT_EQ(field.follow_reference(gray, out), Reference::verified);
    EXPECT_EQ(out.detections_.ids_, (std::vector<int>{121}));
    place_print(227, {280, 310, 112, 112});
    ASSERT_EQ(field.follow_reference(gray, out), Reference::verified);
    EXPECT_EQ(out.detections_.ids_, (std::vector<int>{227}));
    empty.copyTo(gray);
    place_print(18, {626, 324, 16, 16});
    EXPECT_NE(field.follow_reference(gray, out), Reference::verified);
    field.reset();
    EXPECT_NE(field.follow_reference(gray, out), Reference::verified);
    options.strong_reference_crop_fraction_ = 1.1F;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{options}, std::invalid_argument);
}

TEST(CpuStationaryField, ClippedInkRequiresTwoRunsAndNoSeparateInteriorPrint) {
    const CpuStationaryNoiseOptions options;
    cv::Mat storage(138, 212, CV_8U, cv::Scalar(165));
    auto gray = storage(cv::Rect(5, 3, 192, 128));
    cv::Mat background(16, 24, CV_8U, cv::Scalar(165));
    const cv::Rect region(0, 8, 80, 88);
    const auto truncated = [&] {
        cv::Mat current, mask;
        cv::resize(gray, current, background.size(), 0, 0, cv::INTER_AREA);
        cv::absdiff(current, background, mask);
        cv::threshold(mask, mask, 5, 255, cv::THRESH_BINARY);
        return detail::edge_geometry::is_truncated(gray, background, mask, region, options);
    };
    EXPECT_FALSE(truncated());
    gray(cv::Rect(0, 24, 16, 8)).setTo(60);
    gray(cv::Rect(12, 24, 4, 52)).setTo(60);
    EXPECT_FALSE(truncated());
    gray(cv::Rect(0, 68, 16, 8)).setTo(60);
    ASSERT_TRUE(truncated());
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(117, 20, marker);
    marker.copyTo(gray(cv::Rect(28, 41, 20, 20)));
    EXPECT_FALSE(truncated());
}

TEST(CpuStationaryField, DisjointClippedSectionsLeaveTheirInterveningRegionSearchable) {
    CpuStationaryNoiseOptions options;
    cv::Mat gray(160, 192, CV_8U, cv::Scalar(160));
    cv::Mat background(20, 24, CV_8U, cv::Scalar(160));
    const cv::Rect region(0, 0, 64, 152);
    for (int top : {16, 104}) {
        gray(cv::Rect(0, top, 20, 8)).setTo(58);
        gray(cv::Rect(0, top + 28, 20, 8)).setTo(58);
        gray(cv::Rect(14, top, 6, 36)).setTo(58);
    }
    ASSERT_TRUE(detail::edge_geometry::ink_stays_inside_clipped_hull(gray, background, region,
                                                                     options));
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(83, 16, marker);
    marker.copyTo(gray(cv::Rect(4, 68, 16, 16)));
    EXPECT_FALSE(detail::edge_geometry::ink_stays_inside_clipped_hull(gray, background, region,
                                                                      options));
}

TEST(CpuStationaryField, MissingOrReplacedInkDoesNotConfirmAPreviousWord) {
    namespace geometry = detail::edge_geometry;
    cv::Mat gray(96, 96, CV_8U, cv::Scalar(150));
    cv::Mat marker;
    auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const cv::Rect location(16, 16, 64, 64);
    apriltag_small_cpu::Detection old{91, {{{16, 16}, {80, 16}, {80, 80}, {16, 80}}}, 0};
    dictionary.generateImageMarker(91, 64, marker);
    marker.copyTo(gray(location));
    ASSERT_TRUE(geometry::recover_known(gray, gray, old, 6));
    gray.setTo(150);
    EXPECT_FALSE(geometry::recover_known(gray, gray, old, 6));
    dictionary.generateImageMarker(112, 64, marker);
    marker.copyTo(gray(location));
    EXPECT_FALSE(geometry::recover_known(gray, gray, old, 6));
    CpuStationaryFieldOptions invalid;
    invalid.noise_.edge_minimum_run_px_ = 0;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{invalid}, std::invalid_argument);
}

TEST(CpuStationaryField, ModerateNoiseDoesNotCertifyAnUnexplainedTinyEntrantAsEmpty) {
    cv::Mat storage(250, 335, CV_8U, cv::Scalar(250));
    cv::Mat gray = storage(cv::Rect(6, 5, 320, 240));
    cv::RNG random(30849173);
    random.fill(gray, cv::RNG::NORMAL, 160, 5.5);
    detail::StationaryNoiseSearch search(CpuStationaryNoiseOptions{});
    search.set(gray);
    random.fill(gray, cv::RNG::NORMAL, 160, 5.5);
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11)
            .generateImageMarker(21, 12, marker);
    marker.copyTo(gray(cv::Rect(101, 77, 12, 12)));
    std::vector<apriltag_small_cpu::Detection> found, edges;
    if (search.find(gray, {}, found, edges)) {
        ASSERT_EQ(found.size(), 1U);
        EXPECT_EQ(found.front().id_, 21);
    }
    CpuStationaryFieldOptions invalid;
    invalid.noise_.moderate_minimum_residual_ = 256;
    EXPECT_THROW(detail::CpuStationaryFieldSearch{invalid}, std::invalid_argument);
}

TEST(CpuStationaryField, EarlyReferenceFallsBackOnCurrentSceneCutAndSizeChange) {
    using Field = detail::CpuStationaryFieldSearch;
    using Reference = Field::ReferenceResult;
    Field field;
    cv::Mat frame(720, 1280, CV_8U);
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(105 + x / 40 + y / 80);
    CpuVideoResult result;
    EXPECT_EQ(field.follow_reference(frame, result), Reference::absent);
    ASSERT_TRUE(field.detect(frame, result));
    EXPECT_EQ(field.follow_reference(frame, result), Reference::verified);
    EXPECT_TRUE(result.detections_.ids_.empty());
    frame.setTo(249);
    const auto cut = field.follow_reference(frame, result);
    ASSERT_EQ(cut, Reference::ambiguous);
    EXPECT_FALSE(field.detect(frame, result, nullptr, cut));
    field.supplement(result);
    EXPECT_TRUE(result.detections_.ids_.empty());
    EXPECT_EQ(field.follow_reference(frame(cv::Rect(0, 0, 640, 480)), result), Reference::absent);
}

TEST(CpuStationaryField, NoisyFieldDecodesAdjacentEntrantsReplacementRemovalAndCut) {
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize({}), Status::kOk);
    cv::Mat storage(730, 1300, CV_8U, cv::Scalar(250));
    cv::Mat frame = storage(cv::Rect(9, 5, 1280, 720));
    cv::Mat reference(frame.size(), CV_8U);
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            reference.at<uchar>(y, x) = static_cast<uchar>(120 + x / 36 + y / 75);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::RNG rng(731829);
    CpuVideoResult result;
    const auto render = [&](int left, int right, int edge = -1) {
        reference.copyTo(frame);
        const auto print = [&](int id, cv::Rect box) {
            if (id < 0)
                return;
            cv::Mat marker;
            dictionary.generateImageMarker(id, box.width, marker);
            marker.convertTo(frame(box), CV_8U, 90. / 255., 69);
        };
        print(left, {407, 241, 96, 96});
        print(right, {513, 247, 88, 88});
        print(edge, {1247, 191, 31, 31});
        cv::Mat noise(frame.size(), CV_16S), signal;
        rng.fill(noise, cv::RNG::NORMAL, 0, 8);
        frame.convertTo(signal, CV_16S);
        cv::add(signal, noise, signal);
        signal.convertTo(frame, CV_8U);
        ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
        auto actual = result.detections_.ids_;
        std::sort(actual.begin(), actual.end());
        std::vector<int> expected;
        if (left >= 0)
            expected.push_back(left);
        if (right >= 0)
            expected.push_back(right);
        if (edge >= 0)
            expected.push_back(edge);
        std::sort(expected.begin(), expected.end());
        EXPECT_EQ(actual, expected);
    };
    render(-1, -1);
    render(-1, -1);
    render(87, -1);
    render(87, 265);
    render(110, 265, 80);
    render(110, 265);
    render(-1, 265);
    render(-1, -1);
    rng.fill(frame, cv::RNG::UNIFORM, 0, 255);
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
    render(12, 42);
    CpuTag36h11VideoOptions invalid;
    invalid.stationary_field_->noise_.maximum_crop_fraction_ = 0;
    EXPECT_NE(detector.initialize(invalid), Status::kOk);
}
TEST(CpuStationaryField, FindsSmallBoardEnteringAnAlreadySearchedField) {
    CpuTag36h11VideoOptions options;
    options.dense_field_->minimum_probe_frame_pixels_ = 0;
    options.dense_field_->minimum_frame_pixels_ = 0;
    CpuTag36h11VideoDetector detector;
    ASSERT_EQ(detector.initialize(options), Status::kOk);
    cv::Mat frame(720, 1280, CV_8U);
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            frame.at<uchar>(y, x) = static_cast<uchar>(129 + x / 48 + 4 * ((x / 12 + y / 12) % 2));
    const auto background = frame.clone();
    CpuVideoResult result;
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
        ASSERT_TRUE(result.detections_.ids_.empty());
    }
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    std::vector<int> expected;
    for (int i = 0; i < 15; ++i) {
        cv::Mat tag;
        expected.push_back(109 + i);
        dictionary.generateImageMarker(109 + i, 24, tag);
        tag.copyTo(frame({530 + (i % 5) * 34, 240 + (i / 5) * 34, 24, 24}));
    }
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    std::sort(result.detections_.ids_.begin(), result.detections_.ids_.end());
    EXPECT_EQ(result.detections_.ids_, expected);
    background.copyTo(frame);
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.detections_.ids_.empty());
}
TEST(CpuStationaryField, SharedSamplesMatchPitchedCurrentPixelsAndIndependentThresholds) {
    detail::CpuFieldSamples samples;
    cv::Mat parent(410, 550, CV_8U, cv::Scalar(0));
    cv::RNG rng(9326081);
    for (const auto size :
         {cv::Size(9, 9), cv::Size(10, 10), cv::Size(397, 287), cv::Size(448, 384)}) {
        cv::Mat view = parent(cv::Rect(7, 11, size.width, size.height));
        rng.fill(view, cv::RNG::UNIFORM, 0, 256);
        std::vector<int> sorted, differences;
        int interior = 0, interior_edges = 0;
        const cv::Rect center(size.width / 6, size.height / 6, size.width * 2 / 3,
                              size.height * 2 / 3);
        for (int y = 5; y + 4 < view.rows; y += std::max(11, view.rows / 24)) {
            for (int x = 5; x + 4 < view.cols; x += std::max(13, view.cols / 32)) {
                const int value = view.at<uchar>(y, x);
                sorted.push_back(value);
                const int contrast = std::max(std::abs(value - view.at<uchar>(y + 3, x)),
                                              std::abs(value - view.at<uchar>(y, x + 3)));
                differences.push_back(contrast);
                if (center.contains(cv::Point{x, y})) {
                    ++interior;
                    interior_edges += contrast >= 41;
                }
            }
        }
        samples.collect(view, 41);
        ASSERT_EQ(samples.size(), static_cast<int>(sorted.size()));
        ASSERT_TRUE(std::equal(sorted.begin(), sorted.end(), samples.values().begin()));
        EXPECT_EQ(samples.interior(), interior);
        EXPECT_EQ(samples.interior_edges(), interior_edges);
        std::sort(sorted.begin(), sorted.end());
        for (int i = 0; i < samples.size(); ++i)
            EXPECT_EQ(samples.rank(i + 1), sorted[i]);
        for (int level : {0, 16, 41, 128, 255})
            EXPECT_EQ(samples.edges_at(level), std::count_if(differences.begin(), differences.end(),
                                                             [=](int v) { return v >= level; }));
        EXPECT_EQ(samples.below(100),
                  std::lower_bound(sorted.begin(), sorted.end(), 100) - sorted.begin());
    }
}
}  // namespace
}  // namespace aruco3cuda::cpu
