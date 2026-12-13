// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <stdexcept>
#include "cpu_compact_change_bounds.hpp"
#include "cpu_returning_view_search.hpp"
#include "cpu_returning_view_windows.hpp"

namespace aruco3cuda::cpu {
namespace {
void draw_print(cv::Mat& gray, int id, cv::Point position) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(id, 80, marker);
    marker.copyTo(gray(cv::Rect(position, marker.size())));
}
}  // namespace
#if (defined(__GNUC__) && defined(__x86_64__)) || (defined(__aarch64__) && defined(__ARM_NEON))
TEST(ReturningViewSearch, PackedChangeBoundsPreserveReplicatedEdgesAndWordSeams) {
#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx2"))
        GTEST_SKIP();
#endif
    cv::Mat reference(23, 99, CV_8U, cv::Scalar(173));
    const auto previous = reference(cv::Rect(1, 1, 96, 20));
    std::vector<unsigned> mask;
    for (const int x : {0, 30, 31, 32, 62, 63, 64, 94}) {
        for (const int y : {0, 1, 17, 18}) {
            cv::Mat storage = reference.clone();
            auto now = storage(cv::Rect(1, 1, 96, 20));
            now(cv::Rect(x, y, 2, 2)).setTo(186);
            now.at<uchar>(19 - y, 95 - x) = 160;
            cv::Mat difference, filtered;
            cv::absdiff(previous, now, difference);
            cv::threshold(difference, difference, 12, 255, cv::THRESH_BINARY);
            for (const int limit : {2, 7, 96}) {
                auto expected = cv::boundingRect(difference);
                if (std::max(expected.width, expected.height) > limit) {
                    cv::medianBlur(difference, filtered, 3);
                    expected = cv::boundingRect(filtered);
                }
                if (std::max(expected.width, expected.height) > limit)
                    expected = {};
                EXPECT_EQ(detail::compact_change_bounds(previous, now, 12, limit, mask), expected);
            }
        }
    }
}
#endif

TEST(ReturningViewSearch, RejectsInvalidBoundsAndPreservesResultOnUnsupportedView) {
    CpuReturningViewSearchOptions options;
    options.preliminary_edge_samples_ = -1;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.preliminary_edge_samples_ = 301;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.preliminary_edge_samples_ = 0;
    EXPECT_TRUE(detail::valid_returning_view_search(options));
    options.maximum_matte_contours_ = 0;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    EXPECT_THROW({ detail::CpuReturningViewSearch search(options); }, std::invalid_argument);
    detail::CpuReturningViewSearch search;
    CpuResult result;
    result.ids_ = {42};
    const cv::Mat full(768, 1024, CV_8UC1, cv::Scalar(190));
    EXPECT_TRUE(search.supports(full));
    const cv::Mat unsupported[] = {
            full.colRange(0, 1023),
            full.rowRange(0, 560),
            cv::Mat(1024, 1200, CV_8UC1),
            cv::Mat(124, 4900, CV_8UC1),
    };
    for (const auto& image : unsupported) {
        EXPECT_FALSE(search.supports(image));
        EXPECT_FALSE(search.detect(image, true, result));
        EXPECT_EQ(result.ids_, (std::vector<int>{42}));
    }
}

TEST(ReturningViewSearch, ValidatesNativeGuideWordLimits) {
    CpuReturningViewSearchOptions options;
    auto& word = *options.current_guide_word_;
    EXPECT_TRUE(detail::valid_returning_view_search(options));
    word.maximum_edge_radius_px_ = 1;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    word.maximum_edge_radius_px_ = 6;
    word.required_samples_per_edge_ = 7;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    word.required_samples_per_edge_ = 4;
    word.minimum_sharp_edge_fraction_ = 1.2F;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.current_guide_word_.reset();
    EXPECT_TRUE(detail::valid_returning_view_search(options));
}

TEST(ReturningViewSearch, UsesOnlyCurrentPixelsAfterResetAndOnPitchedInput) {
    detail::CpuReturningViewSearch search;
    cv::Mat parent(728, 1301, CV_8UC1, cv::Scalar(4));
    auto view = parent(cv::Rect(9, 5, 1280, 720));
    view.setTo(182);
    draw_print(view, 341, {209, 305});
    CpuResult result;
    ASSERT_TRUE(search.detect(view, false, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{341}));
    view.setTo(182);
    ASSERT_TRUE(search.detect(view, true, result));
    EXPECT_TRUE(result.ids_.empty());
    search.reset();
    draw_print(view, 207, {399, 205});
    ASSERT_TRUE(search.detect(view, false, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{207}));
}

TEST(ReturningViewSearch, ReusesOnlyTheCurrentSlotGenerationToFindSmallEntrants) {
    cv::Mat empty(720, 1280, CV_8UC1);
    cv::RNG noise(17480);
    for (int y = 0; y < empty.rows; ++y) {
        auto* pixels = empty.ptr<unsigned char>(y);
        for (int x = 0; x < empty.cols; ++x)
            pixels[x] = static_cast<unsigned char>(149 + 5 * x / empty.cols + y / 145 +
                                                   noise.uniform(-2, 3));
    }
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker, paper(96, 96, CV_8UC1, cv::Scalar(176));
    dictionary.generateImageMarker(215, 80, marker);
    marker.convertTo(paper(cv::Rect(8, 8, 80, 80)), CV_8UC1, 43. / 255., 133.);
    const std::array<cv::Point2f, 4> sheet{{{0, 0}, {95, 0}, {95, 95}, {0, 95}}};
    const std::array<cv::Point2f, 4> rotated{{{50.11670F, 631.49992F},
                                              {82.67008F, 644.08670F},
                                              {68.68330F, 675.24008F},
                                              {37.52992F, 663.75330F}}};
    auto entry = empty.clone();
    const auto map = cv::getPerspectiveTransform(sheet.data(), rotated.data());
    cv::warpPerspective(paper, entry, map, entry.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);

    detail::CpuReturningViewSearch fresh, search;
    CpuResult result, independent;
    ASSERT_TRUE(fresh.detect(entry, false, independent));
    ASSERT_TRUE(search.detect(empty, false, result, 1, 19));
    ASSERT_TRUE(search.detect(entry, false, result, 1, 19));
    EXPECT_EQ(result.ids_, (std::vector<int>{215}));
    ASSERT_TRUE(search.detect(empty, false, result, 1, 19));
    EXPECT_TRUE(result.ids_.empty());

    ASSERT_TRUE(search.detect(entry, false, result, 0, 19));
    EXPECT_EQ(result.ids_, independent.ids_);
    ASSERT_TRUE(search.detect(entry, false, result, 1, 20));
    EXPECT_EQ(result.ids_, independent.ids_);
    ASSERT_TRUE(search.detect(empty, false, result, 1, 20));
    search.reset();
    ASSERT_TRUE(search.detect(entry, false, result, 1, 20));
    EXPECT_EQ(result.ids_, independent.ids_);
}

TEST(ReturningViewSearch, DeclinesUnexplainedInkBesideRotatedMarkerOnFirstVisit) {
    detail::CpuReturningViewSearch search;
    cv::Mat marker, view(720, 1280, CV_8UC1, cv::Scalar(182));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    dictionary.generateImageMarker(42, 128, marker);
    auto transform = cv::getRotationMatrix2D(cv::Point2f(64, 64), 35, 1);
    transform.at<double>(0, 2) += 320;
    transform.at<double>(1, 2) += 208;
    cv::warpAffine(marker, view, transform, view.size(), cv::INTER_NEAREST, cv::BORDER_TRANSPARENT);
    CpuResult result;
    ASSERT_TRUE(search.detect(view, true, result));
    ASSERT_EQ(result.ids_, (std::vector<int>{42}));
    // The undecoded mark is outside the print, but inside its rotated bounding box.
    view(cv::Rect(295, 183, 12, 12)).setTo(115);
    result.ids_ = {100};
    EXPECT_FALSE(search.detect(view, true, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{100}));
}

TEST(ReturningViewSearch, DeclinesUnexplainedInkOnAllFourFirstVisitEdges) {
    detail::CpuReturningViewSearch search;
    CpuResult result;
    cv::Mat frame(720, 1280, CV_8UC1);
    for (const cv::Point corner : {cv::Point(0, 0), {1272, 0}, {0, 712}, {1272, 712}}) {
        frame.setTo(182);
        frame(cv::Rect(corner, cv::Size(8, 8))).setTo(122);
        EXPECT_FALSE(search.detect(frame, true, result));
    }
}

TEST(ReturningViewSearch, ChecksTwoSmallEntrantsInOneNewViewRegion) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat storage(730, 1293, CV_8UC1, cv::Scalar(33));
    cv::Mat frame = storage(cv::Rect(5, 3, 1280, 720));
    frame.setTo(177);
    const auto paint = [&](int id, cv::Point at, int side) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, side, marker);
        marker.convertTo(frame(cv::Rect(at, marker.size())), CV_8U, 58. / 255., 119.);
    };
    paint(361, {115, 63}, 24);
    paint(37, {184, 93}, 24);
    detail::CpuReturningViewSearch search;
    CpuResult result;
    ASSERT_TRUE(search.detect(frame, true, result));
    std::sort(result.ids_.begin(), result.ids_.end());
    EXPECT_EQ(result.ids_, (std::vector<int>{37, 361}));

    CpuReturningViewSearchOptions limited;
    limited.maximum_novel_zoom_pixels_ = 1;
    detail::CpuReturningViewSearch constrained(limited);
    EXPECT_FALSE(constrained.detect(frame, true, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{37, 361}));
}

TEST(ReturningViewSearch, ReevaluatesMatteCapacityAfterRepeatedDeclines) {
    CpuReturningViewSearchOptions options;
    options.maximum_matte_crop_pixels_ = 16;
    detail::CpuReturningViewSearch search(options);
    cv::Mat view(720, 1280, CV_8UC1, cv::Scalar(182));
    draw_print(view, 42, {320, 208});
    view(cv::Rect(88, 88, 16, 16)).setTo(50);
    CpuResult result;
    result.ids_ = {100};
    for (int i = 0; i < 3; ++i) {
        EXPECT_FALSE(search.detect(view, false, result, 2, 7));
        EXPECT_EQ(result.ids_, (std::vector<int>{100}));
    }
    view(cv::Rect(88, 88, 16, 16)).setTo(182);
    ASSERT_TRUE(search.detect(view, false, result, 2, 7));
    EXPECT_EQ(result.ids_, (std::vector<int>{42}));
}

TEST(ReturningViewSearch, RetriesDisjointQuadWhenAnotherRimCannotBeDecoded) {
    cv::Mat frame(720, 1280, CV_8UC1, cv::Scalar(115));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const auto paint = [&](int id, int side, cv::Point center, int contrast, bool damage) {
        cv::Mat tag, paper(96, 96, CV_8UC1, cv::Scalar(185));
        dictionary.generateImageMarker(id, 80, tag);
        if (damage) {
            // Leave the rim intact but flip two interior columns in every row.
            for (int cell = 0; cell < 36; cell += 3) {
                auto block = tag(cv::Rect(10 + 10 * (cell % 6), 10 + 10 * (cell / 6), 10, 10));
                cv::bitwise_not(block, block);
            }
        }
        tag.convertTo(paper(cv::Rect(8, 8, 80, 80)), CV_8U, contrast / 255., 185 - contrast);
        auto transform = cv::getRotationMatrix2D({48, 48}, 0, side / 80.);
        transform.at<double>(0, 2) += center.x - 48;
        transform.at<double>(1, 2) += center.y - 48;
        cv::warpAffine(paper, frame, transform, frame.size(), cv::INTER_LINEAR,
                       cv::BORDER_TRANSPARENT);
    };
    detail::CpuReturningViewSearch search;
    CpuResult result;
    paint(125, 18, {782, 389}, 163, false);
    ASSERT_TRUE(search.detect(frame, false, result));
    ASSERT_EQ(result.ids_, (std::vector<int>{125}));
    const auto single = result.corners_;
    paint(232, 64, {270, 232}, 135, true);
    ASSERT_TRUE(search.detect(frame, false, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{125}));
    EXPECT_EQ(result.corners_, single);
}

TEST(ReturningViewSearch, DeclinesWhenCurrentQuadBudgetWouldDropAnEntrant) {
    CpuReturningViewSearchOptions options;
    options.maximum_quads_ = 1;
    detail::CpuReturningViewSearch search(options);
    cv::Mat view(720, 1280, CV_8UC1, cv::Scalar(182));
    draw_print(view, 42, {220, 190});
    draw_print(view, 113, {572, 326});
    // Each square fits inside its own 64-pixel shading tile and forms a current quad.
    view(cv::Rect(80, 80, 24, 24)).setTo(0);
    view(cv::Rect(144, 80, 24, 24)).setTo(0);
    detail::CpuReturningViewSearch unrestricted;
    CpuResult reference;
    ASSERT_TRUE(unrestricted.detect(view, false, reference));
    ASSERT_EQ(reference.ids_.size(), 2U);
    CpuResult result;
    result.ids_ = {100};
    EXPECT_FALSE(search.detect(view, false, result));
    EXPECT_EQ(result.ids_, (std::vector<int>{100}));
}

TEST(ReturningViewSearch, RegionalLimitsRejectInvalidTileCountOrFrameCoverage) {
    CpuReturningViewSearchOptions options;
    options.windows_->changed_samples_ = 65;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.windows_->changed_samples_ = 64;
    EXPECT_TRUE(detail::valid_returning_view_search(options));
    options.windows_->maximum_gradual_crop_side_px_ = -1;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.windows_->maximum_gradual_crop_side_px_ = 0;
    EXPECT_TRUE(detail::valid_returning_view_search(options));
    options.windows_->maximum_frame_fraction_ = 1.1;
    EXPECT_FALSE(detail::valid_returning_view_search(options));
    options.windows_.reset();
    EXPECT_TRUE(detail::valid_returning_view_search(options));
}

TEST(ReturningViewSearch, GradualContrastReturnsToATileAfterClutterClears) {
    CpuReturningWindowOptions options;
    options.maximum_frame_fraction_ = 1.;
    cv::Mat backing(53, 97, CV_8U, cv::Scalar(92));
    auto guide = backing(cv::Rect(3, 2, 83, 48));
    const auto native = guide.size() * 4;
    // Cover each half of a vector pair and the last partial tile in a strided view.
    for (const int x : {0, 8, 16, 80}) {
        detail::ReturningWindowReference reference;
        detail::ReturningViewWindows search;
        guide.setTo(92);
        auto changed = guide(cv::Rect(x, 16, 2, 8));
        changed.setTo(212);
        reference.update(guide, {}, 1, true);
        std::vector<cv::Rect> regions;
        auto previous = guide.clone();
        changed.setTo(92);
        ASSERT_TRUE(search.locate(guide, previous, reference, options, native, regions));
        reference.update(guide, {}, 1, false);
        guide.copyTo(previous);
        ASSERT_TRUE(search.locate(guide, previous, reference, options, native, regions));
        ASSERT_TRUE(regions.empty());
        for (int contrast = 2; contrast <= options.contrast_growth_; contrast += 2) {
            guide.copyTo(previous);
            changed.setTo(92 + contrast);
            ASSERT_TRUE(search.locate(guide, previous, reference, options, native, regions));
            reference.update(guide, {}, 1, false);
        }
        const cv::Point arrival(4 * x, 4 * 16);
        EXPECT_TRUE(std::any_of(regions.begin(), regions.end(), [&](const cv::Rect& region) {
            return region.contains(arrival);
        })) << x;
    }
}

TEST(ReturningViewSearch, VerifiesAFaintRotatedArrivalBeforeNativeScaleAcquisition) {
    cv::Mat background(720, 1280, CV_8UC1, cv::Scalar(175));
    cv::Mat marker, paper(96, 96, CV_8UC1, cv::Scalar(202));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    dictionary.generateImageMarker(215, 80, marker);
    marker.convertTo(paper(cv::Rect(8, 8, 80, 80)), CV_8U, 55. / 255., 147.);
    auto transform = cv::getRotationMatrix2D({48, 48}, 17., 24. / 80.);
    transform.at<double>(0, 2) += 59.4 - 48;
    transform.at<double>(1, 2) += 653.37 - 48;
    auto target = background.clone();
    cv::warpAffine(paper, target, transform, target.size(), cv::INTER_LINEAR,
                   cv::BORDER_TRANSPARENT);
    const std::vector<cv::Point2f> on_paper{
            {7.5F, 7.5F}, {87.5F, 7.5F}, {87.5F, 87.5F}, {7.5F, 87.5F}};
    std::vector<cv::Point2f> corners;
    cv::transform(on_paper, corners, transform);

    CpuReturningViewSearchOptions native_options;
    native_options.windows_->maximum_gradual_crop_side_px_ = 0;
    detail::CpuReturningViewSearch native(native_options), regional;
    int earlier = 0;
    for (int visit = 0; visit <= 20; ++visit) {
        cv::Mat frame;
        cv::addWeighted(background, 1. - visit / 20., target, visit / 20., 0., frame);
        CpuResult reference, actual;
        ASSERT_TRUE(native.detect(frame, visit == 0, reference, 2, 3));
        ASSERT_TRUE(regional.detect(frame, visit == 0, actual, 2, 3));
        if (actual.ids_.empty()) {
            EXPECT_TRUE(reference.ids_.empty());
            continue;
        }
        ASSERT_EQ(actual.ids_, (std::vector<int>{215}));
        for (std::size_t i = 0; i < corners.size(); ++i)
            EXPECT_LT(cv::norm(actual.corners_[0][i] - corners[i]), 2.);
        earlier += reference.ids_.empty();
    }
    EXPECT_GT(earlier, 0);
    CpuResult cleared;
    ASSERT_TRUE(regional.detect(background, false, cleared, 2, 3));
    EXPECT_TRUE(cleared.ids_.empty());
}

TEST(ReturningViewSearch, RegionalReadsFollowGradualArrivalsAcrossPitchedViews) {
    CpuReturningViewSearchOptions full_options;
    full_options.windows_.reset();
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat print;
    dictionary.generateImageMarker(241, 32, print);

    for (const int level : {112, 175, 224}) {
        detail::CpuReturningViewSearch full(full_options), regional;
        cv::Mat backing(727, 1301, CV_8UC1, cv::Scalar(241));
        auto frame = backing(cv::Rect(7, 3, 1280, 720));
        for (int y = 0; y < frame.rows; ++y)
            for (int x = 0; x < frame.cols; ++x)
                frame.at<uchar>(y, x) =
                        static_cast<uchar>(level + 4 * x / frame.cols +
                                           (level == 175 ? 6 * ((x / 13 + y / 9) % 2) : 0));
        draw_print(frame, 42, {318, 206});
        const cv::Mat background = frame.clone();
        const cv::Rect arrival(1017, 639, print.cols, print.rows);
        int confirmed = 0;
        for (int visit = 0; visit <= 40; ++visit) {
            background.copyTo(frame);
            for (int y = 0; y < print.rows; ++y)
                for (int x = 0; x < print.cols; ++x)
                    if (print.at<uchar>(y, x) == 0)
                        frame.at<uchar>(arrival.y + y, arrival.x + x) -=
                                static_cast<uchar>(visit * 2);
            CpuResult expected, actual;
            ASSERT_TRUE(full.detect(frame, visit == 0, expected, 2, 17));
            ASSERT_TRUE(regional.detect(frame, visit == 0, actual, 2, 17));
            for (std::size_t i = 0; i < actual.ids_.size(); ++i) {
                const int id = actual.ids_[i];
                EXPECT_TRUE(id == 42 || id == 241);
                EXPECT_EQ(std::count(actual.ids_.begin(), actual.ids_.end(), id), 1);
                if (id == 241) {
                    EXPECT_GT(visit, 0);
                    EXPECT_LT(cv::norm(actual.corners_[i][0] - cv::Point2f(arrival.tl())), 2.);
                    EXPECT_LT(cv::norm(actual.corners_[i][2] - cv::Point2f(arrival.br())), 2.);
                }
            }
            for (std::size_t i = 0; i < expected.ids_.size(); ++i) {
                const auto found =
                        std::find(actual.ids_.begin(), actual.ids_.end(), expected.ids_[i]);
                ASSERT_NE(found, actual.ids_.end());
                const auto j = static_cast<std::size_t>(found - actual.ids_.begin());
                for (std::size_t corner = 0; corner < 4; ++corner)
                    EXPECT_LT(cv::norm(expected.corners_[i][corner] - actual.corners_[j][corner]),
                              2.);
                confirmed += expected.ids_[i] == 241;
            }
        }
        EXPECT_GT(confirmed, 0);
        background.copyTo(frame);
        CpuResult removed;
        ASSERT_TRUE(regional.detect(frame, false, removed, 2, 17));
        EXPECT_EQ(removed.ids_, (std::vector<int>{42}));
    }
}
}  // namespace aruco3cuda::cpu
