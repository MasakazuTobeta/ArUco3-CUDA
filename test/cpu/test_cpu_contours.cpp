// SPDX-License-Identifier: Apache-2.0
#include "cpu_contours.hpp"

#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "aruco3cuda/config.hpp"
#include "cpu_candidates.hpp"

namespace {

using Quads = std::vector<std::vector<cv::Point2f>>;
using Contours = std::vector<std::vector<cv::Point>>;
using aruco3cuda::DetectorConfig;
using aruco3cuda::cpu::detail::ContourWorkspace;

class CpuContoursTest : public ::testing::Test {
protected:
    void SetUp() override {
        this->previous_threads_ = cv::getNumThreads();
        cv::setNumThreads(1);
    }
    void TearDown() override { cv::setNumThreads(this->previous_threads_); }

private:
    int previous_threads_ = 1;
};

void expect_same_candidates(ContourWorkspace& workspace, const cv::Mat& image,
                            const DetectorConfig& config, Quads* actual, Contours* paths) {
    Quads expected = *actual;
    Contours expected_paths = *paths;
    const cv::Mat original = image.clone();
    // The pinned OpenCV TRU implementation requires an isolated binary image;
    // feeding a raw ROI can read its parent's nonzero border and is not a
    // reliable oracle. The custom workspace must isolate the supplied ROI.
    aruco3cuda::hybrid::find_quad_candidates(original, config, expected, expected_paths);
    workspace.append(image, config, *actual, *paths);
    ASSERT_EQ(*actual, expected);
    ASSERT_EQ(*paths, expected_paths);
    ASSERT_EQ(cv::countNonZero(image != original), 0);
}

TEST_F(CpuContoursTest, reused_scratch_preserves_exact_paths_on_strided_random_binary_inputs) {
    ContourWorkspace workspace;
    cv::RNG random(2026111703U);
    for (cv::Size size : {cv::Size(1, 1), cv::Size(2, 3), cv::Size(31, 17), cv::Size(127, 65),
                          cv::Size(321, 239)}) {
        cv::Mat owner(size.height + 9, size.width + 31, CV_8UC1, cv::Scalar(255));
        cv::Mat image = owner(cv::Rect(5, 3, size.width, size.height));
        for (int sample = 0; sample < 12; ++sample) {
            random.fill(image, cv::RNG::UNIFORM, 0, 100);
            cv::threshold(image, image, (sample * 13) % 100,
                          sample % 3 == 0 ? 1.0 : (sample % 3 == 1 ? 128.0 : 255.0),
                          cv::THRESH_BINARY);
            for (bool aruco3 : {false, true}) {
                DetectorConfig config;
                config.use_aruco3_detection_ = aruco3;
                config.min_side_length_canonical_img_px_ = 1 + sample % 9;
                config.min_marker_perimeter_rate_ = sample % 2 == 0 ? 0.001 : 0.03;
                config.max_marker_perimeter_rate_ = sample % 3 == 0 ? 1.5 : 4.0;
                config.polygonal_approx_accuracy_rate_ = sample % 2 == 0 ? 0.005 : 0.03;
                config.min_corner_distance_rate_ = sample % 3 == 0 ? 0.0 : 0.05;
                SCOPED_TRACE("size=" + std::to_string(size.width) + "x" +
                             std::to_string(size.height) + " sample=" + std::to_string(sample) +
                             " aruco3=" + std::to_string(aruco3));
                Quads candidates;
                Contours paths;
                expect_same_candidates(workspace, image, config, &candidates, &paths);
                ASSERT_FALSE(::testing::Test::HasFailure());
            }
        }
    }
}

TEST_F(CpuContoursTest, holes_diagonal_contacts_and_append_order_match_serial_opencv) {
    ContourWorkspace workspace;
    cv::Mat image(239, 321, CV_8UC1, cv::Scalar(0));
    for (int inset : {7, 23, 41, 61, 83}) {
        cv::rectangle(image, cv::Point(inset, inset),
                      cv::Point(image.cols - 1 - inset, image.rows - 1 - inset), cv::Scalar(255),
                      1 + inset % 3);
    }
    cv::rectangle(image, cv::Rect(15, 15, 16, 16), cv::Scalar(255), cv::FILLED);
    cv::rectangle(image, cv::Rect(31, 31, 16, 16), cv::Scalar(255), cv::FILLED);
    cv::line(image, cv::Point(4, 201), cv::Point(200, 5), cv::Scalar(255), 1);
    DetectorConfig config;
    config.use_aruco3_detection_ = false;
    config.min_marker_perimeter_rate_ = 0.001;
    Quads candidates{{cv::Point2f(1.0F, 2.0F), cv::Point2f(3.0F, 4.0F), cv::Point2f(5.0F, 6.0F),
                      cv::Point2f(7.0F, 8.0F)}};
    Contours paths{{cv::Point(17, 23)}};
    for (int repeat = 0; repeat < 4; ++repeat) {
        expect_same_candidates(workspace, image, config, &candidates, &paths);
        ASSERT_FALSE(::testing::Test::HasFailure());
        cv::bitwise_not(image, image);
    }
    EXPECT_EQ(candidates.front().front(), cv::Point2f(1.0F, 2.0F));
    EXPECT_EQ(paths.front(), std::vector<cv::Point>({cv::Point(17, 23)}));
}

TEST_F(CpuContoursTest, isolated_pixels_keep_order_at_padded_scan_word_boundaries) {
    ContourWorkspace workspace;
    for (int width : {7, 8, 9, 15, 16, 17, 31, 32, 33, 65}) {
        SCOPED_TRACE(width);
        cv::Mat parent(40, width + 11, CV_8UC1, cv::Scalar(177));
        cv::Mat image = parent(cv::Rect(3, 1, width, 35));
        image.setTo(0);
        for (int x = 0; x < width; x += 2) {
            image.at<std::uint8_t>(0, x) = 253;
            image.at<std::uint8_t>(34, x) = 1;
        }
        cv::rectangle(image, cv::Rect(1, 8, 4, 4), cv::Scalar(117), cv::FILLED);
        cv::rectangle(image, cv::Rect(width - 4, 22, 4, 4), cv::Scalar(54), cv::FILLED);
        image.at<std::uint8_t>(7, 0) = 1;  // Diagonal contact with the first component.
        image.at<std::uint8_t>(16, width - 1) = 1;

        DetectorConfig config;
        config.use_aruco3_detection_ = false;
        config.min_marker_perimeter_rate_ = 0.0;
        Quads all_quads;
        Contours all_paths;
        expect_same_candidates(workspace, image, config, &all_quads, &all_paths);
        ASSERT_FALSE(::testing::Test::HasFailure());
        ASSERT_FALSE(all_quads.empty());

        config.min_marker_perimeter_rate_ = 2.125 / std::max(width, image.rows);
        Quads filtered_quads;
        Contours filtered_paths;
        expect_same_candidates(workspace, image, config, &filtered_quads, &filtered_paths);
        ASSERT_FALSE(::testing::Test::HasFailure());
        EXPECT_EQ(filtered_quads, all_quads);
        EXPECT_EQ(filtered_paths, all_paths);
    }
}

TEST_F(CpuContoursTest, packed_transitions_preserve_ordered_full_paths_above_four_pixels) {
    aruco3cuda::cpu::detail::ContourScanner scanner;
    cv::RNG random(20261202);
    for (int width : {63, 64, 65, 127, 128, 129}) {
        cv::Mat owner(42, width + 8, CV_8UC1, cv::Scalar(255));
        cv::Mat image = owner(cv::Rect(3, 2, width, 37));
        for (int sample = 1; sample < 32; ++sample) {
            random.fill(image, cv::RNG::UNIFORM, 0, 32);
            cv::threshold(image, image, sample, 255, cv::THRESH_BINARY);
            Contours expected;
            Contours actual;
            // A closed full path repeats its first point. Single-pixel holes have
            // four steps and are eligible for skipping only above that cutoff.
            scanner.for_each<cv::CHAIN_APPROX_NONE>(image, true, [&](const auto& path) {
                if (path.size() > 5U)
                    expected.push_back(path);
            });
            scanner.for_each<cv::CHAIN_APPROX_NONE, true, true, 0>(image, true,
                                                                   [&](const auto& path) {
                                                                       if (path.size() > 5U)
                                                                           actual.push_back(path);
                                                                   });
            ASSERT_EQ(actual, expected) << width << " " << sample;
        }
    }
}

TEST_F(CpuContoursTest, packed_candidates_keep_exact_paths_across_reused_dense_masks) {
    ContourWorkspace workspace;
    cv::RNG rng(374025080U);
    DetectorConfig config;
    config.use_aruco3_detection_ = true;
    config.min_side_length_canonical_img_px_ = 8;
    for (int width : {63, 64, 65, 79, 80, 81, 127, 128, 129, 641, 1025}) {
        cv::Mat owner(178, width + 27, CV_8UC1, cv::Scalar(190));
        auto mask = owner(cv::Rect(5, 3, width, 169));
        for (const int threshold : {19, 51, 82}) {
            rng.fill(mask, cv::RNG::UNIFORM, 0, 100);
            cv::threshold(mask, mask, threshold, 255, cv::THRESH_BINARY);
            cv::rectangle(mask, {2, 2}, {width - 3, 166}, cv::Scalar(255), 2);
            cv::rectangle(mask, {9, 9}, {width - 10, 155}, cv::Scalar(0), 2);
            cv::line(mask, {3, 165}, {width - 4, 4}, cv::Scalar(255), 1);
            SCOPED_TRACE(width);
            SCOPED_TRACE(threshold);
            Quads candidates;
            Contours contours;
            expect_same_candidates(workspace, mask, config, &candidates, &contours);
            ASSERT_FALSE(::testing::Test::HasFailure());
        }
    }
}

TEST_F(CpuContoursTest, anchored_runs_preserve_the_scan_origin_and_all_unit_steps) {
    using namespace aruco3cuda::cpu::detail;
    BasicContourScanner<true> scanner;
    cv::Mat owner(111, 663, CV_8UC1, cv::Scalar(77));
    cv::Mat mask = owner(cv::Rect(7, 2, 645, 105));
    mask.setTo(0);
    cv::rectangle(mask, {0, 0}, {75, 90}, cv::Scalar(255), cv::FILLED);
    cv::rectangle(mask, {10, 10}, {65, 75}, cv::Scalar(0), cv::FILLED);
    const std::vector<cv::Point> polygon{{127, 6},  {166, 6},  {191, 31}, {191, 69},
                                         {168, 92}, {126, 92}, {107, 73}, {107, 26}};
    cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
    cv::line(mask, {191, 69}, {250, 10}, cv::Scalar(255), 1);
    cv::line(mask, {641, 104}, {642, 104}, cv::Scalar(255), 1);
    mask.at<std::uint8_t>(0, 644) = 255;

    for (int invert = 0; invert < 2; ++invert) {
        Contours expected;
        cv::findContours(mask.clone(), expected, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        std::reverse(expected.begin(), expected.end());
        Contours actual;
        scanner.for_each<cv::CHAIN_APPROX_SIMPLE, true, false, 0>(
                mask, false, [&](const auto& runs) {
                    auto& path = actual.emplace_back();
                    if (runs.size() == 1) {
                        path = runs;
                        EXPECT_EQ(scanner.run_perimeter(), 1U);
                        return;
                    }
                    for (std::size_t i = 0; i < runs.size(); ++i) {
                        auto point = runs[i];
                        const auto end = runs[(i + 1) % runs.size()];
                        const auto delta = end - point;
                        ASSERT_TRUE(delta.x == 0 || delta.y == 0 ||
                                    std::abs(delta.x) == std::abs(delta.y));
                        const cv::Point step((delta.x > 0) - (delta.x < 0),
                                             (delta.y > 0) - (delta.y < 0));
                        for (; point != end; point += step)
                            path.push_back(point);
                    }
                    EXPECT_EQ(scanner.run_perimeter(), path.size());
                });
        EXPECT_EQ(actual, expected);
        cv::bitwise_not(mask, mask);
    }
}

TEST_F(CpuContoursTest, invalid_images_fail_before_scratch_access) {
    ContourWorkspace workspace;
    DetectorConfig config;
    Quads candidates;
    Contours paths;
    EXPECT_THROW(workspace.append(cv::Mat(), config, candidates, paths), cv::Exception);
    EXPECT_THROW(workspace.append(cv::Mat(17, 19, CV_16UC1), config, candidates, paths),
                 cv::Exception);
    cv::Mat oversized(1, 1, CV_8UC1);
    oversized.rows = 65536;
    oversized.cols = 65536;
    oversized.step[0] = 65536U;
    EXPECT_THROW(workspace.append(oversized, config, candidates, paths), cv::Exception);
}

TEST_F(CpuContoursTest, compressed_paths_keep_opencv_order_and_isolate_strided_input) {
    aruco3cuda::cpu::detail::ContourScanner scanner;
    cv::RNG random(1203993317U);
    for (const int width : {1, 7, 16, 31, 32, 33, 81}) {
        cv::Mat storage(59, width + 35, CV_8UC1, cv::Scalar(183));
        cv::Mat image = storage(cv::Rect(8, 5, width, 47));
        for (int sample = 0; sample < 8; ++sample) {
            random.fill(image, cv::RNG::UNIFORM, 0, 100);
            cv::threshold(image, image, sample * 13, 117, cv::THRESH_BINARY);
            if (width >= 16) {
                // A hollow border and a diagonally touching pixel can affect the
                // first point and direction of both the outer and inner paths.
                cv::rectangle(image, {2, 3}, {width - 3, 37}, cv::Scalar(255), 1);
                cv::rectangle(image, {5, 6}, {width - 6, 33}, cv::Scalar(0), cv::FILLED);
                image.at<std::uint8_t>(2, 1) = 255;
            }
            const cv::Mat original = storage.clone();
            Contours expected, actual;
            cv::findContours(image.clone(), expected, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
            scanner.for_each<cv::CHAIN_APPROX_SIMPLE>(
                    image, false, [&](const auto& path) { actual.push_back(path); });
            std::reverse(actual.begin(), actual.end());
            ASSERT_EQ(actual, expected);
            ASSERT_EQ(cv::countNonZero(storage != original), 0);
        }
    }
}

}  // namespace
