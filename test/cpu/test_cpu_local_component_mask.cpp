// SPDX-License-Identifier: Apache-2.0
#include "cpu_local_component_mask.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

#include <opencv2/objdetect/aruco_detector.hpp>
#include "cpu_detector.hpp"
#include "cpu_tag36h11_video.hpp"

namespace aruco3cuda::cpu {
namespace {
cv::Mat reference_tiles(const cv::Mat& image, int min_count, int contrast) {
    cv::Mat tiles((image.rows + 15) / 16, (image.cols + 15) / 16, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < tiles.rows; ++row) {
        for (int col = 0; col < tiles.cols; ++col) {
            int counts[4]{};
            const int left = col * 16, top = row * 16;
            const int right = std::min(image.cols, left + 16),
                      bottom = std::min(image.rows, top + 16);
            for (int y = top; y + 2 < bottom; y += 2) {
                for (int x = left; x + 2 < right; x += 2) {
                    const int center = image.at<std::uint8_t>(y, x);
                    const int dx = image.at<std::uint8_t>(y, x + 2) - center;
                    const int dy = image.at<std::uint8_t>(y + 2, x) - center;
                    counts[0] += dx > contrast;
                    counts[1] += -dx > contrast;
                    counts[2] += dy > contrast;
                    counts[3] += -dy > contrast;
                }
            }
            if (std::all_of(std::begin(counts), std::end(counts),
                            [&](int n) { return n >= min_count; }))
                tiles.at<std::uint8_t>(row, col) = 255;
        }
    }
    cv::dilate(tiles, tiles, cv::Mat());
    return tiles;
}

TEST(LocalComponentMask, PitchedInputsMatchIsolatedAdaptiveThresholdAndScalarTileSelection) {
    cv::Mat parent(81, 1044, CV_8UC1), actual_tiles;
    cv::RNG random(9277);
    random.fill(parent, cv::RNG::UNIFORM, 0, 256);
    std::vector<std::uint64_t> packed;
    for (const int width : {1, 16, 17, 18, 63, 64, 65, 127, 128, 129, 192, 193, 1023, 1024, 1025}) {
        const cv::Mat image = parent(cv::Rect(3, 2, width, 73));
        for (const int minimum : {1, 7, 20, 49}) {
            const cv::Mat expected_tiles = reference_tiles(image, minimum, 20);
            for (const int offset : {1, 7, 255}) {
                detail::local_component_mask(image, minimum, 20, offset, actual_tiles, packed);
                ASSERT_EQ(cv::countNonZero(actual_tiles != expected_tiles), 0);
                cv::Mat binary;
                cv::adaptiveThreshold(image.clone(), binary, 255, cv::ADAPTIVE_THRESH_MEAN_C,
                                      cv::THRESH_BINARY_INV, 3, offset);
                const int words = (width + 63) / 64;
                ASSERT_EQ(packed.size(), static_cast<std::size_t>(words) * image.rows);
                for (int y = 0; y < image.rows; ++y) {
                    for (int w = 0; w < words; ++w) {
                        std::uint64_t expected = 0;
                        for (int bit = 0; bit < 64 && w * 64 + bit < width; ++bit) {
                            const int x = w * 64 + bit;
                            if (expected_tiles.at<std::uint8_t>(y / 16, x / 16) &&
                                binary.at<std::uint8_t>(y, x))
                                expected |= UINT64_C(1) << bit;
                        }
                        ASSERT_EQ(packed[static_cast<std::size_t>(y) * words + w], expected)
                                << width << " pixels, offset " << offset << ", row " << y
                                << ", word " << w;
                    }
                }
            }
        }
    }
}

TEST(LocalComponentMask, CoarseNativeBorderSearchRecoversLargeMarkerOnPitchedFrame) {
    auto profile = tag36h11_search_config(Tag36h11Search::kMultiscaleComponents);
    CpuDetector detector;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", profile.detector_, nullptr,
                                  profile.video_.detector_options_),
              Status::kOk);
    cv::Mat parent(497, 667, CV_8UC1, cv::Scalar(19));
    cv::Mat frame = parent(cv::Rect(7, 9, 647, 479));
    frame.setTo(247);
    cv::Mat tag;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 43, 192, tag);
    tag.copyTo(frame(cv::Rect(156, 104, tag.cols, tag.rows)));
    CpuResult result;
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    ASSERT_EQ(result.ids_, std::vector<int>{43});
    const std::array<cv::Point2f, 4> corners{
            {{155.5F, 103.5F}, {347.5F, 103.5F}, {347.5F, 295.5F}, {155.5F, 295.5F}}};
    for (std::size_t i = 0; i < corners.size(); ++i)
        EXPECT_LT(cv::norm(result.corners_[0][i] - corners[i]), .7);
    frame.setTo(247);
    ASSERT_EQ(detector.detect(frame, &result), Status::kOk);
    EXPECT_TRUE(result.ids_.empty());
}

TEST(LocalComponentMask, RejectsIncompatibleSamplingAndInvalidLimits) {
    CpuDetector detector;
    CpuOptions options;
    options.local_component_min_transitions_ = 7;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options),
              Status::kInvalidConfig);
    options.decode_at_source_resolution_ = true;
    options.candidate_box_stride_px_ = 2;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options), Status::kOk);
    for (int invalid : {-1, 50}) {
        options.local_component_min_transitions_ = invalid;
        EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options),
                  Status::kInvalidConfig);
    }
    options.local_component_min_transitions_ = 7;
    options.local_component_contrast_ = 256;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options),
              Status::kInvalidConfig);
    options.local_component_contrast_ = 20;
    options.local_component_max_side_ = 32768;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options),
              Status::kInvalidConfig);
}
}  // namespace
}  // namespace aruco3cuda::cpu
