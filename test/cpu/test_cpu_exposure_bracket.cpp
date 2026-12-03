// SPDX-License-Identifier: Apache-2.0
#include "cpu_detector.hpp"
#include "cpu_native_tile_mask.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace aruco3cuda::cpu {
namespace {
TEST(CpuExposureBracket, preserves_dictionary_ids_corner_order_and_pitched_input) {
    for (const auto& family : {std::pair{"DICT_4X4_50", cv::aruco::DICT_4X4_50},
                               std::pair{"DICT_APRILTAG_36h11", cv::aruco::DICT_APRILTAG_36h11}}) {
        DetectorConfig config;
        CpuOptions options;
        configure_exposure_bracket(config, options);
        CpuDetector detector;
        std::string message;
        ASSERT_EQ(detector.initialize(family.first, config, &message, options), Status::kOk)
                << message;
        cv::Mat storage(137, 439, CV_8UC1, cv::Scalar(7));
        auto image = storage(cv::Rect(9, 5, 414, 121));
        cv::Mat code;
        cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(family.second), 17, 72,
                                       code);
        const std::array<int, 3> dark = {30, 100, 170};
        const std::array<int, 3> light = {100, 168, 240};
        for (int i = 0; i < 3; ++i) {
            image.colRange(i * 138, (i + 1) * 138).setTo(light[i]);
            cv::Mat marker;
            code.convertTo(marker, CV_8U, (light[i] - dark[i]) / 255.0, dark[i]);
            if (i == 1)
                cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
            if (i == 2)
                cv::rotate(marker, marker, cv::ROTATE_180);
            marker.copyTo(image(cv::Rect(i * 138 + 25, 20, 72, 72)));
        }
        const cv::Mat before = storage.clone();
        CpuResult result;
        ASSERT_EQ(detector.detect(image, &result, &message), Status::kOk) << message;
        ASSERT_EQ(result.ids_.size(), 3U) << family.first;
        std::array<bool, 3> seen{};
        for (std::size_t k = 0; k < result.ids_.size(); ++k) {
            EXPECT_EQ(result.ids_[k], 17);
            const auto& q = result.corners_[k];
            const int i = static_cast<int>(q.front().x) / 138;
            ASSERT_GE(i, 0);
            ASSERT_LT(i, 3);
            EXPECT_FALSE(seen[i]);
            seen[i] = true;
            const cv::Point2f expected[4] = {{25.0F + 138 * i, 20},
                                             {96.0F + 138 * i, 20},
                                             {96.0F + 138 * i, 91},
                                             {25.0F + 138 * i, 91}};
            for (int j = 0; j < 4; ++j)
                EXPECT_LT(cv::norm(q[j] - expected[(j + i) % 4]), 2.0);
        }
        EXPECT_EQ(cv::countNonZero(before != storage), 0);
        image.setTo(127);
        ASSERT_EQ(detector.detect(image, &result, &message), Status::kOk);
        EXPECT_TRUE(result.ids_.empty());
    }
}

TEST(CpuExposureBracket, retains_tags_beyond_the_packed_component_coordinate_range) {
    cv::Mat code;
    cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), 17,
                                   48, code);
    for (const auto extent : {cv::Size(65536, 84), cv::Size(84, 65536)}) {
        cv::Mat image(extent, CV_8UC1, cv::Scalar(250));
        const cv::Point origin(image.cols > image.rows ? image.cols - 100 : 17,
                               image.rows > image.cols ? image.rows - 100 : 17);
        code.copyTo(image(cv::Rect(origin, code.size())));
        for (auto configure : {configure_exposure_bracket, configure_native_tiles}) {
            for (const auto& mode :
                 {std::pair<bool, bool>{false, false}, {true, false}, {true, true}}) {
                DetectorConfig config;
                CpuOptions options;
                configure(config, options);
                options.fused_cells_ = mode.first;
                options.sparse_pyramid_ = mode.second;
                CpuDetector detector;
                ASSERT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options),
                          Status::kOk);
                CpuResult result;
                std::string message;
                ASSERT_EQ(detector.detect(image, &result, &message), Status::kOk) << message;
                ASSERT_EQ(result.ids_, std::vector<int>{17});
                const std::array<cv::Point2f, 4> local = {
                        cv::Point2f(0, 0), {47, 0}, {47, 47}, {0, 47}};
                ASSERT_EQ(result.corners_.front().size(), local.size());
                for (std::size_t corner = 0; corner < local.size(); ++corner)
                    EXPECT_LT(cv::norm(result.corners_.front()[corner] -
                                       (cv::Point2f(origin) + local[corner])),
                              2.0);
            }
        }
    }
}

TEST(CpuNativeTiles, pitched_rows_odd_edges_and_bit_boundaries_match_scalar_mask) {
    cv::RNG rng(481302);
    for (const int width : {1, 15, 17, 32, 63, 64, 65, 128, 131, 192, 256}) {
        for (const int height : {1, 2, 17, 39}) {
            cv::Mat storage(height + 5, width + 11, CV_8UC1);
            rng.fill(storage, cv::RNG::UNIFORM, 0, 256);
            auto input = storage(cv::Rect(5, 3, width, height));
            if (width >= 192)
                input.colRange(0, 64).setTo(127);
            CpuNativeTileOptions options;
            detail::NativeTileMask helper;
            std::vector<std::uint64_t> packed;
            const auto size = helper.build(input, options, packed);
            ASSERT_EQ(size, cv::Size(width, (height + 1) / 2));
            cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);
            for (int y = 0; y < height; y += 32)
                for (int x = 0; x < width; x += 32) {
                    int lo = 255, hi = 0;
                    for (int yy = y; yy < std::min(y + 32, height); yy += 4)
                        for (int xx = x; xx < std::min(x + 32, width); xx += 2) {
                            const int pixel = input.at<std::uint8_t>(yy, xx);
                            lo = std::min(lo, pixel);
                            hi = std::max(hi, pixel);
                        }
                    if (hi - lo < std::clamp(hi / 2, 8, 64))
                        continue;
                    for (int yy = y; yy < std::min(y + 32, height); ++yy)
                        for (int xx = x; xx < std::min(x + 32, width); ++xx)
                            mask.at<std::uint8_t>(yy / 2, xx) |=
                                    input.at<std::uint8_t>(yy, xx) <= (hi + lo) / 2;
                }
            const int words = (width + 63) / 64;
            for (int y = 0; y < size.height; ++y)
                for (int x = 0; x < words * 64; ++x) {
                    bool expected = x < width && mask.at<std::uint8_t>(y, x);
                    if (expected && y > 0 && y + 1 < size.height) {
                        const int count = mask.at<std::uint8_t>(y - 1, x) +
                                          mask.at<std::uint8_t>(y + 1, x) +
                                          (x > 0 && mask.at<std::uint8_t>(y, x - 1)) +
                                          (x + 1 < width && mask.at<std::uint8_t>(y, x + 1));
                        expected = count >= 2;
                    }
                    ASSERT_EQ(bool((packed[y * words + x / 64] >> (x % 64)) & 1U), expected)
                            << width << " " << height << " at " << x << "," << y;
                }
        }
    }
}

TEST(CpuNativeTiles, decodes_rotated_repeated_ids_in_different_illumination) {
    DetectorConfig config;
    CpuOptions options;
    configure_native_tiles(config, options);
    CpuDetector detector;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    cv::Mat storage(76, 196, CV_8U, cv::Scalar(220));
    auto image = storage(cv::Rect(3, 5, 183, 65));
    image.colRange(0, 80).setTo(30);
    cv::Mat code, dark;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), 17, 24, code);
    code.convertTo(dark, CV_8U, 27. / 255, 3);
    dark.copyTo(image(cv::Rect(20, 17, 24, 24)));
    cv::rotate(code, code, cv::ROTATE_90_CLOCKWISE);
    code.copyTo(image(cv::Rect(126, 27, 24, 24)));
    CpuResult result;
    ASSERT_EQ(detector.detect(image, &result), Status::kOk);
    ASSERT_EQ(result.ids_, (std::vector<int>{17, 17}));
    for (const auto& q : result.corners_) {
        const auto first = q[0].x < 90 ? cv::Point2f(20, 17) : cv::Point2f(149, 27);
        EXPECT_LT(cv::norm(q[0] - first), 2);
    }
    image.setTo(17);
    ASSERT_EQ(detector.detect(image, &result), Status::kOk);
    EXPECT_TRUE(result.ids_.empty());
    options.exposure_bracket_->native_tiles_->tile_side_px_ = 17;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options),
              Status::kInvalidConfig);
}

TEST(CpuNativeTiles, SamplesSmallPayloadAtProjectedCellCenters) {
    DetectorConfig config;
    CpuOptions options;
    configure_native_tiles(config, options);
    CpuDetector detector;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat marker;
    dictionary.generateImageMarker(41, 44, marker);
    cv::Mat large(220, 300, CV_8U, cv::Scalar(196));
    marker.convertTo(large(cv::Rect(81, 67, 44, 44)), CV_8U, 160. / 255., 36.);
    cv::Mat storage(61, 91, CV_8U, cv::Scalar(17));
    cv::Mat gray = storage(cv::Rect(7, 3, 75, 55));
    cv::resize(large, gray, gray.size(), 0, 0, cv::INTER_AREA);
    CpuResult result;
    ASSERT_EQ(detector.detect(gray, &result), Status::kOk);
    ASSERT_EQ(result.ids_, std::vector<int>{41});
    EXPECT_LT(cv::norm(result.corners_[0][0] - cv::Point2f(19.75F, 16.25F)), 1.F);
    auto& tiles = *options.exposure_bracket_->native_tiles_;
    tiles.subpixel_max_diagonal_px_ = 0;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options), Status::kOk);
    ASSERT_EQ(detector.detect(gray, &result), Status::kOk);
    EXPECT_TRUE(result.ids_.empty());
    tiles.subpixel_max_code_errors_ = 6;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options),
              Status::kInvalidConfig);
    tiles.subpixel_max_code_errors_ = 1;
    tiles.subpixel_max_border_errors_ = 29;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, nullptr, options),
              Status::kInvalidConfig);
}

TEST(CpuExposureBracket, rejects_invalid_masks_and_contrast) {
    DetectorConfig config;
    CpuOptions options;
    configure_exposure_bracket(config, options);
    CpuDetector detector;
    auto& settings = *options.exposure_bracket_;
    settings.mask_count_ = 0;
    EXPECT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options), Status::kInvalidConfig);
    settings = {};
    settings.prefit_stride_px_ = 5;
    EXPECT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options), Status::kInvalidConfig);
    settings = {};
    settings.thresholds_ = {20, 20, 200};
    EXPECT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options), Status::kInvalidConfig);
    settings = {};
    settings.sample_strides_px_[1] = 5;
    EXPECT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options), Status::kInvalidConfig);
    settings = {};
    settings.minimum_ring_contrast_ = 0;
    EXPECT_EQ(detector.initialize("DICT_4X4_50", config, nullptr, options), Status::kInvalidConfig);
}
}  // namespace
}  // namespace aruco3cuda::cpu
