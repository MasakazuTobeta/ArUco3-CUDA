// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "cpu_box_sample.hpp"
#include "cpu_detector.hpp"
#include "cpu_grid_refine.hpp"
#include "square_tag_line_fit.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace {
using aruco3cuda::DetectorConfig;
using aruco3cuda::Status;
using aruco3cuda::cpu::CpuDetector;
using aruco3cuda::cpu::CpuOptions;
using aruco3cuda::cpu::CpuResult;
using aruco3cuda::cpu::detail::fit_decoded_grid;

TEST(DecodedGrid, fits_projected_cells_using_only_visible_pitched_pixels) {
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat cells, tag;
    dict.generateImageMarker(17, 8, cells, 1);
    dict.generateImageMarker(17, 80, tag, 1);
    cv::Mat storage(120, 157, CV_8UC1, cv::Scalar(14));
    auto img = storage(cv::Rect(7, 9, 128, 96));
    img.setTo(244);
    tag.colRange(2, 80).copyTo(img(cv::Rect(0, 8, 78, 80)));
    const std::vector<cv::Point2f> truth{
            {-2.5F, 7.5F}, {77.5F, 7.5F}, {77.5F, 87.5F}, {-2.5F, 87.5F}};
    std::vector<cv::Point2f> fitted{{-.5F, 7.5F}, {77.5F, 8.0F}, {77.5F, 87.5F}, {-.5F, 87.5F}};
    auto dense = fitted, dense_packed = fitted;
    ASSERT_TRUE(aruco3cuda::cpu::detail::fit_dense_decoded_grid(img, cells, 6, dense));
    ASSERT_TRUE(
            aruco3cuda::cpu::detail::fit_dense_decoded_grid(img.clone(), cells, 6, dense_packed));
    EXPECT_EQ(dense, dense_packed);
    for (std::size_t i = 0; i < 4; ++i)
        EXPECT_LT(cv::norm(dense[i] - truth[i]), 1.4);
    auto packed = fitted;
    ASSERT_TRUE(fit_decoded_grid(img, cells, 6, fitted));
    ASSERT_TRUE(fit_decoded_grid(img.clone(), cells, 6, packed));
    EXPECT_EQ(fitted, packed);
    for (std::size_t i = 0; i < 4; ++i)
        EXPECT_LT(cv::norm(fitted[i] - truth[i]), 1.4);
    const auto saved = fitted;
    img.setTo(105);
    EXPECT_FALSE(fit_decoded_grid(img, cells, 6, fitted));
    EXPECT_EQ(fitted, saved);
    EXPECT_FALSE(fit_decoded_grid(img, cells, 1, fitted));
    EXPECT_FALSE(aruco3cuda::cpu::detail::fit_dense_decoded_grid(img, cells, 6, dense));
    EXPECT_EQ(dense, dense_packed);
}

TEST(DecodedGrid, checks_all_black_layers_at_maximum_grid_side) {
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_7X7_50);
    constexpr int border = 16, side = 7 + 2 * border, cell_px = 5;
    constexpr int offset = 10, print_side = side * cell_px;
    cv::Mat cells, marker;
    dict.generateImageMarker(17, side, cells, border);
    dict.generateImageMarker(17, print_side, marker, border);
    cv::Mat frame(220, 240, CV_8UC1, cv::Scalar(240));
    auto print = frame(cv::Rect(offset, offset, print_side, print_side));
    marker.copyTo(print);
    const float first = offset - .5F, last = first + print_side;
    const std::vector<cv::Point2f> corners{
            {first, first}, {last, first}, {last, last}, {first, last}};
    using aruco3cuda::cpu::detail::visible_grid_matches;
    ASSERT_TRUE(visible_grid_matches(frame, cells, corners, 0, 0, border));
    print(cv::Rect(border * cell_px, (border - 1) * cell_px, cell_px, cell_px)).setTo(255);
    EXPECT_FALSE(visible_grid_matches(frame, cells, corners, 1, 0, border));
    EXPECT_TRUE(visible_grid_matches(frame, cells, corners, 0, 1, border));
    auto rotated = corners;
    std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end());
    EXPECT_FALSE(visible_grid_matches(frame, cells, rotated, 0, 1, border));
    auto clipped = corners;
    for (auto& point : clipped)
        point.x -= offset + 3;
    EXPECT_FALSE(visible_grid_matches(frame, cells, clipped, 0, 1, border));
}

void check_oriented_grid_fit(const char* name, cv::aruco::PredefinedDictionaryType type,
                             int border) {
    const auto dict = cv::aruco::getPredefinedDictionary(type);
    CpuOptions options;
    options.decoded_grid_radius_px_ = 6;
    CpuDetector detector;
    DetectorConfig config;
    config.marker_border_bits_ = border;
    std::string message;
    ASSERT_EQ(detector.initialize(name, config, &message, options), Status::kOk) << message;
    cv::Mat tag;
    dict.generateImageMarker(17, 120, tag, border);
    const std::array<cv::Point2f, 4> truth{
            {{39.5F, 39.5F}, {159.5F, 39.5F}, {159.5F, 159.5F}, {39.5F, 159.5F}}};
    cv::Mat parent(219, 235, CV_8UC1, cv::Scalar(14));
    auto image = parent(cv::Rect(7, 5, 200, 200));
    image.setTo(245);
    const int side = dict.markerSize + 2 * border;
    cv::Mat cells;
    dict.generateImageMarker(17, side, cells, border);
    for (int rotation = 0; rotation < 4; ++rotation) {
        tag.copyTo(image(cv::Rect(40, 40, 120, 120)));
        CpuResult result;
        ASSERT_EQ(detector.detect(image, &result, &message), Status::kOk);
        ASSERT_EQ(result.ids_, std::vector<int>{17});
        auto predicted = result.corners_[0];
        for (std::size_t i = 0; i < truth.size(); ++i) {
            EXPECT_LT(cv::norm(predicted[i] - truth[(i + rotation) % truth.size()]), .7);
            predicted[i] += cv::Point2f(.75F, -.6F);
        }
        ASSERT_TRUE(fit_decoded_grid(image, cells, 6, predicted));
        for (std::size_t i = 0; i < truth.size(); ++i)
            EXPECT_LT(cv::norm(predicted[i] - truth[(i + rotation) % truth.size()]), .7);
        EXPECT_TRUE(aruco3cuda::cpu::detail::visible_grid_matches(image, cells, predicted, 0, 0,
                                                                  border));
        cv::rotate(tag, tag, cv::ROTATE_90_CLOCKWISE);
    }
}

TEST(DecodedGrid, detector_preserves_id_and_order_in_all_quarter_turns) {
    check_oriented_grid_fit("DICT_APRILTAG_36h11", cv::aruco::DICT_APRILTAG_36h11, 1);
    check_oriented_grid_fit("DICT_4X4_50", cv::aruco::DICT_4X4_50, 1);
    check_oriented_grid_fit("DICT_7X7_50", cv::aruco::DICT_7X7_50, 2);
    CpuOptions options;
    options.decoded_grid_radius_px_ = 33;
    CpuDetector detector;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", {}, nullptr, options),
              Status::kInvalidConfig);
}
void render_mixed_tag(cv::Mat& gray, cv::aruco::PredefinedDictionaryType type, int id,
                      const cv::Rect& bounds, int dark, int light) {
    cv::Mat marker;
    cv::aruco::getPredefinedDictionary(type).generateImageMarker(id, bounds.width, marker);
    cv::rotate(marker, marker, cv::ROTATE_90_CLOCKWISE);
    auto print = gray(bounds);
    marker.convertTo(print, CV_8UC1, (light - dark) / 255.0, dark);
}

TEST(DecodedGrid, dictionary_specific_searches_on_same_pitched_mixed_exposure) {
    namespace april = aruco3cuda::apriltag_small_cpu;
    const cv::Rect aruco_box(46, 61, 64, 64), april_box(266, 43, 64, 64);
    cv::Mat owner(201, 445, CV_8U, cv::Scalar(5));
    auto gray = owner(cv::Rect(7, 9, 421, 169));
    ASSERT_FALSE(gray.isContinuous());
    for (int x = 0; x < gray.cols; ++x)
        gray.col(x).setTo(190 + x * 40 / gray.cols);
    render_mixed_tag(gray, cv::aruco::DICT_ARUCO_MIP_36h12, 17, aruco_box, 30, 195);
    render_mixed_tag(gray, cv::aruco::DICT_APRILTAG_36h11, 53, april_box, 142, 216);

    DetectorConfig config;
    config.use_aruco3_detection_ = false;
    CpuOptions options;
    options.shared_square_payload_ = true;
    CpuDetector aruco;
    ASSERT_EQ(aruco.initialize("DICT_ARUCO_MIP_36h12", config, nullptr, options), Status::kOk);
    april::Config april_config;
    auto& local = april_config.components_.emplace();
    local.sampled_contours_ = true;
    local.local_midrange_side_samples_ = 3;
    april::Detector detector(april_config);
    const auto packed = gray.clone();
    CpuResult a, contiguous;
    ASSERT_EQ(aruco.detect(gray, &a), Status::kOk);
    ASSERT_EQ(aruco.detect(packed, &contiguous), Status::kOk);
    ASSERT_EQ(a.ids_, std::vector<int>{17});
    EXPECT_EQ(a.ids_, contiguous.ids_);
    EXPECT_EQ(a.corners_, contiguous.corners_);
    EXPECT_LT(cv::norm(a.corners_[0][0] - cv::Point2f(aruco_box.br().x - .5F, aruco_box.y - .5F)),
              1.5);
    const auto b = detector.detect(gray);
    const auto b_packed = detector.detect(packed);
    ASSERT_EQ(b.size(), 1U);
    ASSERT_EQ(b_packed.size(), 1U);
    EXPECT_EQ(b.front().id_, 53);
    EXPECT_EQ(b_packed.front().id_, 53);
    EXPECT_EQ(b.front().corners_px_, b_packed.front().corners_px_);
    EXPECT_LT(cv::norm(b.front().corners_px_[0] -
                       cv::Point2f(april_box.br().x - .5F, april_box.y - .5F)),
              1.5);
}

}  // namespace

TEST(DecodedGridSampling, centered_samples_match_scalar_on_pitched_odd_images) {
    cv::Mat storage(40, 131, CV_8UC1);
    cv::randu(storage, 0, 256);
    for (int width : {3, 31, 63, 95, 97, 105}) {
        const cv::Mat image = storage(cv::Rect(3, 1, width, 35));
        for (int step = 2; step <= 8; ++step) {
            const auto size = cv::Size(std::max(1, cvRound(static_cast<double>(width) / step)),
                                       cvRound(35.0 / step));
            cv::Mat sampled;
            aruco3cuda::cpu::detail::sample_box_grid(image, sampled, size, step);
            for (int y = 0; y < size.height; ++y)
                for (int x = 0; x < size.width; ++x) {
                    const int cx = std::min(x * step + (step - 2) / 2, width - 1);
                    const int cy = std::min(y * step + (step - 2) / 2, 34);
                    const auto row_value = [&](int row) {
                        return (image.at<unsigned char>(row, cx) +
                                image.at<unsigned char>(row, std::min(cx + 1, width - 1)) + 1) /
                               2;
                    };
                    EXPECT_EQ(sampled.at<unsigned char>(y, x),
                              (row_value(cy) + row_value(std::min(cy + 1, 34)) + 1) / 2);
                }
        }
    }
}

TEST(DecodedGridSampling, public_detector_handles_odd_pitched_frames_and_empty_results) {
    using namespace aruco3cuda;
    cpu::CpuDetector detector;
    DetectorConfig config;
    config.min_side_length_canonical_img_px_ = 12;
    cpu::CpuOptions options;
    options.candidate_box_stride_px_ = 6;
    std::string message;
    EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options),
              Status::kInvalidConfig);
    options.decode_at_source_resolution_ = true;
    options.decoded_grid_radius_px_ = 6;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options), Status::kOk);
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat tag, parent(238, 301, CV_8UC1, cv::Scalar(7));
    auto image = parent(cv::Rect(3, 4, 285, 229));
    image.setTo(238);
    dict.generateImageMarker(253, 166, tag);
    tag.copyTo(image(cv::Rect(71, 29, 166, 166)));
    cpu::CpuResult result;
    ASSERT_EQ(detector.detect(image, &result, &message), Status::kOk) << message;
    ASSERT_EQ(result.ids_, std::vector<int>{253});
    const auto pitched = result.corners_;
    cv::Mat invalid_pitch = image;
    invalid_pitch.step[0] = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(detector.detect(invalid_pitch, &result, &message), Status::kInvalidImage);
    EXPECT_EQ(result.corners_, pitched);
    ASSERT_EQ(detector.detect(image.clone(), &result, &message), Status::kOk) << message;
    ASSERT_EQ(result.corners_, pitched);
    EXPECT_LT(cv::norm(result.corners_[0][0] - cv::Point2f(70.5F, 28.5F)), .7);
    ASSERT_EQ(detector.detect(cv::Mat(2, 1, CV_8UC1, cv::Scalar(100)), &result, &message),
              Status::kOk)
            << message;
    EXPECT_TRUE(result.ids_.empty());
    for (const int invalid : {-1, 1, 9}) {
        options.candidate_box_stride_px_ = invalid;
        EXPECT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options),
                  Status::kInvalidConfig);
    }
}

TEST(DecodedGridSampling, supplemental_search_keeps_interior_and_recovers_two_same_side_tags) {
    using namespace aruco3cuda;
    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Mat frame(480, 640, CV_8UC1, cv::Scalar(235)), tag;
    dict.generateImageMarker(17, 96, tag);
    tag.colRange(2, 96).copyTo(frame(cv::Rect(0, 40, 94, 96)));
    tag.colRange(1, 96).copyTo(frame(cv::Rect(0, 230, 95, 96)));
    dict.generateImageMarker(33, 128, tag);
    tag.copyTo(frame(cv::Rect(355, 105, 128, 128)));
    cpu::CpuDetector detector;
    cpu::CpuOptions options;
    options.decode_at_source_resolution_ = true;
    options.decoded_grid_radius_px_ = 6;
    DetectorConfig config;
    config.min_marker_length_ratio_original_img_ = .04F;
    config.min_distance_to_border_px_ = 0;
    config.adaptive_thresh_win_size_step_px_ = 20;
    cpu::CpuResult plain, augmented;
    std::string message;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options), Status::kOk);
    ASSERT_EQ(detector.detect(frame, &plain, &message), Status::kOk);
    ASSERT_NE(std::find(plain.ids_.begin(), plain.ids_.end(), 33), plain.ids_.end());
    options.search_frame_edges_ = true;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options), Status::kOk);
    ASSERT_EQ(detector.detect(frame, &augmented, &message), Status::kOk) << message;
    ASSERT_GE(augmented.ids_.size(), plain.ids_.size());
    for (std::size_t i = 0; i < plain.ids_.size(); ++i) {
        EXPECT_EQ(augmented.ids_[i], plain.ids_[i]);
        EXPECT_EQ(augmented.corners_[i], plain.corners_[i]);
    }
    EXPECT_EQ(std::count(augmented.ids_.begin(), augmented.ids_.end(), 17), 2);
    EXPECT_EQ(std::count(augmented.ids_.begin(), augmented.ids_.end(), 33), 1);
    options.frame_edge_max_pixels_ = 0;
    ASSERT_EQ(detector.initialize("DICT_APRILTAG_36h11", config, &message, options), Status::kOk);
    ASSERT_EQ(detector.detect(frame, &augmented, &message), Status::kOk);
    EXPECT_EQ(augmented.ids_, plain.ids_);
    EXPECT_EQ(augmented.corners_, plain.corners_);
}

TEST(DecodedGrid, SharedEdgeFitBreaksEqualSupportTiesAndRejectsDegenerateSamples) {
    using aruco3cuda::square_tag::EdgeFit;
    using aruco3cuda::square_tag::EdgeSample;
    using aruco3cuda::square_tag::WeightedEdgeFit;
    const std::array<EdgeSample, 4> samples{
            {{.125F, -3.F, 32.F}, {.125F, 3.F, 32.F}, {.875F, -3.F, 32.F}, {.875F, 3.F, 32.F}}};
    EdgeFit result{};
    ASSERT_TRUE(aruco3cuda::square_tag::fit_robust_edge(samples, result));
    EXPECT_FLOAT_EQ(result.offset_px_, -3.F);
    EXPECT_FLOAT_EQ(result.slope_px_, 0.F);

    WeightedEdgeFit degenerate;
    degenerate.add({.5F, -3.F, 32.F}, 32.F);
    degenerate.add({.5F, 3.F, 32.F}, 32.F);
    EXPECT_FALSE(degenerate.solve(32.F, result));
    EXPECT_FLOAT_EQ(result.offset_px_, -3.F);
}
