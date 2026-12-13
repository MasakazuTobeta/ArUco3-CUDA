// SPDX-License-Identifier: Apache-2.0
#include <opencv2/objdetect/aruco_detector.hpp>
#include "cpu_detector.hpp"
#include "cpu_prepared_test_support.hpp"
#include "cpu_video_detector.hpp"
using namespace aruco3cuda;
using namespace aruco3cuda::cpu;
namespace {
CpuOptions options(bool prepared) {
    CpuOptions value;
    value.prepared_threshold_masks_ = prepared;
    value.decode_at_source_resolution_ = false;
    value.candidate_box_stride_px_ = 0;
    value.search_frame_edges_ = false;
    value.decoded_grid_radius_px_ = 0;
    value.dense_decoded_grid_ = false;
    value.component_prefilter_ = false;
    value.component_candidates_ = false;
    value.local_component_min_transitions_ = 0;
    value.coarse_components_.reset();
    value.exposure_bracket_.reset();
    return value;
}
cv::Mat board() {
    cv::Mat image(480, 640, CV_8UC1, cv::Scalar(255));
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    const std::vector<cv::Point> positions{{32, 32}, {352, 48}, {40, 288}, {368, 288}};
    for (std::size_t i = 0; i < positions.size(); ++i) {
        cv::Mat marker;
        cv::aruco::generateImageMarker(dictionary, 7 + int(i) * 13, 120, marker, 1);
        marker.copyTo(image(cv::Rect(positions[i], marker.size())));
    }
    return image;
}
void same_result(const CpuResult& first, const CpuResult& second) {
    prepared_test::check(first.ids_ == second.ids_, "detector ordered IDs exact");
    prepared_test::check(first.corners_ == second.corners_, "detector ordered corners exact");
    prepared_test::check(first.candidate_count_ == second.candidate_count_,
                         "detector candidate count exact");
    prepared_test::check(first.rejected_count_ == second.rejected_count_,
                         "detector rejected count exact");
}
void detect_pair(CpuDetector& generic, CpuDetector& prepared, const cv::Mat& image) {
    CpuResult first, second;
    std::string message;
    const cv::Mat before = image.clone();
    prepared_test::check(generic.detect(image, &first, &message) == Status::kOk,
                         "generic detect " + message);
    prepared_test::check(prepared.detect(image, &second, &message) == Status::kOk,
                         "prepared detect " + message);
    same_result(first, second);
    prepared_test::same_image(image, before, "detector borrowed Gray unchanged");
}
void detector_frames(int threads) {
    cv::setNumThreads(threads);
    CpuDetector generic, prepared;
    std::string message;
    const auto config = DetectorConfig::opencv_defaults();
    prepared_test::check(generic.initialize("DICT_APRILTAG_36h11", config, &message,
                                            options(false)) == Status::kOk,
                         "initialize default-false generic");
    prepared_test::check(prepared.initialize("DICT_APRILTAG_36h11", config, &message,
                                             options(true)) == Status::kOk,
                         "initialize prepared");
    const cv::Mat image = board();
    detect_pair(generic, prepared, image);
    cv::Mat parent(image.rows + 9, image.cols + 13, CV_8UC1, cv::Scalar(11));
    cv::Mat roi = parent(cv::Rect(5, 3, image.cols, image.rows));
    image.copyTo(roi);
    detect_pair(generic, prepared, roi);
    detect_pair(generic, prepared, cv::Mat(image.size(), CV_8UC1, cv::Scalar(255)));
    detect_pair(generic, prepared, prepared_test::random_roi({321, 239}, 712));
    detect_pair(generic, prepared, image);
}
void detector_errors() {
    CpuDetector prepared;
    CpuResult result;
    std::string message;
    const cv::Mat image = board();
    prepared_test::check(prepared.detect(image, &result, &message) == Status::kNotInitialized,
                         "uninitialized entry");
    const auto config = DetectorConfig::opencv_defaults();
    prepared_test::check(prepared.initialize("DICT_APRILTAG_36h11", config, &message,
                                             options(true)) == Status::kOk,
                         "prepared initialization");
    prepared_test::check(prepared.detect(image, nullptr, &message) == Status::kInvalidArgument,
                         "null result clears state");
    prepared_test::check(prepared.detect(cv::Mat(), &result, &message) == Status::kInvalidImage,
                         "empty input clears state");
    prepared_test::check(
            prepared.detect(cv::Mat(9, 11, CV_16SC1), &result, &message) == Status::kInvalidImage,
            "wrong type clears state");
    prepared_test::check(prepared.initialize("not-a-dictionary", config, &message,
                                             options(false)) == Status::kUnsupportedDictionary,
                         "failed configuration attempt");
    prepared_test::check(prepared.detect(image, &result, &message) == Status::kNotInitialized,
                         "failed initialize retains baseline uninitialized state");
    prepared_test::check(prepared.initialize("DICT_APRILTAG_36h11", config, &message,
                                             options(true)) == Status::kOk,
                         "valid reinitialize after failure");
    CpuDetector generic;
    prepared_test::check(generic.initialize("DICT_APRILTAG_36h11", config, &message,
                                            options(false)) == Status::kOk,
                         "generic recovery oracle");
    detect_pair(generic, prepared, image);
}
void reconfigure() {
    CpuDetector generic, prepared;
    std::string message;
    auto config = DetectorConfig::opencv_defaults();
    const cv::Mat image = board();
    for (const bool enabled : {true, false, true}) {
        prepared_test::check(generic.initialize("DICT_APRILTAG_36h11", config, &message,
                                                options(false)) == Status::kOk,
                             "generic reinitialize");
        prepared_test::check(prepared.initialize("DICT_APRILTAG_36h11", config, &message,
                                                 options(enabled)) == Status::kOk,
                             "prepared/generic reinitialize");
        detect_pair(generic, prepared, image);
        config.adaptive_thresh_win_size_min_px_ = 5;
        config.adaptive_thresh_win_size_max_px_ = 35;
    }
    CpuDetector moved = std::move(prepared);
    detect_pair(generic, moved, image);
}
void video_pair(CpuVideoDetector& generic, CpuVideoDetector& prepared, const cv::Mat& frame) {
    CpuVideoResult first, second;
    std::string message;
    prepared_test::check(generic.detect(frame, &first, &message) == Status::kOk,
                         "generic video status");
    prepared_test::check(prepared.detect(frame, &second, &message) == Status::kOk,
                         "prepared video status");
    same_result(first.detections_, second.detections_);
    prepared_test::check(
            first.full_frame_ == second.full_frame_ && first.roi_count_ == second.roi_count_,
            "video search route diagnostics exact");
}
void video_entries() {
    CpuVideoDetector generic, prepared;
    CpuVideoOptions first, second;
    std::string message;
    first.detector_options_ = options(false);
    second.detector_options_ = options(true);
    first.refresh_interval_ = second.refresh_interval_ = 3;
    const auto config = DetectorConfig::opencv_defaults();
    prepared_test::check(
            generic.initialize("DICT_APRILTAG_36h11", config, &message, first) == Status::kOk,
            "generic video initialize");
    prepared_test::check(
            prepared.initialize("DICT_APRILTAG_36h11", config, &message, second) == Status::kOk,
            "prepared video initialize");
    const cv::Mat image = board();
    for (int i = 0; i < 6; ++i)
        video_pair(generic, prepared, image);
    generic.reset();
    prepared.reset();
    video_pair(generic, prepared, image);
}
}  // namespace

namespace {
using aruco3cuda::cpu::prepared_test::PreparedMaskTest;
TEST_F(PreparedMaskTest, default_false) {
    EXPECT_FALSE(CpuOptions{}.prepared_threshold_masks_);
}
TEST_F(PreparedMaskTest, detector_frames_threads) {
    for (int threads : {1, 2, 4})
        detector_frames(threads);
}
TEST_F(PreparedMaskTest, detector_errors) {
    detector_errors();
}
TEST_F(PreparedMaskTest, reconfigure) {
    reconfigure();
}
TEST_F(PreparedMaskTest, video_entries) {
    video_entries();
}
}  // namespace
