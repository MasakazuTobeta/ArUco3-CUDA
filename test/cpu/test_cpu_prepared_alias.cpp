// SPDX-License-Identifier: Apache-2.0
#include <opencv2/imgproc.hpp>
#include "cpu_detector.hpp"
#include "cpu_prepared_test_support.hpp"
#include "cpu_prepared_threshold.hpp"
using namespace aruco3cuda;
using namespace aruco3cuda::cpu;
using namespace aruco3cuda::cpu::detail;
namespace {
std::vector<CpuOptions> excluded_options() {
    CpuOptions base;
    base.prepared_threshold_masks_ = true;
    std::vector<CpuOptions> modes(12, base);
    modes[0].multiwindow_threshold_ = false;
    modes[1].filtered_contours_ = false;
    modes[2].simple_contours_ = true;
    modes[3].component_prefilter_ = true;
    modes[4].component_candidates_ = true;
    modes[5].decode_at_source_resolution_ = true;
    modes[6].candidate_box_stride_px_ = 2;
    modes[7].search_frame_edges_ = true;
    modes[8].local_component_min_transitions_ = 1;
    modes[9].exposure_bracket_.emplace();
    modes[10].coarse_components_.emplace();
    modes[11].prepared_threshold_masks_ = false;
    return modes;
}
void exclusions() {
    CpuOptions options;
    DetectorConfig config = DetectorConfig::opencv_defaults();
    PreparedContourWorkspaces windows(3);
    std::vector<cv::Mat> outputs;
    PreparedThresholdWorkspace adapter(&windows, &options, &config, &outputs);
    const cv::Mat gray = prepared_test::random_roi({65, 47}, 115);
    std::vector<cv::Mat> expected(3);
    const std::vector<int> sizes{3, 13, 23};
    for (std::size_t i = 0; i < 3; ++i)
        cv::adaptiveThreshold(gray, expected[i], 255, cv::ADAPTIVE_THRESH_MEAN_C,
                              cv::THRESH_BINARY_INV, sizes[i], 7);
    for (const auto& mode : excluded_options()) {
        options = mode;
        adapter.apply(gray, sizes, 7, &outputs);
        for (std::size_t i = 0; i < 3; ++i) {
            prepared_test::same_image(outputs[i], expected[i],
                                      "excluded route forwarded original thresholds");
            prepared_test::check(!outputs[i].isSubmatrix(),
                                 "excluded route does not publish scanner centers");
        }
    }
    options.prepared_threshold_masks_ = true;
    config.use_aruco3_detection_ = true;
    adapter.apply(gray, sizes, 7, &outputs);
    for (std::size_t i = 0; i < 3; ++i)
        prepared_test::check(!outputs[i].isSubmatrix(),
                             "ArUco3 route keeps generic threshold storage");
}
void null_contexts() {
    CpuOptions options;
    DetectorConfig config = DetectorConfig::opencv_defaults();
    PreparedContourWorkspaces windows(3);
    std::vector<cv::Mat> outputs;
    prepared_test::expect_cv_error(
            [&] { PreparedThresholdWorkspace bad(nullptr, &options, &config, &outputs); },
            "null windows rejected");
    prepared_test::expect_cv_error(
            [&] { PreparedThresholdWorkspace bad(&windows, nullptr, &config, &outputs); },
            "null options rejected");
    prepared_test::expect_cv_error(
            [&] { PreparedThresholdWorkspace bad(&windows, &options, nullptr, &outputs); },
            "null configuration rejected");
    prepared_test::expect_cv_error(
            [&] { PreparedThresholdWorkspace bad(&windows, &options, &config, nullptr); },
            "null output owner rejected");
}
}  // namespace
namespace {
void registered_header_alias() {
    CpuOptions options;
    options.prepared_threshold_masks_ = true;
    DetectorConfig config = DetectorConfig::opencv_defaults();
    PreparedContourWorkspaces windows(3);
    std::vector<cv::Mat> outputs;
    PreparedThresholdWorkspace adapter(&windows, &options, &config, &outputs);
    const cv::Mat gray = prepared_test::random_roi({97, 73}, 1903);
    const std::vector<int> sizes{3, 13, 23};
    adapter.apply(gray, sizes, 7, &outputs);
    const cv::Mat old_view = outputs[0];
    const cv::Mat snapshot = old_view.clone();
    std::vector<cv::Mat> expected(3);
    for (std::size_t i = 0; i < 3; ++i)
        cv::adaptiveThreshold(snapshot, expected[i], 255, cv::ADAPTIVE_THRESH_MEAN_C,
                              cv::THRESH_BINARY_INV, sizes[i], 7);
    adapter.apply(outputs[0], sizes, 7, &outputs);
    for (std::size_t i = 0; i < 3; ++i) {
        prepared_test::same_image(outputs[i], expected[i], "registered Gray header pixels");
        prepared_test::zero_guard(outputs[i]);
    }
    prepared_test::same_image(old_view, snapshot, "borrowed Gray allocation unchanged");
    adapter.invalidate();
    for (const auto& output : outputs)
        prepared_test::check(output.empty(), "bound aliases detached");
}
}  // namespace

namespace {
using aruco3cuda::cpu::prepared_test::PreparedMaskTest;
TEST_F(PreparedMaskTest, registered_header_alias) {
    registered_header_alias();
}
TEST_F(PreparedMaskTest, exclusions) {
    exclusions();
}
TEST_F(PreparedMaskTest, null_contexts) {
    null_contexts();
}
}  // namespace
