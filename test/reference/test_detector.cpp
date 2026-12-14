// SPDX-License-Identifier: Apache-2.0
//
// Verifies the detector exposed through the public API.
//
// The completion criterion is that a test can confirm the detection results are
// reachable without a host synchronization. Merely being able to call the API
// is not enough, so a kernel that occupies the stream is enqueued first, and we
// confirm that the stream is still running by the time detect_async returns.
#include "aruco3cuda/detector.hpp"

#include <gtest/gtest.h>

#include <cuda_runtime_api.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ratio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "aruco3cuda/config.hpp"
#include "aruco3cuda/detections.hpp"
#include "aruco3cuda/dictionary.hpp"
#include "aruco3cuda/status.hpp"
#include "aruco3cuda/types.hpp"
#include "aruco3cuda/workspace.hpp"
#include "device_image.hpp"
#include "test_detector_probe.hpp"

namespace {

using aruco3cuda::Detector;
using aruco3cuda::DetectorConfig;
using aruco3cuda::DeviceDetections;
using aruco3cuda::HostDetections;
using aruco3cuda::Status;

constexpr int kMarkerId = 42;
constexpr int kMarkerSidePx = 160;

bool has_cuda_device() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const aruco3cuda::DictionaryTable& table() {
    const aruco3cuda::DictionaryTable* found =
            aruco3cuda::find_builtin_dictionary("DICT_ARUCO_MIP_36h12");
    EXPECT_NE(found, nullptr);
    return *found;
}

/// Builds a scene with a single marker placed in it.
cv::Mat make_scene(int width, int height, const cv::Point& origin, int id = kMarkerId) {
    const cv::aruco::Dictionary dictionary =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    cv::Mat marker;
    dictionary.generateImageMarker(id, kMarkerSidePx, marker, 1);
    cv::Mat scene(height, width, CV_8UC1, cv::Scalar(235));
    marker.copyTo(scene(cv::Rect(origin.x, origin.y, kMarkerSidePx, kMarkerSidePx)));
    return scene;
}

/// Builds a configuration whose input limits match the scene.
DetectorConfig config_for(const cv::Mat& scene) {
    DetectorConfig config;
    config.max_width_px_ = scene.cols;
    config.max_height_px_ = scene.rows;
    return config;
}

/// Uploads the scene to the device.
class SceneImage {
public:
    SceneImage() = default;
    SceneImage(const SceneImage&) = delete;
    SceneImage& operator=(const SceneImage&) = delete;

    bool upload(const cv::Mat& scene) {
        return this->image_.reserve(scene.cols, scene.rows) == Status::kOk &&
               this->image_.upload(scene.data, scene.cols, scene.rows, scene.step) == Status::kOk;
    }
    const aruco3cuda::ImageViewU8& view() const { return this->image_.view(); }

private:
    aruco3cuda::hybrid::DeviceImage image_;
};

/// OpenCV's detection result, used as the comparison reference.
struct ReferenceMarker {
    int id_ = -1;
    std::vector<cv::Point2f> corners_;
};

std::vector<ReferenceMarker> detect_with_opencv(const cv::Mat& scene,
                                                const DetectorConfig& config) {
    cv::aruco::DetectorParameters parameters;
    parameters.useAruco3Detection = config.use_aruco3_detection_;
    parameters.minSideLengthCanonicalImg = config.min_side_length_canonical_img_px_;
    parameters.minMarkerLengthRatioOriginalImg = config.min_marker_length_ratio_original_img_;
    parameters.cornerRefinementMethod = static_cast<int>(cv::aruco::CORNER_REFINE_SUBPIX);
    const cv::aruco::Dictionary dictionary =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    const cv::aruco::ArucoDetector detector(dictionary, parameters);

    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    detector.detectMarkers(scene, corners, ids);

    std::vector<ReferenceMarker> result;
    result.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ReferenceMarker marker;
        marker.id_ = ids[i];
        marker.corners_ = corners[i];
        result.push_back(marker);
    }
    return result;
}

/// Extracts the four corners of a single detection.
std::vector<cv::Point2f> corners_of(const HostDetections& detections, std::size_t index) {
    std::vector<cv::Point2f> result;
    result.reserve(4U);
    for (int corner = 0; corner < 4; ++corner) {
        const std::size_t base = (index * 8U) + (static_cast<std::size_t>(corner) * 2U);
        result.emplace_back(detections.corners_[base], detections.corners_[base + 1U]);
    }
    return result;
}

/// Maximum vertex distance between two quads, allowing for a cyclic shift.
double quad_distance(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
    double best = 1e30;
    for (int shift = 0; shift < 4; ++shift) {
        double worst = 0.0;
        for (int i = 0; i < 4; ++i) {
            const cv::Point2f& first = a[static_cast<std::size_t>(i)];
            const cv::Point2f& second = b[static_cast<std::size_t>((i + shift) % 4)];
            const double dx = static_cast<double>(first.x) - static_cast<double>(second.x);
            const double dy = static_cast<double>(first.y) - static_cast<double>(second.y);
            worst = std::max(worst, std::sqrt((dx * dx) + (dy * dy)));
        }
        best = std::min(best, worst);
    }
    return best;
}

// Happy path: initializes and detects a marker.
TEST(DetectorTest, detects_marker_and_matches_opencv) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    const DetectorConfig config = config_for(scene);

    SceneImage image;
    ASSERT_TRUE(image.upload(scene));

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    EXPECT_TRUE(detector.initialized());

    ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    HostDetections detections;
    ASSERT_EQ(detector.download(&detections, nullptr, &message), Status::kOk) << message;

    const std::vector<ReferenceMarker> expected = detect_with_opencv(scene, config);
    ASSERT_EQ(expected.size(), 1U);
    ASSERT_EQ(detections.ids_.size(), 1U);
    EXPECT_EQ(detections.ids_[0], kMarkerId);
    EXPECT_EQ(detections.ids_[0], expected[0].id_);

    const double distance = quad_distance(corners_of(detections, 0U), expected[0].corners_);
    std::printf("[detector] ID %d, corner deviation %.4f px\n", detections.ids_[0], distance);
    EXPECT_LT(distance, 1.0);
}

// Happy path: detect_async does not synchronize with the host.
//
// A kernel that occupies the stream for a long time is enqueued first, and
// detect_async is enqueued behind it. If the call synchronized with the host,
// the occupation would have finished before the call returned and the stream
// would be complete. If it does not synchronize, the stream is still running.
// The suite name contains Timing on purpose: under Compute Sanitizer the wall
// time of the occupying kernel cannot be read and the ordering between dispatch
// and occupation breaks down, so this suite is on the default exclusion list.
TEST(DetectorTimingTest, detect_async_does_not_synchronize) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    const DetectorConfig config = config_for(scene);

    SceneImage image;
    ASSERT_TRUE(image.upload(scene));

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;

    // The default stream synchronizes implicitly with other streams, so create
    // a dedicated one.
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    int* sink = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&sink), sizeof(int)), cudaSuccess);

    // Run once to settle the layout. The input is identical afterwards, so the
    // layout is not rebuilt.
    ASSERT_EQ(detector.detect_async(image.view(), stream, &message), Status::kOk) << message;
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // The clock frequency differs across machines. Enqueue a generously large
    // value and check only the lower bound.
    constexpr long long kSpinCycles = 2000000000LL;
    ASSERT_TRUE(aruco3cuda::test::enqueue_spin(kSpinCycles, sink, stream));

    const auto start = std::chrono::steady_clock::now();
    const Status status = detector.detect_async(image.view(), stream, &message);
    DeviceDetections device;
    const Status view_status = detector.device_detections(&device);
    const auto finish = std::chrono::steady_clock::now();
    const cudaError_t query = cudaStreamQuery(stream);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(finish - start).count();

    // Clean up first so that no resource is left behind if an assertion fails.
    const cudaError_t sync = cudaStreamSynchronize(stream);
    const auto spin_finish = std::chrono::steady_clock::now();
    const double spin_ms = std::chrono::duration<double, std::milli>(spin_finish - start).count();
    EXPECT_EQ(cudaFree(sink), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    ASSERT_EQ(status, Status::kOk) << message;
    ASSERT_EQ(view_status, Status::kOk);
    ASSERT_EQ(sync, cudaSuccess);
    EXPECT_NE(device.count_, nullptr);
    EXPECT_GT(device.capacity_, 0);

    std::printf("[detector] dispatch %.3f ms, until occupation completes %.3f ms, query=%s\n",
                elapsed_ms, spin_ms, cudaGetErrorName(query));
    // First confirm the occupation was long enough; if it was short, this test
    // measured nothing.
    ASSERT_GT(spin_ms, 50.0) << "the spin kernel is too short; increase the cycle count";
    // The dispatch must not have waited for the occupation to complete.
    EXPECT_EQ(query, cudaErrorNotReady);
    EXPECT_LT(elapsed_ms, spin_ms / 2.0);
}

// Happy path: the device-resident results are reachable without a host
// synchronization.
TEST(DetectorTest, device_detections_needs_no_synchronization) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    const DetectorConfig config = config_for(scene);
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;

    DeviceDetections device;
    ASSERT_EQ(detector.device_detections(&device), Status::kOk);
    ASSERT_NE(device.count_, nullptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    // Read the device pointer directly, checking agreement without going
    // through the host-side repacking.
    std::int32_t count = 0;
    ASSERT_EQ(cudaMemcpy(&count, device.count_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(count, 1);
    std::int32_t id = 0;
    ASSERT_EQ(cudaMemcpy(&id, device.ids_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(id, kMarkerId);

    HostDetections host;
    ASSERT_EQ(detector.download(&host, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(host.ids_.size(), 1U);
    EXPECT_EQ(host.ids_[0], id);
}

// Happy path: the workspace is not reallocated on every frame.
TEST(DetectorTest, allocates_workspace_once) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    const DetectorConfig config = config_for(scene);
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    const std::size_t after_initialize = detector.workspace_statistics().allocation_count_;
    EXPECT_EQ(after_initialize, 1U);

    for (int i = 0; i < 8; ++i) {
        ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    }
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    EXPECT_EQ(detector.workspace_statistics().allocation_count_, after_initialize);
    EXPECT_EQ(detector.workspace_statistics().exhausted_count_, 0U);
    std::printf("[detector] workspace %zu bytes, %zu allocations\n",
                detector.workspace_statistics().capacity_bytes_,
                detector.workspace_statistics().allocation_count_);
}

// Happy path: detects multiple markers.
TEST(DetectorTest, detects_multiple_markers) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::aruco::Dictionary dictionary =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    cv::Mat scene(720, 1280, CV_8UC1, cv::Scalar(235));
    const std::vector<int> ids = {7, 42, 100};
    const std::vector<cv::Point> origins = {cv::Point(120, 120), cv::Point(520, 120),
                                            cv::Point(320, 420)};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        cv::Mat marker;
        dictionary.generateImageMarker(ids[i], kMarkerSidePx, marker, 1);
        marker.copyTo(scene(cv::Rect(origins[i].x, origins[i].y, kMarkerSidePx, kMarkerSidePx)));
    }
    const DetectorConfig config = config_for(scene);

    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    HostDetections detections;
    ASSERT_EQ(detector.download(&detections, nullptr, &message), Status::kOk) << message;

    std::vector<int> found(detections.ids_.begin(), detections.ids_.end());
    std::sort(found.begin(), found.end());
    std::printf("[detector] detected %zu markers\n", found.size());
    EXPECT_EQ(found, ids);
    EXPECT_EQ(detections.corners_.size(), found.size() * 8U);
    EXPECT_FALSE(detections.marker_overflow_);
}

// Boundary: detection stays correct when the input dimensions change.
TEST(DetectorTest, handles_changed_input_size) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat large = make_scene(1280, 720, cv::Point(400, 260));
    const cv::Mat small = make_scene(960, 540, cv::Point(300, 180));
    DetectorConfig config = config_for(large);

    SceneImage large_image;
    SceneImage small_image;
    ASSERT_TRUE(large_image.upload(large));
    ASSERT_TRUE(small_image.upload(small));

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;

    HostDetections detections;
    ASSERT_EQ(detector.detect_async(large_image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&detections, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detections.ids_.size(), 1U);

    ASSERT_EQ(detector.detect_async(small_image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&detections, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detections.ids_.size(), 1U);
    EXPECT_EQ(detections.ids_[0], kMarkerId);
    // Even for the smaller image the capacity was not reallocated.
    EXPECT_EQ(detector.workspace_statistics().allocation_count_, 1U);

    // Switching back to the larger image does not break anything.
    ASSERT_EQ(detector.detect_async(large_image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&detections, nullptr, &message), Status::kOk) << message;
    EXPECT_EQ(detections.ids_.size(), 1U);
}

/// Creates an explicit stream and always destroys it.
class OwnedStream {
public:
    OwnedStream() {
        if (cudaStreamCreateWithFlags(&this->stream_, cudaStreamNonBlocking) != cudaSuccess) {
            this->stream_ = nullptr;
        }
    }
    ~OwnedStream() {
        if (this->stream_ != nullptr) {
            static_cast<void>(cudaStreamDestroy(this->stream_));
        }
    }
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;
    cudaStream_t get() const { return this->stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

TEST(DetectorTest, native_tile_appends_candidates_and_clears_reused_graph) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Mat scene = make_scene(640, 480, cv::Point(227, 141));
    const cv::Mat blank(scene.size(), CV_8UC1, cv::Scalar(235));
    auto config = config_for(scene);
    config.native_tile_candidates_ = true;
    EXPECT_EQ(config.validate(), Status::kInvalidConfig);
    config.use_aruco3_detection_ = false;
    config.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kNone;
    config.adaptive_thresh_constant_ = 255;
    config.error_correction_rate_ = 0;

    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    std::string message;
    HostDetections detections;

    config.native_tile_candidates_ = false;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
    EXPECT_TRUE(detections.ids_.empty());

    config.native_tile_candidates_ = true;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    for (const cv::Mat* frame : {&scene, &blank, &scene}) {
        ASSERT_TRUE(image.upload(*frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk)
                << message;
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
        if (frame == &scene) {
            EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
        } else {
            EXPECT_TRUE(detections.ids_.empty());
        }
    }
}

TEST(DetectorTest, video_reacquires_current_geometry_without_displacing_regular_detection) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point left(71, 107);
    const cv::Point right(379, 141);
    const cv::Point moved = left + cv::Point(4, 3);
    const cv::Rect right_marker(right.x, right.y, kMarkerSidePx, kMarkerSidePx);
    const auto bright = make_scene(640, 480, left);
    cv::Mat seed = bright.clone();
    make_scene(640, 480, right)(right_marker).copyTo(seed(right_marker));

    const auto dim = [&](int id) {
        cv::Mat result;
        make_scene(seed.cols, seed.rows, moved, id).convertTo(result, CV_8U, 20.0 / 255, 90);
        return result;
    };
    const cv::Mat dim_original = dim(kMarkerId);
    const cv::Mat dim_replacement = dim(7);
    cv::Mat mixed = dim_original.clone();
    const cv::Rect right_patch = right_marker + cv::Size(32, 32) - cv::Point(16, 16);
    seed(right_patch).copyTo(mixed(right_patch));
    const cv::Mat blank(seed.size(), CV_8UC1, cv::Scalar(110));

    auto config = config_for(seed);
    config.use_aruco3_detection_ = false;
    config.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kNone;
    config.adaptive_thresh_constant_ = 32;
    config.error_correction_rate_ = 0;

    SceneImage image;
    SceneImage alternate;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    HostDetections detections;
    std::string message;
    const auto submit = [&](const cv::Mat& frame, SceneImage& input) {
        ASSERT_TRUE(input.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(detector.detect_async(input.view(), stream.get(), &message), Status::kOk)
                << message;
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
    };

    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_NO_FATAL_FAILURE(submit(mixed, image));
    ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
    const auto regular_corners = corners_of(detections, 0);

    config.video_reacquisition_ = true;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_NO_FATAL_FAILURE(submit(seed, image));
    ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId, kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(mixed, image));
    ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId, kMarkerId}));
    EXPECT_EQ(corners_of(detections, 0), regular_corners);
    EXPECT_EQ(detections.rotations_[1], 0);
    const auto quad = corners_of(detections, 1);
    const float x = static_cast<float>(moved.x);
    const float y = static_cast<float>(moved.y);
    const float side = static_cast<float>(kMarkerSidePx - 1);
    const std::vector<cv::Point2f> expected{
            {x, y}, {x + side, y}, {x + side, y + side}, {x, y + side}};
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_LT(cv::norm(quad[i] - expected[i]), 2.0);

    // A different ID occupies the old guide in the next frame. Its edges alone cannot recover it.
    ASSERT_NO_FATAL_FAILURE(submit(dim_replacement, image));
    EXPECT_TRUE(detections.ids_.empty());
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, image));
    EXPECT_TRUE(detections.ids_.empty());

    ASSERT_NO_FATAL_FAILURE(submit(bright, image));
    ASSERT_EQ(detections.ids_.size(), 1U);
    ASSERT_NO_FATAL_FAILURE(submit(blank, image));
    EXPECT_TRUE(detections.ids_.empty());
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, image));
    EXPECT_TRUE(detections.ids_.empty());

    ASSERT_NO_FATAL_FAILURE(submit(bright, image));
    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, image));
    EXPECT_TRUE(detections.ids_.empty());

    ASSERT_NO_FATAL_FAILURE(submit(bright, image));
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, alternate));
    EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));

    ASSERT_NO_FATAL_FAILURE(submit(bright, image));
    const cv::Mat cropped = dim_original(cv::Rect(0, 0, seed.cols - 1, seed.rows));
    ASSERT_NO_FATAL_FAILURE(submit(cropped, alternate));
    EXPECT_TRUE(detections.ids_.empty());

    // A visually rotated tag still seeds its guide in dictionary corner order.
    const auto rotate_marker = [](const cv::Mat& frame, const cv::Point& origin) {
        cv::Mat result = frame.clone();
        const cv::Rect marker(origin.x, origin.y, kMarkerSidePx, kMarkerSidePx);
        cv::Mat rotated;
        cv::rotate(frame(marker), rotated, cv::ROTATE_90_CLOCKWISE);
        rotated.copyTo(result(marker));
        return result;
    };
    const cv::Mat rotated_bright = rotate_marker(bright, left);
    const cv::Mat rotated_dim = rotate_marker(dim_original, moved);
    ASSERT_NO_FATAL_FAILURE(submit(rotated_bright, image));
    ASSERT_EQ(detections.ids_.size(), 1U);
    const auto rotated_seed_corners = corners_of(detections, 0);
    ASSERT_NO_FATAL_FAILURE(submit(rotated_dim, image));
    ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
    const auto rotated_quad = corners_of(detections, 0);
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_LT(cv::norm(rotated_quad[i] - rotated_seed_corners[i] - cv::Point2f(4.F, 3.F)), 2.0);

    // An unsupported large rotation must fall back on independent discovery.
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, image));
    EXPECT_TRUE(detections.ids_.empty());

    ASSERT_NO_FATAL_FAILURE(submit(bright, image));
    EXPECT_EQ(detector.detect_async({}, stream.get(), &message), Status::kInvalidImage);
    ASSERT_NO_FATAL_FAILURE(submit(dim_original, image));
    EXPECT_TRUE(detections.ids_.empty());
}

TEST(DetectorTest, ordered_video_skips_exact_frames_and_rediscovers_changes) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const auto original = make_scene(640, 480, cv::Point(75, 143));
    const cv::Point entry(350, 101);
    const cv::Rect entry_marker(entry.x, entry.y, kMarkerSidePx, kMarkerSidePx);
    const cv::Mat blank(original.size(), CV_8UC1, cv::Scalar(235));
    cv::Mat entered = original.clone();
    make_scene(640, 480, entry, 7)(entry_marker).copyTo(entered(entry_marker));
    auto config = config_for(original);
    config.video_full_search_interval_ = 3;
    EXPECT_EQ(config.validate(), Status::kInvalidConfig);
    config.video_reacquisition_ = true;
    SceneImage input;
    SceneImage alternate;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    HostDetections detections;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;

    const auto submit = [&](const cv::Mat& frame, SceneImage& target, bool expected_skip) {
        ASSERT_TRUE(target.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        bool skipped = !expected_skip;
        ASSERT_EQ(detector.detect_ordered(target.view(), stream.get(), &message, &skipped),
                  Status::kOk)
                << message;
        EXPECT_EQ(skipped, expected_skip);
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
    };

    ASSERT_NO_FATAL_FAILURE(submit(original, input, false));
    ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
    const auto prior = detections;
    ASSERT_NO_FATAL_FAILURE(submit(original, input, true));
    EXPECT_EQ(detections.ids_, prior.ids_);
    EXPECT_EQ(detections.rotations_, prior.rotations_);
    EXPECT_EQ(detections.corners_, prior.corners_);
    ASSERT_NO_FATAL_FAILURE(submit(original, alternate, true));
    EXPECT_EQ(detections.corners_, prior.corners_);
    ASSERT_NO_FATAL_FAILURE(submit(original, input, false));  // Scheduled full search.
    ASSERT_NO_FATAL_FAILURE(submit(entered, input, false));
    std::sort(detections.ids_.begin(), detections.ids_.end());
    EXPECT_EQ(detections.ids_, (std::vector<int>{7, kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(blank, input, false));
    EXPECT_TRUE(detections.ids_.empty());
    ASSERT_NO_FATAL_FAILURE(submit(blank, input, true));
    EXPECT_TRUE(detections.ids_.empty());

    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(blank, input, false));
    ASSERT_EQ(detector.detect_async(input.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(submit(blank, input, false));
    ASSERT_NO_FATAL_FAILURE(submit(blank(cv::Rect(0, 0, 639, 480)), alternate, false));

    // When more detections were found than can be retained, there is no complete certificate.
    config.video_reacquisition_max_guides_ = 1;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_NO_FATAL_FAILURE(submit(entered, input, false));
    EXPECT_EQ(detections.ids_.size(), 2U);
    ASSERT_NO_FATAL_FAILURE(submit(entered, input, false));
    EXPECT_EQ(detections.ids_.size(), 2U);
}

TEST(DetectorTest, ordered_tolerant_video_requires_current_payloads) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point position(179, 101);
    const cv::Mat first = make_scene(640, 480, position);
    cv::Mat adjusted;
    first.convertTo(adjusted, CV_8U, 0.95, 4);
    const cv::Mat replacement = make_scene(640, 480, position, 7);
    const cv::Mat blank(first.size(), CV_8UC1, cv::Scalar(235));
    auto config = config_for(first);
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 6;
    // Admit even a replacement through the pixel test to exercise guide rejection.
    config.video_max_pixel_delta_ = 255;
    SceneImage input;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    HostDetections detections;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;

    const auto submit = [&](const cv::Mat& frame, bool expected_skip, std::vector<int> ids) {
        ASSERT_TRUE(input.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        bool skipped = !expected_skip;
        ASSERT_EQ(detector.detect_ordered(input.view(), stream.get(), &message, &skipped),
                  Status::kOk)
                << message;
        EXPECT_EQ(skipped, expected_skip);
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
        EXPECT_EQ(detections.ids_, ids);
    };
    ASSERT_NO_FATAL_FAILURE(submit(first, false, {kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(adjusted, true, {kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(replacement, false, {7}));
    ASSERT_NO_FATAL_FAILURE(submit(blank, false, {}));
    ASSERT_NO_FATAL_FAILURE(submit(blank, false, {}));
}

TEST(DetectorTest, ordered_video_searches_changed_crop_and_updates_reference) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point left(179, 201);
    const cv::Point moved = left + cv::Point(11, -8);

    for (const bool aruco3 : {false, true}) {
        SCOPED_TRACE(aruco3);
        // In ArUco3 mode the fixed tag is wholly inside the padded crop but outside
        // the changed pixels. In source-size mode it is outside the crop as well.
        const cv::Point fixed(aruco3 ? 399 : 851, 277);
        const cv::Mat original = make_scene(1280, 720, fixed);
        const auto with_left = [&](cv::Point origin) {
            cv::Mat result = original.clone();
            const cv::Rect marker(origin.x, origin.y, kMarkerSidePx, kMarkerSidePx);
            make_scene(result.cols, result.rows, origin, 7)(marker).copyTo(result(marker));
            return result;
        };
        const cv::Mat entered = with_left(left);
        const cv::Mat shifted = with_left(moved);
        cv::Mat global;
        original.convertTo(global, CV_8U, 1, -3);

        auto config = config_for(original);
        config.use_aruco3_detection_ = aruco3;
        config.corner_refine_method_ = aruco3 ? aruco3cuda::CornerRefineMethod::kSubpix
                                              : aruco3cuda::CornerRefineMethod::kNone;
        config.video_region_max_area_fraction_ = aruco3 ? 0.52 : 0.20;
        config.video_region_padding_px_ = aruco3 ? 240 : 64;
        EXPECT_EQ(config.validate(), Status::kInvalidConfig);
        config.video_reacquisition_ = true;
        config.video_full_search_interval_ = 12;
        config.video_max_pixel_delta_ = 1;
        EXPECT_EQ(config.validate(), Status::kInvalidConfig);
        config.video_max_pixel_delta_ = 0;

        SceneImage input;
        OwnedStream stream;
        ASSERT_NE(stream.get(), nullptr);
        Detector detector;
        HostDetections detections;
        std::string message;
        ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;

        const auto submit = [&](const cv::Mat& frame, bool expected_stationary,
                                bool expected_region) {
            ASSERT_TRUE(input.upload(frame));
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            bool stationary = !expected_stationary;
            bool regional = !expected_region;
            ASSERT_EQ(detector.detect_ordered(input.view(), stream.get(), &message, &stationary,
                                              &regional),
                      Status::kOk)
                    << message;
            EXPECT_EQ(stationary, expected_stationary);
            EXPECT_EQ(regional, expected_region);
            ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk)
                    << message;
        };
        const auto corners_for = [&](int id) {
            const auto index = std::find(detections.ids_.begin(), detections.ids_.end(), id);
            EXPECT_NE(index, detections.ids_.end()) << id;
            return index == detections.ids_.end()
                           ? std::vector<cv::Point2f>{}
                           : corners_of(detections,
                                        static_cast<std::size_t>(index - detections.ids_.begin()));
        };
        const auto read_source = [&](int id, int& result) {
            const auto found = std::find(detections.ids_.begin(), detections.ids_.end(), id);
            ASSERT_NE(found, detections.ids_.end());
            DeviceDetections device;
            ASSERT_EQ(detector.device_detections(&device), Status::kOk);
            ASSERT_EQ(cudaMemcpy(&result, device.source_ + (found - detections.ids_.begin()),
                                 sizeof(result), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        };
        const auto expected_quad = [](cv::Point origin) {
            const cv::Point2f p(origin);
            const float last = kMarkerSidePx - 1;
            return std::vector<cv::Point2f>{p, p + cv::Point2f(last, 0),
                                            p + cv::Point2f(last, last), p + cv::Point2f(0, last)};
        };

        ASSERT_NO_FATAL_FAILURE(submit(original, false, false));
        ASSERT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
        const auto fixed_corners = corners_for(kMarkerId);
        int fixed_source = -1;
        ASSERT_NO_FATAL_FAILURE(read_source(kMarkerId, fixed_source));
        EXPECT_GE(fixed_source, 0);
        ASSERT_NO_FATAL_FAILURE(submit(entered, false, true));
        ASSERT_EQ(detections.ids_.size(), 2U);
        ASSERT_EQ(corners_for(7).size(), 4U);
        EXPECT_LT(quad_distance(corners_for(7), expected_quad(left)), 3.0);
        EXPECT_EQ(corners_for(kMarkerId), fixed_corners);
        int current_source = -1;
        ASSERT_NO_FATAL_FAILURE(read_source(kMarkerId, current_source));
        EXPECT_EQ(current_source, fixed_source);

        ASSERT_NO_FATAL_FAILURE(submit(entered, true, false));
        EXPECT_EQ(detections.ids_.size(), 2U);
        ASSERT_NO_FATAL_FAILURE(submit(shifted, false, true));
        ASSERT_EQ(corners_for(7).size(), 4U);
        EXPECT_LT(quad_distance(corners_for(7), expected_quad(moved)), 3.0);
        ASSERT_NO_FATAL_FAILURE(submit(entered, false, true));
        ASSERT_EQ(corners_for(7).size(), 4U);
        EXPECT_LT(quad_distance(corners_for(7), expected_quad(left)), 3.0);
        ASSERT_NO_FATAL_FAILURE(submit(original, false, false));
        EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
        EXPECT_EQ(corners_for(kMarkerId), fixed_corners);
        ASSERT_NO_FATAL_FAILURE(submit(original, true, false));
        EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
        ASSERT_NO_FATAL_FAILURE(submit(global, false, false));
        EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
        detector.reset_history();
        ASSERT_NO_FATAL_FAILURE(submit(global, false, false));
        EXPECT_EQ(detections.ids_, (std::vector<int>{kMarkerId}));
    }
}

TEST(DetectorTest, ordered_video_falls_back_on_straddling_or_unexplained_changes) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point origin(232, 167);
    const cv::Mat original = make_scene(640, 480, origin);
    cv::Mat changed = original.clone();
    changed.at<std::uint8_t>(origin.y + 20, origin.x - 2) = 231;
    auto config = config_for(original);
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 8;
    config.video_region_max_area_fraction_ = 0.25;
    config.video_region_padding_px_ = 16;

    SceneImage input;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    const auto submit = [&](const cv::Mat& frame, bool expected_stationary, bool tagged) {
        ASSERT_TRUE(input.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        bool stationary = !expected_stationary;
        bool regional = true;
        ASSERT_EQ(detector.detect_ordered(input.view(), stream.get(), &message, &stationary,
                                          &regional),
                  Status::kOk)
                << message;
        EXPECT_EQ(stationary, expected_stationary);
        EXPECT_FALSE(regional);
        HostDetections detections;
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
        const auto ids = tagged ? std::vector<int>{kMarkerId} : std::vector<int>{};
        EXPECT_EQ(detections.ids_, ids);
    };
    ASSERT_NO_FATAL_FAILURE(submit(original, false, true));
    ASSERT_NO_FATAL_FAILURE(submit(changed, false, true));
    ASSERT_NO_FATAL_FAILURE(submit(changed, true, true));

    // Non-tag motion in a blank frame must not be certified by an empty crop.
    detector.reset_history();
    const cv::Mat blank(original.size(), CV_8UC1, cv::Scalar(235));
    cv::Mat disturbed = blank.clone();
    disturbed(cv::Rect(154, 117, 13, 7)).setTo(20);
    ASSERT_NO_FATAL_FAILURE(submit(blank, false, false));
    ASSERT_NO_FATAL_FAILURE(submit(disturbed, false, false));
    ASSERT_NO_FATAL_FAILURE(submit(disturbed, true, false));
}

TEST(DetectorTest, ordered_crop_revalidates_affected_tags_missing_from_discovery) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point left(179, 239);
    const cv::Point right(427, 239);
    const cv::Rect left_marker(left.x, left.y, kMarkerSidePx, kMarkerSidePx);
    const cv::Rect right_marker(right.x, right.y, kMarkerSidePx, kMarkerSidePx);
    const cv::Rect left_patch = left_marker + cv::Size(64, 64) - cv::Point(32, 32);
    const cv::Mat seed = make_scene(1280, 720, left);
    cv::Mat dim = seed.clone();
    seed(left_patch).convertTo(dim(left_patch), CV_8U, 20.0 / 255, 90);

    cv::Mat seed_two = seed.clone();
    make_scene(1280, 720, right, 7)(right_marker).copyTo(seed_two(right_marker));
    cv::Mat partially_dim = dim.clone();
    make_scene(1280, 720, right, 17)(right_marker).copyTo(partially_dim(right_marker));
    cv::Mat disjoint = dim.clone();
    disjoint(cv::Rect(779, 260, 11, 9)).setTo(210);

    auto config = config_for(seed);
    config.use_aruco3_detection_ = false;
    config.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kNone;
    config.adaptive_thresh_constant_ = 32;
    config.error_correction_rate_ = 0.0;
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 8;
    config.video_region_max_area_fraction_ = 0.55;

    SceneImage input;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    const auto submit = [&](const cv::Mat& frame, bool expected_region, std::vector<int> ids) {
        ASSERT_TRUE(input.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        bool regional = !expected_region;
        ASSERT_EQ(detector.detect_ordered(input.view(), stream.get(), &message, nullptr, &regional),
                  Status::kOk)
                << message;
        EXPECT_EQ(regional, expected_region);
        HostDetections detections;
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
        std::sort(detections.ids_.begin(), detections.ids_.end());
        EXPECT_EQ(detections.ids_, ids);
    };

    // The dim tag falls below the threshold sweep's contrast requirement. Its current
    // edges and exact payload still allow verification when a previous guide is available.
    ASSERT_NO_FATAL_FAILURE(submit(dim, false, {}));
    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(seed, false, {kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(dim, true, {kMarkerId}));

    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(seed_two, false, {7, kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(partially_dim, true, {17, kMarkerId}));

    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(seed, false, {kMarkerId}));
    // A separate distant disturbance cannot use the affected tag to explain its crop.
    ASSERT_NO_FATAL_FAILURE(submit(disjoint, false, {kMarkerId}));
}

TEST(DetectorTest, ordered_motion_verifies_shifted_guides_and_searches_exposed_strip) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "no CUDA device available";
    }
    const cv::Point marker(213, 159);
    const cv::Rect tag(marker.x, marker.y, kMarkerSidePx, kMarkerSidePx);
    cv::Mat texture(480, 640, CV_8UC1);
    cv::RNG random(202234);
    random.fill(texture, cv::RNG::UNIFORM, 220, 240);
    cv::Mat first = texture.clone();
    make_scene(640, 480, marker)(tag).copyTo(first(tag));
    const auto shifted = [](const cv::Mat& source, int dx, int dy) {
        cv::Mat output(source.size(), CV_8UC1, cv::Scalar(233));
        source(cv::Rect(0, 0, source.cols - dx, source.rows - dy))
                .copyTo(output(cv::Rect(dx, dy, source.cols - dx, source.rows - dy)));
        return output;
    };
    const cv::Mat moved = shifted(first, 7, 0);
    const cv::Mat diagonal = shifted(first, 5, 4);
    const cv::Mat removed = shifted(texture, 7, 0);
    cv::Mat entered = shifted(first, 24, 0);
    const cv::Rect incoming(6, 117, 16, 16);
    cv::Mat small_marker;
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12)
            .generateImageMarker(7, incoming.width, small_marker, 1);
    small_marker.copyTo(entered(incoming));

    auto config = config_for(first);
    config.use_aruco3_detection_ = false;
    config.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kNone;
    config.adaptive_thresh_constant_ = 32;
    config.error_correction_rate_ = 0.0;
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 12;
    config.video_motion_search_radius_px_ = 24;
    EXPECT_EQ(config.validate(), Status::kInvalidConfig);
    config.video_region_max_area_fraction_ = 0.20;
    EXPECT_EQ(config.validate(), Status::kOk);

    SceneImage input;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    Detector detector;
    HostDetections detections;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    const auto submit = [&](const cv::Mat& frame, bool expected_motion, bool expected_stationary,
                            std::vector<int> ids) {
        ASSERT_TRUE(input.upload(frame));
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        bool stationary = !expected_stationary;
        bool motion = !expected_motion;
        bool regional = !expected_motion;
        ASSERT_EQ(detector.detect_ordered(input.view(), stream.get(), &message, &stationary,
                                          &regional, &motion),
                  Status::kOk)
                << message;
        EXPECT_EQ(motion, expected_motion);
        EXPECT_EQ(stationary, expected_stationary);
        EXPECT_EQ(regional, expected_motion);
        ASSERT_EQ(detector.download(&detections, stream.get(), &message), Status::kOk) << message;
        auto sorted = detections.ids_;
        std::sort(sorted.begin(), sorted.end());
        EXPECT_EQ(sorted, ids);
    };

    ASSERT_NO_FATAL_FAILURE(submit(first, false, false, {kMarkerId}));
    ASSERT_EQ(detections.ids_.size(), 1U);
    const auto before = corners_of(detections, 0);
    ASSERT_NO_FATAL_FAILURE(submit(moved, true, false, {kMarkerId}));
    ASSERT_EQ(detections.ids_.size(), 1U);
    const auto after = corners_of(detections, 0);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_LT(cv::norm(after[i] - before[i] - cv::Point2f(7.F, 0.F)), 2.0);
    ASSERT_NO_FATAL_FAILURE(submit(moved, false, true, {kMarkerId}));
    EXPECT_EQ(corners_of(detections, 0), after);
    ASSERT_NO_FATAL_FAILURE(submit(first, true, false, {kMarkerId}));

    // A new tag in the exposed strip comes from current crop discovery.
    ASSERT_NO_FATAL_FAILURE(submit(entered, true, false, {7, kMarkerId}));
    EXPECT_EQ(std::count(detections.ids_.begin(), detections.ids_.end(), 7), 1);
    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(first, false, false, {kMarkerId}));

    // Two exposed edges exceed the single-crop policy and trigger full search.
    ASSERT_NO_FATAL_FAILURE(submit(diagonal, false, false, {kMarkerId}));
    detector.reset_history();
    ASSERT_NO_FATAL_FAILURE(submit(first, false, false, {kMarkerId}));
    // A motion estimate cannot certify a prior marker that is no longer visible.
    ASSERT_NO_FATAL_FAILURE(submit(removed, false, false, {}));

    config.video_motion_confidence_.min_improvement_levels_ = 255.F;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_NO_FATAL_FAILURE(submit(first, false, false, {kMarkerId}));
    ASSERT_NO_FATAL_FAILURE(submit(moved, false, false, {kMarkerId}));
}

TEST(DetectorTest, source_payload_recovers_exact_word_and_drops_removed_tag) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    auto config = config_for(scene);
    // Force uniform votes in the canonical reader. The native reader sees the
    // actual cells and uses its independent, configurable contrast threshold.
    config.min_otsu_std_dev_ = 255;
    config.error_correction_rate_ = 0;
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    Detector detector;
    std::string message;
    HostDetections canonical;
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&canonical, stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(canonical.ids_, (std::vector<int>{kMarkerId}));

    HostDetections tags;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&tags, stream.get(), &message), Status::kOk) << message;
    EXPECT_TRUE(tags.ids_.empty());

    config.shared_square_payload_ = true;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&tags, stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(tags.ids_, canonical.ids_);
    EXPECT_EQ(tags.rotations_, canonical.rotations_);
    const std::vector<cv::Point2f> expected{{400, 260}, {559, 260}, {559, 419}, {400, 419}};
    // A contour may start from any vertex. The public corners, after applying
    // the decoded rotation, must start at the canonical top-left vertex.
    const auto actual = corners_of(tags, 0);
    for (std::size_t corner = 0; corner < expected.size(); ++corner) {
        EXPECT_LT(cv::norm(actual[corner] - expected[corner]), 1.0);
    }

    const cv::Mat blank(scene.size(), CV_8UC1, cv::Scalar(235));
    ASSERT_TRUE(image.upload(blank));
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&tags, stream.get(), &message), Status::kOk) << message;
    EXPECT_TRUE(tags.ids_.empty());
}

/// Reduces a detection result to a comparable form.
std::string digest_of(const HostDetections& detections) {
    std::ostringstream out;
    for (std::size_t i = 0; i < detections.ids_.size(); ++i) {
        out << detections.ids_[i] << ':' << detections.rotations_[i] << '(';
        for (int corner = 0; corner < 8; ++corner) {
            out << detections.corners_[(i * 8U) + static_cast<std::size_t>(corner)] << ',';
        }
        out << ") ";
    }
    return out.str();
}

// Happy path: folding the dispatch sequence does not change the result.
//
// Passing an explicit stream folds the dispatch sequence into a CUDA graph.
// Because a graph bakes in the kernel arguments, the hazard is not rounding but
// **stale references**. We compare directly against the default stream (the
// path that does not fold).
TEST(DetectorTest, graph_path_agrees_with_direct_dispatch) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    const DetectorConfig config = config_for(scene);
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);

    Detector direct;
    Detector graph;
    std::string message;
    ASSERT_EQ(direct.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(graph.initialize(table(), config, &message), Status::kOk) << message;

    HostDetections expected;
    ASSERT_EQ(direct.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(direct.download(&expected, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(expected.ids_.size(), 1U);

    // Run three frames: the first captures, and the rest launch the folded
    // sequence.
    for (int frame = 0; frame < 3; ++frame) {
        HostDetections actual;
        ASSERT_EQ(graph.detect_async(image.view(), stream.get(), &message), Status::kOk)
                << "frame " << frame << " " << message;
        ASSERT_EQ(graph.download(&actual, stream.get(), &message), Status::kOk) << message;
        EXPECT_EQ(digest_of(actual), digest_of(expected)) << "frame " << frame;
    }
}

// Boundary: the dispatch sequence is recaptured when the input dimensions
// change.
//
// A captured sequence bakes in the workspace pointers. A change in dimensions
// rebuilds the layout, so without a recapture the graph would **silently poke
// at stale pointers**.
TEST(DetectorTest, graph_is_rebuilt_when_layout_changes) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat large = make_scene(1280, 720, cv::Point(400, 260));
    const cv::Mat small = make_scene(960, 540, cv::Point(300, 180), 7);
    DetectorConfig config = config_for(large);
    SceneImage large_image;
    SceneImage small_image;
    ASSERT_TRUE(large_image.upload(large));
    ASSERT_TRUE(small_image.upload(small));
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);

    // Produce the expected values through the non-folding path.
    Detector direct;
    std::string message;
    ASSERT_EQ(direct.initialize(table(), config, &message), Status::kOk) << message;
    HostDetections expected_large;
    HostDetections expected_small;
    ASSERT_EQ(direct.detect_async(large_image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(direct.download(&expected_large, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(direct.detect_async(small_image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(direct.download(&expected_small, nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(expected_large.ids_.size(), 1U);
    ASSERT_EQ(expected_small.ids_.size(), 1U);
    ASSERT_NE(expected_large.ids_[0], expected_small.ids_[0]);

    Detector graph;
    ASSERT_EQ(graph.initialize(table(), config, &message), Status::kOk) << message;
    // Alternate large, small, large, small; a recapture happens every time.
    const std::vector<std::pair<const SceneImage*, const HostDetections*>> sequence = {
            {&large_image, &expected_large},
            {&small_image, &expected_small},
            {&large_image, &expected_large},
            {&small_image, &expected_small},
    };
    for (std::size_t step = 0; step < sequence.size(); ++step) {
        HostDetections actual;
        ASSERT_EQ(graph.detect_async(sequence[step].first->view(), stream.get(), &message),
                  Status::kOk)
                << "step " << step << " " << message;
        ASSERT_EQ(graph.download(&actual, stream.get(), &message), Status::kOk) << message;
        EXPECT_EQ(digest_of(actual), digest_of(*sequence[step].second)) << "step " << step;
    }
    // Even across layout rebuilds the workspace was not reallocated.
    EXPECT_EQ(graph.workspace_statistics().allocation_count_, 1U);
}

// Boundary: the dispatch sequence is recaptured when the stream changes.
TEST(DetectorTest, graph_is_rebuilt_when_stream_changes) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    OwnedStream first;
    OwnedStream second;
    ASSERT_NE(first.get(), nullptr);
    ASSERT_NE(second.get(), nullptr);

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;

    // Hand over the first stream, the second stream, the default stream, then
    // the first stream again.
    const std::vector<cudaStream_t> streams = {first.get(), second.get(), nullptr, first.get()};
    for (std::size_t step = 0; step < streams.size(); ++step) {
        HostDetections actual;
        ASSERT_EQ(detector.detect_async(image.view(), streams[step], &message), Status::kOk)
                << "step " << step << " " << message;
        ASSERT_EQ(detector.download(&actual, streams[step], &message), Status::kOk) << message;
        ASSERT_EQ(actual.ids_.size(), 1U) << "step " << step;
        EXPECT_EQ(actual.ids_[0], kMarkerId) << "step " << step;
    }
}

// Boundary: reinitializing with a changed configuration discards the dispatch
// sequence.
TEST(DetectorTest, graph_is_rebuilt_after_reinitialize) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(1280, 720, cv::Point(400, 260));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);

    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    HostDetections first;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&first, stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(first.ids_.size(), 1U);

    // Switch to a configuration without downscaling; the segmentation
    // dimensions and the pyramid level count both change.
    DetectorConfig changed = config_for(scene);
    changed.min_marker_length_ratio_original_img_ = 0.0F;
    changed.min_side_length_canonical_img_px_ = 32;
    ASSERT_EQ(detector.initialize(table(), changed, &message), Status::kOk) << message;
    HostDetections second;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&second, stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(second.ids_.size(), 1U);
    EXPECT_EQ(second.ids_[0], kMarkerId);
    // Without downscaling the corners come out at full resolution. They are not
    // guaranteed to land where the previous configuration put them, but they
    // must not stray from the marker's position.
    EXPECT_NEAR(static_cast<double>(second.corners_[0]), 400.0, 3.0);
    EXPECT_NEAR(static_cast<double>(second.corners_[1]), 260.0, 3.0);
}

// Boundary: exceeding the detection limit returns kMarkerOverflow.
TEST(DetectorTest, reports_marker_overflow) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::aruco::Dictionary dictionary =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    cv::Mat scene(720, 1280, CV_8UC1, cv::Scalar(235));
    for (int i = 0; i < 3; ++i) {
        cv::Mat marker;
        dictionary.generateImageMarker(i, kMarkerSidePx, marker, 1);
        marker.copyTo(scene(cv::Rect(60 + (i * 400), 260, kMarkerSidePx, kMarkerSidePx)));
    }
    DetectorConfig config = config_for(scene);
    config.max_markers_ = 2;

    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;

    HostDetections detections;
    EXPECT_EQ(detector.download(&detections, nullptr, &message), Status::kMarkerOverflow);
    EXPECT_EQ(detections.ids_.size(), 2U);
    EXPECT_TRUE(detections.marker_overflow_);
    EXPECT_EQ(detections.accepted_total_, 3);
}

// Candidate truncation must not be hidden by successful decoding of the subset
// that happened to fit. Preserve caller output on error and recover next frame.
TEST(DetectorTest, candidate_overflow_preserves_output_and_recovers) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::aruco::Dictionary dictionary =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    cv::Mat scene(480, 960, CV_8UC1, cv::Scalar(235));
    for (int id = 0; id < 3; ++id) {
        cv::Mat marker;
        dictionary.generateImageMarker(id, kMarkerSidePx, marker, 1);
        marker.copyTo(scene(cv::Rect(30 + id * 300, 150, kMarkerSidePx, kMarkerSidePx)));
    }
    DetectorConfig config = config_for(scene);
    config.max_candidates_ = 1;
    config.max_markers_ = 1;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    HostDetections output;
    output.ids_ = {999};
    output.rotations_ = {3};
    output.corners_ = {1, 2, 3, 4, 5, 6, 7, 8};
    output.accepted_total_ = 23;
    const std::string before = digest_of(output);
    ASSERT_EQ(detector.download(&output, stream.get(), &message), Status::kCandidateOverflow)
            << message;
    EXPECT_NE(message.find("candidate budget"), std::string::npos) << message;
    EXPECT_EQ(digest_of(output), before);
    EXPECT_EQ(output.accepted_total_, 23);
    EXPECT_FALSE(output.marker_overflow_);
    DeviceDetections device;
    ASSERT_EQ(detector.device_detections(&device), Status::kOk);
    if (device.failure_bits_ != nullptr) {
        std::int32_t bits = 0;
        std::int32_t count = -1;
        ASSERT_EQ(cudaMemcpy(&bits, device.failure_bits_, sizeof(bits), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&count, device.count_, sizeof(count), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_NE(bits & 4, 0);
        EXPECT_EQ(count, 0);
    }

    scene.setTo(235);
    ASSERT_TRUE(image.upload(scene));
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&output, stream.get(), &message), Status::kOk) << message;
    EXPECT_TRUE(output.ids_.empty());
    EXPECT_EQ(output.accepted_total_, 0);
}

// The device diagnostic is observable without a host download on both routes.
// Inject each diagnostic after completion, then verify download refuses to
// publish invalid results and the following direct/graph invocation clears it.
TEST(DetectorTest, device_failure_bits_preserve_output_and_reset_per_frame) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene(96, 128, CV_8UC1, cv::Scalar(235));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    for (const bool use_graph : {false, true}) {
        OwnedStream owned_stream;
        ASSERT_NE(owned_stream.get(), nullptr);
        const cudaStream_t stream = use_graph ? owned_stream.get() : nullptr;
        Detector detector;
        std::string message;
        ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk)
                << message;
        ASSERT_EQ(detector.detect_async(image.view(), stream, &message), Status::kOk) << message;
        DeviceDetections device;
        ASSERT_EQ(detector.device_detections(&device), Status::kOk);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(device.failure_bits_, nullptr);
        struct FailureCase {
            std::int32_t bits;
            Status status;
            const char* message;
        };
        const FailureCase failures[] = {{1, Status::kCudaError, "invalid cycle"},
                                        {2, Status::kInvalidConfig, "point budget"},
                                        {4, Status::kCandidateOverflow, "candidate budget"},
                                        {8, Status::kInvalidConfig, "stack budget"},
                                        {16, Status::kCudaError, "candidate counters"},
                                        {32, Status::kCudaError, "failure bits=32"}};
        for (const FailureCase& failure : failures) {
            ASSERT_EQ(cudaMemcpyAsync(device.failure_bits_, &failure.bits, sizeof(failure.bits),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            HostDetections output;
            output.ids_ = {999};
            output.rotations_ = {3};
            output.corners_ = {1, 2, 3, 4, 5, 6, 7, 8};
            output.accepted_total_ = 23;
            const std::string before = digest_of(output);
            ASSERT_EQ(detector.download(&output, stream, &message), failure.status) << message;
            EXPECT_NE(message.find(failure.message), std::string::npos) << message;
            EXPECT_EQ(digest_of(output), before);
            EXPECT_EQ(output.accepted_total_, 23);
            EXPECT_FALSE(output.marker_overflow_);
            ASSERT_EQ(detector.detect_async(image.view(), stream, &message), Status::kOk)
                    << message;
            ASSERT_EQ(detector.download(&output, stream, &message), Status::kOk) << message;
            EXPECT_TRUE(output.ids_.empty());
            std::int32_t cleared = -1;
            ASSERT_EQ(cudaMemcpy(&cleared, device.failure_bits_, sizeof(cleared),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(cleared, 0);
        }
    }
}

// Failure path: rejects unsupported configuration combinations.
TEST(DetectorTest, rejects_unsupported_combinations) {
    DetectorConfig aruco3_without_refine;
    aruco3_without_refine.use_aruco3_detection_ = true;
    aruco3_without_refine.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kNone;
    Detector first;
    std::string message;
    EXPECT_EQ(first.initialize(table(), aruco3_without_refine, &message), Status::kInvalidConfig);
    EXPECT_NE(message.find("corner_refine_method"), std::string::npos) << message;
    EXPECT_FALSE(first.initialized());

    DetectorConfig plain_with_refine = DetectorConfig::opencv_defaults();
    plain_with_refine.corner_refine_method_ = aruco3cuda::CornerRefineMethod::kSubpix;
    Detector second;
    EXPECT_EQ(second.initialize(table(), plain_with_refine, &message), Status::kInvalidConfig);
    EXPECT_FALSE(second.initialized());
}

// Failure path: invalid arguments perform no work.
TEST(DetectorTest, rejects_invalid_arguments) {
    Detector detector;
    std::string message;
    DeviceDetections device;
    HostDetections host;

    // Before initialize.
    EXPECT_EQ(detector.device_detections(&device), Status::kNotInitialized);
    EXPECT_EQ(detector.download(&host, nullptr, &message), Status::kNotInitialized);
    aruco3cuda::ImageViewU8 empty;
    EXPECT_EQ(detector.detect_async(empty, nullptr, &message), Status::kNotInitialized);
    EXPECT_EQ(detector.workspace_statistics().allocation_count_, 0U);

    aruco3cuda::DictionaryTable broken;
    EXPECT_EQ(detector.initialize(broken, DetectorConfig(), &message),
              Status::kUnsupportedDictionary);

    DetectorConfig invalid;
    invalid.adaptive_thresh_win_size_min_px_ = 2;
    EXPECT_EQ(detector.initialize(table(), invalid, &message), Status::kInvalidConfig);

    if (!has_cuda_device()) {
        return;
    }
    const cv::Mat scene = make_scene(640, 480, cv::Point(200, 150));
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    EXPECT_EQ(detector.device_detections(nullptr), Status::kInvalidArgument);
    EXPECT_EQ(detector.download(nullptr, nullptr, &message), Status::kInvalidArgument);

    // An image in host memory is not accepted, because the kernels read it
    // directly.
    aruco3cuda::ImageViewU8 host_view;
    host_view.data_ = scene.data;
    host_view.width_px_ = scene.cols;
    host_view.height_px_ = scene.rows;
    host_view.pitch_bytes_ = scene.step;
    host_view.space_ = aruco3cuda::MemorySpace::kHostPageable;
    EXPECT_EQ(detector.detect_async(host_view, nullptr, &message), Status::kInvalidImage);

    // Dimensions beyond the configured limits.
    const cv::Mat oversized = make_scene(1280, 720, cv::Point(400, 260));
    SceneImage big;
    ASSERT_TRUE(big.upload(oversized));
    EXPECT_EQ(detector.detect_async(big.view(), nullptr, &message), Status::kInvalidArgument);
}

// Happy path: still usable after a move.
TEST(DetectorTest, supports_move) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "skipping: no CUDA device available in this environment";
    }
    const cv::Mat scene = make_scene(640, 480, cv::Point(200, 150));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));

    Detector source;
    std::string message;
    ASSERT_EQ(source.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    Detector moved(std::move(source));
    EXPECT_TRUE(moved.initialized());
    ASSERT_EQ(moved.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    HostDetections detections;
    ASSERT_EQ(moved.download(&detections, nullptr, &message), Status::kOk) << message;
    EXPECT_EQ(detections.ids_.size(), 1U);

    // The moved-from object behaves as if uninitialized; it must not crash.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_FALSE(source.initialized());
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_EQ(source.device_detections(nullptr), Status::kNotInitialized);
}

/// Storage allocated before delayed submissions, avoiding an implicit allocation drain.
struct CompletionProbe {
    aruco3cuda::Workspace workspace_;
    int* values_ = nullptr;
    bool reserve() {
        void* data = nullptr;
        if (this->workspace_.ensure_capacity(256, aruco3cuda::MemorySpace::kDevice) !=
                    Status::kOk ||
            this->workspace_.allocate(3 * sizeof(int), alignof(int), &data) != Status::kOk) {
            return false;
        }
        this->values_ = static_cast<int*>(data);
        return true;
    }
};

TEST(DetectorTest, orders_same_layout_across_nonblocking_streams) {
    if (!has_cuda_device())
        GTEST_SKIP();
    const cv::Mat original = make_scene(640, 480, cv::Point(240, 140));
    const cv::Mat replacement = make_scene(640, 480, cv::Point(240, 140), 7);
    SceneImage image;
    SceneImage changed;
    ASSERT_TRUE(image.upload(original));
    ASSERT_TRUE(changed.upload(replacement));
    CompletionProbe probe;
    ASSERT_TRUE(probe.reserve());
    Detector detector;
    OwnedStream first;
    OwnedStream second;
    ASSERT_NE(first.get(), nullptr);
    ASSERT_NE(second.get(), nullptr);
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config_for(original), &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), first.get(), &message), Status::kOk) << message;
    HostDetections warm;
    ASSERT_EQ(detector.download(&warm, first.get(), &message), Status::kOk) << message;
    ASSERT_EQ(warm.ids_, std::vector<int>({kMarkerId}));

    ASSERT_TRUE(aruco3cuda::test::enqueue_spin(500000000LL, probe.values_, first.get()));
    ASSERT_EQ(cudaMemcpy2DAsync(const_cast<std::uint8_t*>(image.view().data_),
                                image.view().pitch_bytes_, changed.view().data_,
                                changed.view().pitch_bytes_, original.cols, original.rows,
                                cudaMemcpyDeviceToDevice, first.get()),
              cudaSuccess);
    ASSERT_EQ(detector.detect_async(image.view(), first.get(), &message), Status::kOk) << message;
    // Same pointer/dimensions, but another nonblocking stream. Its work must
    // follow the first detector submission, including that stream's prior copy.
    ASSERT_EQ(detector.detect_async(image.view(), second.get(), &message), Status::kOk) << message;
    HostDetections actual;
    ASSERT_EQ(detector.download(&actual, second.get(), &message), Status::kOk) << message;
    EXPECT_EQ(actual.ids_, std::vector<int>({7}));
}

TEST(DetectorTest, orders_layout_change_after_work_on_another_stream) {
    if (!has_cuda_device())
        GTEST_SKIP();
    const cv::Mat original = make_scene(640, 480, cv::Point(240, 140));
    const cv::Mat replacement = make_scene(800, 600, cv::Point(300, 200), 7);
    SceneImage image;
    SceneImage changed;
    ASSERT_TRUE(image.upload(original));
    ASSERT_TRUE(changed.upload(replacement));
    CompletionProbe probe;
    ASSERT_TRUE(probe.reserve());
    Detector detector;
    OwnedStream first;
    OwnedStream second;
    ASSERT_NE(first.get(), nullptr);
    ASSERT_NE(second.get(), nullptr);
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config_for(replacement), &message), Status::kOk)
            << message;
    ASSERT_EQ(detector.detect_async(image.view(), first.get(), &message), Status::kOk) << message;
    HostDetections warm;
    ASSERT_EQ(detector.download(&warm, first.get(), &message), Status::kOk) << message;
    ASSERT_TRUE(aruco3cuda::test::enqueue_spin(500000000LL, probe.values_, first.get()));
    ASSERT_EQ(detector.detect_async(image.view(), first.get(), &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(changed.view(), second.get(), &message), Status::kOk)
            << message;
    // Deliberately complete both streams before inspecting the final output:
    // an old delayed frame must not overwrite the newer frame's reusable storage.
    ASSERT_EQ(cudaStreamSynchronize(first.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(second.get()), cudaSuccess);
    HostDetections actual;
    ASSERT_EQ(detector.download(&actual, second.get(), &message), Status::kOk) << message;
    EXPECT_EQ(actual.ids_, std::vector<int>({7}));
}

TEST(DetectorTest, reinitialize_waits_before_reusing_dictionary_storage) {
    if (!has_cuda_device())
        GTEST_SKIP();
    const cv::Mat scene = make_scene(640, 480, cv::Point(240, 140));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    CompletionProbe probe;
    ASSERT_TRUE(probe.reserve());
    Detector detector;
    OwnedStream stream;
    ASSERT_NE(stream.get(), nullptr);
    std::string message;
    const DetectorConfig config = config_for(scene);
    ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    HostDetections warm;
    ASSERT_EQ(detector.download(&warm, stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(warm.ids_, std::vector<int>({kMarkerId}));
    DeviceDetections view;
    ASSERT_EQ(detector.device_detections(&view), Status::kOk);
    ASSERT_TRUE(aruco3cuda::test::enqueue_spin(500000000LL, probe.values_, stream.get()));
    ASSERT_EQ(detector.detect_async(image.view(), stream.get(), &message), Status::kOk) << message;
    ASSERT_EQ(cudaMemcpyAsync(probe.values_ + 1, view.count_, sizeof(int), cudaMemcpyDeviceToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(probe.values_ + 2, view.ids_, sizeof(int), cudaMemcpyDeviceToDevice,
                              stream.get()),
              cudaSuccess);
    // Equal capacity avoids any allocation implicitly synchronizing old work.
    auto replacement = table();
    std::vector<aruco3cuda::MarkerCode> empty_codes(
            static_cast<std::size_t>(replacement.code_count_) * 4U, 0);
    replacement.codes_ = empty_codes.data();
    ASSERT_EQ(detector.initialize(replacement, config, &message), Status::kOk) << message;
    int copied[2] = {-1, -1};
    ASSERT_EQ(cudaMemcpy(copied, probe.values_ + 1, sizeof(copied), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(copied[0], 1);
    EXPECT_EQ(copied[1], kMarkerId);
    EXPECT_EQ(detector.device_detections(&view), Status::kNotInitialized);
}

TEST(DetectorTest, completion_survives_destroyed_producer_stream) {
    if (!has_cuda_device())
        GTEST_SKIP();
    const cv::Mat scene = make_scene(640, 480, cv::Point(240, 140));
    SceneImage image;
    ASSERT_TRUE(image.upload(scene));
    Detector detector;
    std::string message;
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    {
        OwnedStream producer;
        ASSERT_NE(producer.get(), nullptr);
        ASSERT_EQ(detector.detect_async(image.view(), producer.get(), &message), Status::kOk)
                << message;
        ASSERT_EQ(cudaStreamSynchronize(producer.get()), cudaSuccess);
    }
    HostDetections actual;
    ASSERT_EQ(detector.download(&actual, nullptr, &message), Status::kOk) << message;
    EXPECT_EQ(actual.ids_, std::vector<int>({kMarkerId}));
    // Reinitialization must wait on an owned event, never the dead stream handle.
    ASSERT_EQ(detector.initialize(table(), config_for(scene), &message), Status::kOk) << message;
    ASSERT_EQ(detector.detect_async(image.view(), nullptr, &message), Status::kOk) << message;
    ASSERT_EQ(detector.download(&actual, nullptr, &message), Status::kOk) << message;
    EXPECT_EQ(actual.ids_, std::vector<int>({kMarkerId}));
}

// Replays changing frames at one device pointer on direct and captured routes.
// The configured border margin applies to segmentation pixels, before refinement.
TEST(DetectorTest, border_margin_matches_cpu_during_changing_frame_replay) {
    if (!has_cuda_device()) {
        GTEST_SKIP();
    }
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12);
    for (const bool aruco3 : {false, true}) {
        DetectorConfig config;
        config.max_width_px_ = 640;
        config.max_height_px_ = 480;
        config.min_distance_to_border_px_ = 32;
        config.use_aruco3_detection_ = aruco3;
        config.corner_refine_method_ = aruco3 ? aruco3cuda::CornerRefineMethod::kSubpix
                                              : aruco3cuda::CornerRefineMethod::kNone;
        cv::aruco::DetectorParameters parameters;
        parameters.useAruco3Detection = aruco3;
        parameters.minDistanceToBorder = config.min_distance_to_border_px_;
        parameters.minSideLengthCanonicalImg = config.min_side_length_canonical_img_px_;
        parameters.minMarkerLengthRatioOriginalImg = config.min_marker_length_ratio_original_img_;
        parameters.cornerRefinementMethod =
                aruco3 ? cv::aruco::CORNER_REFINE_SUBPIX : cv::aruco::CORNER_REFINE_NONE;
        const cv::aruco::ArucoDetector reference(dictionary, parameters);
        for (const bool graph : {false, true}) {
            Detector detector;
            OwnedStream owned;
            ASSERT_NE(owned.get(), nullptr);
            const cudaStream_t stream = graph ? owned.get() : nullptr;
            std::string message;
            ASSERT_EQ(detector.initialize(table(), config, &message), Status::kOk) << message;
            SceneImage image;
            const std::uint8_t* previous_pointer = nullptr;
            for (int repetition = 0; repetition < 2; ++repetition) {
                for (const bool accepted : {true, false}) {
                    // The default 640x480 ArUco3 scale is 1/2: a source gap of 40
                    // must fail the 32-pixel segmentation margin, though it would
                    // pass an incorrect check against original-image coordinates.
                    const int gap = (accepted ? 40 : 20) * (aruco3 ? 2 : 1);
                    const std::vector<cv::Point> origins = {{gap, 160},
                                                            {640 - kMarkerSidePx - gap, 160},
                                                            {240, gap},
                                                            {240, 480 - kMarkerSidePx - gap}};
                    for (const cv::Point& origin : origins) {
                        SCOPED_TRACE(::testing::Message()
                                     << aruco3 << "/" << graph << "/" << accepted << "/" << origin);
                        const cv::Mat scene = make_scene(640, 480, origin);
                        ASSERT_TRUE(image.upload(scene));
                        if (previous_pointer != nullptr) {
                            ASSERT_EQ(image.view().data_, previous_pointer);
                        }
                        previous_pointer = image.view().data_;
                        std::vector<int> expected_ids;
                        std::vector<std::vector<cv::Point2f>> expected_corners;
                        reference.detectMarkers(scene, expected_corners, expected_ids);
                        ASSERT_EQ(expected_ids.size(), accepted ? 1U : 0U);
                        ASSERT_EQ(detector.detect_async(image.view(), stream, &message),
                                  Status::kOk)
                                << message;
                        HostDetections actual;
                        ASSERT_EQ(detector.download(&actual, stream, &message), Status::kOk)
                                << message;
                        EXPECT_EQ(actual.ids_, expected_ids);
                        if (accepted && actual.ids_.size() == 1U) {
                            EXPECT_LT(quad_distance(corners_of(actual, 0), expected_corners[0]),
                                      1.0);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace
