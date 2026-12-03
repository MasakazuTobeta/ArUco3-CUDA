// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include "cpu_camera_reacquisition_options.hpp"

namespace aruco3cuda::cpu {
class CpuTag36h11VideoDetector;
struct CpuResult;

namespace detail {

using CameraViewSignature = std::array<std::uint16_t, 16>;

/// Sum the luminance in sixteen distributed 4×4 patches.
/// @param gray Gray8 view at least 20 pixels wide and high.
/// @return Sixteen sums in row-major patch order.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: a uniform image of intensity 10. Example output: sixteen sums of 160.
CameraViewSignature sample_camera_view(const cv::Mat& gray);
/// Measure the clipped absolute difference over corresponding signature cells.
/// @param first Earlier camera signature.
/// @param second Signature to compare.
/// @return Sum of the clipped cell differences.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: two identical signatures. Example output: zero.
int camera_view_difference(const CameraViewSignature& first, const CameraViewSignature& second);

/// Validate the camera history, size and native verification limits.
/// @param options Proposed reacquisition settings.
/// @return True if all limits are supported.
/// Ownership: arguments remain with the caller.
/// Synchronization: synchronous host operation.
/// Example input: default settings. Example output: true.
bool valid_camera_reacquisition(const CpuCameraReacquisitionOptions& options);

/// Retry known print positions after an intervening camera view.
/// Ownership: owns the history and copies its settings.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a returning camera with one previously visible print.
/// Example output: a current-frame observation if its payload verifies.
class CpuCameraReacquisition {
public:
    /// Start an empty view history.
    /// @param options Bounds for lag, eligible marker size and native verification.
    /// Example input: default settings. Example output: an empty history.
    explicit CpuCameraReacquisition(const CpuCameraReacquisitionOptions& options);
    ~CpuCameraReacquisition();

    /// A previously seen print verified in the current camera image.
    /// Ownership: stores the ID and four corners by value.
    /// Synchronization: plain host values.
    /// Example input: a verified print with ID 7.
    /// Example output: ID 7 and its four oriented native-image corners.
    struct Observation {
        int id_;
        std::array<cv::Point2f, 4> corners_;
    };

    /// Observe ordinary current detections and return at most one verified addition.
    std::optional<Observation> find(const cv::Mat& gray, const CpuResult& current,
                                    const CameraViewSignature* sampled_view = nullptr);
    void reset() noexcept;

private:
    struct Pose {
        Observation observation_;
        float side_;
    };
    struct PriorFrame {
        CameraViewSignature samples_{};
        std::array<Pose, 2> poses_;
        std::uint64_t timestamp_ = 0;
        std::size_t size_ = 0;
    };

    static bool covered(const CpuResult& current, const Pose& pose);
    bool verify(const cv::Mat& gray, const Observation& observation) const;
    std::optional<Observation> refit(const cv::Mat& gray, const Pose& prior,
                                     const CpuResult& current) const;
    std::optional<Observation> polish(const cv::Mat& gray, const Pose& prior,
                                      const CpuResult& current);

    CpuCameraReacquisitionOptions options_;
    cv::Size image_size_;
    std::array<PriorFrame, CpuCameraReacquisitionOptions::kMaximumLagFrames + 1> history_{};
    std::uint64_t timestamp_ = 1;
    std::unique_ptr<CpuTag36h11VideoDetector> crop_detector_;
};

}  // namespace detail
}  // namespace aruco3cuda::cpu
