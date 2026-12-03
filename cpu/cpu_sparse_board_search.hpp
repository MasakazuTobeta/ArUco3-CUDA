// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_tag36h11_video.hpp"
#include "dense_board_search.hpp"
#include "large_board_search.hpp"

namespace aruco3cuda::cpu::detail {
/// Searches a medium frame for sparse dark or light prints against a dominant background.
/// Ownership: owns configured readers and scratch images. Synchronization: synchronous; serialize
/// calls per instance. This applies to all public member functions. Example input: a small dark
/// print on an even field. Example output: a verified native detection.
class CpuSparseBoardSearch {
public:
    /// Configure sparse acquisition.
    /// @param options Dominant-background and crop limits.
    /// Example input: default options. Example output: a reader ready for a frame.
    explicit CpuSparseBoardSearch(const CpuSparseBoardOptions& options);
    /// Appends native detections. True means the current search also accounted for the background.
    /// @param gray Current Gray8 frame.
    /// @param found Receives verified prints.
    /// @return True if the background was accounted for.
    /// Example input: a verified isolated print. Example output: its native corners in found.
    bool detect(const cv::Mat& gray, CpuResult& found);

    /// Return full coverage or leave confirmed partial reads for the normal fine search.
    /// The caller supplies an empty result and an optional native detector for small crops.
    /// @param gray Current Gray8 frame.
    /// @param native Optional detector for fine native crops.
    /// @param found Receives verified full or partial results.
    /// @return True when the illumination-plane search accounted for the frame.
    /// Example input: a plane with unexplained foreground. Example output: false requests ordinary
    /// acquisition.
    bool detect_plane(const cv::Mat& gray, CpuDetector* native, CpuResult& found);

private:
    struct Plane;
    static int histogram_quantile(const std::array<int, 256>& histogram, int rank);
    bool fit_plane(const cv::Mat& gray, Plane& plane);
    void threshold_plane(const cv::Mat& gray, Plane& plane);
    bool read_plane_regions(const cv::Mat& gray, const Plane& plane, CpuResult& found,
                            std::vector<cv::Rect>& unknown);
    bool read_plane_candidate(const cv::Mat& gray, const std::vector<cv::Point>& path,
                              const cv::Rect& bounds, const cv::Rect& crop, CpuResult& found);
    bool read_small_regions(const cv::Mat& gray, const Plane& plane, CpuDetector* native,
                            CpuResult& found);
    bool verify_background(const cv::Mat& gray, const Plane& plane, const CpuResult& found,
                           bool unexplained_ink);
    apriltag_small_cpu::detail::DenseBoardSearch dense_;
    cv::Mat blocks_, residual_, seed_;
    std::vector<int> column_luma_, sample_luma_;
    std::vector<cv::Point> polygon_;
    std::vector<std::vector<cv::Point>> islands_;

    CpuSparseBoardOptions options_;
    apriltag_small_cpu::detail::LargeBoardSearch board_, small_;
    cv::Mat guide_, mask_, counts_, noise_samples_, noise_means_;
};
}  // namespace aruco3cuda::cpu::detail
