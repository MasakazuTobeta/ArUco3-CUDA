// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_tag36h11_video.hpp"
#include "dense_board_search.hpp"

namespace aruco3cuda::cpu::detail {
/// Rechecks dense fields at native resolution once current payloads establish occupancy.
/// Ownership: owns occupancy history, probe storage and both readers.
/// Synchronization: synchronous host operations (applies to all public member functions).
/// Example input: a densely populated board.
/// Example output: a full-frame result after occupancy verification.
class CpuDenseFieldSearch {
public:
    /// Configure native verification and the cold occupancy probe.
    /// @param options Tile geometry, tag counts and hold interval.
    /// @param patch_contrast Minimum local contrast for the optional probe prefilter; zero disables
    /// it. Example input: valid limits and zero prefilter contrast. Example output: a reader ready
    /// to discover a field.
    explicit CpuDenseFieldSearch(const CpuDenseFieldOptions& options, int patch_contrast = 0);
    void reset() noexcept {
        remaining_ = 0;
        size_ = {};
    }
    /// Check the minimum area for a dense-field search.
    /// @param gray Current source frame.
    /// @return True when the frame meets the area limit.
    /// Example input: an empty frame and a positive area limit. Example output: false.
    bool eligible(const cv::Mat& gray) const {
        return gray.total() >= options_.minimum_frame_pixels_;
    }
    /// Verify current occupancy during the hold interval.
    /// @param gray Current Gray8 frame.
    /// @param value Receives the verified full-frame result on success.
    /// @return True when enough current tags verify.
    /// Example input: a frame after reset. Example output: false.
    bool follow(const cv::Mat& gray, CpuVideoResult& value);
    /// Check ordinary detections or probe native tiles to establish dense occupancy.
    /// @param gray Current Gray8 frame.
    /// @param ordinary Ordinary detections from the same frame.
    /// @param value Receives native detections on success.
    /// @return True when the field is verified.
    /// Example input: a verified field meeting the minimum count.
    /// Example output: true and a new hold interval.
    bool discover(const cv::Mat& gray, const CpuVideoResult& ordinary, CpuVideoResult& value);

private:
    bool verify(const cv::Mat& gray, CpuVideoResult& value);
    bool probe(const cv::Mat& gray);
    bool has_dark_patch(const cv::Mat& crop);
    struct Tile {
        int score;
        cv::Rect region;
    };
    CpuDenseFieldOptions options_;
    int patch_contrast_;
    cv::Mat patch_rows_;
    apriltag_small_cpu::detail::DenseBoardSearch dense_, probe_;
    std::vector<Tile> tiles_;
    cv::Size size_;
    int remaining_ = 0;
};
}  // namespace aruco3cuda::cpu::detail
