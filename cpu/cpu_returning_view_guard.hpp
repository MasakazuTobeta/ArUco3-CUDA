// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_camera_reacquisition.hpp"

#include <optional>
#include <vector>

namespace aruco3cuda::apriltag_small_cpu {
struct Detection;
}

namespace aruco3cuda::cpu {

/// Admission thresholds for alternating camera views. Differences are sums of Gray8 values.
/// Ownership: Copyable configuration values. Synchronization: Set before constructing the reader.
/// Example input: A 28-frame signature age. Example output: Older signatures expire.
struct CpuReturningViewGuardOptions {
    int match_limit_ = 1280;
    int match_margin_ = 112;
    bool use_distributed_witness_ = true;
    int witness_minimum_contrast_ = 24;
    int witness_clip_difference_ = 32;
    int witness_close_difference_ = 8;
    int witness_minimum_close_ = 40;
    int witness_distance_limit_ = 240;
    int witness_match_margin_ = 48;
    int changed_patch_sum_ = 256;
    int minimum_changed_patches_ = 8;
    int minimum_strong_returns_ = 3;
    int minimum_recent_returns_ = 4;
    int signature_age_frames_ = 28;
    int recent_return_gap_frames_ = 6;
    int strong_return_gap_frames_ = 8;
    int strong_hold_frames_ = 24;
    int novel_hold_frames_ = 20;
    int small_hold_frames_ = 20;
    float minimum_certified_side_px_ = 43;
    int ring_contrast_ = 23;
    int payload_contrast_ = 9;
    /// Admit a current-image check with one verified view during strong alternating returns.
    bool check_early_arrivals_ = true;
};

namespace detail {
/// Check the view-matching and current-image verification limits.
/// @param options Proposed guard configuration.
/// @return Whether its thresholds and intervals are valid.
/// Example input: Default options. Example output: true.
/// Ownership: Caller owns the arguments. Synchronization: Synchronous CPU call.
bool valid_returning_view_guard(const CpuReturningViewGuardOptions& options);

/// Use recurring luminance signatures and verified prints to admit camera views.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: First view in a stream. Example output: Ordinary acquisition.
class CpuReturningViewGuard {
public:
    enum class Decision { ordinary, known_view, new_view, early_view };
    explicit CpuReturningViewGuard(const CpuReturningViewGuardOptions& options)
        : options_(options) {}
    void reset() noexcept;
    cv::Size image_size() const noexcept { return shape_; }
    bool recently_recurring() const noexcept {
        return this->strong_until_ && this->frame_ <= this->strong_until_;
    }
    /// Match the frame to a view slot and select its acquisition route.
    /// @param image Current supported Gray8 frame.
    /// @return Ordinary, known-view, new-view or early-view admission.
    /// Example input: First frame after reset. Example output: Decision::ordinary.
    Decision observe(const cv::Mat& image);
    const CameraViewSignature& current_signature() const noexcept { return previous_; }
    bool confirms_payload(const cv::Mat& image, const std::vector<cv::Point2f>& corners, int id,
                          int maximum_bit_errors) const;
    int slot() const noexcept { return slot_; }
    std::uint64_t generation() const noexcept { return slot_ < 0 ? 0 : views_[slot_].generation; }
    /// Use current detections to qualify future visits to this slot.
    /// @param image Observed Gray8 frame.
    /// @param result Detections from this frame.
    /// @param ordinary True if ordinary acquisition produced the detections.
    /// Example input: A verified large tag. Example output: A qualified view when its payload
    /// confirms.
    void record(const cv::Mat& image, const CpuResult& result, bool ordinary);
    void record(const cv::Mat& image, const std::vector<apriltag_small_cpu::Detection>& result,
                bool ordinary);

private:
    template <typename DetectionAt>
    void record_current(const cv::Mat& image, std::size_t count, bool ordinary,
                        DetectionAt get_detection);
    using DistributedWitness = std::array<std::uint8_t, 48>;
    static DistributedWitness sample_witness(const cv::Mat& image);
    int match_witness(const DistributedWitness& witness, std::uint64_t max_age) const;
    struct View {
        std::optional<DistributedWitness> witness;
        CameraViewSignature signature{};
        std::uint64_t seen = 0;
        std::uint64_t generation = 0;
        std::uint64_t certified = 0;
    };
    CpuReturningViewGuardOptions options_;
    cv::Size shape_;
    std::array<View, 4> views_{};
    struct Return {
        int slot = -1;
        bool strong = false;
    };
    std::array<Return, 12> returns_{};
    CameraViewSignature previous_{};
    std::uint64_t frame_ = 0, strong_until_ = 0, novel_until_ = 0;
    int slot_ = -1;
    int small_hold_ = 0;
};
}  // namespace detail
}  // namespace aruco3cuda::cpu
