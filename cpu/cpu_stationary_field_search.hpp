// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_stationary_field_options.hpp"
#include "cpu_video_alignment.hpp"
#include "cpu_video_detector.hpp"

#include <memory>

namespace aruco3cuda::cpu::detail {

class CpuFieldSamples;

/// Selects native tag36h11 verification on low-contrast, spatially stable fields.
/// A fallback can supplement the ordinary search with independently decoded current tags.
/// Ownership: owns its sampling buffers and reference images. Synchronization: process one frame
/// at a time per instance (applies to all public member functions).
/// Example input: a fixed view followed by a tag entering the field.
/// Example output: a verified current-frame result or a request for ordinary acquisition.
class CpuStationaryFieldSearch {
public:
    explicit CpuStationaryFieldSearch(const CpuStationaryFieldOptions& options = {});
    ~CpuStationaryFieldSearch();
    CpuStationaryFieldSearch(const CpuStationaryFieldSearch&) = delete;
    CpuStationaryFieldSearch& operator=(const CpuStationaryFieldSearch&) = delete;

    enum class ReferenceResult { absent, ambiguous, verified };
    /// Inspect a validated fine-plane Gray8 view before other routes. An ambiguous
    /// reference leaves any current edge observations available to ordinary acquisition.
    /// @param gray Current fine-plane input.
    /// @param out Receives detections on verification.
    /// @return Status of the reference-based search.
    /// Example input: a scene change. Example output: ordinary acquisition is requested.
    ReferenceResult follow_reference(const cv::Mat& gray, CpuVideoResult& out);
    /// Called with a validated Gray8 frame before ordinary search. Writes out on success.
    /// @param gray Current image.
    /// @param out Destination for verified detections.
    /// @param current_samples Optional precomputed samples from this frame.
    /// @param reference Prior follow_reference decision for this frame.
    /// @return True when the stationary search completes acquisition.
    /// Example input: a confirmed empty surround. Example output: a complete empty result.
    bool detect(const cv::Mat& gray, CpuVideoResult& out,
                const CpuFieldSamples* current_samples = nullptr,
                ReferenceResult reference = ReferenceResult::absent);
    /// Collect current samples and determine whether the medium plane has a smooth surround.
    /// @param gray Current Gray8 image.
    /// @param large_plane Select the large-plane settings.
    /// @return Whether the sampled luma and edge density qualify.
    /// Example input: a patterned surface. Example output: false if edge density is too high.
    bool prepare_medium(const cv::Mat& gray, bool large_plane = false);
    /// Use the samples collected by prepare_medium on the same frame.
    /// @param gray Same image passed to prepare_medium.
    /// @param out Destination for verified results.
    /// @return True when this search can finish the frame.
    /// Example input: an ambiguous local change. Example output: false to continue acquisition.
    bool detect_prepared_medium(const cv::Mat& gray, CpuVideoResult& out);
    /// Appends pending current-frame observations after a successful ordinary search.
    /// @param out Completed ordinary result to merge with current-frame evidence.
    /// Example input: a missing independently verified print. Example output: its ID and corners
    /// appended.
    void supplement(CpuVideoResult& out);
    /// Retains a textured reference only after every current-frame supplement finished.
    /// @param gray Current image.
    /// @param out Complete acquisition and supplement results.
    /// Example input: an eligible empty field. Example output: a reference for the next frame.
    void finish_acquisition(const cv::Mat& gray, const CpuVideoResult& out);
    bool verified_changes() const noexcept;
    CameraTexture camera_texture() const noexcept;
    void reset() noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aruco3cuda::cpu::detail
