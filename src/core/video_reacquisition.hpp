// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>

#include "aruco3cuda/config.hpp"
#include "aruco3cuda/detections.hpp"
#include "aruco3cuda/status.hpp"
#include "aruco3cuda/types.hpp"
#include "aruco3cuda/workspace.hpp"
#include "dictionary_match.hpp"
#include "square_tag_changed_region.hpp"

namespace aruco3cuda::detail {

struct VideoGuide;

/// State for current-image validation of the previous detections.
///
/// Ownership: the persistent detector workspace holds all pointed-to storage.
/// Synchronization: access is ordered on the detector stream.
/// Example input: a limit of 128 guide detections.
/// Example output: space for 128 previous guides and their current proposals.
struct VideoReacquisitionBuffers {
    VideoGuide* previous = nullptr;
    VideoGuide* proposals = nullptr;
    VideoGuide* shifted = nullptr;
    int* count = nullptr;
    int* complete = nullptr;
    int* invalid = nullptr;
    int capacity = 0;
};

/// Sizes the two guide arrays and the history count.
/// @param config Validated detection configuration.
/// @return Required capacity in bytes.
/// Ownership: retains none of the arguments.
/// Synchronization: host only, with no synchronization point.
/// Example input: video history allows 128 guides.
/// Example output: aligned space for 256 guides and one count.
std::size_t video_reacquisition_workspace_bytes(const DetectorConfig& config);

/// Reserves the persistent detector storage for video guides.
/// @param config Validated detection configuration.
/// @param workspace Persistent device workspace with room for the guide storage.
/// @param buffers Receives the workspace views on success.
/// @return kOk on success, or the workspace allocation error.
/// Ownership: the persistent workspace owns the storage.
/// Synchronization: host only, with no synchronization point.
/// Example input: a persistent workspace with capacity for a history of 128 guides.
/// Example output: the two arrays and the count refer to device storage.
Status reserve_video_reacquisition(const DetectorConfig& config, Workspace& workspace,
                                   VideoReacquisitionBuffers* buffers);

/// Queues a history clear independently of CUDA graph replay.
/// @param buffers Bound persistent guide storage.
/// @param stream Stream ordered after previous detector work.
/// @return kOk, or kCudaError when the clear could not be submitted.
/// Ownership: retains none of the arguments.
/// Synchronization: enqueues on the stream without blocking the host.
/// Example input: the stream preceding the first dispatch of an independent clip.
/// Example output: the first dispatch observes a previous guide count of zero.
Status clear_video_reacquisition_async(const VideoReacquisitionBuffers& buffers,
                                       cudaStream_t stream);

/// Validates prior guides in the current image and appends missing detections.
/// @param image Current source-resolution Gray8 device image.
/// @param dictionary Device dictionary supplying the expected oriented words.
/// @param config Validated video and payload settings.
/// @param output Current frame detections in dictionary corner order.
/// @param buffers Previous guides and proposal scratch owned by the detector.
/// @param stream Stream ordered after current frame discovery and corner refinement.
/// @return kOk, or kCudaError when a kernel could not be submitted.
/// Ownership: retains none of the arguments.
/// Synchronization: enqueues on the stream without blocking the host.
/// Example input: a failed full-frame read of a still visible previous detection.
/// Example output: a current-image verified detection is appended and saved to history.
Status reacquire_video_detections_async(const ImageViewU8& image,
                                        const DeviceDictionary& dictionary,
                                        const DetectorConfig& config,
                                        const DeviceDetections& output,
                                        const VideoReacquisitionBuffers& buffers,
                                        cudaStream_t stream);

/// Region and margins used when merging independent GPU crop results.
///
/// Ownership: owns coordinates only.
/// Synchronization: passed by value to the crop merge kernel.
/// Example input: a 240x240 crop of a full HD image.
/// Example output: bounds used to identify crop-only and full-image edges.
struct VideoRegionSearch {
    square_tag::ChangedRegion crop;
    square_tag::ChangedRegion change;
    square_tag::FrameTranslation shift;
    int frame_width;
    int frame_height;
    int segmentation_width;
    int segmentation_height;
    int segmentation_margin;
    int source_margin;
};

/// Reference frame and probe state for ordered stationary submissions.
///
/// Ownership: owns device reference pixels and pinned host status.
/// Synchronization: the owning detector orders calls on its stream and waits before destruction.
/// Example input: the first 1280x720 frame of an ordered video.
/// Example output: a reference frame for future stationary probes.
class VideoFrameChange {
public:
    VideoFrameChange();
    ~VideoFrameChange();
    VideoFrameChange(const VideoFrameChange&) = delete;
    VideoFrameChange& operator=(const VideoFrameChange&) = delete;

    /// Reserve the reference image and status storage for the current dimensions.
    /// @param image Source frame supplying the width and height.
    /// @return kOk, or kCudaError when the storage could not be reserved.
    /// Ownership: the object owns the allocated memory.
    /// Synchronization: can allocate device memory; the caller drains outstanding uses first.
    /// Example input: a 640x480 image. Example output: room for a 640x480 reference.
    Status reserve(const ImageViewU8& image);

    /// Invalidate the reference logically without releasing its storage.
    /// Ownership: the reference remains owned by this object.
    /// Synchronization: host only, with no synchronization point.
    /// Example input: a reference from a previous sequence. Example output: ready() is false.
    void reset();

    /// Report whether a reference copy was submitted since the last reset.
    /// @return Whether a reference exists for an ordered comparison.
    /// Ownership: retains none of the arguments.
    /// Synchronization: host only; stream completion governs availability of the pixels.
    /// Example input: a successful remember() call. Example output: true.
    bool ready() const;

    /// Queue an ordered copy of the visible source pixels as the comparison reference.
    /// @param image Current full-search image.
    /// @param stream Stream ordered after reading the full-search image.
    /// @return kOk, or kCudaError when the copy could not be submitted.
    /// Ownership: owns the copy, while the caller owns the source pixels.
    /// Synchronization: enqueues on the stream without blocking the host.
    /// Example input: a 640x480 full-search frame. Example output: a queued reference copy.
    Status remember(const ImageViewU8& image, cudaStream_t stream);

    /// Check source pixels and, if needed, the complete set of current-image guides.
    /// @param image Current Gray8 frame to compare and validate.
    /// @param dictionary Device dictionary for validating expected words.
    /// @param config Validated ordered video policy.
    /// @param buffers Previous guide set, validation scratch and device flags.
    /// @param stream Stream ordered after previous detector work.
    /// @param stationary Set to true when the full search can be skipped.
    /// @return kOk, or kCudaError if a CUDA operation failed.
    /// Ownership: retains none of the arguments.
    /// Synchronization: waits for the comparison and optional guide verification on the stream.
    /// Example input: unchanged pixels and complete reference results. Example output: stationary
    /// is true.
    /// @param change Receives the changed bounds when regional comparison can be attempted.
    /// @param shift Receives a reliable nonzero translation if the aligned crop is eligible.
    Status check(const ImageViewU8& image, const DeviceDictionary& dictionary,
                 const DetectorConfig& config, const VideoReacquisitionBuffers& buffers,
                 cudaStream_t stream, bool& stationary, square_tag::ChangedRegion& change,
                 square_tag::FrameTranslation& shift);

    /// Accept a complete crop merge and update the comparison reference at the crop.
    /// @param image Current source image used for the crop.
    /// @param search Crop bounds, full geometry and edge margins.
    /// @param dictionary Device dictionary for recovering otherwise missing affected tags.
    /// @param config Validated configuration supplying current-image recovery thresholds.
    /// @param candidates Candidate quads prior to dictionary matching in crop segmentation space.
    /// @param cropped Detections published by the independent crop detector.
    /// @param output Destination in full-image coordinates.
    /// @param buffers Persistent complete prior results and merge status.
    /// @param stream Stream ordered after the crop detection pipeline.
    /// @param accepted Set true if both the detections and reference are updated.
    /// @return kOk, including unsafe crops that need full search, or kCudaError.
    /// Ownership: retains none of the arguments.
    /// Synchronization: waits for the device merge verdict before issuing the reference copy.
    /// Example input: a complete prior set and a crop with no tag crossing an artificial edge.
    /// Example output: accepted is true and the new crop results supersede detections inside it.
    Status merge_region(const ImageViewU8& image, const VideoRegionSearch& search,
                        const DeviceDictionary& dictionary, const DetectorConfig& config,
                        const DeviceCandidates& candidates, const DeviceDetections& cropped,
                        const DeviceDetections& output, const VideoReacquisitionBuffers& buffers,
                        cudaStream_t stream, bool& accepted);

private:
    struct State;
    std::unique_ptr<State> state_;
};

/// Publishes complete stationary detections checked by VideoFrameChange.
/// @param output Destination for the current frame's detections.
/// @param buffers History and checked proposal arrays.
/// @param exact Whether the current pixels exactly match the reference frame.
/// @param stream CUDA stream ordered after the gate.
/// @return kOk, or kCudaError when the launch could not be submitted.
/// Ownership: the caller owns all device buffers.
/// Synchronization: enqueues on the stream without blocking the host.
/// Example input: a reference and current frame with identical visible bytes.
/// Example output: the previously detected ordered corners, IDs and metadata.
Status publish_stationary_detections(const DeviceDetections& output,
                                     const VideoReacquisitionBuffers& buffers, bool exact,
                                     cudaStream_t stream);

}  // namespace aruco3cuda::detail
