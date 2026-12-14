// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO3CUDA_DETECTOR_HPP
#define ARUCO3CUDA_DETECTOR_HPP

#include <cuda_runtime_api.h>

#include <memory>
#include <string>

#include "aruco3cuda/config.hpp"
#include "aruco3cuda/detections.hpp"
#include "aruco3cuda/dictionary.hpp"
#include "aruco3cuda/status.hpp"
#include "aruco3cuda/types.hpp"
#include "aruco3cuda/workspace.hpp"

namespace aruco3cuda {

/// CUDA implementation of the ArUco3 detection strategy.
///
/// Purpose:
///   Issues everything from preprocessing through corner refinement onto a single
///   stream and returns the results while they stay on the device. If the stages that
///   follow run on the same device, there is no need to bring the data back to the host.
///
/// Only two combinations of settings are supported.
///
/// | use_aruco3_detection_ | corner_refine_method_ | Corner coordinates |
/// | --- | --- | --- |
/// | true | kSubpix | Full resolution (recovered by climbing back up the levels) |
/// | false | kNone | Full resolution (nothing is downscaled) |
///
/// initialize() rejects the other two combinations. With ArUco3 enabled and refinement
/// off, the corners would stay in downscaled coordinates; with ArUco3 disabled there is
/// only one level, so refinement would never run even if it were enabled.
///
/// Ownership:
///   This class owns the memory behind the workspace and the DeviceDetections. The
///   caller owns the input image and the stream. The DictionaryTable is copied to the
///   device inside initialize(), so it may be destroyed once that call returns.
///   **This ownership applies to all public member functions.**
/// Synchronization:
///   initialize(), download(), and destruction wait for prior detector work. An owned
///   completion event orders submissions even across nonblocking streams or destroyed
///   caller streams; unchanged-layout detect_async() remains host-asynchronous. A changed
///   input pointer, dimensions, or pitch waits before rebuilding the layout. KLEIDI_PRECOMPUTED
///   resize coefficients additionally synchronize during first-layout/rebuilt-layout preparation,
///   before graph capture. This startup work stores no pixels or prior detections. A single
///   instance must not be used from several threads at once.
///
/// Folding the issue sequence:
///   When an explicit stream is given, one frame worth of the issue sequence is
///   captured as a CUDA Graph, so every subsequent frame costs a single launch. A
///   captured sequence bakes in the kernel arguments, so it must always be discarded
///   and recaptured when any of the following happens: initialize() is called again;
///   the input dimensions, pitch, or pointer change; the stream changes. Changing a
///   setting requires calling initialize() again, so there is no path by which a baked
///   value silently goes stale.
///
/// Example input: initialize with DICT_ARUCO_MIP_36h12 and the default settings
/// Example output: kOk; detect_async() may be called from then on
class Detector {
public:
    Detector();
    ~Detector();
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;

    /// Allocates the workspace and transfers the dictionary to the device.
    ///
    /// The workspace is allocated for the worst case implied by the configured limits
    /// (max_width_px_, max_height_px_, max_candidates_, max_markers_). detect_async()
    /// never adds an allocation afterwards.
    ///
    /// @param dictionary The dictionary used for matching. Its contents are copied to
    ///                   the device.
    /// @param config Detection settings. They are passed through validate().
    /// @param out_message On failure, receives the reason. May be nullptr.
    /// @return kOk. kUnsupportedDictionary if the dictionary is invalid,
    ///         kInvalidConfig if the settings are invalid or if allocation failed, and
    ///         kCudaError if a CUDA API call failed.
    ///
    /// Host validation failure preserves an existing initialized detector. Once resource
    /// replacement begins, any failure leaves initialized() false and invalidates result
    /// views, including when dictionary growth succeeds but frame allocation fails.
    ///
    /// Synchronization: synchronizes the whole device at the end, so that the dictionary
    ///                  transfer is complete as seen from any stream afterwards.
    ///
    /// Example input: the DICT_ARUCO_MIP_36h12 table and the default settings
    /// Example output: kOk; initialized() becomes true
    Status initialize(const DictionaryTable& dictionary, const DetectorConfig& config,
                      std::string* out_message = nullptr);

    /// Issues a detection onto the stream.
    ///
    /// **A return value of kOk does not mean nothing was truncated at a limit.**
    /// First inspect failure_bits_ after stream completion: any nonzero value invalidates
    /// the invocation. Only with zero failure bits does accepted_total_ > count_ indicate
    /// marker-limit truncation. To learn these conditions from the host, call download().
    ///
    /// @param image The input image. It must live in device or managed space. The
    ///              caller owns the memory and its write ordering. Keep it valid and
    ///              unmodified while this invocation may read it. Uploads queued before
    ///              this call on another stream need caller-provided ordering against
    ///              earlier invocations that read the same buffer; the detector cannot
    ///              retroactively order work the caller already submitted.
    /// @param stream The stream the kernels are issued on. nullptr means the default
    ///               stream. **Passing an explicit stream folds the issue sequence into
    ///               a CUDA Graph, so every subsequent frame is issued in a single
    ///               launch.** CUDA does not permit capture on the default stream, so
    ///               that takes the path issuing one step at a time.
    /// @param out_message On failure, receives the reason. May be nullptr.
    /// A failed dispatch can already have queued partial work. Keep its input alive and
    /// order input reuse after the supplied stream completes, even when this call fails.
    /// The detector tracks that partial work before reusing its own storage.
    ///
    /// If recording completion fails after work was queued, the invocation and detector
    /// are invalidated; a successful initialize() is required before further detection.
    ///
    /// @return kOk. kNotInitialized before initialize(), kInvalidImage if the image is
    ///         invalid, kInvalidArgument if its dimensions exceed the limits,
    ///         kInvalidConfig if allocation failed, and kCudaError if a kernel launch
    ///         failed.
    ///
    /// Synchronization: unchanged-layout steady submissions are host-asynchronous and
    ///                  ordered with an owned event, independent of stream handle lifetime.
    ///                  A changed pointer, dimensions, or pitch waits for prior completion
    ///                  before layout rebuilding.
    ///                  KLEIDI_PRECOMPUTED resize coefficients may also synchronize during first
    ///                  layout or rebuilt-layout preparation, before graph capture.
    ///
    /// Example input: a 1280x720 device image
    /// Example output: kOk; the results are written into the memory device_detections()
    ///                 points at
    Status detect_async(const ImageViewU8& image, cudaStream_t stream,
                        std::string* out_message = nullptr);

    /// Submits the next frame of an ordered video and optionally skips a full search.
    ///
    /// A search interval larger than one enables a comparison against the latest full-search frame.
    /// Exact pixel agreement permits reuse of complete results. With a nonzero maximum pixel delta,
    /// every prior detection must pass current-image geometry and exact payload verification.
    /// A new tag whose pixels stay within the tolerance may wait until the next full search.
    /// Exact regional detection can search a padded crop and keep complete detections outside it.
    /// Opt-in translation aligns the comparison and revalidates each prior tag in the current
    /// image before merging detections.
    /// Calling detect_async() also forces the next ordered frame to perform a full search.
    ///
    /// @param image Current Gray8 frame in device or managed space. The same lifetime rules as
    ///              detect_async() apply.
    /// @param stream Stream for detector work. nullptr means the default stream.
    /// @param out_message On failure, receives the reason. May be nullptr.
    /// @param out_stationary Optional host pointer written during the call. True on success when
    ///                       the full search was skipped, false otherwise.
    /// @param out_region Optional host pointer written during the call. True on success when a
    ///                   changed-region search replaced the full search, false otherwise.
    /// @param out_motion Optional host pointer written during the call. True if an estimated
    ///                   translation was used in an accepted changed-region search.
    /// @return The same statuses as detect_async().
    ///
    /// Ownership: follows the same image and result ownership as detect_async(). The detector
    ///            lazily reserves storage for the reference frame and optional crop workspace.
    /// Synchronization: eligible stationary submissions synchronize the comparison and, when
    ///                  needed, guide validation or crop merging. Result publication and fallback
    ///                  full-search work are submitted on the stream and may still be pending at
    ///                  return.
    ///
    /// Example input: a second unchanged frame with an interval of 8.
    /// Example output: kOk with out_stationary true if complete reference results are available.
    Status detect_ordered(const ImageViewU8& image, cudaStream_t stream,
                          std::string* out_message = nullptr, bool* out_stationary = nullptr,
                          bool* out_region = nullptr, bool* out_motion = nullptr);

    /// Start an independent sequence on the next submission in video reacquisition mode.
    ///
    /// Reinitialization, a dimension change, and a failed, truncated, or empty frame also clear
    /// the previous detections. The history only guides current-image validation.
    /// Calling this does not affect the most recent detection result.
    ///
    /// Ownership: the detector retains no caller memory.
    /// Synchronization: schedules the reset for the next submission, ordered with prior work
    ///                  using the detector's completion event. This call does not synchronize.
    ///
    /// Example input: after the last frame of a video, before submitting another video.
    /// Example output: the next detect_async() starts without history.
    void reset_history() noexcept;

    /// Copies out the device-resident results of the most recent detect_async().
    ///
    /// No synchronization takes place. The contents of the memory pointed at are not
    /// final until the kernels already issued have completed. Call this again after
    /// every detect_async(): when the input dimensions change, the layout changes and
    /// so do the pointers. kOk here means that references were returned, not that
    /// asynchronous detection succeeded. Inspect the non-null failure_bits_
    /// device scalar after stream completion (or in an ordered downstream kernel);
    /// nonzero invalidates the entire result. No host download is required to do so. The
    /// caller must order downstream readers before the next detector submission can
    /// overwrite these borrowed buffers; the detector does not track caller kernels.
    ///
    /// @param out On success, receives the references. The caller owns the storage.
    /// @return kOk. kInvalidArgument if out is nullptr, and kNotInitialized if
    ///         detect_async() has never been called.
    ///
    /// Synchronization: **does not synchronize.** Calls no CUDA API.
    ///
    /// Example input: called right after detect_async()
    /// Example output: kOk; out->count_ points at the detection count on the device
    Status device_detections(DeviceDetections* out) const;

    /// Waits for the stream to complete and obtains the results on the host.
    ///
    /// @param out On success, receives the results. The caller owns the storage.
    /// @param stream The stream to synchronize. Use the same one passed to detect_async().
    /// @param out_message On failure, receives the reason. May be nullptr.
    /// @return kOk. kMarkerOverflow if the results were truncated at the limit (out is
    ///         still filled in). kInvalidArgument if out is nullptr, kNotInitialized if
    ///         detect_async() has never been called, and kCudaError if a CUDA API call
    ///         or GPU topology/counter consistency check failed. kCandidateOverflow when the
    ///         candidate pool was exceeded; kInvalidConfig when experimental contour
    ///         point/approximation storage was exceeded. These failures preserve out.
    ///
    /// Synchronization: **synchronizes the stream.** In steady state this is the only
    ///                  place in this class that synchronizes, but it is not the only one
    ///                  overall: initialize() synchronizes the whole device, and
    ///                  detect_async() may synchronize during layout changes and immutable
    ///                  resize-coefficient preparation; see its synchronization contract.
    ///
    /// Example input: a stream that wrote two detections
    /// Example output: kOk; out->ids_ has 2 elements and out->corners_ has 16
    Status download(HostDetections* out, cudaStream_t stream, std::string* out_message = nullptr);

    /// Returns how the device workspace is being used.
    ///
    /// Confirming that allocation_count_ stays at 1 after initialize() shows that
    /// nothing is being allocated per frame.
    ///
    /// @return The statistics. All zero before initialize().
    ///
    /// Ownership: the return value refers to memory owned by this instance.
    /// Synchronization: host only, with no synchronization point.
    ///
    /// Example input: an instance on which initialize() has been called
    /// Example output: allocation_count_ = 1
    const WorkspaceStatistics& workspace_statistics() const;

    /// Whether initialize() has succeeded.
    ///
    /// @return true if it has.
    ///
    /// Ownership: holds no resource.
    /// Synchronization: host only, with no synchronization point.
    ///
    /// Example input: an instance on which initialize() has been called
    /// Example output: true
    bool initialized() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aruco3cuda

#endif  // ARUCO3CUDA_DETECTOR_HPP
