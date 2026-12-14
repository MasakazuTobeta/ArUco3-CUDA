// SPDX-License-Identifier: Apache-2.0
#include "video_reacquisition.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cuda_check.hpp"
#include "square_tag_frame_change.cuh"
#include "square_tag_reacquisition.cuh"

namespace aruco3cuda::detail {

struct VideoGuide {
    float2 corners[4];
    int id;
    int rotation;
    int source;
    // Complete the last aligned word read by vectorized guide copies.
    int reserved = 0;
};

namespace {

constexpr int kThreads = 64;
constexpr std::size_t kAlignment = 256U;

struct ReacquisitionParameters {
    int border_cells;
    int minimum_ring_matches;
    float minimum_contrast;
    float search_fraction;
    float minimum_edge_contrast;
    float maximum_shift_px;
};

__device__ VideoGuide read_guide(const DeviceDetections& detections, int index) {
    VideoGuide guide;
    guide.id = detections.ids_[index];
    guide.rotation = detections.rotations_[index];
    guide.source = detections.source_[index];
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::size_t>(i) * detections.capacity_ + index;
        guide.corners[i] = {detections.corner_x_[offset], detections.corner_y_[offset]};
    }
    return guide;
}

__device__ void write_guide(const DeviceDetections& detections, int index,
                            const VideoGuide& guide) {
    detections.ids_[index] = guide.id;
    detections.source_[index] = guide.source;
    detections.rotations_[index] = guide.rotation;
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::size_t>(i) * detections.capacity_ + index;
        detections.corner_x_[offset] = guide.corners[i].x;
        detections.corner_y_[offset] = guide.corners[i].y;
    }
}

__device__ float2 quad_center(const float2* corners) {
    return {(corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25F,
            (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25F};
}

__device__ bool inside_quad(const float2* corners, float2 point) {
    for (int i = 0; i < 4; ++i) {
        const float2 a = corners[i], b = corners[(i + 1) % 4];
        if ((b.x - a.x) * (point.y - a.y) < (b.y - a.y) * (point.x - a.x))
            return false;
    }
    return true;
}

__device__ bool same_location(const VideoGuide& a, const VideoGuide& b) {
    return inside_quad(a.corners, quad_center(b.corners)) &&
           inside_quad(b.corners, quad_center(a.corners));
}

__device__ bool already_discovered(const DeviceDetections& output, const VideoGuide& guide,
                                   bool require_same_id) {
    for (int slot = 0; slot < *output.count_; ++slot) {
        if ((!require_same_id || output.ids_[slot] == guide.id) &&
            same_location(guide, read_guide(output, slot))) {
            return true;
        }
    }
    return false;
}

__device__ bool verify_guide(square_tag::DeviceGrayImage image, DeviceDictionary dictionary,
                             ReacquisitionParameters params, const VideoGuide& guide,
                             VideoGuide& proposal) {
    if (guide.id < 0 || guide.id >= dictionary.code_count_ ||
        !square_tag::refine_history_quad(image, guide.corners, proposal.corners,
                                         params.search_fraction, params.minimum_edge_contrast,
                                         params.maximum_shift_px)) {
        return false;
    }
    const auto* orientations = dictionary.codes_ + static_cast<std::size_t>(guide.id) * 4U;
    if (!square_tag::verify_history_word(image, proposal.corners, dictionary.marker_size_,
                                         params.border_cells, params.minimum_ring_matches,
                                         params.minimum_contrast, orientations)) {
        return false;
    }
    proposal.id = guide.id;
    proposal.rotation = 0;
    proposal.source = -1;
    return true;
}

__global__ void propose_reacquisitions(square_tag::DeviceGrayImage image,
                                       DeviceDictionary dictionary, ReacquisitionParameters params,
                                       DeviceDetections output, VideoReacquisitionBuffers buffers) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= *buffers.count || *output.failure_bits_ != 0 ||
        *output.accepted_total_ > *output.count_) {
        return;
    }

    buffers.proposals[index].id = -1;
    const VideoGuide guide = buffers.previous[index];
    if (already_discovered(output, guide, true))
        return;
    VideoGuide proposal{};
    if (verify_guide(image, dictionary, params, guide, proposal) &&
        !already_discovered(output, proposal, false)) {
        buffers.proposals[index] = proposal;
    }
}

__device__ bool overlaps_proposals(const VideoGuide* proposals, int count,
                                   const VideoGuide& guide) {
    for (int i = 0; i < count; ++i) {
        if (proposals[i].id >= 0 && same_location(proposals[i], guide))
            return true;
    }
    return false;
}

// The bounded serial merge preserves regular detections and the order of the prior frame.
__global__ void append_reacquisitions(DeviceDetections output, VideoReacquisitionBuffers buffers) {
    if (*output.failure_bits_ != 0 || *output.accepted_total_ > *output.count_)
        return;
    int total = *output.count_;
    for (int i = 0; i < *buffers.count; ++i) {
        VideoGuide& proposal = buffers.proposals[i];
        if (proposal.id < 0)
            continue;
        if (overlaps_proposals(buffers.proposals, i, proposal)) {
            proposal.id = -1;
            continue;
        }
        if (total < output.capacity_)
            write_guide(output, total, proposal);
        ++total;
    }
    *output.accepted_total_ = total;
    *output.count_ = min(total, output.capacity_);
}

__global__ void save_video_history(DeviceDetections output, VideoReacquisitionBuffers buffers) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool completed = *output.failure_bits_ == 0 && *output.accepted_total_ == *output.count_;
    const int count = completed ? min(*output.count_, buffers.capacity) : 0;
    if (index == 0) {
        *buffers.count = count;
        *buffers.complete = completed && *output.count_ <= buffers.capacity;
    }
    if (index < count)
        buffers.previous[index] = read_guide(output, index);
}

__global__ void verify_stationary_guides(square_tag::DeviceGrayImage image,
                                         DeviceDictionary dictionary,
                                         ReacquisitionParameters params,
                                         VideoReacquisitionBuffers buffers) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index == 0 && *buffers.count == 0) {
        // With tolerated pixel changes, a frame with no guides needs a full search.
        atomicExch(buffers.invalid, 1);
        return;
    }
    if (index >= *buffers.count)
        return;
    VideoGuide proposal{};
    const bool valid = verify_guide(image, dictionary, params, buffers.previous[index], proposal);
    if (!valid) {
        atomicExch(buffers.invalid, 1);
        proposal.id = -1;
    }
    buffers.proposals[index] = proposal;
}

__global__ void verify_distinct_guides(VideoReacquisitionBuffers buffers) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < *buffers.count && buffers.proposals[index].id >= 0 &&
        overlaps_proposals(buffers.proposals, index, buffers.proposals[index])) {
        atomicExch(buffers.invalid, 1);
    }
}

__global__ void publish_stationary(DeviceDetections output, VideoReacquisitionBuffers buffers,
                                   bool exact) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int count = *buffers.count;
    if (index == 0) {
        *output.failure_bits_ = 0;
        *output.count_ = count;
        *output.accepted_total_ = count;
    }
    if (index < count)
        write_guide(output, index, exact ? buffers.previous[index] : buffers.proposals[index]);
}

struct GuideBounds {
    float left, top, right, bottom;
};

__device__ GuideBounds bounds(const float2* quad) {
    GuideBounds result{quad[0].x, quad[0].y, quad[0].x, quad[0].y};
    for (int i = 1; i < 4; ++i) {
        result.left = fminf(result.left, quad[i].x);
        result.top = fminf(result.top, quad[i].y);
        result.right = fmaxf(result.right, quad[i].x);
        result.bottom = fmaxf(result.bottom, quad[i].y);
    }
    return result;
}

__device__ bool intersects(GuideBounds bbox, square_tag::ChangedRegion crop) {
    return bbox.left < crop.right && bbox.right >= crop.left && bbox.top < crop.bottom &&
           bbox.bottom >= crop.top;
}

__device__ GuideBounds padded_bounds(GuideBounds bbox, int margin) {
    return {bbox.left - margin, bbox.top - margin, bbox.right + margin, bbox.bottom + margin};
}

__device__ bool near_artificial_edge(GuideBounds bbox, const VideoRegionSearch& search, int width,
                                     int height, int margin) {
    return (search.crop.left > 0 && bbox.left < margin) ||
           (search.crop.top > 0 && bbox.top < margin) ||
           (search.crop.right < search.frame_width && bbox.right >= width - margin) ||
           (search.crop.bottom < search.frame_height && bbox.bottom >= height - margin);
}

__global__ void check_crop_candidates(DeviceCandidates candidates, VideoRegionSearch search,
                                      int* invalid) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= *candidates.count_)
        return;
    float2 corners[4];
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::size_t>(i) * candidates.capacity_ + index;
        corners[i] = {static_cast<float>(candidates.corner_x_[offset]),
                      static_cast<float>(candidates.corner_y_[offset])};
    }
    if (near_artificial_edge(bounds(corners), search, search.segmentation_width,
                             search.segmentation_height, search.segmentation_margin)) {
        atomicExch(invalid, 1);
    }
}

__device__ bool may_replace(GuideBounds bbox, const VideoRegionSearch& search) {
    const auto crop = search.crop;
    bbox.left -= crop.left;
    bbox.right -= crop.left;
    bbox.top -= crop.top;
    bbox.bottom -= crop.top;
    return !near_artificial_edge(bbox, search, crop.right - crop.left, crop.bottom - crop.top,
                                 search.source_margin);
}

__device__ bool valid_crop_output(GuideBounds bbox, const VideoRegionSearch& search) {
    // The crop leaves its border filter disabled so clipped detections can force fallback.
    return may_replace(bbox, search) && bbox.left >= search.source_margin &&
           bbox.top >= search.source_margin &&
           bbox.right < search.frame_width - search.source_margin &&
           bbox.bottom < search.frame_height - search.source_margin;
}

__device__ VideoGuide global_guide(const DeviceDetections& crop, int index,
                                   square_tag::ChangedRegion region) {
    VideoGuide guide = read_guide(crop, index);
    guide.source = -1;
    for (auto& corner : guide.corners) {
        corner.x += region.left;
        corner.y += region.top;
    }
    return guide;
}

__global__ void verify_shifted_guides(square_tag::DeviceGrayImage image,
                                      DeviceDictionary dictionary, ReacquisitionParameters params,
                                      square_tag::FrameTranslation shift, int source_margin,
                                      VideoReacquisitionBuffers buffers) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= *buffers.count)
        return;
    VideoGuide guide = buffers.previous[index];
    for (auto& corner : guide.corners) {
        corner.x += shift.x;
        corner.y += shift.y;
    }
    VideoGuide verified{};
    if (!verify_guide(image, dictionary, params, guide, verified)) {
        atomicExch(buffers.invalid, 1);
        return;
    }
    const auto bbox = bounds(verified.corners);
    if (bbox.left < source_margin || bbox.top < source_margin ||
        bbox.right >= image.width - source_margin || bbox.bottom >= image.height - source_margin) {
        atomicExch(buffers.invalid, 1);
        return;
    }
    buffers.shifted[index] = verified;
}

// The bitmap reports tiles. Only a pure one-edge exposure may be unexplained.
__device__ bool only_exposed_strip(const VideoRegionSearch& search) {
    if (!search.shift.reliable)
        return false;
    constexpr int kTileSide = square_tag::frame_change::kTileSide;
    const auto fits = [](int size, int before, int after, int shift) {
        return shift > 0 ? after <= ((shift + kTileSide - 1) / kTileSide) * kTileSide
                         : before >= ((size + shift) / kTileSide) * kTileSide;
    };
    if (search.shift.y == 0 && search.shift.x != 0)
        return fits(search.frame_width, search.change.left, search.change.right, search.shift.x);
    if (search.shift.x == 0 && search.shift.y != 0)
        return fits(search.frame_height, search.change.top, search.change.bottom, search.shift.y);
    return false;
}

// Validate the complete proposed output before changing either published or historical results.
__global__ void merge_crop(square_tag::DeviceGrayImage image, DeviceDictionary dictionary,
                           ReacquisitionParameters params, VideoRegionSearch search,
                           DeviceDetections cropped, DeviceDetections output,
                           VideoReacquisitionBuffers buffers) {
    if (*buffers.invalid || !*buffers.complete || *cropped.failure_bits_ != 0 ||
        *cropped.accepted_total_ != *cropped.count_) {
        *buffers.invalid = 1;
        return;
    }

    const VideoGuide* previous = search.shift.reliable ? buffers.shifted : buffers.previous;
    int total = 0;
    bool found_changed_tag = only_exposed_strip(search);
    for (int i = 0; i < *buffers.count; ++i) {
        const auto guide = previous[i];
        const auto bbox = bounds(guide.corners);
        const auto support = padded_bounds(bbox, search.source_margin);
        const bool affected = intersects(support, search.change);
        if ((affected || intersects(bbox, search.crop)) && !may_replace(bbox, search)) {
            *buffers.invalid = 1;
            return;
        }
        if (affected) {
            found_changed_tag = true;
        } else {
            buffers.proposals[total++] = guide;
        }
    }
    const int observed_begin = total;
    for (int i = 0; i < *cropped.count_; ++i) {
        const auto guide = global_guide(cropped, i, search.crop);
        const auto bbox = bounds(guide.corners);
        if (!valid_crop_output(bbox, search)) {
            *buffers.invalid = 1;
            return;
        }
        const auto support = padded_bounds(bbox, search.source_margin);
        if (!intersects(support, search.change))
            continue;
        found_changed_tag = true;
        if (overlaps_proposals(buffers.proposals, total, guide))
            continue;
        if (total == buffers.capacity) {
            *buffers.invalid = 1;
            return;
        }
        buffers.proposals[total++] = guide;
    }

    // An empty or unrelated crop cannot explain changes with no known tag support.
    if (!found_changed_tag) {
        *buffers.invalid = 1;
        return;
    }

    const int observed_count = total - observed_begin;
    for (int i = 0; i < *buffers.count; ++i) {
        const auto guide = previous[i];
        const auto support = padded_bounds(bounds(guide.corners), search.source_margin);
        if (!intersects(support, search.change) ||
            overlaps_proposals(buffers.proposals + observed_begin, observed_count, guide)) {
            continue;
        }

        // A prior tag can still be visible when the independent crop misses it.
        VideoGuide recovered = guide;
        if ((!search.shift.reliable &&
             !verify_guide(image, dictionary, params, guide, recovered)) ||
            !valid_crop_output(bounds(recovered.corners), search)) {
            *buffers.invalid = 1;
            return;
        }
        if (overlaps_proposals(buffers.proposals, total, recovered))
            continue;
        if (total == buffers.capacity) {
            *buffers.invalid = 1;
            return;
        }
        buffers.proposals[total++] = recovered;
    }

    for (int i = 0; i < total; ++i) {
        const auto guide = buffers.proposals[i];
        write_guide(output, i, guide);
        buffers.previous[i] = guide;
    }
    *buffers.count = total;
    *output.count_ = total;
    *output.accepted_total_ = total;
    *output.failure_bits_ = 0;
}

square_tag::DeviceGrayImage image_view(const ImageViewU8& image) {
    return {image.data_, image.pitch_bytes_, image.width_px_, image.height_px_};
}

ReacquisitionParameters reacquisition_parameters(const DetectorConfig& config) {
    return {config.marker_border_bits_,          config.square_payload_min_ring_matches_,
            config.square_payload_min_contrast_, config.video_search_fraction_,
            config.video_min_edge_contrast_,     config.video_max_shift_px_};
}

}  // namespace

std::size_t video_reacquisition_workspace_bytes(const DetectorConfig& config) {
    const int capacity = std::min(config.max_markers_, config.video_reacquisition_max_guides_);
    const std::size_t arrays = config.video_motion_search_radius_px_ > 0 ? 3U : 2U;
    return align_up(sizeof(VideoGuide) * static_cast<std::size_t>(capacity) * arrays, kAlignment) +
           align_up(3U * sizeof(int), kAlignment);
}

Status reserve_video_reacquisition(const DetectorConfig& config, Workspace& workspace,
                                   VideoReacquisitionBuffers* buffers) {
    const int capacity = std::min(config.max_markers_, config.video_reacquisition_max_guides_);
    const bool motion = config.video_motion_search_radius_px_ > 0;
    const std::size_t arrays = motion ? 3U : 2U;
    void* guides = nullptr;
    const Status status = workspace.allocate(
            sizeof(VideoGuide) * static_cast<std::size_t>(capacity) * arrays, kAlignment, &guides);
    if (status != Status::kOk)
        return status;
    void* count = nullptr;
    const Status allocated = workspace.allocate(3U * sizeof(int), kAlignment, &count);
    if (allocated == Status::kOk) {
        auto* first = static_cast<VideoGuide*>(guides);
        auto* scalars = static_cast<int*>(count);
        *buffers = {first,   first + capacity, motion ? first + 2 * capacity : nullptr,
                    scalars, scalars + 1,      scalars + 2,
                    capacity};
    }
    return allocated;
}

Status clear_video_reacquisition_async(const VideoReacquisitionBuffers& buffers,
                                       cudaStream_t stream) {
    return check_cuda(cudaMemsetAsync(buffers.count, 0, 2U * sizeof(int), stream),
                      "cudaMemsetAsync", "video.clear_reacquisition", -1, stream);
}

Status reacquire_video_detections_async(const ImageViewU8& image,
                                        const DeviceDictionary& dictionary,
                                        const DetectorConfig& config,
                                        const DeviceDetections& output,
                                        const VideoReacquisitionBuffers& buffers,
                                        cudaStream_t stream) {
    const auto source = image_view(image);
    const auto params = reacquisition_parameters(config);
    const int blocks = (buffers.capacity + kThreads - 1) / kThreads;
    propose_reacquisitions<<<blocks, kThreads, 0, stream>>>(source, dictionary, params, output,
                                                            buffers);
    Status status = check_kernel_launch("video.propose_reacquisitions", -1, false, stream);
    if (status != Status::kOk)
        return status;
    append_reacquisitions<<<1, 1, 0, stream>>>(output, buffers);
    status = check_kernel_launch("video.append_reacquisitions", -1, false, stream);
    if (status != Status::kOk)
        return status;
    save_video_history<<<blocks, kThreads, 0, stream>>>(output, buffers);
    return check_kernel_launch("video.save_history", -1, false, stream);
}

struct VideoFrameChange::State {
    square_tag::FrameChange reference;
    int* host_status = nullptr;

    ~State() {
        if (this->host_status)
            static_cast<void>(cudaFreeHost(this->host_status));
    }

    Status read_status(const int* device, cudaStream_t stream) {
        Status status = check_cuda(cudaMemcpyAsync(this->host_status, device, sizeof(int),
                                                   cudaMemcpyDeviceToHost, stream),
                                   "cudaMemcpyAsync", "video.stationary_status", -1, stream);
        if (status != Status::kOk)
            return status;
        return check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                          "video.stationary_status", -1, stream);
    }
};

VideoFrameChange::VideoFrameChange() = default;
VideoFrameChange::~VideoFrameChange() = default;

Status VideoFrameChange::reserve(const ImageViewU8& image) {
    if (!this->state_)
        this->state_ = std::make_unique<State>();
    if (!this->state_->host_status) {
        const auto error = cudaMallocHost(&this->state_->host_status, sizeof(int));
        const Status status = check_cuda(error, "cudaMallocHost", "video.stationary_status", -1);
        if (status != Status::kOk)
            return status;
    }
    return check_cuda(this->state_->reference.reserve(image.width_px_, image.height_px_),
                      "FrameChange::reserve", "video.stationary_reference", -1);
}

void VideoFrameChange::reset() {
    if (this->state_)
        this->state_->reference.reset();
}

bool VideoFrameChange::ready() const {
    return this->state_ && this->state_->reference.ready();
}

Status VideoFrameChange::remember(const ImageViewU8& image, cudaStream_t stream) {
    return check_cuda(this->state_->reference.remember(image_view(image), stream),
                      "FrameChange::remember", "video.stationary_reference", -1, stream);
}

Status VideoFrameChange::check(const ImageViewU8& image, const DeviceDictionary& dictionary,
                               const DetectorConfig& config,
                               const VideoReacquisitionBuffers& buffers, cudaStream_t stream,
                               bool& stationary, square_tag::ChangedRegion& change,
                               square_tag::FrameTranslation& shift) {
    stationary = false;
    change = {};
    shift = {};
    const auto source = image_view(image);
    const bool regional = config.video_region_max_area_fraction_ > 0.0;
    const auto error =
            regional ? this->state_->reference.probe_region(source, 0, stream)
                     : this->state_->reference.probe(source, config.video_max_pixel_delta_, stream);
    Status status =
            check_cuda(error, "FrameChange::probe", "video.stationary_reference", -1, stream);
    if (status != Status::kOk)
        return status;
    status = this->state_->read_status(buffers.complete, stream);
    if (status != Status::kOk || !*this->state_->host_status)
        return status;
    if (this->state_->reference.changed()) {
        if (!regional)
            return Status::kOk;
        auto& reference = this->state_->reference;
        const int alignment = config.native_tile_candidates_ ? config.native_tile_side_px_ : 1;
        const auto find_crop = [&](square_tag::FrameTranslation candidate) {
            std::vector<square_tag::ChangedRegion> changes;
            const int padding = square_tag::video_region_padding(
                    config.video_region_padding_px_, source.width, source.height, candidate);
            const auto crops = reference.regions(padding, config.video_region_max_area_fraction_,
                                                 alignment, &changes);
            if (crops.size() != 1U)
                return false;
            change = changes.front();
            return true;
        };
        if (find_crop({}) || config.video_motion_search_radius_px_ == 0)
            return Status::kOk;

        // Ordinary local changes use the existing path. Align only when the
        // unshifted difference does not fit inside one crop.
        status = check_cuda(
                reference.estimate_translation(source, config.video_motion_search_radius_px_,
                                               config.video_motion_confidence_, stream),
                "FrameChange::estimate_translation", "video.motion", -1, stream);
        if (status != Status::kOk)
            return status;
        status = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize", "video.motion",
                            -1, stream);
        if (status != Status::kOk)
            return status;
        const auto estimated = reference.translation();
        if (!estimated.reliable)
            return Status::kOk;
        status = check_cuda(reference.probe_region(source, 0, stream, estimated),
                            "FrameChange::probe_region", "video.motion", -1, stream);
        if (status != Status::kOk)
            return status;
        status = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize", "video.motion",
                            -1, stream);
        if (status == Status::kOk && find_crop(estimated))
            shift = estimated;
        return status;
    }

    if (config.video_max_pixel_delta_ > 0) {
        status = check_cuda(cudaMemsetAsync(buffers.invalid, 0, sizeof(int), stream),
                            "cudaMemsetAsync", "video.verify_stationary_guides", -1, stream);
        if (status != Status::kOk)
            return status;
        const int blocks = (buffers.capacity + kThreads - 1) / kThreads;
        verify_stationary_guides<<<blocks, kThreads, 0, stream>>>(
                image_view(image), dictionary, reacquisition_parameters(config), buffers);
        status = check_kernel_launch("video.verify_stationary_guides", -1, false, stream);
        if (status != Status::kOk)
            return status;
        verify_distinct_guides<<<blocks, kThreads, 0, stream>>>(buffers);
        status = check_kernel_launch("video.verify_distinct_guides", -1, false, stream);
        if (status != Status::kOk)
            return status;
        status = this->state_->read_status(buffers.invalid, stream);
        if (status != Status::kOk || *this->state_->host_status)
            return status;
    }
    stationary = true;
    return Status::kOk;
}

Status VideoFrameChange::merge_region(const ImageViewU8& image, const VideoRegionSearch& search,
                                      const DeviceDictionary& dictionary,
                                      const DetectorConfig& config,
                                      const DeviceCandidates& candidates,
                                      const DeviceDetections& cropped,
                                      const DeviceDetections& output,
                                      const VideoReacquisitionBuffers& buffers, cudaStream_t stream,
                                      bool& accepted) {
    accepted = false;
    Status status = check_cuda(cudaMemsetAsync(buffers.invalid, 0, sizeof(int), stream),
                               "cudaMemsetAsync", "video.crop_candidates", -1, stream);
    if (status != Status::kOk)
        return status;
    const int blocks = (candidates.capacity_ + kThreads - 1) / kThreads;
    check_crop_candidates<<<blocks, kThreads, 0, stream>>>(candidates, search, buffers.invalid);
    status = check_kernel_launch("video.crop_candidates", -1, false, stream);
    if (status != Status::kOk)
        return status;
    const auto source = image_view(image);
    const auto params = reacquisition_parameters(config);
    if (search.shift.reliable) {
        const int guide_blocks = (buffers.capacity + kThreads - 1) / kThreads;
        verify_shifted_guides<<<guide_blocks, kThreads, 0, stream>>>(
                source, dictionary, params, search.shift, search.source_margin, buffers);
        status = check_kernel_launch("video.verify_shifted_guides", -1, false, stream);
        if (status != Status::kOk)
            return status;
    }
    merge_crop<<<1, 1, 0, stream>>>(source, dictionary, params, search, cropped, output, buffers);
    status = check_kernel_launch("video.merge_crop", -1, false, stream);
    if (status != Status::kOk)
        return status;
    status = this->state_->read_status(buffers.invalid, stream);
    if (status != Status::kOk || *this->state_->host_status)
        return status;
    auto& reference = this->state_->reference;
    const auto result = search.shift.reliable
                                ? reference.remember(source, stream)
                                : reference.remember_region(source, search.crop, stream);
    status = check_cuda(result, "FrameChange::remember", "video.stationary_reference", -1, stream);
    accepted = status == Status::kOk;
    return status;
}

Status publish_stationary_detections(const DeviceDetections& output,
                                     const VideoReacquisitionBuffers& buffers, bool exact,
                                     cudaStream_t stream) {
    const int blocks = (buffers.capacity + kThreads - 1) / kThreads;
    publish_stationary<<<blocks, kThreads, 0, stream>>>(output, buffers, exact);
    return check_kernel_launch("video.publish_stationary", -1, false, stream);
}

}  // namespace aruco3cuda::detail
