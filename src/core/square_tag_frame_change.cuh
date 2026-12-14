// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstring>

#include "square_tag_changed_region.hpp"
#include "square_tag_translation.cuh"

namespace aruco3cuda::square_tag {
namespace frame_change {

__device__ inline bool pixels_differ(const std::uint8_t* current, const std::uint8_t* previous,
                                     int count, int maximum_delta) {
    const auto alignment =
            reinterpret_cast<std::uintptr_t>(current) | reinterpret_cast<std::uintptr_t>(previous);
    if (count == 4 && (alignment & 3U) == 0) {
        const auto now = *reinterpret_cast<const unsigned*>(current);
        const auto before = *reinterpret_cast<const unsigned*>(previous);
        const unsigned limits = static_cast<unsigned>(maximum_delta) * 0x01010101U;
        return __vcmpgtu4(__vabsdiffu4(now, before), limits) != 0;
    }
    for (int i = 0; i < count; ++i) {
        if (abs(int(current[i]) - int(previous[i])) > maximum_delta)
            return true;
    }
    return false;
}

// Each warp reads contiguous words. Both tails and unaligned rows use
// visible byte loads. Pixels newly exposed by the shift need discovery.
template <bool kTranslated = false>
__device__ inline bool changed_word(DeviceGrayImage image, const std::uint8_t* reference,
                                    std::size_t reference_pitch, int maximum_delta, int x, int y,
                                    FrameTranslation shift = {}) {
    if (y >= image.height || x >= image.width)
        return false;
    const int count = min(4, image.width - x);
    int ref_x = x;
    int ref_y = y;
    if constexpr (kTranslated) {
        ref_x -= shift.x;
        ref_y -= shift.y;
        if (ref_x < 0 || ref_x + count > image.width || ref_y < 0 || ref_y >= image.height)
            return true;
    }
    const auto* current = image.data + static_cast<std::size_t>(y) * image.pitch + x;
    const auto* previous = reference + static_cast<std::size_t>(ref_y) * reference_pitch + ref_x;
    return pixels_differ(current, previous, count, maximum_delta);
}

static __global__ void compare_reference(DeviceGrayImage image, const std::uint8_t* reference,
                                         std::size_t pitch, int maximum_delta, int* changed) {
    const int x = 4 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const bool differs = changed_word(image, reference, pitch, maximum_delta, x, y);
    if (__syncthreads_or(differs) && threadIdx.x == 0 && threadIdx.y == 0)
        atomicExch(changed, 1);
}

constexpr int kTileSide = 32;
constexpr int kTileThreads = 128;

// One block scans a tile and writes its byte, including unchanged tiles.
template <bool kTranslated>
static __global__ void compare_region(DeviceGrayImage image, const std::uint8_t* reference,
                                      std::size_t pitch, int maximum_delta, std::uint8_t* tiles,
                                      FrameTranslation shift) {
    constexpr int kWords = kTileSide / 4;
    const int left = static_cast<int>(blockIdx.x) * kTileSide;
    const int top = static_cast<int>(blockIdx.y) * kTileSide;
    bool differs = false;
    for (int i = static_cast<int>(threadIdx.x); i < kWords * kTileSide; i += kTileThreads)
        differs |= changed_word<kTranslated>(image, reference, pitch, maximum_delta,
                                             left + 4 * (i % kWords), top + i / kWords, shift);
    const bool tile_changed = __syncthreads_or(differs);
    if (threadIdx.x == 0)
        tiles[blockIdx.y * gridDim.x + blockIdx.x] = tile_changed;
}

}  // namespace frame_change

// The owner orders operations on its detector stream and drains that stream
// before resizing or releasing storage. Probe is readable after synchronization.
class FrameChange {
public:
    FrameChange() = default;
    FrameChange(const FrameChange&) = delete;
    FrameChange& operator=(const FrameChange&) = delete;

    ~FrameChange() {
        if (this->reference_)
            static_cast<void>(cudaFree(this->reference_));
        if (this->device_changed_)
            static_cast<void>(cudaFree(this->device_changed_));
        if (this->host_changed_)
            static_cast<void>(cudaFreeHost(this->host_changed_));
        if (this->device_tiles_)
            static_cast<void>(cudaFree(this->device_tiles_));
        if (this->host_tiles_)
            static_cast<void>(cudaFreeHost(this->host_tiles_));
        if (this->device_scores_)
            static_cast<void>(cudaFree(this->device_scores_));
        if (this->device_translation_)
            static_cast<void>(cudaFree(this->device_translation_));
        if (this->host_translation_)
            static_cast<void>(cudaFreeHost(this->host_translation_));
    }

    cudaError_t reserve(int width, int height) {
        const auto pitch = (static_cast<std::size_t>(width) + 127U) & ~std::size_t{127};
        const auto bytes = pitch * static_cast<std::size_t>(height);
        if (width == this->width_ && height == this->height_ && this->reference_)
            return cudaSuccess;
        this->reset();
        if (!this->device_changed_) {
            const auto error = cudaMalloc(&this->device_changed_, sizeof(int));
            if (error != cudaSuccess)
                return error;
        }
        if (!this->host_changed_) {
            const auto error = cudaMallocHost(&this->host_changed_, sizeof(int));
            if (error != cudaSuccess)
                return error;
        }
        if (bytes > this->bytes_) {
            std::uint8_t* larger = nullptr;
            const auto error = cudaMalloc(&larger, bytes);
            if (error != cudaSuccess)
                return error;
            if (this->reference_) {
                const auto released = cudaFree(this->reference_);
                if (released != cudaSuccess) {
                    static_cast<void>(cudaFree(larger));
                    return released;
                }
            }
            this->reference_ = larger;
            this->bytes_ = bytes;
        }
        this->width_ = width;
        this->height_ = height;
        this->pitch_ = pitch;
        return cudaSuccess;
    }

    cudaError_t probe(DeviceGrayImage image, int maximum_delta, cudaStream_t stream) {
        if (!this->ready() || !this->matches(image))
            return cudaErrorInvalidValue;
        this->regional_probe_ = false;
        auto error = cudaMemsetAsync(this->device_changed_, 0, sizeof(int), stream);
        if (error != cudaSuccess)
            return error;
        constexpr unsigned kColumns = 512;
        constexpr unsigned kRows = 4;
        const dim3 block(kColumns / 4, kRows);
        const dim3 grid((image.width + kColumns - 1) / kColumns,
                        (image.height + kRows - 1) / kRows);
        frame_change::compare_reference<<<grid, block, 0, stream>>>(
                image, this->reference_, this->pitch_, maximum_delta, this->device_changed_);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        return cudaMemcpyAsync(this->host_changed_, this->device_changed_, sizeof(int),
                               cudaMemcpyDeviceToHost, stream);
    }

    cudaError_t probe_region(DeviceGrayImage image, int maximum_delta, cudaStream_t stream,
                             FrameTranslation shift = {}) {
        if (!this->ready() || !this->matches(image))
            return cudaErrorInvalidValue;
        const auto bytes = this->tile_count();
        auto error = this->reserve_tiles(bytes);
        if (error != cudaSuccess)
            return error;
        constexpr unsigned kSide = frame_change::kTileSide;
        const dim3 grid((image.width + kSide - 1) / kSide, (image.height + kSide - 1) / kSide);
        if (shift.reliable && (shift.x || shift.y)) {
            frame_change::compare_region<true><<<grid, frame_change::kTileThreads, 0, stream>>>(
                    image, this->reference_, this->pitch_, maximum_delta, this->device_tiles_,
                    shift);
        } else {
            frame_change::compare_region<false><<<grid, frame_change::kTileThreads, 0, stream>>>(
                    image, this->reference_, this->pitch_, maximum_delta, this->device_tiles_,
                    shift);
        }
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        this->regional_probe_ = true;
        return cudaMemcpyAsync(this->host_tiles_, this->device_tiles_, bytes,
                               cudaMemcpyDeviceToHost, stream);
    }

    cudaError_t estimate_translation(DeviceGrayImage image, int radius,
                                     VideoMotionConfidence confidence, cudaStream_t stream) {
        using namespace frame_translation;
        this->translation_ready_ = false;
        if (!this->ready() || !this->matches(image) || radius < 1 || radius > kMaximumRadius)
            return cudaErrorInvalidValue;
        if (image.width - 2 * radius < kColumns || image.height - 2 * radius < kRows)
            return cudaSuccess;
        auto error = this->reserve_translation();
        if (error != cudaSuccess)
            return error;
        const int side = 2 * radius + 1;
        const DeviceGrayImage reference{this->reference_, this->pitch_, this->width_,
                                        this->height_};
        score_translations<<<side * side, kThreads, 0, stream>>>(image, reference, radius,
                                                                 this->device_scores_);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        select_translation<<<1, kThreads, 0, stream>>>(this->device_scores_, radius, confidence,
                                                       this->device_translation_);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        error = cudaMemcpyAsync(this->host_translation_, this->device_translation_,
                                sizeof(FrameTranslation), cudaMemcpyDeviceToHost, stream);
        this->translation_ready_ = error == cudaSuccess;
        return error;
    }

    FrameTranslation translation() const {
        return this->translation_ready_ ? *this->host_translation_ : FrameTranslation{};
    }

    cudaError_t remember(DeviceGrayImage image, cudaStream_t stream) {
        return this->remember_region(image, {0, 0, image.width, image.height}, stream);
    }

    cudaError_t remember_region(DeviceGrayImage image, ChangedRegion region, cudaStream_t stream) {
        if (!this->matches(image) || region.empty() || region.left < 0 || region.top < 0 ||
            region.right > image.width || region.bottom > image.height)
            return cudaErrorInvalidValue;
        auto* destination = this->reference_ + static_cast<std::size_t>(region.top) * this->pitch_ +
                            region.left;
        const auto* source =
                image.data + static_cast<std::size_t>(region.top) * image.pitch + region.left;
        const auto error =
                cudaMemcpy2DAsync(destination, this->pitch_, source, image.pitch, region.width(),
                                  region.height(), cudaMemcpyDeviceToDevice, stream);
        this->ready_ = error == cudaSuccess;
        return error;
    }

    bool changed() const {
        return this->regional_probe_
                       ? std::memchr(this->host_tiles_, 1, this->tile_count()) != nullptr
                       : *this->host_changed_ != 0;
    }

    ChangedRegion region() const {
        ChangedRegion total;
        if (!this->regional_probe_)
            return total;
        constexpr int kSide = frame_change::kTileSide;
        const int columns = (this->width_ + kSide - 1) / kSide;
        const std::size_t count = this->tile_count();
        for (std::size_t i = 0; i < count; ++i) {
            if (!this->host_tiles_[i])
                continue;
            const int left = static_cast<int>(i % columns) * kSide;
            const int top = static_cast<int>(i / columns) * kSide;
            total = enclosing_region(total, {left, top, std::min(this->width_, left + kSide),
                                             std::min(this->height_, top + kSide)});
        }
        return total;
    }

    std::vector<ChangedRegion> regions(int padding, double max_area_fraction, int alignment = 1,
                                       std::vector<ChangedRegion>* changed_bounds = nullptr,
                                       std::size_t maximum_regions = 8) const {
        if (!this->regional_probe_) {
            if (changed_bounds)
                changed_bounds->clear();
            return {};
        }
        return changed_tile_regions(this->host_tiles_, frame_change::kTileSide, this->width_,
                                    this->height_, padding, max_area_fraction, alignment,
                                    changed_bounds, maximum_regions);
    }

    bool ready() const { return this->ready_; }
    void reset() { this->ready_ = false; }

private:
    std::size_t tile_count() const {
        constexpr int kSide = frame_change::kTileSide;
        return static_cast<std::size_t>((this->width_ + kSide - 1) / kSide) *
               ((this->height_ + kSide - 1) / kSide);
    }

    cudaError_t reserve_tiles(std::size_t bytes) {
        if (this->tile_bytes_ >= bytes)
            return cudaSuccess;
        std::uint8_t* host = nullptr;
        auto error = cudaMallocHost(&host, bytes);
        if (error != cudaSuccess)
            return error;
        std::uint8_t* device = nullptr;
        error = cudaMalloc(&device, bytes);
        if (error != cudaSuccess) {
            static_cast<void>(cudaFreeHost(host));
            return error;
        }
        if (this->device_tiles_)
            static_cast<void>(cudaFree(this->device_tiles_));
        if (this->host_tiles_)
            static_cast<void>(cudaFreeHost(this->host_tiles_));
        this->host_tiles_ = host;
        this->device_tiles_ = device;
        this->tile_bytes_ = bytes;
        return cudaSuccess;
    }

    cudaError_t reserve_translation() {
        if (!this->device_scores_) {
            constexpr auto width = frame_translation::kCandidateWidth;
            const auto error = cudaMalloc(&this->device_scores_, width * width * sizeof(int));
            if (error != cudaSuccess)
                return error;
        }
        if (!this->device_translation_) {
            const auto error = cudaMalloc(&this->device_translation_, sizeof(FrameTranslation));
            if (error != cudaSuccess)
                return error;
        }
        if (!this->host_translation_)
            return cudaMallocHost(&this->host_translation_, sizeof(FrameTranslation));
        return cudaSuccess;
    }

    bool matches(DeviceGrayImage image) const {
        return this->reference_ && image.width == this->width_ && image.height == this->height_;
    }

    std::uint8_t* reference_ = nullptr;
    int* device_changed_ = nullptr;
    int* host_changed_ = nullptr;
    std::uint8_t* device_tiles_ = nullptr;
    std::uint8_t* host_tiles_ = nullptr;
    std::size_t tile_bytes_ = 0;
    std::size_t bytes_ = 0;
    std::size_t pitch_ = 0;
    int width_ = 0;
    int height_ = 0;
    bool ready_ = false;
    bool regional_probe_ = false;
    int* device_scores_ = nullptr;
    FrameTranslation* device_translation_ = nullptr;
    FrameTranslation* host_translation_ = nullptr;
    bool translation_ready_ = false;
};

}  // namespace aruco3cuda::square_tag
