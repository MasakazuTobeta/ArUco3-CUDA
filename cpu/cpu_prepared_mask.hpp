// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <opencv2/core.hpp>
namespace aruco3cuda::cpu::detail {
template <bool>
class BasicContourScanner;
/// One-shot producer capability; only its originating scanner can publish or consume it.
/// Ownership: owns no pixels. Synchronization: use on the scanner's calling thread.
/// Example input: prepare_mask(size). Example output: an opaque current-generation token.
class PreparedMaskToken {
public:
    PreparedMaskToken() = default;

private:
    template <bool>
    friend class BasicContourScanner;
    const void* owner_ = nullptr;
    std::uint64_t generation_ = 0;
};
/// Writable center and its capability. Write every pixel as 0/255 before publication.
/// Ownership: borrows the scanner allocation until invalidation/resize/destruction.
/// Synchronization: publish only after all producer workers have joined.
/// Example input: prepare_mask({640,480}). Example output: a strided center and token.
struct PreparedMaskWrite {
    cv::Mat pixels_;
    PreparedMaskToken token_;
};
}  // namespace aruco3cuda::cpu::detail
