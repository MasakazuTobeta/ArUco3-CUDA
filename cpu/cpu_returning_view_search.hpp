// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_detector.hpp"
#include "cpu_returning_view_options.hpp"

namespace aruco3cuda::cpu::detail {
/// Decode current pixels after the caller establishes a recurring camera sequence.
/// Ownership: The instance owns its workspace and borrows call arguments.
/// Synchronization: Synchronous, one stream per instance (applies to all public member functions).
/// Example input: A recognized 720p view. Example output: Current IDs and native corners.
class CpuReturningViewSearch {
public:
    explicit CpuReturningViewSearch(const CpuReturningViewSearchOptions& options = {});
    ~CpuReturningViewSearch();
    void reset() noexcept;
    bool supports(const cv::Mat& image) const noexcept;
    /// Replace result only on success. A decline requests ordinary acquisition.
    /// A valid slot and matching generation can localize changes using its prior guide.
    /// The caller changes generation on slot reuse. Passing -1 disables reference use.
    bool detect(const cv::Mat& image, bool first_view, CpuResult& result, int slot = -1,
                std::uint64_t generation = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aruco3cuda::cpu::detail
