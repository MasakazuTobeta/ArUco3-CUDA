// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_contour_scan.hpp"
#include "cpu_current_guide_word_options.hpp"
#include "noisy_crop_filter.hpp"

#include "aruco3cuda/apriltag/small_cpu/read_noise_config.hpp"
#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

// The ordinary faint decoder and the noisy crop use the same current-source verification.
bool verify_faint_source(const cv::Mat& gray, const std::array<cv::Point2f, 4>& seed,
                         Detection& tag, int contrast, int radius, int expected_id = -1,
                         int preliminary_samples = 0);

// Refine the current filtered crop and commit only a verified word (26 ring matches,
// at most one corrected bit and no more corrections than the input detection).
bool fit_noisy_grid(const cv::Mat& filtered, const ReadNoiseConfig& noise, Detection& tag);

class NoisyInk {
public:
    // Reuse the ordinary profile's spatial grid and raw histogram information.
    static bool plausible(const cv::Mat& gray, const VideoConfig& settings,
                          const ReadNoiseConfig& noise, int row_step, int column_step, int count,
                          int rough, int raw_span);
    static void validate(const ReadNoiseConfig& noise);

    struct Proposals {
        std::vector<Detection> ordinary_;
        std::vector<Detection> outline_retries_;

        bool empty() const { return ordinary_.empty() && outline_retries_.empty(); }
    };

    // Supplemental proposals must verify the current filtered source crop.
    // If requested, return this frame's guide when every sample averages a full 4x4 block.
    // A supplied current guide must already describe the same input view.
    Proposals find(const cv::Mat& gray, const VideoConfig& settings, const ReadNoiseConfig& noise,
                   cv::Mat* area4 = nullptr, bool supplied_current = false);

    struct UnreadRim {
        cv::Rect bounds;
        std::array<cv::Point2f, 4> corners;
    };

    // Return native-coordinate rims that passed the guide check but failed source verification.
    Proposals find_with_rims(const cv::Mat& gray, const VideoConfig& settings,
                             const ReadNoiseConfig& noise, cv::Mat* area4, bool supplied_current,
                             std::vector<UnreadRim>* unread,
                             float maximum_native_edge_shift_px = 0.F, int preliminary_samples = 0,
                             const cpu::CpuCurrentGuideWordOptions* current_word = nullptr);

private:
    const cv::Mat& prepare_guide(const cv::Mat& gray, double reduction, cv::Mat* area4);
    void trace_guide(const cv::Mat& current, const VideoConfig& settings,
                     const ReadNoiseConfig& noise, std::vector<std::vector<cv::Point>>& contours);
    Proposals read_guide_contours(const cv::Mat& gray, const cv::Mat& current,
                                  const std::vector<std::vector<cv::Point>>& contours,
                                  const VideoConfig& settings, const ReadNoiseConfig& noise,
                                  float guide_step, int source_samples,
                                  const cpu::CpuCurrentGuideWordOptions* current_word,
                                  std::vector<UnreadRim>* unread,
                                  float maximum_native_edge_shift_px);

    aruco3cuda::cpu::detail::ContourScanner guide_contours_;
    cv::Mat guide_, mask_, median_, local_mean_, filtered_;
    NoisyCropFilter crop_filter_;
    std::vector<std::uint64_t> mask_words_, median_words_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
