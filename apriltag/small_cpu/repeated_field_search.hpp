// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/video_detector.hpp"
#include "dense_board_search.hpp"
#include "native_crop_reuse.hpp"
#include "oblique_print_search.hpp"
#include "print_reader.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

struct FieldObservations {
    std::vector<Detection> tags_;
    bool replaces_ordinary_ = false;
};

// Search aligned copies of a single printed word on the current source frame.
// Mixed IDs supplement ordinary discovery after native payload verification.
class RepeatedFieldSearch {
public:
    explicit RepeatedFieldSearch(const RepeatedFieldConfig& config = {});
    FieldObservations find(const cv::Mat& gray);
    void begin_frame(cv::Size size);
    void reset() noexcept;
    void recover_registered(const cv::Mat& gray, cv::Rect region,
                            const std::vector<Detection>& previous,
                            std::vector<Detection>& current);

private:
    void scout(const cv::Mat& gray);
    void recover_crops(const cv::Mat& gray, const cv::Mat& guide, cv::Point origin,
                       cv::Rect excluded, int primary, std::vector<Detection>& output);
    std::vector<Detection> verify_mixed(const cv::Mat& gray, int excluded_id = -1) const;
    bool crops_eligible(std::size_t pixels) const;
    bool occupied(const Quad& quad) const;
    void add(Quad quad, const Decode& word);
    void search_band(const cv::Mat& gray, cv::Rect band, const std::vector<float>& sides,
                     cv::Rect& bounds);
    RepeatedFieldConfig config_;
    cpu::CpuRepeatedPrintOptions options_;
    cpu::detail::RepeatedPrintRim rim_{this->options_};
    cpu::CpuExposureBracketOptions tiles_;
    cpu::detail::ExposureBracketCandidates proposals_;
    DenseBoardSearch dense_;
    ComponentCandidates finder_;
    ObliquePrintSearch neighbors_;
    NativeCropReuse crops_;
    cv::Mat guide_, local_guide_, active_;
    std::vector<std::uint64_t> bits_;
    std::vector<std::vector<cv::Point>> paths_;
    std::vector<std::vector<cv::Point2f>> quads_;
    std::vector<Detection> tags_;
};
}  // namespace aruco3cuda::apriltag_small_cpu::detail
