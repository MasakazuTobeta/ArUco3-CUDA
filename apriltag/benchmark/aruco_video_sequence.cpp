// SPDX-License-Identifier: Apache-2.0
#include <optional>
#include "cpu_tag36h11_video.hpp"
#include "host_sequence.hpp"

namespace {
using namespace aruco3cuda::cpu;
class ArucoVideoSequence {
public:
    ArucoVideoSequence(int stride, std::optional<Tag36h11Search> profile, bool budgeted,
                       bool returning) {
        if (stride != 0)
            throw std::invalid_argument("ArUco video uses the configured ArUco3 search scale");
        if (budgeted) {
            adaptive_.emplace();
            CpuTag36h11VideoOptions options;
            if (returning)
                options.returning_views_.emplace();
            if (adaptive_->initialize(options, &message_) != aruco3cuda::Status::kOk)
                throw std::runtime_error(message_);
        } else {
            const auto config = profile ? tag36h11_search_config(*profile) : Tag36h11SearchConfig{};
            if (detector_.initialize("DICT_APRILTAG_36h11", config.detector_, &message_,
                                     config.video_) != aruco3cuda::Status::kOk)
                throw std::runtime_error(message_);
        }
    }
    void reset() {
        if (adaptive_)
            adaptive_->reset();
        else
            detector_.reset();
    }
    void detect(const cv::Mat& frame) {
        const auto status = adaptive_ ? adaptive_->detect(frame, &result_, &message_)
                                      : detector_.detect(frame, &result_, &message_);
        if (status != aruco3cuda::Status::kOk)
            throw std::runtime_error(message_);
    }
    void write(std::size_t index) const {
        const auto& detections = this->result_.detections_;
        for (std::size_t i = 0; i < detections.ids_.size(); ++i)
            apriltag_benchmark::write_tag(index, detections.ids_[i], detections.corners_[i]);
    }

private:
    std::optional<CpuTag36h11VideoDetector> adaptive_;
    CpuVideoDetector detector_;
    aruco3cuda::cpu::CpuVideoResult result_;
    std::string message_;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        std::optional<Tag36h11Search> profile;
        const std::string_view option = argc > 1 ? argv[1] : "";
        const bool returning = option == "--returning-views";
        const bool budgeted = returning || option == "--budgeted";
        if (option == "--source-grid")
            profile = Tag36h11Search::kSourceGrid;
        else if (option == "--small-regions")
            profile = Tag36h11Search::kSmallRegions;
        else if (option == "--boundary-guide")
            profile = Tag36h11Search::kBoundaryGuide;
        else if (option == "--local-components")
            profile = Tag36h11Search::kLocalComponents;
        const int option_count = profile || budgeted ? 1 : 0;
        return apriltag_benchmark::run_with_prepare<ArucoVideoSequence>(
                argc - option_count, argv + option_count,
                [](ArucoVideoSequence& sequence) { sequence.reset(); }, false, profile, budgeted,
                returning);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
