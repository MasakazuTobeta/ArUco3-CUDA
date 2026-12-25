// SPDX-License-Identifier: Apache-2.0
#include "cpu_prepared_threshold.hpp"
#include <algorithm>
#include "cpu_detector.hpp"
namespace aruco3cuda::cpu::detail {
namespace {
bool compatible_routes(const CpuOptions& options) {
    return options.prepared_threshold_masks_ && options.multiwindow_threshold_ &&
           options.filtered_contours_ && !options.simple_contours_ &&
           !options.component_prefilter_ && !options.compact_component_prefilter_ &&
           !options.component_candidates_;
}
bool compatible_geometry(const CpuOptions& options, const DetectorConfig& config) {
    return !config.use_aruco3_detection_ && !options.decode_at_source_resolution_ &&
           options.candidate_box_stride_px_ == 0 && !options.search_frame_edges_ &&
           options.local_component_min_transitions_ == 0 && !options.exposure_bracket_ &&
           !options.coarse_components_;
}
bool same_center(const cv::Mat& first, const cv::Mat& second) {
    return first.data == second.data && first.datastart == second.datastart &&
           first.size() == second.size() && first.type() == second.type() &&
           first.step[0] == second.step[0];
}
bool shares_allocation(const cv::Mat& first, const cv::Mat& second) {
    return first.datastart != nullptr && first.datastart == second.datastart;
}
class ProducerRollback {
public:
    explicit ProducerRollback(PreparedThresholdWorkspace& workspace) : workspace_(workspace) {}
    ~ProducerRollback() {
        if (!this->complete_)
            this->workspace_.invalidate();
    }
    void complete() noexcept { this->complete_ = true; }

private:
    PreparedThresholdWorkspace& workspace_;
    bool complete_ = false;
};
}  // namespace
PreparedContourWorkspace::PreparedContourWorkspace(PreparedContourWorkspace&& other) noexcept
    : workspace_(std::move(other.workspace_)) {
    this->invalidate();
    other.invalidate();
}
PreparedContourWorkspace& PreparedContourWorkspace::operator=(
        PreparedContourWorkspace&& other) noexcept {
    if (this != &other) {
        this->invalidate();
        other.invalidate();
        this->workspace_ = std::move(other.workspace_);
        this->invalidate();
    }
    return *this;
}
PreparedMaskWrite PreparedContourWorkspace::prepare_mask(cv::Size size) {
    this->invalidate();
    return this->workspace_.prepare_mask(size);
}
void PreparedContourWorkspace::publish_mask(const PreparedMaskWrite& write) {
    this->published_.reset();
    this->workspace_.publish_mask(write.pixels_, write.token_);
    this->published_ = write.token_;
}
void PreparedContourWorkspace::invalidate() noexcept {
    this->published_.reset();
    this->workspace_.invalidate_prepared();
}
bool PreparedContourWorkspace::overlaps_owned(const cv::Mat& image) const {
    return this->workspace_.overlaps_owned(image);
}
cv::Mat PreparedContourWorkspace::detach_borrowed(const cv::Mat& image) {
    this->published_.reset();
    return this->workspace_.detach_borrowed(image);
}
void PreparedContourWorkspace::append(const cv::Mat& binary, const DetectorConfig& config,
                                      std::vector<std::vector<cv::Point2f>>& candidates,
                                      std::vector<std::vector<cv::Point>>& contours,
                                      double fraction) {
    if (!this->published_) {
        this->workspace_.append(binary, config, candidates, contours, fraction);
        return;
    }
    const PreparedMaskToken token = *this->published_;
    this->published_.reset();
    this->workspace_.append_prepared(binary, token, config, candidates, contours, fraction);
}
PreparedThresholdWorkspace::PreparedThresholdWorkspace(PreparedContourWorkspaces* windows,
                                                       const CpuOptions* options,
                                                       const DetectorConfig* config,
                                                       std::vector<cv::Mat>* outputs)
    : windows_(windows), options_(options), config_(config), outputs_(outputs) {
    CV_Assert(windows != nullptr && options != nullptr && config != nullptr && outputs != nullptr);
}
PreparedThresholdWorkspace::~PreparedThresholdWorkspace() {
    this->invalidate();
}
void PreparedThresholdWorkspace::detach_aliases() noexcept {
    for (cv::Mat& output : *this->outputs_) {
        const auto aliases = [&](const PreparedMaskWrite& write) {
            return shares_allocation(output, write.pixels_);
        };
        if (std::any_of(this->writes_.begin(), this->writes_.end(), aliases))
            output.release();
    }
    this->writes_.clear();
}
void PreparedThresholdWorkspace::invalidate_windows() noexcept {
    for (PreparedContourWorkspace& window : *this->windows_)
        window.invalidate();
}
void PreparedThresholdWorkspace::invalidate() noexcept {
    this->invalidate_windows();
    this->detach_aliases();
    this->input_owners_.clear();
}
void PreparedThresholdWorkspace::preserve_input(const cv::Mat& gray) {
    this->input_owners_.reserve(this->windows_->size());
    for (PreparedContourWorkspace& window : *this->windows_) {
        cv::Mat owner = window.detach_borrowed(gray);
        if (!owner.empty())
            this->input_owners_.push_back(std::move(owner));
    }
}
bool PreparedThresholdWorkspace::eligible(const cv::Mat& gray, std::size_t count) const {
    if (!compatible_routes(*this->options_) ||
        !compatible_geometry(*this->options_, *this->config_))
        return false;
    if (this->windows_->size() != count)
        return false;
    const auto overlaps = [&](const PreparedContourWorkspace& window) {
        return window.overlaps_owned(gray);
    };
    return !std::any_of(this->windows_->begin(), this->windows_->end(), overlaps);
}
void PreparedThresholdWorkspace::bind(cv::Size size) {
    this->outputs_->resize(this->windows_->size());
    this->writes_.reserve(this->windows_->size());
    for (std::size_t index = 0; index < this->windows_->size(); ++index) {
        this->writes_.push_back((*this->windows_)[index].prepare_mask(size));
        (*this->outputs_)[index] = this->writes_.back().pixels_;
    }
}
bool PreparedThresholdWorkspace::centers_retained() const {
    if (this->outputs_->size() != this->writes_.size())
        return false;
    for (std::size_t index = 0; index < this->writes_.size(); ++index)
        if (!same_center((*this->outputs_)[index], this->writes_[index].pixels_))
            return false;
    return true;
}
void PreparedThresholdWorkspace::publish() {
    if (!this->centers_retained()) {
        this->invalidate_windows();
        return;
    }
    for (std::size_t index = 0; index < this->windows_->size(); ++index)
        (*this->windows_)[index].publish_mask(this->writes_[index]);
}
void PreparedThresholdWorkspace::apply(const cv::Mat& gray, const std::vector<int>& window_sizes,
                                       double constant, std::vector<cv::Mat>* outputs,
                                       int parallel_min_pixels, std::size_t max_prefix_bytes) {
    const cv::Mat source = gray;
    this->invalidate();
    CV_Assert(outputs == this->outputs_);
    this->preserve_input(source);
    if (!this->eligible(source, window_sizes.size())) {
        this->original_.apply(source, window_sizes, constant, outputs, parallel_min_pixels,
                              max_prefix_bytes);
        return;
    }
    ProducerRollback rollback(*this);
    this->bind(source.size());
    this->original_.apply(source, window_sizes, constant, outputs, parallel_min_pixels,
                          max_prefix_bytes);
    this->publish();
    rollback.complete();
}
PreparedMaskFrameGuard::PreparedMaskFrameGuard(PreparedThresholdWorkspace& workspace)
    : workspace_(workspace) {
    this->workspace_.invalidate();
}
PreparedMaskFrameGuard::~PreparedMaskFrameGuard() {
    this->workspace_.invalidate();
}
}  // namespace aruco3cuda::cpu::detail
