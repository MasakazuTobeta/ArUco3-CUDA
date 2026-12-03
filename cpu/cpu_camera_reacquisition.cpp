// SPDX-License-Identifier: Apache-2.0
#include "cpu_camera_reacquisition.hpp"

#include "cpu_tag36h11_video.hpp"
#include "grid_alignment.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace aruco3cuda::cpu::detail {
namespace {
namespace family = apriltag_small_cpu::detail;
constexpr int kCellsPerSide = 4;
constexpr int kSampleSide = 4;
constexpr int kSignatureUnits = kCellsPerSide * kCellsPerSide * kSampleSide * kSampleSide;
constexpr int kClippedCellDifference = 16 * kSampleSide * kSampleSide;
constexpr int kMinimumFrameSidePx = 160;
}  // namespace

bool valid_camera_reacquisition(const CpuCameraReacquisitionOptions& options) {
    return options.minimum_frame_pixels_ > 0 &&
           options.minimum_frame_pixels_ <= options.maximum_frame_pixels_ &&
           options.maximum_frame_pixels_ <=
                   static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
           options.maximum_current_detections_ > 0 && options.minimum_marker_side_px_ >= 8 &&
           options.minimum_marker_side_px_ <= options.maximum_marker_side_px_ &&
           options.maximum_marker_side_px_ <= 4096 && options.maximum_lag_frames_ >= 2 &&
           options.maximum_lag_frames_ <= CpuCameraReacquisitionOptions::kMaximumLagFrames &&
           options.maximum_view_difference_levels_ >= 1 &&
           options.maximum_view_difference_levels_ < options.minimum_view_change_levels_ &&
           options.minimum_view_change_levels_ <= 16 && options.minimum_edge_contrast_ > 0 &&
           options.minimum_edge_contrast_ <= 255 && options.minimum_supported_edges_ >= 1 &&
           options.minimum_supported_edges_ <= 4 && options.minimum_seed_ring_matches_ >= 1 &&
           options.minimum_seed_ring_matches_ <= 32 && options.minimum_payload_ring_matches_ >= 1 &&
           options.minimum_payload_ring_matches_ <= 32 && options.minimum_seed_contrast_ > 0 &&
           options.minimum_seed_contrast_ <= 255 && options.minimum_payload_contrast_ > 0 &&
           options.minimum_payload_contrast_ <= 255 && options.probe_shift_sides_ > 0 &&
           options.probe_shift_sides_ <= .5F && options.crop_margin_sides_ > 0 &&
           options.crop_margin_sides_ <= 1 && options.maximum_crop_pixels_ > 0 &&
           options.maximum_crop_pixels_ <= 2400000;
}

CpuCameraReacquisition::CpuCameraReacquisition(const CpuCameraReacquisitionOptions& options)
    : options_(options) {}

CpuCameraReacquisition::~CpuCameraReacquisition() = default;

void CpuCameraReacquisition::reset() noexcept {
    this->timestamp_ = 1;
    this->image_size_ = {};
    for (auto& frame : this->history_) {
        frame.timestamp_ = 0;
        frame.size_ = 0;
    }
}

CameraViewSignature sample_camera_view(const cv::Mat& gray) {
    CameraViewSignature signature;
    std::size_t i = 0;
    for (int sy = 1; sy <= kCellsPerSide; ++sy) {
        const int top = gray.rows * sy / (kCellsPerSide + 1);
        for (int sx = 1; sx <= kCellsPerSide; ++sx) {
            const int left = gray.cols * sx / (kCellsPerSide + 1);
            unsigned sum = 0;
            for (int y = 0; y < kSampleSide; ++y) {
                const auto* row = gray.ptr<std::uint8_t>(top + y) + left;
                sum += row[0] + row[1] + row[2] + row[3];
            }
            signature[i++] = static_cast<std::uint16_t>(sum);
        }
    }
    return signature;
}

int camera_view_difference(const CameraViewSignature& first, const CameraViewSignature& second) {
    int difference = 0;
    for (std::size_t i = 0; i < first.size(); ++i)
        difference += std::min(kClippedCellDifference, std::abs(int(first[i]) - int(second[i])));
    return difference;
}

bool CpuCameraReacquisition::covered(const CpuResult& current, const Pose& pose) {
    const auto& q = pose.observation_.corners_;
    const auto center = (q[0] + q[2]) * .5F;
    const float radius = .4F * pose.side_;
    for (const auto& other : current.corners_) {
        const auto delta = (other[0] + other[2]) * .5F - center;
        if (delta.dot(delta) <= radius * radius)
            return true;
    }
    return false;
}

std::optional<CpuCameraReacquisition::Observation> CpuCameraReacquisition::find(
        const cv::Mat& gray, const CpuResult& current, const CameraViewSignature* sampled_view) {
    const auto& options = this->options_;
    if (gray.dims != 2 || gray.type() != CV_8UC1 || gray.rows < kMinimumFrameSidePx ||
        gray.cols < kMinimumFrameSidePx || gray.total() < options.minimum_frame_pixels_ ||
        gray.total() > options.maximum_frame_pixels_) {
        if (!this->image_size_.empty())
            this->reset();
        return std::nullopt;
    }
    if (gray.size() != this->image_size_) {
        this->reset();
        this->image_size_ = gray.size();
    }
    auto& save = this->history_[this->timestamp_ % this->history_.size()];
    save.timestamp_ = this->timestamp_;
    save.size_ = 0;
    if (current.ids_.size() <= options.maximum_current_detections_) {
        const float minimum = static_cast<float>(options.minimum_marker_side_px_);
        const float maximum = static_cast<float>(options.maximum_marker_side_px_);
        for (std::size_t i = 0; i < current.ids_.size() && save.size_ < save.poses_.size(); ++i) {
            const auto& corners = current.corners_[i];
            const auto edge = corners[1] - corners[0];
            const float squared = edge.dot(edge);
            if (squared >= minimum * minimum && squared <= maximum * maximum) {
                auto& pose = save.poses_[save.size_++];
                pose.observation_.id_ = current.ids_[i];
                pose.side_ = std::sqrt(squared);
                std::copy_n(corners.begin(), 4, pose.observation_.corners_.begin());
            }
        }
    }
    const auto preceding = [&](std::uint64_t age) -> const PriorFrame& {
        return this->history_[(this->timestamp_ - age) % this->history_.size()];
    };
    bool active = save.size_ != 0;
    for (unsigned age = 1; age <= options.maximum_lag_frames_ && age < this->timestamp_ && !active;
         ++age) {
        const auto& prior = preceding(age);
        active = prior.timestamp_ == this->timestamp_ - age && prior.size_ != 0;
    }
    if (!active) {
        save.timestamp_ = 0;
        ++this->timestamp_;
        return std::nullopt;
    }

    save.samples_ = sampled_view ? *sampled_view : sample_camera_view(gray);
    const auto& previous = preceding(1);
    const bool view_change = previous.timestamp_ == this->timestamp_ - 1 &&
                             camera_view_difference(previous.samples_, save.samples_) >=
                                     options.minimum_view_change_levels_ * kSignatureUnits;
    const Pose* candidate = nullptr;
    int best_difference = options.maximum_view_difference_levels_ * kSignatureUnits;
    if (view_change) {
        for (unsigned age = 2; age <= options.maximum_lag_frames_ && age < this->timestamp_;
             ++age) {
            const auto& prior = preceding(age);
            if (prior.timestamp_ != this->timestamp_ - age || prior.size_ == 0)
                continue;
            const int difference = camera_view_difference(prior.samples_, save.samples_);
            if (difference >= best_difference)
                continue;
            for (std::size_t i = 0; i < prior.size_; ++i) {
                if (!covered(current, prior.poses_[i])) {
                    candidate = &prior.poses_[i];
                    best_difference = difference;
                    break;
                }
            }
        }
    }
    // Store only ordinary observations. A recovered pose cannot prolong its own lifetime.
    ++this->timestamp_;
    if (!candidate)
        return std::nullopt;
    auto observation = this->refit(gray, *candidate, current);
    if (observation) {
        if (auto polished = this->polish(gray, *candidate, current))
            return polished;
    }
    return observation;
}

bool CpuCameraReacquisition::verify(const cv::Mat& gray, const Observation& value) const {
    return family::verify_payload(gray, value.corners_, value.id_,
                                  this->options_.minimum_payload_ring_matches_,
                                  this->options_.minimum_payload_contrast_, 0)
            .has_value();
}

std::optional<CpuCameraReacquisition::Observation> CpuCameraReacquisition::refit(
        const cv::Mat& gray, const Pose& prior, const CpuResult& current) const {
    const auto& options = this->options_;
    const auto& old = prior.observation_;
    const auto& original = old.corners_;
    const auto center = (original[0] + original[1] + original[2] + original[3]) * .25F;
    const auto sample = [&](cv::Point2f point) {
        const int x = cvRound(point.x), y = cvRound(point.y);
        return x < 0 || x >= gray.cols || y < 0 || y >= gray.rows
                       ? -1
                       : int(gray.ptr<std::uint8_t>(y)[x]);
    };
    int supported = 0;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto edge = (original[i] + original[(i + 1) % original.size()]) * .5F;
        const auto normal = edge - center;
        const int outside = sample(edge + .28F * normal);
        const int near = sample(edge - .10F * normal);
        const int far = sample(edge - .22F * normal);
        supported += near >= 0 && far >= 0 &&
                     outside - std::min(near, far) >= options.minimum_edge_contrast_;
    }
    if (supported < options.minimum_supported_edges_)
        return std::nullopt;

    constexpr std::array<std::pair<int, int>, 9> kOffsets{
            {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {-1, 0}, {0, -1}, {-1, -1}, {-1, 1}, {1, -1}}};
    const float step = prior.side_ * options.probe_shift_sides_;
    for (const auto& offset : kOffsets) {
        auto quad = original;
        for (auto& point : quad)
            point += step * cv::Point2f(offset.first, offset.second);
        family::Projection projection;
        family::Plane dark, light;
        if (!family::sample_border_planes(gray, quad, .0625F, options.minimum_seed_ring_matches_,
                                          options.minimum_seed_contrast_, projection, dark, light))
            continue;
        apriltag_small_cpu::Detection fitted{old.id_, quad, 0};
        if (family::align_decoded_grid(gray, fitted) &&
            this->verify(gray, Observation{old.id_, fitted.corners_px_})) {
            quad = fitted.corners_px_;
        } else if (!(family::propose_diffuse_grid(gray, old.id_, options.minimum_payload_contrast_,
                                                  quad) &&
                     this->verify(gray, Observation{old.id_, quad}))) {
            continue;
        }
        const Pose recovered{{old.id_, quad}, prior.side_};
        if (!covered(current, recovered))
            return recovered.observation_;
    }
    return std::nullopt;
}

std::optional<CpuCameraReacquisition::Observation> CpuCameraReacquisition::polish(
        const cv::Mat& gray, const Pose& prior, const CpuResult& current) {
    const auto& old = prior.observation_;
    const float padding = prior.side_ * this->options_.crop_margin_sides_;
    float left = old.corners_[0].x, right = left, top = old.corners_[0].y, bottom = top;
    for (const auto& point : old.corners_) {
        left = std::min(left, point.x);
        right = std::max(right, point.x);
        top = std::min(top, point.y);
        bottom = std::max(bottom, point.y);
    }
    const cv::Rect crop =
            cv::Rect(cv::Point(cvFloor(left - padding), cvFloor(top - padding)),
                     cv::Point(cvCeil(right + padding) + 1, cvCeil(bottom + padding) + 1)) &
            cv::Rect({}, gray.size());
    if (crop.empty() || crop.area() > this->options_.maximum_crop_pixels_)
        return std::nullopt;
    if (!this->crop_detector_) {
        CpuTag36h11VideoOptions options;
        options.camera_reacquisition_.reset();
        auto detector = std::make_unique<CpuTag36h11VideoDetector>();
        if (detector->initialize(options) != Status::kOk)
            return std::nullopt;
        this->crop_detector_ = std::move(detector);
    }
    this->crop_detector_->reset();
    CpuVideoResult result;
    if (this->crop_detector_->detect(gray(crop), &result) != Status::kOk)
        return std::nullopt;
    for (std::size_t i = 0; i < result.detections_.ids_.size(); ++i) {
        if (result.detections_.ids_[i] != old.id_)
            continue;
        Observation observation{old.id_, {}};
        auto& corners = observation.corners_;
        for (std::size_t j = 0; j < corners.size(); ++j)
            corners[j] = result.detections_.corners_[i][j] + cv::Point2f(crop.tl());
        const auto displacement =
                (corners[0] + corners[2] - old.corners_[0] - old.corners_[2]) * .5F;
        if (displacement.dot(displacement) <= padding * padding &&
            this->verify(gray, observation) && !covered(current, Pose{observation, prior.side_}))
            return observation;
    }
    return std::nullopt;
}

}  // namespace aruco3cuda::cpu::detail
