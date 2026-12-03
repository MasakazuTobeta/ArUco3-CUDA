// SPDX-License-Identifier: Apache-2.0
#include "cpu_sparse_board_search.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include "cpu_periodic_field.hpp"
#include "grid_alignment.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace tag = apriltag_small_cpu::detail;
namespace {
tag::LargeBoardConfig proposal_scale(int step) {
    tag::LargeBoardConfig config;
    config.stride_px_ = step;
    config.minimum_side_samples_ = 4;
    config.minimum_area_samples_ = 12;
    return config;
}

bool decode_single_crop(const cv::Mat& gray, const cv::Mat& mask, int step,
                        std::vector<apriltag_small_cpu::Detection>& tags) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.size() != 1)
        return false;
    const auto bounds = cv::boundingRect(contours.front());
    if (std::min(bounds.width, bounds.height) < 5)
        return false;

    tag::CandidateQuad candidate;
    std::vector<cv::Point> polygon;
    if (!tag::sampled_quad(contours.front(), 3, .045F, polygon, candidate))
        return false;

    const float scale_x = static_cast<float>(gray.cols) / mask.cols;
    const float scale_y = static_cast<float>(gray.rows) / mask.rows;
    tag::Quad corners;
    for (int i = 0; i < 4; ++i)
        corners[i] = {candidate.corners_[i].x * scale_x, candidate.corners_[i].y * scale_y};
    // The contour follows the centers of the outermost occupied guide samples.
    const auto center = .25F * (corners[0] + corners[1] + corners[2] + corners[3]);
    for (auto& corner : corners) {
        const auto outward = corner - center;
        corner += outward * (.48F * step / std::max(3.F, static_cast<float>(cv::norm(outward))));
    }
    tag::try_fit_sharp_border(gray, corners);
    const auto decoded = tag::decode(gray, corners, 23, 9, 2);
    if (decoded.id < 0)
        return false;
    apriltag_small_cpu::Detection detection{decoded.id, {}, decoded.distance};
    for (int i = 0; i < 4; ++i)
        detection.corners_px_[i] = corners[(i + 4 - decoded.rotation) % 4];
    tags.push_back(detection);
    return true;
}

bool matches_uniform_noise(const cv::Mat& gray, int span, const CpuSparseBoardOptions& options,
                           cv::Mat& samples, cv::Mat& means) {
    if (options.minimum_noise_span_ == 0 || span < options.minimum_noise_span_ || gray.cols < 64 ||
        gray.rows < 64)
        return false;

    // A smooth gradient or coherent ink changes the patch means more than it changes
    // adjacent pixels. Reject these cases before preparing a full-frame guide.
    constexpr int rows = 11, cols = 19;
    int smallest = 255, largest = 0, adjacent_difference = 0;
    for (int j = 0; j < rows; ++j) {
        const int y = std::min(gray.rows - 3, (2 * j + 1) * gray.rows / (2 * rows));
        const auto* top = gray.ptr<uchar>(y);
        const auto* bottom = gray.ptr<uchar>(y + 2);
        for (int i = 0; i < cols; ++i) {
            const int x = std::min(gray.cols - 4, (2 * i + 1) * gray.cols / (2 * cols));
            const int sum = top[x] + top[x + 1] + top[x + 2] + top[x + 3] + bottom[x] +
                            bottom[x + 1] + bottom[x + 2] + bottom[x + 3];
            const int mean = (sum + 4) / 8;
            smallest = std::min(smallest, mean);
            largest = std::max(largest, mean);
            if (largest - smallest > 2 * span + 2)
                return false;
            adjacent_difference += std::abs(top[x] - top[x + 1]);
        }
    }
    const double adjacent_mean = static_cast<double>(adjacent_difference) / (rows * cols);
    if (adjacent_mean < 0.50 * span || adjacent_mean > 1.35 * span)
        return false;

    // Independent noise averages down as the window grows. A compact print can
    // disturb one neighborhood even when it barely affects the frame histogram.
    cv::resize(gray, samples, {}, .25, .25, cv::INTER_LINEAR);
    const double center = cv::mean(samples)[0];
    for (const int side : {3, 11}) {
        cv::blur(samples, means, {side, side}, {-1, -1}, cv::BORDER_REFLECT_101);
        double low, high;
        cv::minMaxLoc(means, &low, &high);
        const double limit = 2. + options.noise_window_scale_ * span / side;
        if (std::max(center - low, high - center) > limit)
            return false;
    }
    return true;
}
}  // namespace

int CpuSparseBoardSearch::histogram_quantile(const std::array<int, 256>& histogram, int rank) {
    int count = 0;
    for (int i = 0; i < 256; ++i) {
        count += histogram[i];
        if (count >= rank)
            return i;
    }
    return 255;
}

CpuSparseBoardSearch::CpuSparseBoardSearch(const CpuSparseBoardOptions& options)
    : options_(options), board_(proposal_scale(4)), small_(proposal_scale(2)) {
    if (options_.fine_plane_) {
        const auto& p = *options_.fine_plane_;
        if (p.minimum_frame_pixels_ > p.maximum_frame_pixels_ || p.minimum_center_luma_ < 0 ||
            p.minimum_center_luma_ > 255 || p.maximum_axis_gradient_ < 0 ||
            p.maximum_axis_gradient_ > 255 || p.maximum_residual_ < 0 ||
            p.maximum_residual_ > 255 || p.maximum_small_crop_side_ < 1 ||
            p.maximum_small_crop_side_ > 256 || p.maximum_small_crops_ == 0 ||
            p.rim_contrast_ < 0 || p.rim_contrast_ > 255 || p.minimum_rim_run_ < 1 ||
            p.minimum_rim_run_ > 32 || p.minimum_dominant_samples_ < 0 ||
            p.minimum_dominant_samples_ > 32 || p.maximum_nonlinear_samples_ < 0 ||
            p.maximum_nonlinear_samples_ > 12 || p.clutter_components_ == 0 ||
            p.maximum_strong_components_ < p.clutter_components_ ||
            p.maximum_weak_components_ == 0 || p.maximum_crop_noise_ < 0 ||
            p.maximum_crop_noise_ > 255 || p.maximum_crop_residual_ < 0 ||
            p.maximum_crop_residual_ > 255)
            throw std::invalid_argument("invalid sparse illumination plane options");
    }
    if (options.guide_stride_px_ < 2 || options.guide_stride_px_ > 32 ||
        options.maximum_background_span_ < 0 || options.maximum_background_span_ > 255 ||
        options.minimum_background_luma_ < 0 || options.minimum_background_luma_ > 255 ||
        options.minimum_periodic_contrast_ < 0 || options.minimum_periodic_contrast_ > 255 ||
        options.minimum_noise_span_ < 0 || options.minimum_noise_span_ > 255 ||
        !(options.noise_window_scale_ > 0.) || !std::isfinite(options.noise_window_scale_) ||
        !(options.maximum_crop_fraction_ > 0. && options.maximum_crop_fraction_ <= 1.))
        throw std::invalid_argument("invalid sparse board field options");
}

bool CpuSparseBoardSearch::detect(const cv::Mat& gray, CpuResult& found) {
    if (matches_periodic_background(gray, options_.minimum_periodic_contrast_))
        return true;
    const int step = options_.guide_stride_px_;
    cv::resize(gray, guide_, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step}, 0, 0,
               cv::INTER_NEAREST);
    std::array<int, 256> histogram{};
    for (int y = 0; y < guide_.rows; ++y) {
        const auto* row = guide_.ptr<uchar>(y);
        for (int x = 0; x < guide_.cols; ++x)
            ++histogram[row[x]];
    }
    const int samples = static_cast<int>(guide_.total());
    const int center = histogram_quantile(histogram, samples / 2);
    const int span = histogram_quantile(histogram, 3 * samples / 4) -
                     histogram_quantile(histogram, samples / 4);
    if (span > options_.maximum_background_span_ || center < options_.minimum_background_luma_)
        return false;
    if (matches_uniform_noise(gray, span, options_, noise_samples_, noise_means_))
        return true;
    const int contrast = std::max(18, 3 * span);
    cv::inRange(guide_, center - contrast, center + contrast, mask_);
    cv::bitwise_not(mask_, mask_);
    const cv::Rect ink = cv::boundingRect(mask_);
    const cv::Rect frame({}, gray.size());
    cv::Rect region = frame;
    if (!ink.empty() && span <= 25) {
        const cv::Rect padded((ink.x - 2) * step, (ink.y - 2) * step, (ink.width + 4) * step,
                              (ink.height + 4) * step);
        const auto bounds = padded & frame;
        if (bounds.area() <= options_.maximum_crop_fraction_ * static_cast<double>(gray.total()))
            region = bounds;
    }
    const auto crop = gray(region);
    std::vector<apriltag_small_cpu::Detection> tags;
    if (options_.decode_single_crop_ && region != frame &&
        decode_single_crop(gray, mask_, step, tags))
        region = frame;  // The source-verified corners already use full-frame coordinates.
    else
        tags = board_.detect(crop);
    if (tags.empty() && crop.total() < gray.total() / 3)
        tags = small_.detect(crop);
    if (tags.empty() && region != frame) {
        region = frame;
        tags = board_.detect(gray);
    }
    if (tags.empty())
        return false;
    for (auto& print : tags) {
        for (auto& corner : print.corners_px_)
            corner += cv::Point2f(region.tl());
        tag::align_decoded_grid(gray, print);
        found.ids_.push_back(print.id_);
        auto& corners = found.corners_.emplace_back();
        corners.reserve(4);
        for (const auto corner : print.corners_px_)
            corners.push_back(corner);
        auto guide_corners = print.corners_px_;
        for (auto& corner : guide_corners)
            corner *= 1.F / static_cast<float>(step);
        const auto occupied = cv::boundingRect(guide_corners) + cv::Size(6, 6) - cv::Point(3, 3);
        mask_(occupied & cv::Rect({}, guide_.size())).setTo(0);
    }
    // Scattered single samples can be sensor noise. Retain the ordinary acquisition
    // if a cluster of foreground samples remains outside the decoded footprints.
    cv::boxFilter(mask_, counts_, CV_16U, {3, 3}, {-1, -1}, false, cv::BORDER_CONSTANT);
    double peak;
    cv::minMaxLoc(counts_, nullptr, &peak);
    return peak < 4 * 255;
}
}  // namespace aruco3cuda::cpu::detail
