// SPDX-License-Identifier: Apache-2.0
#include "noisy_print_search.hpp"

#include "grid_alignment.hpp"
#include "guide_average.hpp"
#include "isolated_ink.hpp"
#include "luma_distribution.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
constexpr int kGuideStride = 4;
constexpr int kNativeDecoderStride = 2;

int decoder_coordinate(int block, int native_extent) {
    const int start = block * kGuideStride;
    const int width = std::min(kGuideStride, native_extent - start);
    return cvRound((start + .5F * (width - 1)) / kNativeDecoderStride);
}

struct ConfirmedFootprint {
    float diagonal;
    Quad corners;
};

Quad native_outline(const std::vector<cv::Point>& outline) {
    Quad corners;
    for (int i = 0; i < 4; ++i)
        corners[i] = Point(outline[i] * kNativeDecoderStride);
    if (cross(corners[1] - corners[0], corners[2] - corners[0]) < 0)
        std::reverse(corners.begin(), corners.end());
    return corners;
}

ConfirmedFootprint footprint(const Quad& corners) {
    return {std::max(length(corners[0] - corners[2]), length(corners[1] - corners[3])), corners};
}

bool already_measured(const std::vector<cv::Point>& outline,
                      const std::vector<ConfirmedFootprint>& known) {
    if (known.empty())
        return false;
    const auto [diagonal, corners] = footprint(native_outline(outline));
    for (const auto& tag : known) {
        if (diagonal < .72F * tag.diagonal || diagonal > 1.35F * tag.diagonal)
            continue;
        const float shorter = std::min(diagonal, tag.diagonal);
        if (close_quad(corners, tag.corners, .14F * shorter, .20F * shorter, false))
            return true;
    }
    return false;
}

bool has_sampling_margin(cv::Size size, const Quad& q) {
    for (const auto p : q)
        if (p.x < 0 || p.y < 0 || p.x >= size.width - 1 || p.y >= size.height - 1)
            return false;
    return true;
}

std::optional<Detection> read_boundary(const cv::Mat& gray, const std::vector<cv::Point>& outline,
                                       int contrast) {
    auto q = native_outline(outline);
    if (!refine_quad(gray, q, false))
        return {};
    if (!has_sampling_margin(gray.size(), q))
        return {};
    const auto word = decode<true>(gray, q, 30, contrast, 0);
    if (word.id < 0)
        return {};
    const auto tag = ordered_detection(q, word);
    // Verify the canonical order on the measured frame before merging the result.
    if (!verify_payload<true>(gray, tag.corners_px_, tag.id_, 30, contrast, 0))
        return {};
    return tag;
}

Config decoder_config() {
    Config config;
    config.components_.emplace();
    config.components_->grid_radius_px_ = 4;
    return config;
}

struct NoisyPatchStatistics {
    int sum, squares, within;
};

NoisyPatchStatistics noisy_patch_statistics(const cv::Mat& gray, int x, int y) {
    int sum = 0, squares = 0, within = 0;
    for (int dy = 0; dy < 6; dy += 2) {
        const auto* top = gray.ptr<std::uint8_t>(y + dy) + x;
        const auto* bottom = gray.ptr<std::uint8_t>(y + dy + 1) + x;
        for (int dx = 0; dx < 6; dx += 2) {
            const int a = top[dx], b = top[dx + 1];
            const int c = bottom[dx], d = bottom[dx + 1];
            const int local_sum = a + b + c + d;
            const int local_squares = a * a + b * b + c * c + d * d;
            within += 4 * local_squares - local_sum * local_sum;
            sum += local_sum;
            squares += local_squares;
        }
    }
    return {sum, squares, within};
}

template <std::size_t Count>
bool has_noise_distribution(const std::array<int, Count>& energies, float minimum_noise_sigma) {
    // Nine four-pixel groups per patch contribute three independent differences each.
    // The histogram uses half-gray-level bins for the estimated noise standard deviation.
    LumaDistribution::Bins noise_bins{};
    for (int energy : energies) {
        const auto bin = static_cast<int>(2 * std::sqrt(float(energy) / 108));
        ++noise_bins[std::min(63, bin)];
    }
    const LumaDistribution distribution(noise_bins);
    const int median = distribution.percentile(50);
    return median >= 2 * minimum_noise_sigma && 3 * distribution.percentile(10) >= median &&
           distribution.percentile(75) < 2 * median + 2;
}

bool has_distributed_noise(const cv::Mat& gray, const NoisyPrintConfig& config) {
    if (std::min(gray.rows, gray.cols) < 128)
        return false;
    // Within white read noise, a 2x2 neighborhood carries most of the variance
    // of the enclosing 6x6 patch. Slow shading and long rails do not have this property.
    constexpr int kRows = 14, kColumns = 20;
    constexpr int kCount = kRows * kColumns;
    std::array<int, kCount> energies{};
    int visited = 0;
    const int required = (kCount * config.minimum_noisy_patches_per_mille_ + 999) / 1000;
    int votes = 0, dark_patches = 0;
    for (int row = 0; row < kRows; ++row) {
        const int y = 3 + row * (gray.rows - 13) / (kRows - 1);
        for (int column = 0; column < kColumns; ++column) {
            const int x = 3 + column * (gray.cols - 13) / (kColumns - 1);
            const auto [sum, squares, within] = noisy_patch_statistics(gray, x, y);
            const int total = 36 * squares - sum * sum;
            votes += within >= 70 && 9 * within > .55 * total;
            dark_patches += sum < 80 * 36;
            energies[visited++] = within;
        }
        if (votes + kCount - visited < required ||
            dark_patches * 1000 > kCount * config.maximum_dark_patches_per_mille_)
            return false;
    }
    return has_noise_distribution(energies, config.minimum_noise_sigma_);
}

bool valid_refinement_geometry(double displacement, double side, double margin) {
    return !(displacement < .05 || side < 30 || margin < std::max(2., .07 * side));
}

bool prefer_refined(const cv::Mat& gray, const Detection& current, const Detection& refined) {
    double displacement = 0, margin = std::numeric_limits<double>::max();
    for (int i = 0; i < 4; ++i) {
        const Point p = refined.corners_px_[i];
        displacement = std::max(displacement, cv::norm(p - current.corners_px_[i]));
        margin = std::min(
                margin, double(std::min({p.x, p.y, gray.cols - 1.F - p.x, gray.rows - 1.F - p.y})));
    }
    const double side = cv::norm(refined.corners_px_[0] - refined.corners_px_[1]);
    return valid_refinement_geometry(displacement, side, margin) &&
           prefers_grid_transition_fit(gray, refined, current);
}

void append_verified(const cv::Mat& gray, std::vector<Detection>& tags, const Detection& tag) {
    const Point centroid = center(tag.corners_px_);
    const float diagonal = length(tag.corners_px_[0] - tag.corners_px_[2]);
    auto same = std::find_if(tags.begin(), tags.end(), [&](const Detection& prior) {
        const auto& corners = prior.corners_px_;
        const float limit = .25F * std::min(diagonal, length(corners[0] - corners[2]));
        return length(centroid - center(corners)) < limit ||
               (prior.id_ == tag.id_ && length(corners[0] - tag.corners_px_[0]) < .30F * diagonal);
    });
    if (same == tags.end()) {
        tags.push_back(tag);
    } else if (same->id_ == tag.id_ && tags.size() <= 5 &&
               tag.corrected_bits_ <= same->corrected_bits_ &&
               length(same->corners_px_[0] - tag.corners_px_[0]) < .30F * diagonal &&
               prefer_refined(gray, *same, tag)) {
        *same = tag;
    }
}

bool valid_noisy_bounds(cv::Rect bounds) {
    const int shortest = std::min(bounds.width, bounds.height);
    return shortest >= 4 && std::max(bounds.width, bounds.height) <= 2.3 * shortest;
}

std::vector<ConfirmedFootprint> confirmed_footprints(const std::vector<Detection>& tags) {
    std::vector<ConfirmedFootprint> occupied;
    // Dense source detections keep their native geometry. Skip only an outline
    // matching a confirmed footprint, leaving smaller and displaced prints eligible.
    if (tags.size() > 5) {
        occupied.reserve(tags.size());
        for (const auto& tag : tags)
            occupied.push_back(footprint(tag.corners_px_));
    }
    return occupied;
}

bool make_candidate_outline(const std::vector<cv::Point>& contour, cv::Size size,
                            std::vector<cv::Point>& polygon) {
    cv::approxPolyDP(contour, polygon, .035 * cv::arcLength(contour, true), true);
    if (polygon.size() != 4 || !cv::isContourConvex(polygon))
        return false;
    for (auto& point : polygon)
        point = {decoder_coordinate(point.x, size.width), decoder_coordinate(point.y, size.height)};
    return true;
}

bool use_noisy_frame(const cv::Mat& gray, const NoisyPrintConfig& config,
                     [[maybe_unused]] std::optional<bool> known_noise) {
#if defined(__aarch64__) && defined(__linux__) && defined(__AARCH64EL__)
    if (known_noise)
        return *known_noise;
#endif
    return has_distributed_noise(gray, config);
}

bool valid_noisy_print_config(const NoisyPrintConfig& config) {
    const auto valid_rate = [](int rate) { return rate >= 0 && rate <= 1000; };
    return valid_rate(config.minimum_noisy_patches_per_mille_) &&
           valid_rate(config.maximum_dark_patches_per_mille_) &&
           config.minimum_noise_sigma_ >= 0.F && config.minimum_noise_sigma_ <= 31.5F &&
           config.maximum_ink_luma_ >= 0 && config.maximum_ink_luma_ <= 255 &&
           config.minimum_local_contrast_ >= 1 && config.minimum_local_contrast_ <= 255;
}

}  // namespace

NoisyPrintSearch::NoisyPrintSearch(const NoisyPrintConfig& config)
    : config_(config), decoder_(decoder_config()) {
    if (!valid_noisy_print_config(config))
        throw std::invalid_argument("Invalid noisy print search configuration");
    this->kernel_ = cv::getStructuringElement(cv::MORPH_RECT, {5, 5});
}

void NoisyPrintSearch::trace_candidates(const cv::Mat& guide) {
    cv::dilate(guide, this->local_maximum_, this->kernel_);
    cv::subtract(this->local_maximum_, guide, this->local_maximum_);
    cv::compare(this->local_maximum_, this->config_.minimum_local_contrast_, this->local_maximum_,
                cv::CMP_GT);
    cv::compare(guide, this->config_.maximum_ink_luma_, this->mask_, cv::CMP_LE);
    cv::bitwise_and(this->mask_, this->local_maximum_, this->mask_);
    cv::findContours(this->mask_, this->contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
}

std::vector<Detection> NoisyPrintSearch::collect_candidates(const cv::Mat& gray,
                                                            cv::Size guide_size,
                                                            int minimum_contrast,
                                                            const std::vector<Detection>& tags) {
    this->candidates_.clear();
    std::vector<Detection> boundary;
    const auto occupied = confirmed_footprints(tags);
    for (const auto& contour : this->contours_) {
        if (contour.size() < 4)
            continue;
        const auto bounds = cv::boundingRect(contour);
        if (!valid_noisy_bounds(bounds))
            continue;
        if (!make_candidate_outline(contour, gray.size(), this->polygon_))
            continue;
        if (already_measured(this->polygon_, occupied))
            continue;
        const int margin = std::min({bounds.x, bounds.y, guide_size.width - bounds.br().x,
                                     guide_size.height - bounds.br().y});
        // Include two guide-sample widths for contour quantization and a half
        // tag cell for an ordinary white-ring sample that may fall off-image.
        if (margin <= 2 + std::min(bounds.width, bounds.height) / (2 * kBorderSide)) {
            if (auto tag = read_boundary(gray, this->polygon_, minimum_contrast)) {
                boundary.push_back(*tag);
                continue;
            }
        }
        this->candidates_.push_back(this->polygon_);
    }

    return boundary;
}

void NoisyPrintSearch::append(const cv::Mat& gray, const VideoConfig& video,
                              std::vector<Detection>& tags, const cv::Mat& area4,
                              std::optional<bool> known_noise) {
    if (!this->config_.enabled_ || !use_noisy_frame(gray, this->config_, known_noise))
        return;
    if (area4.empty())
        average_gray4x4(gray, this->guide_);
    const auto& guide = area4.empty() ? this->guide_ : area4;
    const int contrast = video.faint_decode_contrast_;
    trace_candidates(guide);
    const auto boundary = collect_candidates(gray, guide.size(), contrast, tags);
    auto found = this->decoder_.decode_sampled_contours(gray, this->candidates_);
    refine_diffuse_tags(gray, contrast, found, video.maximum_diffuse_reseed_cells_);
    for (auto& tag : found) {
        if (auto errors = verify_payload(gray, tag.corners_px_, tag.id_, 26, contrast, 1)) {
            tag.corrected_bits_ = *errors;
            append_verified(gray, tags, tag);
        }
    }
    for (const auto& tag : boundary)
        append_verified(gray, tags, tag);
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
