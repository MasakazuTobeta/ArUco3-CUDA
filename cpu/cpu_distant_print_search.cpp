// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_search.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include "cpu_camera_rim.hpp"
#include "geometry.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace {
namespace tag = apriltag_small_cpu::detail;
bool valid_texture(const CpuCameraTextureOptions& t) {
    return t.minimum_span_ >= 1 && t.minimum_span_ <= 255 && t.minimum_edges_per_mille_ >= 0 &&
           t.minimum_edges_per_mille_ <= 1000 && t.dim_maximum_luma_ >= 0 &&
           t.dim_maximum_luma_ <= 255 && t.dim_minimum_span_ >= 1 && t.dim_minimum_span_ <= 255;
}
bool occupied(const CpuResult& result, cv::Point2f center, float square) {
    return std::any_of(result.corners_.begin(), result.corners_.end(), [&](const auto& q) {
        const auto shift = center - (q[0] + q[2]) * .5F;
        return shift.dot(shift) < square;
    });
}
bool supports_component(const cv::Mat& image, cv::Rect box, const CpuDistantPrintOptions& options) {
    const int left = box.x, right = box.br().x, top = box.y, bottom = box.br().y;
    if (left < 3 || top < 3 || right + 3 >= image.cols || bottom + 3 >= image.rows)
        return false;
    const auto pixel = [&](int x, int y) { return image.ptr<std::uint8_t>(y)[x]; };
    const int gradient = options.component_edge_contrast_;
    int votes = 0;
    for (int k = 1; k <= 3; ++k) {
        const int x = left + box.width * k / 4, y = top + box.height * k / 4;
        votes += pixel(left - 2, y) >
                 std::min({pixel(left, y), pixel(left + 1, y), pixel(left + 2, y)}) + gradient;
        votes += pixel(right + 1, y) >
                 std::min({pixel(right - 1, y), pixel(right - 2, y), pixel(right - 3, y)}) +
                         gradient;
        votes += pixel(x, top - 2) >
                 std::min({pixel(x, top), pixel(x, top + 1), pixel(x, top + 2)}) + gradient;
        votes += pixel(x, bottom + 1) >
                 std::min({pixel(x, bottom - 1), pixel(x, bottom - 2), pixel(x, bottom - 3)}) +
                         gradient;
    }
    return votes >= (std::max(box.width, box.height) < options.compact_side_px_
                             ? options.compact_edge_votes_
                             : options.oblique_edge_votes_);
}
}  // namespace

bool valid_distant_print_options(const CpuDistantPrintOptions& o) noexcept {
    if (o.oblique_) {
        const auto& p = *o.oblique_;
        if (p.shadow_threshold_ < 1 || p.shadow_threshold_ > 253 ||
            p.maximum_shadow_luma_ <= p.shadow_threshold_ || p.maximum_shadow_luma_ > 255 ||
            p.minimum_shadow_edges_per_mille_ < 0 || p.minimum_shadow_edges_per_mille_ > 1000 ||
            !(p.maximum_shadow_aspect_ >= 1. && p.maximum_shadow_aspect_ < 32768.) ||
            p.maximum_camera_dark_luma_ < 0 ||
            p.maximum_camera_dark_luma_ >= p.maximum_camera_bright_luma_ ||
            p.maximum_camera_bright_luma_ > 255 || p.minimum_camera_span_ < 1 ||
            p.minimum_camera_span_ > 255 || p.minimum_camera_edges_per_mille_ < 0 ||
            p.minimum_camera_edges_per_mille_ > 1000 || p.minimum_rim_side_px_ < 8 ||
            p.maximum_rim_side_px_ < p.minimum_rim_side_px_ || p.maximum_rim_side_px_ > 256 ||
            !(p.minimum_rim_shift_px_ >= 0.F && p.minimum_rim_shift_px_ <= 8.F) ||
            !(p.boundary_shift_ratio_ > 0.F && p.boundary_shift_ratio_ <= .25F))
            return false;
    }
    if (o.payload_) {
        const auto& p = *o.payload_;
        if (p.minimum_span_ < 1 || p.maximum_span_ < p.minimum_span_ || p.maximum_span_ > 255 ||
            p.peak_luma_divisor_ < 1 || p.peak_luma_divisor_ > 255 || p.minimum_cell_span_ < 1 ||
            p.minimum_cell_span_ > 255 || p.small_side_px_ < 1 || p.small_side_px_ > 65536 ||
            p.small_transitions_ < 0 || p.small_transitions_ > 30 || p.large_transitions_ < 0 ||
            p.large_transitions_ > 30)
            return false;
    }
    return o.minimum_frame_pixels_ <= o.maximum_frame_pixels_ && o.maximum_known_side_px_ >= 1 &&
           o.maximum_known_side_px_ <= 65536 && o.minimum_component_side_px_ >= 3 &&
           o.minimum_component_side_px_ <= o.maximum_component_side_px_ &&
           o.maximum_component_side_px_ <= 64 && o.compact_side_px_ >= 1 &&
           o.compact_side_px_ <= 64 && o.component_padding_px_ >= 0 &&
           o.component_padding_px_ <= 16 && o.compact_edge_votes_ >= 0 &&
           o.compact_edge_votes_ <= 12 && o.oblique_edge_votes_ >= 0 &&
           o.oblique_edge_votes_ <= 12 && o.component_edge_contrast_ >= 1 &&
           o.component_edge_contrast_ <= 255 && o.band_radius_per_mille_ >= 0 &&
           o.band_radius_per_mille_ <= 1000 && o.row_stride_px_ >= 1 && o.row_stride_px_ <= 64 &&
           o.maximum_border_span_px_ >= 8 && o.maximum_border_span_px_ <= 63 &&
           o.border_edge_contrast_ >= 1 && o.border_edge_contrast_ <= 255 &&
           o.band_edge_votes_ >= 0 && o.band_edge_votes_ <= 12 && o.band_padding_px_ >= 0 &&
           o.band_padding_px_ <= 16 && o.dark_threshold_ >= 1 && o.dark_threshold_ <= 254 &&
           o.minimum_ring_matches_ >= 1 && o.minimum_ring_matches_ <= 32 &&
           o.minimum_decode_contrast_ >= 1 && o.minimum_decode_contrast_ <= 255 &&
           o.maximum_code_errors_ >= 0 && o.maximum_code_errors_ <= 5 &&
           o.shadow_sample_stride_px_ >= 2 && o.shadow_sample_stride_px_ <= 4 &&
           valid_texture(o.search_texture_) && valid_texture(o.cut_texture_);
}

CpuDistantPrintSearch::CpuDistantPrintSearch(const CpuDistantPrintOptions& options)
    : regions_{options, {}} {
    if (!options.oblique_)
        return;
    DetectorConfig config;
    CpuOptions search;
    configure_exposure_bracket(config, search);
    auto& bracket = *search.exposure_bracket_;
    bracket.thresholds_[0] = options.oblique_->shadow_threshold_;
    bracket.thresholds_[1] = std::max(bracket.thresholds_[1], bracket.thresholds_[0] + 1);
    bracket.thresholds_[2] = std::max(bracket.thresholds_[2], bracket.thresholds_[1] + 1);
    bracket.mask_count_ = 1;
    bracket.maximum_component_aspect_ = options.oblique_->maximum_shadow_aspect_;
    this->shadow_ = std::make_unique<CpuDetector>();
    std::string message;
    if (this->shadow_->initialize("DICT_APRILTAG_36h11", config, &message, search) != Status::kOk)
        throw std::invalid_argument(message);
}

void CpuDistantPrintSearch::inspect_isolated_print(const cv::Mat& image, CpuResult& result) {
    if (!this->camera_ || !this->shadow_ || result.ids_.size() > 1)
        return;
    const auto& texture = *this->camera_;
    const auto& config = *this->options().oblique_;
    if (texture.high_ <= config.maximum_shadow_luma_ &&
        texture.edges_per_mille_ >= config.minimum_shadow_edges_per_mille_) {
        cv::Rect band({}, image.size());
        if (!result.corners_.empty()) {
            const auto bounds = cv::boundingRect(result.corners_.front());
            const int margin = std::max(32, 2 * std::max(bounds.width, bounds.height));
            const int top = std::max(0, bounds.y - margin) & ~3;
            band.y = top;
            band.height = std::min(image.rows, bounds.br().y + margin) - top;
        }
        CpuResult extra;
        std::string message;
        if (this->shadow_->detect(image(band), &extra, &message) != Status::kOk)
            throw std::runtime_error(message);
        for (std::size_t i = 0; i < extra.ids_.size(); ++i) {
            auto& q = extra.corners_[i];
            for (auto& p : q)
                p.y += static_cast<float>(band.y);
            const auto diagonal = q[0] - q[2];
            if (!occupied(result, (q[0] + q[2]) * .5F, .04F * diagonal.dot(diagonal))) {
                result.ids_.push_back(extra.ids_[i]);
                result.corners_.push_back(std::move(q));
            }
        }
    }
    if (result.ids_.size() == 1 && texture.low_ <= config.maximum_camera_dark_luma_ &&
        texture.high_ <= config.maximum_camera_bright_luma_ &&
        texture.high_ - texture.low_ >= config.minimum_camera_span_ &&
        texture.edges_per_mille_ >= config.minimum_camera_edges_per_mille_)
        refine_camera_rim(image, result.ids_.front(), result.corners_.front(), this->options());
}
void DistantPrintRegions::add(cv::Rect bounds) {
    const int small = std::min(bounds.width, bounds.height),
              large = std::max(bounds.width, bounds.height);
    if (small >= this->options_.minimum_component_side_px_ &&
        large <= this->options_.maximum_component_side_px_ && large <= 3 * small)
        this->boxes_.push_back(bounds);
}

DistantPrintRegions* CpuDistantPrintSearch::native_regions(const cv::Mat& image) noexcept {
    return image.total() >= this->options().minimum_frame_pixels_ &&
                           image.total() <= this->options().maximum_frame_pixels_
                   ? &this->regions_
                   : nullptr;
}

void CpuDistantPrintSearch::trace_window(const cv::Mat& image, cv::Rect window, CpuResult& result) {
    if (window.width > 72 || window.height > 72 || window.width < 6 || window.height < 6)
        return;
    const auto center = cv::Point2f(static_cast<float>(window.x) + window.width * .5F,
                                    static_cast<float>(window.y) + window.height * .5F);
    if (occupied(result, center,
                 .028F * (window.width * window.width + window.height * window.height)))
        return;

    const auto& config = this->options();
    const auto local = image(window);
    const int mid = window.height / 2;
    const auto* row = local.ptr<std::uint8_t>(mid);
    constexpr std::array<int, 8> dx = {1, 1, 0, -1, -1, -1, 0, 1}, dy = {0, 1, 1, 1, 0, -1, -1, -1};
    std::array<cv::Rect, 24> traced;
    int count = 0;
    // Start on a white-to-black transition. Clockwise Moore-neighborhood
    // following only visits the outer boundary of the seeded dark component.
    for (int seed = 1; seed < window.width - 1; ++seed) {
        const cv::Point origin(seed, mid);
        if (row[seed] > config.dark_threshold_ || row[seed - 1] <= config.dark_threshold_ ||
            std::any_of(traced.begin(), traced.begin() + count,
                        [&](cv::Rect r) { return r.contains(origin); }))
            continue;
        auto p = origin, low = p, high = p;
        int back = 4, previous = -1;
        this->path_.clear();
        bool closed = false;
        for (int moves = 0; moves < 420; ++moves) {
            if (p.x == 0 || p.y == 0 || p.x == window.width - 1 || p.y == window.height - 1)
                break;
            int shift = 0;
            for (; shift < 8; ++shift) {
                const int k = (shift + back) & 7;
                if (local.ptr<std::uint8_t>(p.y + dy[k])[p.x + dx[k]] <= config.dark_threshold_)
                    break;
            }
            if (shift == 8)
                break;
            const int direction = (shift + back) & 7;
            if (direction != previous)
                this->path_.push_back(p);
            previous = direction;
            back = ((direction & ~1) + 6) & 7;
            p += cv::Point(dx[direction], dy[direction]);
            low.x = std::min(low.x, p.x);
            low.y = std::min(low.y, p.y);
            high.x = std::max(high.x, p.x);
            high.y = std::max(high.y, p.y);
            if (p == origin) {
                closed = true;
                break;
            }
        }
        const cv::Rect bounds(low, high + cv::Point(1, 1));
        if (!closed || bounds.width < 6 || bounds.height < 6 || this->path_.size() < 4)
            continue;
        if (count < static_cast<int>(traced.size()))
            traced[count++] = bounds;
        if (std::abs(bounds.x + bounds.width / 2 - window.width / 2) > 3 + bounds.width / 3 ||
            std::abs(bounds.y + bounds.height / 2 - mid) > 3 + bounds.height / 3)
            continue;
        cv::convexHull(this->path_, this->hull_);
        cv::approxPolyDP(this->hull_, this->polygon_, .035 * cv::arcLength(this->hull_, true),
                         true);
        if (this->polygon_.size() != 4)
            continue;
        if (cv::contourArea(this->polygon_, true) < 0)
            std::reverse(this->polygon_.begin(), this->polygon_.end());
        tag::Quad quad;
        for (int k = 0; k < 4; ++k)
            quad[k] = cv::Point2f(this->polygon_[k] + window.tl());
        tag::refine_quad(image, quad, false, 1);
        const auto diagonal = quad[0] - quad[2];
        if (occupied(result, (quad[0] + quad[2]) * .5F, .04F * diagonal.dot(diagonal)))
            continue;
        const auto read = tag::decode(image, quad, config.minimum_ring_matches_,
                                      static_cast<float>(config.minimum_decode_contrast_),
                                      config.maximum_code_errors_);
        if (read.id < 0)
            continue;
        std::vector<cv::Point2f> corners(4);
        for (int k = 0; k < 4; ++k)
            corners[k] = quad[(k + 4 - read.rotation) % 4];
        result.ids_.push_back(read.id);
        result.corners_.push_back(std::move(corners));
    }
}

void CpuDistantPrintSearch::supplement(const cv::Mat& image, CpuVideoResult& value) {
    if (!value.full_frame_ || !this->native_regions(image))
        return;
    const auto& config = this->options();
    auto& result = value.detections_;
    this->inspect_isolated_print(image, result);
    const double maximum = config.maximum_known_side_px_;
    for (const auto& q : result.corners_)
        for (int i = 0; i < 4; ++i)
            if (cv::norm(q[i] - q[(i + 1) % 4]) > maximum)
                return;
    if (!sample_camera_texture(image).supports(config.search_texture_))
        return;
    this->windows_.clear();
    for (auto box : this->regions_.boxes_) {
        const cv::Point2f center(box.x + box.width * .5F, box.y + box.height * .5F);
        if (occupied(result, center, .065F * (box.width * box.width + box.height * box.height)) ||
            !supports_component(image, box, config))
            continue;
        const int pad = config.component_padding_px_;
        this->windows_.push_back((box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                                 cv::Rect({}, image.size()));
    }
    if (!result.ids_.empty()) {
        this->bands_.clear();
        const int radius = std::max(12, image.rows * config.band_radius_per_mille_ / 1000);
        for (const auto& q : result.corners_) {
            const int y = cvRound((q[0].y + q[1].y + q[2].y + q[3].y) * .25F);
            this->bands_.emplace_back(y - radius, y + radius);
        }
        this->find_band_windows(image);
    }
    for (auto window : this->windows_)
        this->trace_window(image, window, result);
}
}  // namespace aruco3cuda::cpu::detail
