// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_options.hpp"
#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_option_bounds.hpp"
#include "cpu_repeated_print_search.hpp"

#include "cpu_detector.hpp"
#include "geometry.hpp"
#include "sampled_quad.hpp"
#include "square_tag_decode.hpp"

namespace aruco3cuda::cpu {

void configure_exposure_bracket(DetectorConfig& config, CpuOptions& options) {
    config.use_aruco3_detection_ = true;
    config.min_distance_to_border_px_ = 0;
    config.perspective_remove_pixel_per_cell_ = 3;
    config.perspective_remove_ignored_margin_per_cell_ = 0.4;
    options.exposure_bracket_.emplace();
    options.decode_at_source_resolution_ = true;
    options.decoded_grid_radius_px_ = 0;
    options.dense_decoded_grid_ = false;
    options.search_frame_edges_ = false;
    options.candidate_box_stride_px_ = 0;
    options.local_component_min_transitions_ = 0;
}

void configure_native_tiles(DetectorConfig& config, CpuOptions& options) {
    configure_exposure_bracket(config, options);
    options.exposure_bracket_->native_tiles_.emplace();
    options.exposure_bracket_->minimum_ring_matches_ = 12;
    options.exposure_bracket_->minimum_ring_contrast_ = 6;
}

namespace detail {
namespace photo = apriltag_small_cpu::detail;

namespace {
bool valid_component_shape(const CpuNativeTileOptions& tile) {
    return tile.maximum_component_aspect_ >= 1 && tile.maximum_component_aspect_ < 32768 &&
           tile.minimum_component_fill_ >= 0 &&
           tile.minimum_component_fill_ < tile.maximum_component_fill_ &&
           tile.maximum_component_fill_ <= 1 && tile.minimum_quad_hull_ratio_ >= 0 &&
           tile.minimum_quad_hull_ratio_ < 1;
}

bool valid_native_tile(const CpuNativeTileOptions& tile) {
    return within_bounds({{{tile.tile_side_px_}, 16, 1024}}) && tile.tile_side_px_ % 16 == 0 &&
           within_bounds({{{tile.dim_contrast_floor_}, 1, tile.contrast_floor_},
                          {{tile.contrast_floor_}, 1, 255},
                          {{tile.minimum_component_side_}, 3, tile.maximum_component_side_},
                          {{tile.maximum_component_side_}, 3, 32767}}) &&
           valid_component_shape(tile) && tile.short_fit_max_diagonal_px_ >= 0 &&
           tile.short_fit_max_diagonal_px_ < 65536 && tile.subpixel_max_diagonal_px_ >= 0 &&
           tile.subpixel_max_diagonal_px_ < 65536 &&
           within_bounds({{{tile.subpixel_max_code_errors_}, 0, 5},
                          {{tile.subpixel_max_border_errors_}, 0, 28}});
}
}  // namespace

bool valid_exposure_bracket(const CpuExposureBracketOptions& options) {
    const auto& t = options.thresholds_;
    const auto& strides = options.sample_strides_px_;
    return (!options.native_tiles_ || valid_native_tile(*options.native_tiles_)) &&
           options.maximum_component_aspect_ >= 1. && options.maximum_component_aspect_ < 32768. &&
           within_bounds({{{options.prefit_stride_px_}, 0, 4},
                          {{options.mask_count_}, 1, 3},
                          {{t[0], t[2]}, 0, 255},
                          {{strides[0], strides[1], strides[2]}, 2, 4},
                          {{options.minimum_ring_matches_}, 1, 32}}) &&
           t[0] < t[1] && t[1] < t[2] && options.minimum_ring_contrast_ > 0 &&
           options.minimum_ring_contrast_ <= 255;
}

namespace {
using TileCells = std::array<float, 64>;

bool sample_tile_cells(const cv::Mat& gray, const photo::Projection& projection, TileCells& cells,
                       float& low, float& high) {
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const float value = projection.sample(gray, (x + .5F) / 8, (y + .5F) / 8);
            if (value < 0)
                return false;
            cells[y * 8 + x] = value;
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    return true;
}

std::optional<float> split_tile_cells(const TileCells& cells, float threshold) {
    for (int pass = 0; pass < 2; ++pass) {
        float dark = 0, light = 0;
        int count = 0;
        for (const float value : cells) {
            if (value < threshold) {
                dark += value;
                ++count;
            } else {
                light += value;
            }
        }
        if (count == 0 || count == 64)
            return std::nullopt;
        threshold = .5F * (dark / count + light / (64 - count));
    }
    return threshold;
}

std::optional<std::uint64_t> pack_tile_word(const TileCells& cells, float threshold,
                                            int border_error_limit) {
    int border_errors = 0;
    std::uint64_t word = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            if (cells[y * 8 + x] <= threshold)
                continue;
            if (x == 0 || y == 0 || x == 7 || y == 7) {
                if (++border_errors > border_error_limit)
                    return std::nullopt;
                continue;
            }
            word |= std::uint64_t{1} << ((y - 1) * 6 + x - 1);
        }
    }
    return word;
}
}  // namespace

std::optional<std::uint64_t> read_tile_payload36(const cv::Mat& gray,
                                                 const std::vector<cv::Point2f>& corners,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit) {
    if (corners.size() != 4)
        return std::nullopt;
    photo::Quad quad;
    std::copy_n(corners.begin(), 4, quad.begin());
    return read_tile_payload36(gray, quad, options, border_error_limit);
}

std::optional<std::uint64_t> read_tile_payload36(const cv::Mat& gray, const photo::Quad& quad,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit) {
    const float limit = options.subpixel_max_diagonal_px_ * options.subpixel_max_diagonal_px_;
    const auto diagonal_a = quad[0] - quad[2], diagonal_b = quad[1] - quad[3];
    if (diagonal_a.dot(diagonal_a) > limit || diagonal_b.dot(diagonal_b) > limit)
        return std::nullopt;
    photo::Projection projection;
    if (!photo::project(quad, projection))
        return std::nullopt;

    TileCells cells;
    float low = 255, high = 0;
    if (!sample_tile_cells(gray, projection, cells, low, high) ||
        high - low < static_cast<float>(options.dim_contrast_floor_))
        return std::nullopt;
    const auto threshold = split_tile_cells(cells, (low + high) * .5F);
    return threshold ? pack_tile_word(cells, *threshold, border_error_limit) : std::nullopt;
}

namespace {
constexpr int kExposureContourCapacity = 512;

void record_oblique(const std::vector<cv::Point>& path, int row_stride,
                    RepeatedPrintProposals* repeated) {
    if (!repeated || path.size() != 4)
        return;
    const auto bounds = cv::boundingRect(path);
    const auto& limits = repeated->options_;
    if (!(bounds.width >= limits.oblique_minimum_aspect_ * bounds.height) ||
        bounds.width < limits.oblique_minimum_width_px_ ||
        bounds.width > limits.oblique_maximum_width_px_)
        return;
    photo::Quad quad;
    for (std::size_t i = 0; i < quad.size(); ++i)
        quad[i] = {float(path[i].x), float(path[i].y * row_stride)};
    if (photo::cross(quad[1] - quad[0], quad[2] - quad[1]) < 0)
        std::swap(quad[1], quad[3]);
    repeated->oblique_.push_back(quad);
}

apriltag_small_cpu::ComponentConfig native_tile_components(const CpuNativeTileOptions& tiles,
                                                           int threshold,
                                                           const RepeatedPrintProposals* repeated) {
    apriltag_small_cpu::ComponentConfig config;
    config.sample_stride_px_ = 1;
    config.threshold_ = threshold;
    config.minimum_quad_side_samples_ = tiles.minimum_component_side_;
    config.maximum_quad_side_samples_ = tiles.maximum_component_side_;
    config.maximum_aspect_ratio_ = tiles.maximum_component_aspect_;
    config.minimum_fill_ratio_ = tiles.minimum_component_fill_;
    config.maximum_fill_ratio_ = tiles.maximum_component_fill_;
    config.minimum_quad_hull_ratio_ = tiles.minimum_quad_hull_ratio_;
    if (repeated) {
        // A mask row represents two native rows. An oblique print can be three samples high.
        config.minimum_quad_side_samples_ = 3;
        config.maximum_aspect_ratio_ =
                static_cast<double>(repeated->options_.oblique_maximum_aspect_);
        config.hull_tolerance_ratio_ = repeated->options_.oblique_hull_tolerance_;
    }
    return config;
}

bool supports_native_quad(const cv::Mat& image, const photo::Quad& quad, int minimum_extent,
                          const DistantPrintRegions* regions,
                          const RepeatedPrintProposals* repeated) {
    for (std::size_t i = 0; i < quad.size(); ++i)
        if (photo::length(quad[i] - quad[(i + 1) % 4]) < 6.F)
            return false;
    if (repeated &&
        std::any_of(repeated->known_.begin(), repeated->known_.end(), [&](const photo::Quad& seed) {
            const float radius = .10F * photo::length(seed[0] - seed[2]);
            return photo::close_quad(quad, seed, radius, radius, true);
        }))
        return false;
    return !regions || regions->supports_payload(image, quad, minimum_extent);
}

bool fit_exposure_quad(const cv::Mat& image, const CpuExposureBracketOptions& options, float inset,
                       photo::Quad& quad) {
    if (options.prefit_stride_px_ > 0)
        photo::refine_quad(image, quad, false, options.prefit_stride_px_);
    photo::Projection projection;
    square_tag::Plane dark, light;
    if (!square_tag::sample_border_planes(image, quad, inset, options.minimum_ring_matches_,
                                          options.minimum_ring_contrast_, projection, dark, light))
        return false;
    if (options.prefit_stride_px_ == 0) {
        const auto& tiles = options.native_tiles_;
        const bool short_fit =
                tiles && photo::length(quad[0] - quad[2]) <= tiles->short_fit_max_diagonal_px_;
        photo::refine_quad(image, quad, false, short_fit ? 1 : 0);
    }
    return true;
}
}  // namespace
void ExposureBracketCandidates::extract_native_tiles(
        const cv::Mat& image, const CpuNativeTileOptions& tiles,
        const apriltag_small_cpu::ComponentConfig& config, std::vector<cv::Rect>* bounds) {
    const auto extent = this->native_mask_.build(image, tiles, this->packed_);
    if (extent.width < 32768 && extent.height < 32768) {
        const photo::ComponentBounds collect{bounds, nullptr};
        this->components_.extract_packed(extent, this->packed_, config, this->paths_, nullptr,
                                         bounds ? &collect : nullptr);
        return;
    }

    cv::Mat binary(extent, CV_8UC1);
    const int words = (extent.width + 63) / 64;
    for (int y = 0; y < extent.height; ++y) {
        auto* row = binary.ptr<std::uint8_t>(y);
        const auto* bits = this->packed_.data() + static_cast<std::size_t>(words) * y;
        for (int x = 0; x < extent.width; ++x)
            row[x] = ((bits[x / 64] >> (x % 64)) & 1U) ? 255 : 0;
    }
    cv::findContours(binary, this->paths_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
}

const std::vector<photo::Quad>& ExposureBracketCandidates::find(
        const cv::Mat& image, const CpuExposureBracketOptions& options, int cells_across,
        int border_cells, DistantPrintRegions* regions, RepeatedPrintProposals* repeated,
        std::vector<cv::Rect>* pooled_bounds) {
    this->quads_.clear();
    if (options.mask_count_ == 0)
        return this->quads_;
    const auto& tiles = options.native_tiles_;
    const auto emit = [&](const std::vector<cv::Point>& path, int minimum_side, int stride,
                          int row_stride) {
        photo::CandidateQuad candidate;
        if (!photo::sampled_quad<kExposureContourCapacity>(path, minimum_side, .055F,
                                                           this->polygon_, candidate))
            return;
        if (regions && tiles) {
            const auto& bounds = candidate.bounds_;
            regions->add(
                    {bounds.x, bounds.y * row_stride, bounds.width, bounds.height * row_stride});
        }
        auto quad = photo::source_corners(candidate, image.size(), {}, {stride, row_stride},
                                          (stride - 1) / 2);
        const int minimum_extent =
                std::min(candidate.bounds_.width * stride, candidate.bounds_.height * row_stride);
        if (!supports_native_quad(image, quad, minimum_extent, regions, repeated) ||
            !fit_exposure_quad(image, options, .5F * border_cells / cells_across, quad))
            return;
        this->quads_.push_back(quad);
    };
    if (tiles) {
        constexpr int kTileRowStride = 2;
        const auto config = native_tile_components(*tiles, options.thresholds_[0], repeated);
        this->extract_native_tiles(image, *tiles, config, pooled_bounds);
        for (const auto& path : this->paths_) {
            record_oblique(path, kTileRowStride, repeated);
            emit(path, config.minimum_quad_side_samples_, 1, kTileRowStride);
        }
    } else {
        this->find_fixed(image, options, emit);
    }
    return this->quads_;
}

const std::vector<square_tag::Quad>& ExposureBracketCandidates::find_window(
        const cv::Mat& image, cv::Rect window, const CpuExposureBracketOptions& options,
        int cells_across, int border_cells) {
    this->quads_.clear();
    this->native_mask_.build_window(image, window, *options.native_tiles_, this->window_packed_);
    constexpr int padding = 2;
    const cv::Point low(window.x == 0 ? 0 : padding, window.y == 0 ? 0 : padding);
    const cv::Point high(window.br().x == image.cols ? window.width : window.width - padding,
                         window.br().y == image.rows ? window.height : window.height - padding);
    const cv::Rect enclosure(low, high);
    const photo::ComponentBounds support{nullptr, &enclosure};
    const auto config =
            native_tile_components(*options.native_tiles_, options.thresholds_[0], nullptr);
    this->components_.extract_packed(window.size(), this->window_packed_, config, this->paths_,
                                     nullptr, &support);
    for (const auto& path : this->paths_) {
        photo::CandidateQuad candidate;
        if (!photo::sampled_quad<kExposureContourCapacity>(path, config.minimum_quad_side_samples_,
                                                           .055F, this->polygon_, candidate))
            continue;
        auto quad = photo::source_corners(candidate, image.size(), window.tl(), {1, 1}, 0);
        if (supports_native_quad(image, quad, 0, nullptr, nullptr) &&
            fit_exposure_quad(image, options, .5F * border_cells / cells_across, quad))
            this->quads_.push_back(quad);
    }
    return this->quads_;
}

bool ExposureBracketCandidates::pack_fixed_pair(const cv::Mat& image,
                                                const CpuExposureBracketOptions& options,
                                                int stride, int threshold) {
    return stride == 4 && options.mask_count_ == 3 && options.sample_strides_px_[2] == 4 &&
           photo::ComponentCandidates::pack_exposure_pair(image, threshold, options.thresholds_[2],
                                                          this->packed_, this->paired_mask_);
}

template <class Proposal>
void ExposureBracketCandidates::find_fixed(const cv::Mat& image,
                                           const CpuExposureBracketOptions& options,
                                           const Proposal& propose) {
    bool has_paired_mask = false;
    for (std::size_t pass = 0; pass < static_cast<std::size_t>(options.mask_count_); ++pass) {
        const int stride = options.sample_strides_px_[pass];
        const int threshold = options.thresholds_[pass];
        apriltag_small_cpu::ComponentConfig config;
        config.sample_stride_px_ = stride;
        config.threshold_ = threshold;
        config.maximum_aspect_ratio_ = options.maximum_component_aspect_;
        const cv::Size size((image.cols + stride - 1) / stride, (image.rows + stride - 1) / stride);
        const auto emit = [&](const std::vector<cv::Point>& path) {
            propose(path, config.minimum_quad_side_samples_, stride, stride);
        };
        if (size.width >= 32768 || size.height >= 32768) {
            // The packed run labels require a smaller sampled dimension.
            cv::findContours(this->mask_.build_components(image, config), this->paths_,
                             cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        } else if (pass == 1) {
            const auto begin = this->quads_.size();
            has_paired_mask = this->pack_fixed_pair(image, options, stride, threshold);
            if (has_paired_mask || photo::ComponentCandidates::pack_trace_samples(
                                           image, threshold, stride, this->packed_))
                this->scanner_.for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(size, this->packed_,
                                                                              emit);
            else
                this->scanner_.for_each<cv::CHAIN_APPROX_SIMPLE, true>(
                        this->mask_.build_components(image, config), true, emit);
            // Match the RETR_LIST ordering used by the ArUco grouping stage.
            std::reverse(this->quads_.begin() + static_cast<std::ptrdiff_t>(begin),
                         this->quads_.end());
            continue;
        } else {
            if (has_paired_mask)
                this->components_.extract_packed(size, this->paired_mask_, config, this->paths_,
                                                 nullptr);
            else
                this->components_.extract_sampled(image, config, this->mask_, this->paths_);
        }
        for (const auto& path : this->paths_)
            emit(path);
    }
}
}  // namespace detail
}  // namespace aruco3cuda::cpu
