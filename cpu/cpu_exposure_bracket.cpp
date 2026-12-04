// SPDX-License-Identifier: Apache-2.0
#include "cpu_distant_print_options.hpp"
#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_repeated_print_search.hpp"

#include "cpu_detector.hpp"
#include "cpu_gray_bits.hpp"
#include "geometry.hpp"
#include "sampled_quad.hpp"
#include "tag_decode.hpp"

#include <limits>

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

bool valid_exposure_bracket(const CpuExposureBracketOptions& options) {
    if (options.native_tiles_) {
        const auto& k = *options.native_tiles_;
        if (k.tile_side_px_ < 16 || k.tile_side_px_ > 1024 || k.tile_side_px_ % 16 != 0 ||
            k.dim_contrast_floor_ < 1 || k.dim_contrast_floor_ > k.contrast_floor_ ||
            k.contrast_floor_ > 255 || k.minimum_component_side_ < 3 ||
            k.minimum_component_side_ > k.maximum_component_side_ ||
            k.maximum_component_side_ >= 32768 ||
            !(k.maximum_component_aspect_ >= 1 && k.maximum_component_aspect_ < 32768) ||
            !(k.minimum_component_fill_ >= 0 &&
              k.minimum_component_fill_ < k.maximum_component_fill_ &&
              k.maximum_component_fill_ <= 1) ||
            !(k.minimum_quad_hull_ratio_ >= 0 && k.minimum_quad_hull_ratio_ < 1) ||
            !(k.short_fit_max_diagonal_px_ >= 0 && k.short_fit_max_diagonal_px_ < 65536) ||
            !(k.subpixel_max_diagonal_px_ >= 0 && k.subpixel_max_diagonal_px_ < 65536) ||
            k.subpixel_max_code_errors_ < 0 || k.subpixel_max_code_errors_ > 5 ||
            k.subpixel_max_border_errors_ < 0 || k.subpixel_max_border_errors_ > 28)
            return false;
    }
    const auto& t = options.thresholds_;
    return options.maximum_component_aspect_ >= 1. && options.maximum_component_aspect_ < 32768. &&
           options.prefit_stride_px_ >= 0 && options.prefit_stride_px_ <= 4 &&
           options.mask_count_ >= 1 && options.mask_count_ <= 3 && t[0] >= 0 && t[0] < t[1] &&
           t[1] < t[2] && t[2] <= 255 &&
           std::all_of(options.sample_strides_px_.begin(), options.sample_strides_px_.end(),
                       [](int stride) { return stride >= 2 && stride <= 4; }) &&
           options.minimum_ring_matches_ >= 1 && options.minimum_ring_matches_ <= 32 &&
           options.minimum_ring_contrast_ > 0 && options.minimum_ring_contrast_ <= 255;
}

std::optional<std::uint64_t> read_small_tag36h11(const cv::Mat& gray,
                                                 const std::vector<cv::Point2f>& corners,
                                                 const CpuNativeTileOptions& options,
                                                 int border_error_limit) {
    if (corners.size() != 4)
        return std::nullopt;
    photo::Quad quad;
    std::copy_n(corners.begin(), 4, quad.begin());
    const float limit = options.subpixel_max_diagonal_px_ * options.subpixel_max_diagonal_px_;
    const auto diagonal_a = quad[0] - quad[2], diagonal_b = quad[1] - quad[3];
    if (diagonal_a.dot(diagonal_a) > limit || diagonal_b.dot(diagonal_b) > limit)
        return std::nullopt;
    photo::Projection projection;
    if (!photo::project(quad, projection))
        return std::nullopt;

    std::array<float, 64> cells;
    float low = 255, high = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const float value = projection.sample(gray, (x + .5F) / 8, (y + .5F) / 8);
            if (value < 0)
                return std::nullopt;
            cells[y * 8 + x] = value;
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    if (high - low < static_cast<float>(options.dim_contrast_floor_))
        return std::nullopt;
    float threshold = (low + high) * .5F;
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
            const int index = (y - 1) * 6 + x - 1;
            const int base = index / 8 * 8;
            const int bit = base + std::min(8, 36 - base) - 1 - index % 8;
            word |= std::uint64_t{1} << bit;
        }
    }
    return word;
}

namespace {
bool exposure_quad(const std::vector<cv::Point>& path, int minimum_side,
                   std::vector<cv::Point>& polygon, photo::CandidateQuad& quad) {
    constexpr float tolerance = .055F;
    constexpr int capacity = 512;
    if (path.size() < 4)
        return false;
    if (path.size() > capacity)
        return photo::sampled_quad(path, minimum_side, tolerance, polygon, quad);

    auto low = path.front(), high = low;
    for (const auto& point : path) {
        low.x = std::min(low.x, point.x);
        low.y = std::min(low.y, point.y);
        high.x = std::max(high.x, point.x);
        high.y = std::max(high.y, point.y);
    }
    // arcLength and contourArea convert integer coordinates to float.
    constexpr int exact_float_integer = 1 << std::numeric_limits<float>::digits;
    if (high.x > exact_float_integer || high.y > exact_float_integer)
        return photo::sampled_quad(path, minimum_side, tolerance, polygon, quad);
    const cv::Rect bounds(low, cv::Point(high.x + 1, high.y + 1));
    if (std::min(bounds.width, bounds.height) < minimum_side)
        return false;
    if (std::max(bounds.width, bounds.height) > photo::kClosedPathMaximumExtent)
        return photo::sampled_quad(path, minimum_side, tolerance, polygon, quad);

    // OpenCV adds the float length of each closed edge to a double total.
    double perimeter = 0;
    auto previous = path.back();
    for (const auto& point : path) {
        const auto delta = point - previous;
        const float dx = static_cast<float>(delta.x), dy = static_cast<float>(delta.y);
        perimeter += static_cast<double>(std::sqrt(dx * dx + dy * dy));
        previous = point;
    }
    const double epsilon = static_cast<double>(tolerance) * perimeter;
    if (path.size() == 4) {
        if (!photo::approximate_closed_bounded<4, 4, 4>(path, epsilon, polygon))
            return false;
    } else if (path.size() <= photo::kClosedPathMaximumVertices) {
        if (!photo::approximate_closed_quad(path, epsilon, polygon))
            return false;
    } else if (!photo::approximate_closed_bounded<4, 4, capacity>(path, epsilon, polygon)) {
        return false;
    }

    int winding = 0;
    for (int i = 0; i < 4; ++i) {
        const auto edge = polygon[(i + 1) % 4] - polygon[i];
        const auto next = polygon[(i + 2) % 4] - polygon[(i + 1) % 4];
        const int cross = edge.x * next.y - edge.y * next.x;
        const int turn = (cross > 0) - (cross < 0);
        if (turn == 0 || (winding != 0 && turn != winding))
            return false;
        winding = turn;
    }
    if (winding < 0)
        std::reverse(polygon.begin(), polygon.end());
    quad.bounds_ = bounds;
    std::copy_n(polygon.begin(), 4, quad.corners_.begin());
    return true;
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
// The two stride-four exposure passes share the sampled pixels. Their
// thresholds and the order of their contour/component searches stay distinct.
bool pack_exposure_pair(const cv::Mat& image, int low, int high, std::vector<std::uint64_t>& first,
                        std::vector<std::uint64_t>& second) {
    if (image.cols < 256)
        return false;
    const int width = (image.cols + 3) / 4;
    const int height = (image.rows + 3) / 4;
    const int words = (width + 63) / 64;
    first.resize(static_cast<std::size_t>(words) * height);
    second.resize(first.size());
    const GrayComparisonBits pack;
    const auto low_limit = vdupq_n_u8(static_cast<std::uint8_t>(low));
    const auto high_limit = vdupq_n_u8(static_cast<std::uint8_t>(high));
    for (int y = 0; y < height; ++y) {
        const auto* row = image.ptr<std::uint8_t>(std::min(4 * y + 1, image.rows - 1));
        auto* low_row = first.data() + static_cast<std::size_t>(y) * words;
        auto* high_row = second.data() + static_cast<std::size_t>(y) * words;
        int x = 0;
        for (; image.cols - 4 * x >= 256; x += 64) {
            const auto* p = row + 4 * x;
            const auto a = vld4q_u8(p).val[1], b = vld4q_u8(p + 64).val[1];
            const auto c = vld4q_u8(p + 128).val[1], d = vld4q_u8(p + 192).val[1];
            const auto select = [&](uint8x16_t limit) {
                return pack.pack(vcleq_u8(a, limit), vcleq_u8(b, limit), vcleq_u8(c, limit),
                                 vcleq_u8(d, limit));
            };
            low_row[x / 64] = select(low_limit);
            high_row[x / 64] = select(high_limit);
        }
        if (x < width) {
            std::uint64_t lo = 0, hi = 0;
            for (int i = x; i < width; ++i) {
                const int value = row[std::min(4 * i + 1, image.cols - 1)];
                lo |= std::uint64_t(value <= low) << (i - x);
                hi |= std::uint64_t(value <= high) << (i - x);
            }
            low_row[x / 64] = lo;
            high_row[x / 64] = hi;
        }
    }
    return true;
}
#endif
}  // namespace
void ExposureBracketCandidates::find(const cv::Mat& image, const CpuExposureBracketOptions& options,
                                     int cells_across, int border_cells,
                                     std::vector<std::vector<cv::Point2f>>& candidates,
                                     std::vector<std::vector<cv::Point>>& contours,
                                     DistantPrintRegions* regions,
                                     RepeatedPrintProposals* repeated) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    std::vector<std::uint64_t> last_mask;
#endif
    for (std::size_t pass = 0; pass < static_cast<std::size_t>(options.mask_count_); ++pass) {
        apriltag_small_cpu::ComponentConfig config;
        const auto& tiles = options.native_tiles_;
        const int stride = tiles ? 1 : options.sample_strides_px_[pass];
        const int row_stride = tiles ? 2 : stride;
        config.maximum_aspect_ratio_ = options.maximum_component_aspect_;
        if (tiles) {
            config.minimum_quad_side_samples_ = tiles->minimum_component_side_;
            config.maximum_quad_side_samples_ = tiles->maximum_component_side_;
            config.maximum_aspect_ratio_ = tiles->maximum_component_aspect_;
            config.minimum_fill_ratio_ = tiles->minimum_component_fill_;
            config.maximum_fill_ratio_ = tiles->maximum_component_fill_;
            config.minimum_quad_hull_ratio_ = tiles->minimum_quad_hull_ratio_;
        }
        if (tiles && repeated) {
            // One mask row represents two native rows. A strongly foreshortened print
            // can occupy only three samples on its short axis.
            config.minimum_quad_side_samples_ = 3;
            config.maximum_aspect_ratio_ =
                    static_cast<double>(repeated->options_.oblique_maximum_aspect_);
            config.hull_tolerance_ratio_ = repeated->options_.oblique_hull_tolerance_;
        }
        const int threshold = options.thresholds_[pass];
        config.sample_stride_px_ = stride;
        config.threshold_ = threshold;
        const cv::Size size((image.cols + stride - 1) / stride, (image.rows + stride - 1) / stride);
        const auto emit = [&](const std::vector<cv::Point>& path) {
            photo::CandidateQuad candidate;
            if (!exposure_quad(path, config.minimum_quad_side_samples_, polygon_, candidate))
                return;
            if (regions && tiles) {
                const auto& b = candidate.bounds_;
                regions->add({b.x, b.y * row_stride, b.width, b.height * row_stride});
            }
            photo::Quad quad;
            const int center = (stride - 1) / 2;
            for (std::size_t i = 0; i < quad.size(); ++i) {
                const auto& p = candidate.corners_[i];
                quad[i] = cv::Point2f(
                        static_cast<float>(std::min(p.x * stride + center, image.cols - 1)),
                        static_cast<float>(std::min(p.y * row_stride + center, image.rows - 1)));
            }
            for (std::size_t i = 0; i < quad.size(); ++i)
                if (photo::length(quad[i] - quad[(i + 1) % 4]) < 6.0F)
                    return;
            if (repeated &&
                std::any_of(repeated->known_.begin(), repeated->known_.end(),
                            [&](const photo::Quad& seed) {
                                const float radius = .10F * photo::length(seed[0] - seed[2]);
                                return photo::close_quad(quad, seed, radius, radius, true);
                            }))
                return;
            if (regions &&
                !regions->supports_payload(image, quad,
                                           std::min(candidate.bounds_.width * stride,
                                                    candidate.bounds_.height * row_stride)))
                return;
            if (options.prefit_stride_px_ > 0)
                photo::refine_quad(image, quad, false, options.prefit_stride_px_);
            photo::Projection projection;
            photo::Plane dark, light;
            const float inset = 0.5F * border_cells / cells_across;
            if (!photo::sample_border_planes(image, quad, inset, options.minimum_ring_matches_,
                                             options.minimum_ring_contrast_, projection, dark,
                                             light))
                return;
            const int fit_stride =
                    tiles && photo::length(quad[0] - quad[2]) <= tiles->short_fit_max_diagonal_px_
                            ? 1
                            : 0;
            if (options.prefit_stride_px_ == 0)
                photo::refine_quad(image, quad, false, fit_stride);
            candidates.emplace_back(quad.begin(), quad.end());
            contours.emplace_back(quad.begin(), quad.end());
        };
        if (tiles) {
            const auto extent = native_mask_.build(image, *tiles, packed_);
            if (extent.width < 32768 && extent.height < 32768) {
                components_.extract_packed(extent, packed_, config, paths_, nullptr);
            } else {
                cv::Mat binary(extent, CV_8UC1);
                const int words = (extent.width + 63) / 64;
                for (int y = 0; y < extent.height; ++y) {
                    auto* row = binary.ptr<std::uint8_t>(y);
                    const auto* bits = packed_.data() + static_cast<std::size_t>(words) * y;
                    for (int x = 0; x < extent.width; ++x)
                        row[x] = ((bits[x / 64] >> (x % 64)) & 1U) ? 255 : 0;
                }
                cv::findContours(binary, paths_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
            }
            for (const auto& path : paths_) {
                if (repeated && path.size() == 4) {
                    const auto bounds = cv::boundingRect(path);
                    const auto& limits = repeated->options_;
                    if (bounds.width >= limits.oblique_minimum_aspect_ * bounds.height &&
                        bounds.width >= limits.oblique_minimum_width_px_ &&
                        bounds.width <= limits.oblique_maximum_width_px_) {
                        photo::Quad quad;
                        for (int i = 0; i < 4; i++)
                            quad[i] = {float(path[i].x), float(path[i].y * row_stride)};
                        if (photo::cross(quad[1] - quad[0], quad[2] - quad[1]) < 0)
                            std::swap(quad[1], quad[3]);
                        repeated->oblique_.push_back(quad);
                    }
                }
                emit(path);
            }
            return;
        }
        if (size.width >= 32768 || size.height >= 32768) {
            // The packed run labels require a smaller sampled dimension.
            cv::findContours(mask_.build_components(image, config), paths_, cv::RETR_LIST,
                             cv::CHAIN_APPROX_SIMPLE);
            for (const auto& path : paths_)
                emit(path);
        } else if (pass == 1) {
            const auto begin = candidates.size();
#if defined(__aarch64__) && defined(__AARCH64EL__)
            const bool paired = stride == 4 && options.mask_count_ == 3 &&
                                options.sample_strides_px_[2] == stride &&
                                pack_exposure_pair(image, threshold, options.thresholds_[2],
                                                   packed_, last_mask);
#else
            constexpr bool paired = false;
#endif
            if (paired ||
                photo::ComponentCandidates::pack_trace_samples(image, threshold, stride, packed_))
                scanner_.for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(size, packed_, emit);
            else
                scanner_.for_each<cv::CHAIN_APPROX_SIMPLE, true>(
                        mask_.build_components(image, config), true, emit);
            // Match the RETR_LIST ordering used by the ArUco grouping stage.
            std::reverse(candidates.begin() + static_cast<std::ptrdiff_t>(begin), candidates.end());
            std::reverse(contours.begin() + static_cast<std::ptrdiff_t>(begin), contours.end());
        } else {
#if defined(__aarch64__) && defined(__AARCH64EL__)
            if (!last_mask.empty()) {
                components_.extract_packed(size, last_mask, config, paths_, nullptr);
            } else
#endif
            {
                if (stride == 2 && photo::ComponentCandidates::native_stride2_available(image.cols))
                    components_.extract_native_stride2(image, threshold, config, paths_);
                else if (photo::ComponentCandidates::pack_trace_samples(image, threshold, stride,
                                                                        packed_))
                    components_.extract_packed(size, packed_, config, paths_, nullptr);
                else
                    components_.extract(mask_.build_components(image, config), config, paths_);
            }
            for (const auto& path : paths_)
                emit(path);
        }
    }
}
}  // namespace detail
}  // namespace aruco3cuda::cpu
