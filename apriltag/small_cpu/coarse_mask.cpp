// SPDX-License-Identifier: Apache-2.0
#include "coarse_mask.hpp"
#include "../../cpu/square_tag_sampling.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

using Byte = std::uint8_t;

struct SampleGrid {
    explicit SampleGrid(const cv::Mat& source, int stride)
        : source_(source),
          stride_(stride),
          center_((stride - 1) / 2),
          size_((source.cols + stride - 1) / stride, (source.rows + stride - 1) / stride) {}

    const Byte* row(int y) const {
        return this->source_.ptr<Byte>(
                std::min(y * this->stride_ + this->center_, this->source_.rows - 1));
    }

    int column(int x) const {
        return std::min(x * this->stride_ + this->center_, this->source_.cols - 1);
    }

    const cv::Mat& source_;
    const int stride_;
    const int center_;
    const cv::Size size_;
};

template <int Stride, bool DarkMask>
void sample_interleaved(const cv::Mat& gray, cv::Mat& sampled, int level) {
    constexpr int center = (Stride - 1) / 2;
#if CV_SIMD128
    const auto threshold = cv::v_setall_u8(static_cast<Byte>(level));
    constexpr int lanes = 16;
    // Read only complete interleaved groups, including for pitched ROIs.
    const int vector_end = gray.cols / Stride;
#endif
    for (int y = 0; y < sampled.rows; ++y) {
        const auto* source = gray.ptr<Byte>(std::min(Stride * y + center, gray.rows - 1));
        auto* output = sampled.ptr<Byte>(y);
        int x = 0;
#if CV_SIMD128
        for (; x + lanes <= vector_end; x += lanes) {
            auto samples = square_tag::sample_center_lanes<Stride>(source + Stride * x);
            if constexpr (DarkMask)
                samples = cv::v_le(samples, threshold);
            cv::v_store(output + x, samples);
        }
#endif
        for (; x < sampled.cols; ++x) {
            const Byte value = source[std::min(Stride * x + center, gray.cols - 1)];
            output[x] = DarkMask ? (value <= level ? 255 : 0) : value;
        }
    }
}

template <bool DarkMask = false>
void sample_gray(const SampleGrid& grid, cv::Mat& sampled, int level = 0) {
    sampled.create(grid.size_, CV_8UC1);
    if (grid.stride_ == 2) {
        sample_interleaved<2, DarkMask>(grid.source_, sampled, level);
        return;
    }
    if (grid.stride_ == 3) {
        sample_interleaved<3, DarkMask>(grid.source_, sampled, level);
        return;
    }
    for (int y = 0; y < grid.size_.height; ++y) {
        const Byte* source = grid.row(y);
        Byte* output = sampled.ptr<Byte>(y);
        for (int x = 0; x < grid.size_.width; ++x) {
            const Byte value = source[grid.column(x)];
            output[x] = DarkMask ? (value <= level ? 255 : 0) : value;
        }
    }
}

void fixed_dark_mask(const SampleGrid& grid, int level, const cv::Rect& area, cv::Mat& output) {
    if (area.empty()) {
        output.release();
        return;
    }
    const int stride = grid.stride_;
    const cv::Rect source(area.x * stride, area.y * stride, area.width * stride,
                          area.height * stride);
    const cv::Mat patch = grid.source_(source & cv::Rect({}, grid.source_.size()));
    sample_gray<true>(SampleGrid(patch, stride), output, level);
    cv::erode(output, output, cv::Mat());
    // Internal crop boundaries must stay clear for the contour tracer.
    if (area.x > 0)
        output.col(0).setTo(0);
    if (area.br().x < grid.size_.width)
        output.col(area.width - 1).setTo(0);
    if (area.y > 0)
        output.row(0).setTo(0);
    if (area.br().y < grid.size_.height)
        output.row(area.height - 1).setTo(0);
}

// A tile below the contrast threshold contributes only zeros. One additional
// tile around the nonzero support preserves the original erosion neighborhood
// and the isolated zero border for subsequent contour tracing.
cv::Rect active_tile_region(const cv::Mat& ranges, int contrast) {
    const cv::Rect full(0, 0, ranges.cols, ranges.rows);
    cv::Rect support;
    for (int y = 0; y < ranges.rows; ++y) {
        const auto* row = ranges.ptr<cv::Vec2b>(y);
        for (int x = 0; x < ranges.cols; ++x)
            if (255 - row[x][1] - row[x][0] >= contrast)
                support |= cv::Rect(x, y, 1, 1);
    }
    if (support.empty())
        return {};
    const auto region = (support + cv::Size(2, 2) - cv::Point(1, 1)) & full;
    // A near-full crop saves little scanning and can resize both contour workspaces
    // on successive frames. Reuse the full raster beyond the fixed-mask crossover.
    return std::int64_t{region.area()} * 5 >= std::int64_t{full.area()} * 4 ? full : region;
}

cv::Range dark_span(const Byte* row, int end, int level) {
    int first = 0;
    while (first < end && row[first] > level)
        ++first;
    if (first == end)
        return {};
    while (row[end - 1] > level)
        --end;
    return {first, end};
}

// A nonzero eroded pixel has dark samples in every row of its 3x3 neighborhood.
// Sample one row in three, including the clamped bottom edge. The dark support
// on those complete source rows conservatively bounds all surviving pixels.
cv::Rect fixed_region(const SampleGrid& grid, int level) {
    const int width = grid.size_.width, height = grid.size_.height;
    const cv::Rect full({}, grid.size_);
    if (width < 32 || height < 32)
        return full;
    int left = width, right = 0, top = height, bottom = 0;
    const int probes = (height + 2) / 3;
    for (int i = 0; i < probes; ++i) {
        // Alternating ends abandons the crop early for broad, textured fields.
        const int index = i % 2 ? probes - 1 - i / 2 : i / 2;
        const int y = std::min(1 + 3 * index, height - 1);
        const auto span = dark_span(grid.row(y), grid.source_.cols, level);
        if (span.empty())
            continue;
        left = std::min(left, span.start / grid.stride_);
        right = std::max(right, (span.end - 1) / grid.stride_ + 1);
        top = std::min(top, y);
        bottom = std::max(bottom, y + 1);
        if (std::int64_t{right - left} * (bottom - top) * 5 >= std::int64_t{width} * height * 4)
            return full;
    }
    if (left >= right)
        return {};
    // One sample covers the radius to the nearest probe, one covers the
    // neighborhood, and one remains as an isolated zero boundary for tracing.
    constexpr int kPadding = 3;
    return (cv::Rect(left, top, right - left, bottom - top) + cv::Size(2 * kPadding, 2 * kPadding) -
            cv::Point(kPadding, kPadding)) &
           full;
}

}  // namespace

int CoarseMask::component_threshold(const cv::Mat& gray, const ComponentConfig& config) {
    if (!config.exposure_)
        return config.threshold_;

    const auto& exposure = *config.exposure_;
    std::array<int, 256> histogram{};
    std::int64_t samples = 0;
    for (int y = 7; y < gray.rows; y += 29) {
        const auto* row = gray.ptr<Byte>(y);
        for (int x = 11; x < gray.cols; x += 31) {
            ++histogram[row[x]];
            ++samples;
        }
    }
    if (samples == 0)
        return config.threshold_;

    const auto low_rank = (20 * samples + 99) / 100;
    const auto high_rank = (90 * samples + 99) / 100;
    if (std::accumulate(histogram.begin(), histogram.begin() + exposure.minimum_low_percentile_,
                        std::int64_t{0}) >= low_rank)
        return config.threshold_;

    std::int64_t cumulative = 0;
    int highlight = 0;
    for (; highlight < static_cast<int>(histogram.size()); ++highlight) {
        cumulative += histogram[highlight];
        if (cumulative >= high_rank)
            break;
    }
    const int extra = std::clamp(
            (highlight - exposure.highlight_reference_) * exposure.adjustment_percent_ / 100, 0,
            exposure.maximum_adjustment_);
    return std::min(255, config.threshold_ + extra);
}

namespace {

// A negative level selects adaptive thresholding for dim images.
int fixed_level(const SampleGrid& grid, const Config& config, const CoarseConfig& coarse) {
    int dim = 0, bright = 0, samples = 0;
    for (int y = 5; y < grid.size_.height; y += 13) {
        const Byte* row = grid.row(y);
        for (int x = 5; x < grid.size_.width; x += 17) {
            const int level = row[grid.column(x)];
            dim += level < coarse.dim_sample_floor_;
            bright += level >= config.bright_sample_floor_;
            ++samples;
        }
    }
    if (dim * 100 > samples * coarse.dim_sample_percentage_)
        return -1;
    return bright * 100 > samples * config.bright_sample_percentage_ ? config.bright_threshold_
                                                                     : config.dark_threshold_;
}

cv::Rect tile_bounds(int x, int y, int side, cv::Size size) {
    return cv::Rect(x * side, y * side, side, side) & cv::Rect({}, size);
}

void tile_extrema(const cv::Mat& samples, int side, cv::Mat& ranges) {
    ranges.create((samples.rows + side - 1) / side, (samples.cols + side - 1) / side, CV_8UC2);
    for (int y = 0; y < ranges.rows; ++y) {
        auto* row = ranges.ptr<cv::Vec2b>(y);
        for (int x = 0; x < ranges.cols; ++x) {
            const auto tile = tile_bounds(x, y, side, samples.size());
            Byte low = 255, high = 0;
            for (int j = tile.y; j < tile.br().y; ++j) {
                const auto* line = samples.ptr<Byte>(j);
                for (int i = tile.x; i < tile.br().x; ++i) {
                    low = std::min(low, line[i]);
                    high = std::max(high, line[i]);
                }
            }
            // Complement maxima so a single erosion combines both extrema.
            row[x] = {low, static_cast<Byte>(255 - high)};
        }
    }
}

void threshold_tile(const cv::Mat& samples, cv::Mat& binary, cv::Rect tile, cv::Point origin,
                    cv::Vec2b range, int contrast) {
    const int low = range[0], high = 255 - range[1];
    const int threshold = high - low >= contrast ? (low + high) / 2 : -1;
    for (int y = tile.y; y < tile.br().y; ++y) {
        const auto* source = samples.ptr<Byte>(y) + tile.x;
        auto* output = binary.ptr<Byte>(y - origin.y) + (tile.x - origin.x);
        for (int x = 0; x < tile.width; ++x)
            output[x] = source[x] <= threshold ? 255 : 0;
    }
}

}  // namespace

const cv::Mat& CoarseMask::build(const cv::Mat& gray, const Config& config,
                                 const CoarseConfig& coarse, cv::Point* sample_origin,
                                 bool bound_adaptive) {
    if (sample_origin)
        *sample_origin = {};
    const SampleGrid grid(gray, coarse.sample_stride_px_);
    const int level = fixed_level(grid, config, coarse);
    if (level >= 0) {
        const auto area = sample_origin ? fixed_region(grid, level) : cv::Rect({}, grid.size_);
        fixed_dark_mask(grid, level, area, this->eroded_);
        if (sample_origin)
            *sample_origin = area.tl();
        return this->eroded_;
    }
    sample_gray(grid, this->sampled_);
    this->threshold_tiles(coarse, bound_adaptive ? sample_origin : nullptr);
    if (this->binary_.empty()) {
        this->eroded_.release();
        return this->eroded_;
    }
    cv::erode(this->binary_, this->eroded_, cv::Mat());
    return this->eroded_;
}

void CoarseMask::threshold_tiles(const CoarseConfig& config, cv::Point* sample_origin) {
    const int side = config.tile_side_samples_, contrast = config.tile_minimum_contrast_;
    tile_extrema(this->sampled_, side, this->extrema_);
    cv::erode(this->extrema_, this->neighboring_extrema_, cv::Mat());
    const auto& ranges = this->neighboring_extrema_;
    const auto tiles =
            sample_origin ? active_tile_region(ranges, contrast) : cv::Rect({}, ranges.size());
    if (tiles.empty()) {
        this->binary_.release();
        return;
    }
    const cv::Point origin = tiles.tl() * side;
    if (sample_origin)
        *sample_origin = origin;
    const auto region = cv::Rect(origin, tiles.br() * side) & cv::Rect({}, this->sampled_.size());
    this->binary_.create(region.size(), CV_8UC1);
    for (int y = tiles.y; y < tiles.br().y; ++y) {
        const auto* row = ranges.ptr<cv::Vec2b>(y);
        for (int x = tiles.x; x < tiles.br().x; ++x)
            threshold_tile(this->sampled_, this->binary_,
                           tile_bounds(x, y, side, this->sampled_.size()), origin, row[x],
                           contrast);
    }
}

const cv::Mat& CoarseMask::build_components(const cv::Mat& gray, const ComponentConfig& config) {
    const SampleGrid grid(gray, config.sample_stride_px_);
    const int side = config.local_midrange_side_samples_;
    if (side != 0) {
        sample_gray(grid, this->sampled_);
        this->local_mask_.apply(this->sampled_, side, config.local_midrange_offset_, this->binary_);
        return this->binary_;
    }
    const int level = component_threshold(gray, config);
    sample_gray<true>(grid, this->binary_, level);
    return this->binary_;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
