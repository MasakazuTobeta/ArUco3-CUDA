// SPDX-License-Identifier: Apache-2.0
#include "cpu_video_detector.hpp"

#include "cpu_boundary_search.hpp"
#include "cpu_video_sampling.hpp"
#include "small_tag_refinement.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace aruco3cuda::cpu {
namespace {

Status failure(Status status, const char* message, std::string* out_message) {
    if (out_message != nullptr)
        *out_message = message;
    return status;
}

bool valid_image(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC1 || image.dims != 2 || image.cols > 65536 ||
        image.rows > 65536 ||
        image.total() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return false;
    const auto start = reinterpret_cast<std::uintptr_t>(image.data);
    const auto end = reinterpret_cast<std::uintptr_t>(image.dataend);
    const auto width = static_cast<std::size_t>(image.cols);
    const auto last_row = static_cast<std::size_t>(image.rows - 1);
    return image.step[1] == 1U && image.step[0] >= width && end >= start && end - start >= width &&
           (last_row == 0U || image.step[0] <= (end - start - width) / last_row);
}

cv::Rect expand(const cv::Rect& rectangle, int padding, const cv::Rect& frame) {
    return (rectangle + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) & frame;
}

struct SearchRegion {
    cv::Rect bounds_;
    cv::Rect weak_tiles_;
};

// Merge before applying the region budget. Overlapping searches would discover duplicate
// detections and could handle a shared marker with different crop geometry.
bool add_region(std::vector<SearchRegion>* regions, cv::Rect rectangle,
                const CpuVideoOptions& options, double area_limit, cv::Rect weak_tiles = {}) {
    for (std::size_t i = 0; i < regions->size();) {
        if (((*regions)[i].bounds_ & rectangle).empty()) {
            ++i;
            continue;
        }
        rectangle |= (*regions)[i].bounds_;
        weak_tiles |= (*regions)[i].weak_tiles_;
        (*regions)[i] = regions->back();
        regions->pop_back();
        i = 0;
    }
    regions->push_back({rectangle, weak_tiles});
    if (regions->size() > options.max_rois_)
        return false;
    double area = 0.0;
    for (const auto& region : *regions)
        area += static_cast<double>(region.bounds_.area());
    return area <= area_limit;
}

// Each group of four bits holds a tile row. Mark the starts of straight
// four-sample runs and 2x2 squares within each tile. Missing rows are zero.
unsigned patch_starts(const std::array<unsigned, 4>& rows) {
    unsigned squares = 0U;
    unsigned horizontal = 0U;
    unsigned vertical = 0xffffU;
    unsigned above = 0U;
    for (const unsigned below : rows) {
        const unsigned stacked = above & below;
        squares |= stacked & (stacked >> 1U);
        const unsigned pair = below & (below >> 1U);
        horizontal |= pair & (pair >> 2U);
        vertical &= below;
        above = below;
    }
    return vertical | (squares & 0x7777U) | (horizontal & 0x1111U);
}

// Two neighboring weak changes can support an entry among stationary pixels.
bool same_sign_pair(const std::array<unsigned, 4>& rows) {
    unsigned above = 0U;
    for (unsigned below : rows) {
        if ((below & ((below << 1U) | above)) != 0U)
            return true;
        above = below;
    }
    return false;
}

// Probe evenly spaced samples before relaxing the tile cluster requirement.
// A dense source of sensor grain or block offsets rarely leaves these pairs identical.
bool mostly_unchanged(const cv::Mat& current, const cv::Mat& previous) {
    int varied = 0;
    const int nx = std::min(8, current.cols), ny = std::min(8, current.rows);
    const int limit = nx * ny / 16;
    for (int iy = 0; iy < ny; ++iy) {
        const int y = (2 * iy + 1) * current.rows / (2 * ny);
        const auto* now = current.ptr<std::uint8_t>(y);
        const auto* prior = previous.ptr<std::uint8_t>(y);
        for (int ix = 0; ix < nx; ++ix) {
            const int x = (2 * ix + 1) * current.cols / (2 * nx);
            if (now[x] != prior[x] && ++varied > limit)
                return false;
        }
    }
    return true;
}

// A small entry on a quiet background moves a patch of samples together.
// Opposite shifts in its immediate surroundings indicate local flicker.
bool directional_entry(const cv::Mat& current, const cv::Mat& previous, int x, int y,
                       int threshold) {
    int positive = 0, negative = 0, support = 0;
    for (int sy = std::max(0, y - 2); sy < std::min(current.rows, y + 6); ++sy) {
        const auto* now = current.ptr<std::uint8_t>(sy);
        const auto* prior = previous.ptr<std::uint8_t>(sy);
        for (int sx = std::max(0, x - 2); sx < std::min(current.cols, x + 6); ++sx) {
            const int delta = static_cast<int>(now[sx]) - prior[sx];
            positive += delta > 0;
            negative += delta < 0;
            if (positive > 1 && negative > 1)
                return false;
            support += std::abs(delta) >= threshold;
        }
    }
    return support >= 8;
}

// Look for two four-sample patches, one changing in the same direction and
// one quiet. Only unclipped quiet samples rule out a common exposure shift.
bool coherent_change(const cv::Mat& current, const cv::Mat& previous, int x, int x_end, int y,
                     int y_end, int threshold, bool sparse = false) {
    std::array<unsigned, 4> positive{}, negative{}, quiet{};
    bool excludes_brightening = false;
    bool excludes_darkening = false;
    for (int sy = y; sy < y_end; ++sy) {
        const auto row = static_cast<std::size_t>(sy - y);
        const auto* now = current.ptr<std::uint8_t>(sy);
        const auto* prior = previous.ptr<std::uint8_t>(sy);
        for (int sx = x; sx < x_end; ++sx) {
            const int delta = static_cast<int>(now[sx]) - static_cast<int>(prior[sx]);
            const unsigned bit = 1U << (sx - x);
            if (delta >= threshold)
                positive[row] |= bit;
            else if (delta <= -threshold)
                negative[row] |= bit;
            else if (std::abs(delta) <= threshold / 4) {
                quiet[row] |= bit;
                excludes_brightening |= now[sx] < 255;
                excludes_darkening |= now[sx] > 0;
            }
        }
    }
    if (sparse)
        return same_sign_pair(quiet) && ((excludes_brightening && same_sign_pair(positive)) ||
                                         (excludes_darkening && same_sign_pair(negative)));
    return patch_starts(quiet) != 0U && ((excludes_brightening && patch_starts(positive) != 0U) ||
                                         (excludes_darkening && patch_starts(negative) != 0U));
}

// Confirm a local cluster before charging the ROI budget for a weak tile.
bool nearby_support(const cv::Mat& current, const cv::Mat& previous, int x, int y, int threshold) {
    constexpr int kSamplesPerTile = 4;
    constexpr int kNeighborRadius = 2;
    int neighbors = 0;
    for (int sy = std::max(0, y - kNeighborRadius * kSamplesPerTile);
         sy < std::min(current.rows, y + (kNeighborRadius + 1) * kSamplesPerTile);
         sy += kSamplesPerTile) {
        for (int sx = std::max(0, x - kNeighborRadius * kSamplesPerTile);
             sx < std::min(current.cols, x + (kNeighborRadius + 1) * kSamplesPerTile);
             sx += kSamplesPerTile) {
            if ((x != sx || y != sy) &&
                coherent_change(current, previous, sx, std::min(sx + kSamplesPerTile, current.cols),
                                sy, std::min(sy + kSamplesPerTile, current.rows), threshold) &&
                ++neighbors == 2)
                return true;
        }
    }
    return false;
}

// Map nearest-neighbor samples back to source ranges. Each tile checks up to four
// samples per axis and adds context so a changed cell can propose an entire marker.
bool changed_regions(const cv::Mat& current, const cv::Mat& previous, const cv::Rect& frame,
                     const CpuVideoOptions& options, double area_limit,
                     std::vector<SearchRegion>* regions) {
    constexpr int kSamplesPerTile = 4;
    const bool weak_enabled = options.weak_change_threshold_ > 0 &&
                              options.weak_change_threshold_ < options.change_threshold_;
    const int proposal_threshold =
            weak_enabled ? options.weak_change_threshold_ : options.change_threshold_;
    std::optional<bool> quiet_background;
    const auto sparse = [&] {
        if (!quiet_background.has_value())
            quiet_background = mostly_unchanged(current, previous);
        return *quiet_background;
    };
    const auto cell_begin = [](int index, int extent, int samples) {
        return static_cast<int>(static_cast<std::int64_t>(index) * extent / samples);
    };
    for (int y = 0; y < current.rows; y += kSamplesPerTile) {
        const int y_end = std::min(y + kSamplesPerTile, current.rows);
        const auto add_tile = [&](int x, int x_end, bool weak) {
            if (weak) {
                const bool entry =
                        sparse() && directional_entry(current, previous, x, y, proposal_threshold);
                if (!entry && ((sparse() && !coherent_change(current, previous, x, x_end, y, y_end,
                                                             proposal_threshold)) ||
                               !nearby_support(current, previous, x, y, proposal_threshold)))
                    return true;
            }
            const cv::Point first(cell_begin(x, frame.width, current.cols),
                                  cell_begin(y, frame.height, current.rows));
            const cv::Point last(cell_begin(x_end, frame.width, current.cols),
                                 cell_begin(y_end, frame.height, current.rows));
            const cv::Rect tile(first, last);
            return add_region(regions, expand(tile, options.padding_px_, frame), options,
                              area_limit, weak ? tile : cv::Rect{});
        };
        int x = 0;
#if CV_SIMD128
        // One vector covers four adjacent tiles. The four mask bits for each tile
        // preserve the scalar insertion order, including early region-budget exits.
        constexpr int kVectorSamples = 16;
        const auto threshold =
                cv::v_setall_u8(static_cast<std::uint8_t>(options.change_threshold_));
        const auto proposal = cv::v_setall_u8(static_cast<std::uint8_t>(proposal_threshold));
        for (; x <= current.cols - kVectorSamples; x += kVectorSamples) {
            auto maximum = cv::v_setzero_u8();
            for (int sy = y; sy < y_end; ++sy) {
                const auto now = cv::v_load(current.ptr<std::uint8_t>(sy) + x);
                const auto prior = cv::v_load(previous.ptr<std::uint8_t>(sy) + x);
                maximum = cv::v_max(maximum, cv::v_absdiff(now, prior));
            }
            const auto possible = cv::v_ge(maximum, proposal);
            if (!cv::v_check_any(possible))
                continue;
            const int strong_mask = cv::v_signmask(cv::v_ge(maximum, threshold));
            const int possible_weak = weak_enabled ? cv::v_signmask(possible) & ~strong_mask : 0;
            // Eliminate independent grain in groups of four tiles before the
            // scalar check for quiet, unclipped samples and neighboring support.
            int weak_mask = 0;
            if (possible_weak != 0 && sparse()) {
                weak_mask = possible_weak;
            } else if (possible_weak != 0) {
                std::array<unsigned, 4> positive{}, negative{};
                auto minimum = cv::v_setall_u8(255);
                for (int sy = y; sy < y_end; ++sy) {
                    const auto now = cv::v_load(current.ptr<std::uint8_t>(sy) + x);
                    const auto prior = cv::v_load(previous.ptr<std::uint8_t>(sy) + x);
                    const auto row = static_cast<std::size_t>(sy - y);
                    positive[row] = static_cast<unsigned>(
                            cv::v_signmask(cv::v_ge(cv::v_sub(now, prior), proposal)));
                    negative[row] = static_cast<unsigned>(
                            cv::v_signmask(cv::v_ge(cv::v_sub(prior, now), proposal)));
                    minimum = cv::v_min(minimum, cv::v_absdiff(now, prior));
                }
                const auto quiet =
                        cv::v_setall_u8(static_cast<std::uint8_t>(proposal_threshold / 4));
                if (cv::v_check_any(cv::v_le(minimum, quiet))) {
                    weak_mask = static_cast<int>(patch_starts(positive) | patch_starts(negative));
                }
            }
            for (int lane = 0; lane < kVectorSamples; lane += kSamplesPerTile) {
                const int tile_bits = 0xf << lane;
                const int first = x + lane;
                const int last = first + kSamplesPerTile;
                if (((strong_mask & tile_bits) != 0 ||
                     ((weak_mask & tile_bits) != 0 &&
                      coherent_change(current, previous, first, last, y, y_end, proposal_threshold,
                                      sparse()))) &&
                    !add_tile(first, last, (strong_mask & tile_bits) == 0))
                    return false;
            }
        }
#endif
        for (; x < current.cols; x += kSamplesPerTile) {
            const int x_end = std::min(x + kSamplesPerTile, current.cols);
            bool possible = false;
            bool changed = false;
            for (int sy = y; sy < y_end && !changed; ++sy) {
                const auto* now = current.ptr<std::uint8_t>(sy);
                const auto* prior = previous.ptr<std::uint8_t>(sy);
                for (int sx = x; sx < x_end; ++sx) {
                    const int magnitude =
                            std::abs(static_cast<int>(now[sx]) - static_cast<int>(prior[sx]));
                    possible |= magnitude >= proposal_threshold;
                    if (magnitude >= options.change_threshold_) {
                        changed = true;
                        break;
                    }
                }
            }
            if ((changed || (possible && weak_enabled &&
                             coherent_change(current, previous, x, x_end, y, y_end,
                                             proposal_threshold, sparse()))) &&
                !add_tile(x, x_end, !changed))
                return false;
        }
    }
    return true;
}

void append_detections(CpuResult&& local, const cv::Rect& region, CpuResult* global) {
    global->candidate_count_ += local.candidate_count_;
    global->rejected_count_ += local.rejected_count_;
    for (std::size_t i = 0; i < local.ids_.size(); ++i) {
        auto& corners = local.corners_[i];
        for (auto& corner : corners) {
            corner.x += static_cast<float>(region.x);
            corner.y += static_cast<float>(region.y);
        }
        global->ids_.push_back(local.ids_[i]);
        global->corners_.push_back(std::move(corners));
    }
}

// Centers of a current full-frame and crop detection fall inside one another's
// quad when both decoded the same marker. Adjacent, repeated IDs stay separate.
bool same_location(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second) {
    const auto center = [](const std::vector<cv::Point2f>& quad) {
        return (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25F;
    };
    return cv::pointPolygonTest(first, center(second), false) >= 0.0 &&
           cv::pointPolygonTest(second, center(first), false) >= 0.0;
}

bool contains_track(const CpuResult& result, int id, const std::vector<cv::Point2f>& prior) {
    for (std::size_t i = 0; i < result.ids_.size(); ++i) {
        if (result.ids_[i] == id && same_location(result.corners_[i], prior))
            return true;
    }
    return false;
}

// Full-frame geometry wins wherever both scales decoded a marker. Supplemental
// results have already been decoded in this frame, including their orientation.
void merge_current_detections(CpuResult&& regional, CpuResult* full) {
    const auto original_count = full->ids_.size();
    for (std::size_t i = 0; i < regional.ids_.size(); ++i) {
        const auto& candidate = regional.corners_[i];
        if (std::any_of(full->corners_.begin(), full->corners_.end(),
                        [&](const auto& existing) { return same_location(existing, candidate); }))
            continue;
        full->ids_.push_back(regional.ids_[i]);
        full->corners_.push_back(std::move(regional.corners_[i]));
    }
    if (full->ids_.size() > original_count) {
        full->candidate_count_ += regional.candidate_count_;
        const auto appended = full->ids_.size() - original_count;
        full->rejected_count_ += regional.rejected_count_ + (regional.ids_.size() - appended);
    }
}

}  // namespace

CpuVideoDetector::CpuVideoDetector() = default;
CpuVideoDetector::~CpuVideoDetector() = default;
CpuVideoDetector::CpuVideoDetector(CpuVideoDetector&&) noexcept = default;
CpuVideoDetector& CpuVideoDetector::operator=(CpuVideoDetector&&) noexcept = default;

Status CpuVideoDetector::detect_region(const cv::Mat& crop, CpuResult* out) {
    if (crop.total() > this->options_.small_region_max_pixels_)
        return this->regional_.detect(crop, out);
    const int limit =
            std::max(this->options_.small_region_scale_, this->options_.small_region_retry_scale_);
    if (crop.cols > 65536 / limit || crop.rows > 65536 / limit ||
        crop.total() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / limit / limit)
        return this->regional_.detect(crop, out);
    int scale = this->options_.small_region_scale_;
    cv::resize(crop, this->enlarged_, {}, scale, scale, cv::INTER_CUBIC);
    Status status = this->small_.detect(this->enlarged_, out);
    if (status == Status::kOk && out->ids_.empty() && this->options_.small_region_retry_scale_) {
        scale = this->options_.small_region_retry_scale_;
        cv::normalize(crop, this->normalized_, 0, 255, cv::NORM_MINMAX);
        cv::resize(this->normalized_, this->enlarged_, {}, scale, scale, cv::INTER_CUBIC);
        status = this->small_.detect(this->enlarged_, out);
    }
    if (status == Status::kOk) {
        const cv::Point2f half_pixel(.5F, .5F);
        for (auto& quad : out->corners_)
            for (auto& point : quad)
                point = (point + half_pixel) / static_cast<float>(scale) - half_pixel;
    }
    return status;
}

// Full-image ArUco3 scaling can hide a small tag decoded in a crop.
// Only unmatched prior locations consume the existing crop budget.
void CpuVideoDetector::recheck_prior_regions(const cv::Mat& image, CpuResult* full) {
    const cv::Rect frame({}, image.size());
    const double area_limit = this->options_.max_region_fraction_ * frame.area();
    std::vector<SearchRegion> regions;
    for (std::size_t i = 0; i < this->previous_ids_.size(); ++i) {
        const auto& prior = this->previous_corners_[i];
        if (contains_track(*full, this->previous_ids_[i], prior))
            continue;
        const auto bounds = expand(cv::boundingRect(prior), this->options_.padding_px_, frame);
        if (!add_region(&regions, bounds, this->options_, area_limit))
            return;
    }
    for (const auto& proposal : regions) {
        const auto& region = proposal.bounds_;
        CpuResult local;
        // The successful full search is also the fallback if this crop fails.
        if (this->detect_region(image(region), &local) != Status::kOk)
            continue;
        CpuResult translated;
        append_detections(std::move(local), region, &translated);
        merge_current_detections(std::move(translated), full);
    }
}

Status CpuVideoDetector::initialize(const std::string& dictionary_name,
                                    const DetectorConfig& config, std::string* out_message,
                                    const CpuVideoOptions& options) {
    if (options.refresh_interval_ < 1 || options.tile_side_px_ < 4 ||
        options.tile_side_px_ > 65536 || options.change_threshold_ < 1 ||
        options.change_threshold_ > 255 || options.weak_change_threshold_ < 0 ||
        options.weak_change_threshold_ > 255 || options.padding_px_ < 0 ||
        options.padding_px_ > 65536 || options.max_rois_ == 0U || options.max_rois_ > 1024U ||
        options.small_region_scale_ < 1 || options.small_region_scale_ > 8 ||
        options.small_region_retry_scale_ < 0 || options.small_region_retry_scale_ > 8 ||
        options.boundary_guide_side_px_ < 0 || options.boundary_guide_side_px_ > 32768 ||
        options.small_region_canonical_side_px_ < 1 ||
        !std::isfinite(options.max_region_fraction_) || options.max_region_fraction_ <= 0.0 ||
        options.max_region_fraction_ > 1.0)
        return failure(Status::kInvalidConfig, "invalid video search bounds", out_message);
    if ((options.refine_small_tag36h11_ || options.boundary_guide_side_px_) &&
        (dictionary_name != "DICT_APRILTAG_36h11" || config.marker_border_bits_ != 1))
        return failure(Status::kInvalidConfig,
                       "small-tag refinement and boundary guides require one-border tag36h11",
                       out_message);
    try {
        CpuDetector full;
        Status status =
                full.initialize(dictionary_name, config, out_message, options.detector_options_);
        if (status != Status::kOk)
            return status;
        CpuDetector regional;
        status = regional.initialize(dictionary_name, config, out_message,
                                     options.detector_options_);
        if (status != Status::kOk)
            return status;
        CpuDetector small;
        if (options.small_region_max_pixels_) {
            DetectorConfig sensitive = config;
            sensitive.min_side_length_canonical_img_px_ = options.small_region_canonical_side_px_;
            sensitive.min_marker_length_ratio_original_img_ = 0;
            CpuOptions small_options = options.detector_options_;
            small_options.search_frame_edges_ = false;
            status = small.initialize(dictionary_name, sensitive, out_message, small_options);
            if (status != Status::kOk)
                return status;
        }
        std::unique_ptr<detail::CpuBoundarySearch> boundary;
        if (options.boundary_guide_side_px_) {
            boundary = std::make_unique<detail::CpuBoundarySearch>(options.boundary_field_);
            status = boundary->initialize(config, options.detector_options_, out_message);
            if (status != Status::kOk)
                return status;
        }
        this->boundary_ = std::move(boundary);
        this->small_ = std::move(small);
        this->full_ = std::move(full);
        this->regional_ = std::move(regional);
        this->options_ = options;
        this->reset();
        this->initialized_ = true;
        return Status::kOk;
    } catch (const std::exception& error) {
        return failure(Status::kInvalidConfig, error.what(), out_message);
    }
}

void CpuVideoDetector::reset() noexcept {
    this->previous_size_ = {};
    this->previous_corners_.clear();
    this->previous_ids_.clear();
    this->previous_sorted_ids_.clear();
    this->adjusted_tracks_.clear();
    this->previous_samples_.release();
    this->current_samples_.release();
    this->frames_since_full_ = 0;
}

Status CpuVideoDetector::detect(const cv::Mat& image, CpuVideoResult* out,
                                std::string* out_message) {
    if (!this->initialized_)
        return failure(Status::kNotInitialized, "video detector is not initialized", out_message);
    if (out == nullptr || !valid_image(image)) {
        this->reset();
        return out == nullptr
                       ? failure(Status::kInvalidArgument, "result must not be null", out_message)
                       : failure(Status::kInvalidImage, "expected a valid Gray8 frame",
                                 out_message);
    }

    try {
        if (this->boundary_) {
            CpuVideoResult boundary;
            if (this->boundary_->detect(image, this->options_.boundary_guide_side_px_,
                                        boundary.detections_)) {
                this->reset();
                boundary.full_frame_ = true;
                *out = std::move(boundary);
                return Status::kOk;
            }
        }
        const int step = this->options_.tile_side_px_ / 4;
        const cv::Size sample_size((image.cols + step - 1) / step, (image.rows + step - 1) / step);
        if (!detail::sample_integer_motion_plane(image, sample_size, this->current_samples_))
            cv::resize(image, this->current_samples_, sample_size, 0.0, 0.0, cv::INTER_NEAREST);
        const cv::Rect frame(0, 0, image.cols, image.rows);
        const double area_limit = this->options_.max_region_fraction_ * frame.area();
        const bool same_size = image.size() == this->previous_size_;
        const bool scheduled_refresh =
                same_size && this->frames_since_full_ >= this->options_.refresh_interval_ - 1;
        bool full = !same_size || scheduled_refresh;
        std::vector<SearchRegion> regions;
        if (!full) {
            for (std::size_t i = 0; i < this->previous_corners_.size(); ++i) {
                const bool adjusted = std::binary_search(this->adjusted_tracks_.begin(),
                                                         this->adjusted_tracks_.end(), i);
                const int padding = this->options_.padding_px_ - (adjusted ? 1 : 0);
                if (!add_region(
                            &regions,
                            expand(cv::boundingRect(this->previous_corners_[i]), padding, frame),
                            this->options_, area_limit)) {
                    full = true;
                    break;
                }
            }
            if (!full)
                full = !changed_regions(this->current_samples_, this->previous_samples_, frame,
                                        this->options_, area_limit, &regions);
        }

        bool weak_retry = false;
        bool regional_failed = false;
        CpuVideoResult result;
        if (!full) {
            for (const auto& proposal : regions) {
                const auto& region = proposal.bounds_;
                CpuResult local;
                const Status status = this->detect_region(image(region), &local);
                if (status != Status::kOk) {
                    regional_failed = true;
                    full = true;
                    break;
                }
                if (!proposal.weak_tiles_.empty() && !weak_retry) {
                    // A neighboring strong marker can share the padded crop. Check
                    // coverage and contrast at the unpadded weak tile locations.
                    const bool covered = std::any_of(
                            local.corners_.begin(), local.corners_.end(), [&](const auto& corners) {
                                const auto bounds = expand(cv::boundingRect(corners) + region.tl(),
                                                           this->options_.tile_side_px_, frame);
                                return (bounds & proposal.weak_tiles_) == proposal.weak_tiles_;
                            });
                    if (!covered) {
                        double low = 0.0;
                        double high = 0.0;
                        cv::minMaxLoc(image(proposal.weak_tiles_), &low, &high);
                        weak_retry = high - low >= this->options_.weak_change_threshold_ &&
                                     high - low <= this->options_.change_threshold_;
                    }
                }
                append_detections(std::move(local), region, &result.detections_);
            }
        }
        // Recheck missing IDs with full search. The common unchanged order
        // needs no sorting; changed order still compares ID multiplicities.
        bool retry = !full && weak_retry;
        full |= retry;
        if (!full && !this->previous_ids_.empty() &&
            result.detections_.ids_ != this->previous_ids_) {
            std::vector<int> sorted = result.detections_.ids_;
            std::sort(sorted.begin(), sorted.end());
            retry = !std::includes(sorted.begin(), sorted.end(), this->previous_sorted_ids_.begin(),
                                   this->previous_sorted_ids_.end());
            full = retry;
        }
        std::vector<std::size_t> next_adjusted;
        if (full) {
            CpuResult regional = std::move(result.detections_);
            const Status status = this->full_.detect(image, &result.detections_, out_message);
            if (status != Status::kOk) {
                this->reset();
                return status;
            }
            if (retry) {
                // If the previous tag is still here at full scale, its padded crop
                // missed it. Shift the next crop's sampling phase by one pixel.
                const auto& recovered = result.detections_;
                for (std::size_t i = 0; this->options_.padding_px_ > 0 && i < recovered.ids_.size();
                     ++i) {
                    if (contains_track(regional, recovered.ids_[i], recovered.corners_[i]))
                        continue;
                    for (std::size_t j = 0; j < this->previous_ids_.size(); ++j) {
                        if (this->previous_ids_[j] == recovered.ids_[i] &&
                            same_location(this->previous_corners_[j], recovered.corners_[i])) {
                            next_adjusted.push_back(i);
                            break;
                        }
                    }
                }
            }
            if (!regional.ids_.empty())
                merge_current_detections(std::move(regional), &result.detections_);
            if (!retry && !regional_failed && same_size && !this->previous_ids_.empty()) {
                this->recheck_prior_regions(image, &result.detections_);
            }
        }
        if (same_size && !this->adjusted_tracks_.empty()) {
            for (const std::size_t prior : this->adjusted_tracks_) {
                for (std::size_t i = 0; i < result.detections_.ids_.size(); ++i) {
                    if (this->previous_ids_[prior] == result.detections_.ids_[i] &&
                        same_location(this->previous_corners_[prior],
                                      result.detections_.corners_[i])) {
                        next_adjusted.push_back(i);
                        break;
                    }
                }
            }
            std::sort(next_adjusted.begin(), next_adjusted.end());
            next_adjusted.erase(std::unique(next_adjusted.begin(), next_adjusted.end()),
                                next_adjusted.end());
        }
        this->adjusted_tracks_.swap(next_adjusted);
        result.full_frame_ = full;
        result.roi_count_ = full ? 0U : regions.size();
        if (this->options_.refine_small_tag36h11_) {
            const apriltag_small_cpu::SmallTagRefinementConfig fit;
            if (image.total() >= fit.minimum_frame_pixels_) {
                auto& detections = result.detections_;
                std::vector<apriltag_small_cpu::Detection> tags(detections.ids_.size());
                for (std::size_t i = 0; i < tags.size(); ++i) {
                    tags[i].id_ = detections.ids_[i];
                    tags[i].corrected_bits_ = 0;
                    std::copy_n(detections.corners_[i].begin(), 4, tags[i].corners_px_.begin());
                }
                apriltag_small_cpu::detail::refine_small_tag_corners(image, tags, fit);
                for (std::size_t i = 0; i < tags.size(); ++i)
                    std::copy_n(tags[i].corners_px_.begin(), 4, detections.corners_[i].begin());
            }
        }
        this->previous_corners_ = result.detections_.corners_;
        this->previous_size_ = image.size();
        std::swap(this->previous_samples_, this->current_samples_);
        if (result.detections_.ids_ != this->previous_ids_) {
            this->previous_ids_ = result.detections_.ids_;
            this->previous_sorted_ids_ = this->previous_ids_;
            std::sort(this->previous_sorted_ids_.begin(), this->previous_sorted_ids_.end());
        }
        this->frames_since_full_ = full ? 0 : this->frames_since_full_ + 1;
        *out = std::move(result);
        return Status::kOk;
    } catch (const std::exception& error) {
        this->reset();
        return failure(Status::kInvalidImage, error.what(), out_message);
    }
}

}  // namespace aruco3cuda::cpu
