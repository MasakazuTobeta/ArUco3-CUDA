// SPDX-License-Identifier: Apache-2.0
#include "cpu_video_detector.hpp"

#include "cpu_boundary_search.hpp"
#include "cpu_region_proposals.hpp"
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

// cv::resize(INTER_NEAREST) maps sample i to floor(i * size / samples).
cv::Range changed_sample_range(int low, int high, int samples, int size) {
    const auto first = [&](int pixel) {
        return static_cast<int>((static_cast<std::int64_t>(pixel) * samples + size - 1) / size);
    };
    return {first(low), first(high)};
}

// Ignore stationary photographic texture when estimating the ink and paper levels
// of an entering faint marker. Only the current crop is passed to the decoder.
cv::Mat stretch_changed_ink(const cv::Mat& image, cv::Rect crop, const cv::Mat& current,
                            const cv::Mat& previous, const CpuVideoOptions& options) {
    const auto rows = changed_sample_range(crop.y, crop.br().y, current.rows, image.rows);
    const auto cols = changed_sample_range(crop.x, crop.br().x, current.cols, image.cols);
    int low = 255, high = 0;
    for (int y = rows.start; y < rows.end; ++y) {
        const auto* now = current.ptr<std::uint8_t>(y);
        const auto* prior = previous.ptr<std::uint8_t>(y);
        for (int x = cols.start; x < cols.end; ++x) {
            if (std::abs(now[x] - prior[x]) < options.weak_change_threshold_)
                continue;
            low = std::min(low, static_cast<int>(std::min(now[x], prior[x])));
            high = std::max(high, static_cast<int>(std::max(now[x], prior[x])));
            if (high - low > 2 * options.change_threshold_)
                return {};
        }
    }
    cv::Mat enhanced;
    if (high > low) {
        const double scale = 255. / (high - low);
        image(crop).convertTo(enhanced, CV_8U, scale, -low * scale);
    }
    return enhanced;
}

// Compare only the samples covered by an empty crop. Stationary photographic
// texture contributes no temporal contrast even when it spans the full Gray8 range.
bool mostly_weak_change(const cv::Mat& current, const cv::Mat& previous, cv::Size frame,
                        cv::Rect crop, const CpuVideoOptions& options) {
    const auto sample_range = [](int low, int high, int samples, int size) {
        const auto begin = static_cast<std::int64_t>(low) * samples / size;
        const auto end = (static_cast<std::int64_t>(high) * samples + size - 1) / size;
        return cv::Range(static_cast<int>(begin), static_cast<int>(end));
    };
    const auto rows = sample_range(crop.y, crop.br().y, current.rows, frame.height);
    const auto cols = sample_range(crop.x, crop.br().x, current.cols, frame.width);
    int weak = 0, strong = 0;
    bool neighbors = false;
    for (int y = rows.start; y < rows.end; ++y) {
        const auto* now = current.ptr<std::uint8_t>(y);
        const auto* prior = previous.ptr<std::uint8_t>(y);
        int previous_delta = 0;
        for (int x = cols.start; x < cols.end; ++x) {
            const int change = static_cast<int>(now[x]) - prior[x];
            const int delta = std::abs(change);
            if (delta > options.change_threshold_)
                ++strong;
            else if (delta >= options.weak_change_threshold_) {
                ++weak;
                if (!neighbors) {
                    const auto supports = [&](int other) {
                        return change > 0 ? other >= options.weak_change_threshold_
                                          : other <= -options.weak_change_threshold_;
                    };
                    neighbors = supports(previous_delta) ||
                                (y > rows.start &&
                                 supports(static_cast<int>(current.ptr<std::uint8_t>(y - 1)[x]) -
                                          previous.ptr<std::uint8_t>(y - 1)[x]));
                }
            }
            previous_delta = change;
        }
    }
    return neighbors && weak > strong;
}

// A small entry on a quiet background moves a patch of samples together.
// Opposite shifts in its immediate surroundings indicate local flicker.
bool directional_entry(const cv::Mat& current, const cv::Mat& previous, int x, int y, int threshold,
                       bool require_quiet = false) {
    int positive = 0, negative = 0, support = 0, quiet_above_black = 0, quiet_below_white = 0;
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
            if (require_quiet && std::abs(delta) <= threshold / 4) {
                quiet_above_black += now[sx] > 0;
                quiet_below_white += now[sx] < 255;
            }
        }
    }
    return support >= 8 &&
           (!require_quiet || (positive > negative ? quiet_below_white : quiet_above_black) >= 4);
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
                     std::vector<SearchRegion>* regions, bool& motion) {
    constexpr int kSamplesPerTile = 4;
    const bool weak_enabled = options.weak_change_threshold_ > 0 &&
                              options.weak_change_threshold_ < options.change_threshold_;
    const int proposal_threshold =
            weak_enabled ? options.weak_change_threshold_ : options.change_threshold_;
    bool edge_between_tiles = false;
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
            motion = true;
            return add_region(regions, expand(tile, options.padding_px_, frame), options,
                              area_limit, weak ? tile : cv::Rect{});
        };
        // A marker cell can fill a tile. If its boundary falls between tiles, only
        // the wider neighborhood contains both a directional change and quiet pixels.
        const auto weak_edge = [&](int x, int stop) {
            const bool quiet = sparse();
            if (coherent_change(current, previous, x, stop, y, y_end, proposal_threshold, quiet))
                return true;
            if (!motion && quiet && !edge_between_tiles)
                edge_between_tiles =
                        directional_entry(current, previous, x, y, proposal_threshold, true);
            return false;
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
                     ((weak_mask & tile_bits) != 0 && weak_edge(first, last))) &&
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
            if ((changed || (possible && weak_enabled && weak_edge(x, x_end))) &&
                !add_tile(x, x_end, !changed))
                return false;
        }
    }
    // Ordinary regions take precedence. Otherwise reacquire the whole frame.
    return motion || !edge_between_tiles;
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

// A regional ArUco3 search can use a different pyramid sampling phase from the
// full image. Locate each decoded border on native rows or columns before returning
// a regionally decoded marker. The reported raster corner is on the ink side of the edge.
struct EntryLine {
    cv::Point2f start, direction;
};

bool measure_entry_line(const cv::Mat& image, cv::Point2f start, cv::Point2f side, int radius,
                        EntryLine& line) {
    const bool horizontal = std::abs(side.x) >= std::abs(side.y);
    const float run = horizontal ? side.x : side.y;
    const float rise = horizontal ? side.y : side.x;
    if (std::abs(run) < 4 * radius + 4)
        return false;
    const float major = horizontal ? start.x : start.y;
    const float minor = horizontal ? start.y : start.x;
    const bool ink_after = horizontal ? run > 0 : run < 0;
    const auto pitch = static_cast<std::ptrdiff_t>(image.step[0]);
    const auto across = horizontal ? pitch : 1;
    const auto along = horizontal ? 1 : pitch;
    int count = 0;
    float sum_t = 0, sum_tt = 0, sum_shift = 0, sum_t_shift = 0;
    for (int probe = 0; probe < 5; ++probe) {
        const int x = cvRound(major + (.15F + .175F * probe) * run);
        const float t = (x - major) / run;
        const float expected = minor + t * rise;
        const int y = cvRound(expected);
        if (x < 0 || x >= (horizontal ? image.cols : image.rows) || y < radius ||
            y >= (horizontal ? image.rows : image.cols) - radius)
            return false;
        auto* pixel = image.data + x * along + (y - radius) * across;
        int previous = *pixel;
        int weight = 0, reverse = 0, moment = 0;
        for (int step = 1 - radius; step <= radius; ++step) {
            pixel += across;
            const int current = *pixel;
            const int gradient = ink_after ? previous - current : current - previous;
            previous = current;
            if (gradient > 0) {
                weight += gradient;
                moment += (ink_after ? step : step - 1) * gradient;
            } else {
                reverse -= gradient;
            }
        }
        if (weight < 6 || 4 * reverse > weight)
            continue;
        const float shift = y - expected + static_cast<float>(moment) / weight;
        if (std::abs(shift) > radius - .5F)
            continue;
        ++count;
        sum_t += t;
        sum_tt += t * t;
        sum_shift += shift;
        sum_t_shift += t * shift;
    }
    const float determinant = count * sum_tt - sum_t * sum_t;
    if (count < 3 || determinant < .1F)
        return false;
    const float slope = (count * sum_t_shift - sum_t * sum_shift) / determinant;
    const float offset = (sum_shift - slope * sum_t) / count;
    line.start = start + (horizontal ? cv::Point2f(0, offset) : cv::Point2f(offset, 0));
    line.direction = side + (horizontal ? cv::Point2f(0, slope) : cv::Point2f(slope, 0));
    return true;
}

void refine_entry(const cv::Mat& image, std::vector<cv::Point2f>& quad, int radius) {
    std::array<EntryLine, 4> lines;
    for (int i = 0; i < 4; ++i)
        if (!measure_entry_line(image, quad[i], quad[(i + 1) % 4] - quad[i], radius, lines[i]))
            return;
    std::array<cv::Point2f, 4> corners;
    for (int i = 0; i < 4; ++i) {
        const auto& a = lines[(i + 3) % 4];
        const auto& b = lines[i];
        const double det = a.direction.cross(b.direction);
        if (std::abs(det) < 1.)
            return;
        const float t = static_cast<float>((b.start - a.start).cross(b.direction) / det);
        corners[i] = a.start + a.direction * t;
        const auto delta = corners[i] - quad[i];
        if (delta.dot(delta) > radius * radius)
            return;
    }
    std::copy(corners.begin(), corners.end(), quad.begin());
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

Status CpuVideoDetector::detect_region(const cv::Mat& crop, CpuResult* out,
                                       detail::CpuRegionProposals* prior) {
    if (crop.total() > this->options_.small_region_max_pixels_)
        return this->regional_.detect_with_regions(crop, out, nullptr, nullptr, nullptr, prior);
    const int limit =
            std::max(this->options_.small_region_scale_, this->options_.small_region_retry_scale_);
    if (crop.cols > 65536 / limit || crop.rows > 65536 / limit ||
        crop.total() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / limit / limit)
        return this->regional_.detect_with_regions(crop, out, nullptr, nullptr, nullptr, prior);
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
void CpuVideoDetector::recheck_prior_regions(const cv::Mat& image, CpuResult* full,
                                             bool weak_track) {
    const cv::Rect frame({}, image.size());
    const double area_limit = this->options_.max_region_fraction_ * frame.area();
    const int padding =
            weak_track ? std::min(this->options_.padding_px_, this->options_.tile_side_px_ / 2)
                       : this->options_.padding_px_;
    std::vector<SearchRegion> regions;
    for (std::size_t i = 0; i < this->previous_ids_.size(); ++i) {
        const auto& prior = this->previous_corners_[i];
        if (contains_track(*full, this->previous_ids_[i], prior))
            continue;
        const auto bounds = expand(cv::boundingRect(prior), padding, frame);
        if (!add_region(&regions, bounds, this->options_, area_limit))
            return;
    }
    for (const auto& proposal : regions) {
        const auto& region = proposal.bounds_;
        CpuResult local;
        // The successful full search is also the fallback if this crop fails.
        cv::Mat pixels = image(region);
        cv::Mat enhanced;
        if (weak_track) {
            // A small translation can change the crop's sampling phase. On a missed
            // track, stretch the current ink range with two motion samples of context.
            if (pixels.cols <= 2 * padding || pixels.rows <= 2 * padding)
                continue;
            const cv::Rect inner(padding, padding, pixels.cols - 2 * padding,
                                 pixels.rows - 2 * padding);
            double low, high;
            cv::minMaxLoc(pixels(inner), &low, &high);
            if (high <= low || high - low > 2 * this->options_.change_threshold_)
                continue;
            const double scale = 255. / (high - low);
            pixels.convertTo(enhanced, CV_8U, scale, -low * scale);
            pixels = enhanced;
        }
        if (this->detect_region(pixels, &local) != Status::kOk)
            continue;
        CpuResult translated;
        append_detections(std::move(local), region, &translated);
        if (weak_track)
            for (auto& quad : translated.corners_)
                refine_entry(image, quad, this->regional_edge_radius_px_);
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
        this->regional_edge_radius_px_ =
                options.refine_regional_edges_ && dictionary_name != "DICT_APRILTAG_36h11" &&
                                config.corner_refine_method_ == CornerRefineMethod::kSubpix
                        ? std::clamp(config.corner_refinement_win_size_px_, 0, 16)
                        : 0;
        this->reset();
        this->initialized_ = true;
        return Status::kOk;
    } catch (const std::exception& error) {
        return failure(Status::kInvalidConfig, error.what(), out_message);
    }
}

void CpuVideoDetector::reset() noexcept {
    this->prior_regions_.clear();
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
        if (!same_size)
            this->prior_regions_.clear();
        const bool scheduled_refresh =
                same_size && this->frames_since_full_ >= this->options_.refresh_interval_ - 1;
        bool full = !same_size || scheduled_refresh;
        bool motion = false;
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
                                        this->options_, area_limit, &regions, motion);
        }

        bool weak_retry = false;
        std::optional<bool> quiet_background;
        bool regional_failed = false;
        CpuVideoResult result;
        if (!full) {
            const bool remember = !motion && this->regional_edge_radius_px_ > 0;
            if (remember)
                this->prior_regions_.resize(regions.size());
            for (std::size_t i = 0; i < regions.size(); ++i) {
                const auto& proposal = regions[i];
                const auto& region = proposal.bounds_;
                CpuResult local;
                const Status status = this->detect_region(
                        image(region), &local, remember ? &this->prior_regions_[i] : nullptr);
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
                if (!weak_retry && motion && local.ids_.empty() &&
                    this->options_.weak_change_threshold_ > 0 &&
                    this->options_.weak_change_threshold_ < this->options_.change_threshold_) {
                    if (!quiet_background)
                        quiet_background =
                                mostly_unchanged(this->current_samples_, this->previous_samples_);
                    if (*quiet_background)
                        weak_retry =
                                mostly_weak_change(this->current_samples_, this->previous_samples_,
                                                   image.size(), region, this->options_);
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
            if (weak_retry && this->regional_edge_radius_px_ > 0 && regional.ids_.empty() &&
                result.detections_.ids_.empty()) {
                for (const auto& proposal : regions) {
                    if (proposal.weak_tiles_.empty())
                        continue;
                    const cv::Mat enhanced =
                            stretch_changed_ink(image, proposal.bounds_, this->current_samples_,
                                                this->previous_samples_, this->options_);
                    CpuResult local;
                    if (!enhanced.empty() && this->detect_region(enhanced, &local) == Status::kOk)
                        append_detections(std::move(local), proposal.bounds_, &regional);
                }
                for (auto& quad : regional.corners_)
                    refine_entry(image, quad, this->regional_edge_radius_px_);
            }
            if (!regional.ids_.empty())
                merge_current_detections(std::move(regional), &result.detections_);
            const bool weak_track = retry && this->regional_edge_radius_px_ > 0;
            if ((!retry || weak_track) && !regional_failed && same_size &&
                !this->previous_ids_.empty()) {
                this->recheck_prior_regions(image, &result.detections_, weak_track);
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
        if (!full && this->regional_edge_radius_px_ > 0)
            for (auto& corners : result.detections_.corners_)
                refine_entry(image, corners, this->regional_edge_radius_px_);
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
