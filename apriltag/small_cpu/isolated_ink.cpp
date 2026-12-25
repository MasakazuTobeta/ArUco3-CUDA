// SPDX-License-Identifier: Apache-2.0
#include "isolated_ink.hpp"
#include "noisy_ink.hpp"

#include "faint_guide.hpp"
#include "grid_alignment.hpp"
#include "guide_average.hpp"
#include "guide_contours.hpp"
#include "tag_codebook.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
// Luma changes along both native axes indicate that one-pixel sampling can
// amplify read noise or fine texture. Straight rails are sparse on this grid.
bool noisy_guide(const cv::Mat& gray, int delta, int per_mille) {
    const int dx = std::max(29, gray.cols / 50);
    const int dy = std::max(23, gray.rows / 44);
    const int x_end = gray.cols - 2, y_end = gray.rows - 2;
    const int columns = 1 + (x_end - 1 - 3) / dx;
    const int rows = 1 + (y_end - 1 - 3) / dy;
    const int required = (columns * rows * per_mille + 999) / 1000;
    int votes = 0;
    for (int y = 3; y < y_end; y += dy) {
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* above = gray.ptr<std::uint8_t>(y - 1);
        const auto* below = gray.ptr<std::uint8_t>(y + 1);
        for (int x = 3; x < x_end; x += dx) {
            const int twice = 2 * row[x];
            if (std::abs(row[x - 1] + row[x + 1] - twice) >= delta &&
                std::abs(above[x] + below[x] - twice) >= delta && ++votes >= required)
                return true;
        }
    }
    return false;
}

bool refine(const cv::Mat& gray, Detection& tag) {
    if (try_align_curved_grid(gray, tag))
        return true;
    if (align_decoded_grid(gray, tag)) {
        try_align_curved_grid(gray, tag);
        return true;
    }
    return verify_payload(gray, tag.corners_px_, tag.id_, 20, 12, Config{}.maximum_corrected_bits_)
            .has_value();
}

struct FaintLine {
    Point anchor, direction;
};

// Regress native half-intensity crossings along the major image axis.
struct CrossingFit {
    int contrast_;
    std::size_t minor_;
    int sign_;
    double count_ = 0, sum_t_ = 0, sum_t_squared_ = 0, sum_offset_ = 0, sum_t_offset_ = 0;

    void record(const std::uint8_t* column, float t, float expected, int chosen, float best) {
        if (best < .55F * this->contrast_)
            return;
        const auto pixel = [&](int where) { return column[where * this->minor_]; };
        const int y = chosen;
        const float left = (pixel(y - 4) + pixel(y - 3) + pixel(y - 2)) / 3.F;
        const float right = (pixel(y + 2) + pixel(y + 3) + pixel(y + 4)) / 3.F;
        if (this->sign_ * (left - right) < .7F * this->contrast_)
            return;
        float sum = 0;
        for (int j = -2; j <= 3; ++j)
            sum += pixel(y + j);
        // Integrating six native pixels estimates a fractional boundary even at low contrast.
        const float offset_sample = y - 2.5F + (sum - 6 * right) / (left - right) - expected;
        this->count_ += 1;
        this->sum_t_ += t;
        this->sum_t_squared_ += t * t;
        this->sum_offset_ += offset_sample;
        this->sum_t_offset_ += t * offset_sample;
    }

    std::optional<Point> solve(int span, int stride) const {
        if (this->count_ < kMinimumFaintLineSamples || this->count_ * 2 * stride < span ||
            this->count_ * this->sum_t_squared_ - this->sum_t_ * this->sum_t_ < 1)
            return std::nullopt;
        const float slope =
                (this->count_ * this->sum_t_offset_ - this->sum_t_ * this->sum_offset_) /
                (this->count_ * this->sum_t_squared_ - this->sum_t_ * this->sum_t_);
        const float offset = (this->sum_offset_ - slope * this->sum_t_) / this->count_;
        return Point(offset, slope);
    }
};

void record_crossings(const cv::Mat& gray, Point a, Point delta, int x, int last, int stride,
                      int rows, int radius, int spread, int sign, std::size_t major,
                      std::size_t minor, CrossingFit& fit) {
    for (; x <= last; x += stride) {
        const float t = (x - a.x) / delta.x, expected = a.y + t * delta.y;
        const int center = cvFloor(expected);
        if (center - radius < 5 || center + radius >= rows - 6)
            continue;
        const auto* column = gray.data + x * major;
        auto pixel = [&](int y) { return column[y * minor]; };
        int chosen = center;
        float best = 0;
        int candidate = center - radius;
        for (int y = candidate; y <= center + radius; ++y) {
            const int difference = sign * (int(pixel(y - spread)) - int(pixel(y + spread)));
            const float weight = difference * (1 - .20F * std::abs(y - expected) / (radius + 1));
            if (weight > best) {
                chosen = y;
                best = weight;
            }
        }
        fit.record(column, t, expected, chosen, best);
    }
}

bool faint_line(const cv::Mat& gray, Point a, Point b, int radius, int minimum_contrast,
                FaintLine& line, int spread, int maximum_samples) {
    const bool horizontal = std::abs(b.x - a.x) >= std::abs(b.y - a.y);
    const auto transpose = [&](Point p) { return horizontal ? p : Point(p.y, p.x); };
    a = transpose(a);
    b = transpose(b);
    const Point delta = b - a;
    const int cols = horizontal ? gray.cols : gray.rows, rows = horizontal ? gray.rows : gray.cols;
    const auto interval = faint_line_interval(a.x, b.x, cols);
    if (!interval)
        return false;
    const int sign = ((delta.x > 0) == horizontal) ? 1 : -1;
    const auto [first, last] = *interval;
    const int stride = std::max(1, (last - first + maximum_samples) / maximum_samples);
    const auto major = horizontal ? 1UL : gray.step[0], minor = horizontal ? gray.step[0] : 1UL;
    CrossingFit fit{minimum_contrast, minor, sign};
    record_crossings(gray, a, delta, first, last, stride, rows, radius, spread, sign, major, minor,
                     fit);
    const auto fitted = fit.solve(last - first, stride);
    if (!fitted)
        return false;
    line = {transpose(a + Point(0, fitted->x)), transpose(delta + Point(0, fitted->y))};
    return true;
}

bool fit_faint_border(const cv::Mat& gray, const Quad& q, int radius, int contrast, Quad& fit,
                      int spread = 1, int maximum_samples = 300) {
    std::array<FaintLine, 4> lines;
    for (int i = 0; i < 4; ++i)
        if (!faint_line(gray, q[i], q[(i + 1) % 4], radius, contrast, lines[i], spread,
                        maximum_samples))
            return false;
    for (int i = 0; i < 4; ++i) {
        const auto& a = lines[(i + 3) % 4];
        const auto& b = lines[i];
        const float d = cross(a.direction, b.direction);
        if (std::abs(d) < 1)
            return false;
        fit[i] = a.anchor + a.direction * (cross(b.anchor - a.anchor, b.direction) / d);
        if (length(fit[i] - q[i]) > 2.5F * radius)
            return false;
    }
    return true;
}

// A diffuse edge may need a wider pair of samples to resolve a crossing.
bool fit_faint_rails(const cv::Mat& gray, const Quad& seed, int radius, int contrast, int samples,
                     Quad& fit) {
    return fit_faint_border(gray, seed, radius, contrast, fit, 1, samples) ||
           fit_faint_border(gray, seed, radius, contrast, fit, 2, samples);
}

bool refine_faint(const cv::Mat& gray, Detection& tag, int radius, int contrast,
                  int maximum_samples = 300, bool refine_grid = true) {
    Quad fit;
    if (!fit_faint_rails(gray, tag.corners_px_, radius, contrast, maximum_samples, fit))
        return false;
    // Fit the internal transitions when they can reduce phase bias on long rails.
    Quad payload_fit = fit;
    return (refine_grid && propose_faint_grid(gray, tag.id_, contrast, payload_fit) &&
            commit_verified_refit(gray, payload_fit, contrast, tag)) ||
           commit_verified_refit(gray, fit, contrast, tag);
}

bool read_source_quad(const cv::Mat& gray, Quad q, Detection& tag, int ring, float contrast,
                      int corrections, int faint_radius, bool require_outline, int spread) {
    auto code = decode(gray, q, ring, contrast, corrections);
    // A noisy thumbnail can shift the seed enough to cross a native payload cell.
    if (code.id < 0 && faint_radius &&
        (!require_outline || code.supported ||
         square_tag::supports_payload_border(gray, q, kBorderSide, 18, contrast * .65F))) {
        Quad fit;
        if (fit_faint_border(gray, q, faint_radius, contrast, fit, spread)) {
            q = fit;
            code = decode(gray, q, ring, contrast, corrections);
        }
    }

    if (code.id < 0)
        return false;
    tag = ordered_detection(q, code);
    return true;
}
bool read_quad(const cv::Mat& gray, const std::vector<cv::Point>& contour, const cv::Rect& box,
               InkOutline& outline, cv::Point2f scale, Detection& tag, int ring = 20,
               float contrast = 12, int corrections = 3, int faint_radius = 0,
               bool require_outline = false) {
    std::vector<cv::Point> polygon;
    if (!outline.approximate<4>(contour, box, polygon))
        return false;
    if (cv::contourArea(polygon, true) < 0)
        std::reverse(polygon.begin(), polygon.end());
    Quad q;
    std::copy(polygon.begin(), polygon.end(), q.begin());
    q = square_tag::source_quad(q, scale);
    return read_source_quad(gray, q, tag, ring, contrast, corrections, faint_radius,
                            require_outline, 1);
}

bool read_faint_rectangle(const cv::Mat& gray, const std::vector<cv::Point>& contour,
                          const cv::Rect& bounds, cv::Point2f scale, const VideoConfig& settings,
                          int radius, Detection& tag) {
    const auto& limits = settings.sparse_faint_;
    if (std::max(bounds.width, bounds.height) >
        limits.maximum_box_aspect_ratio_ * std::min(bounds.width, bounds.height))
        return false;
    auto rect = cv::minAreaRect(contour);
    if (std::min(rect.size.width, rect.size.height) < 4)
        return false;
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    if (cv::contourArea(hull) < limits.minimum_hull_fill_ * rect.size.area())
        return false;
    // Keep the fractional support lines. Rounding in this guide can shift a seed
    // by several native pixels, enough to sample the adjacent payload cell.
    Quad q;
    rect.points(q.data());
    q = square_tag::source_quad(q, scale);
    if (cross(q[1] - q[0], q[2] - q[0]) < 0)
        std::reverse(q.begin(), q.end());
    return read_source_quad(gray, q, tag, 26, settings.faint_decode_contrast_, 1, radius, true, 2);
}

// Sample dark local minima that the current ordinary detections do not explain.
bool has_unexplained_ink(const cv::Mat& gray, int difference, const std::vector<Detection>& tags) {
    const int step = std::max(3, std::min(gray.rows, gray.cols) / 64);
    std::vector<cv::Rect> covered;
    for (const auto& tag : tags)
        covered.push_back(square_tag::padded_region(cv::boundingRect(tag.corners_px_), step,
                                                    {{}, gray.size()}));
    int evidence = 0;
    for (int y = step; y + step < gray.rows; y += step) {
        const auto* above = gray.ptr<std::uint8_t>(y - step);
        const auto* row = gray.ptr<std::uint8_t>(y);
        const auto* below = gray.ptr<std::uint8_t>(y + step);
        for (int x = step; x + step < gray.cols; x += step) {
            const int surround = row[x - step] + row[x + step] + above[x] + below[x];
            if (surround - 4 * row[x] >= 4 * difference &&
                std::none_of(covered.begin(), covered.end(),
                             [&](auto box) { return box.contains(cv::Point(x, y)); }) &&
                ++evidence == 3)
                return true;
        }
    }
    return false;
}

// Under symmetric blur the physical boundary is halfway between the two plateaus.
// Measure both halves of every rail so opposite corner displacements cannot cancel.
float rail_error(const cv::Mat& gray, const Quad& quad, int contrast) {
    float error = 0;
    for (int side = 0; side < 4; ++side) {
        const Point start = quad[side], edge = quad[(side + 1) % 4] - start;
        const float extent = length(edge);
        if (extent < 32)
            return -1;
        const Point normal{edge.y / extent, -edge.x / extent};
        for (int half = 0; half < 2; ++half) {
            float residual = 0;
            int count = 0;
            for (int k = 0; k < 4; ++k) {
                const Point p = start + (.15F + .1F * (4 * half + k)) * edge;
                const float inner = bilinear(gray, p - 3.F * normal);
                const float outer = bilinear(gray, p + 3.F * normal);
                if (inner < 0 || outer - inner < .7F * contrast)
                    continue;
                residual += std::clamp((2 * bilinear(gray, p) - outer - inner) / (outer - inner),
                                       -1.5F, 1.5F);
                ++count;
            }
            if (count < 3)
                return -1;
            const float mean = residual / count;
            error += mean * mean;
        }
    }
    return error / 8;
}

bool fit_diffuse_seed(const cv::Mat& gray, const Quad& seed, int id, int radius, int contrast,
                      Quad& fit) {
    if (!fit_faint_border(gray, seed, radius, contrast, fit))
        return false;
    Quad grid = fit;
    if (propose_diffuse_grid(gray, id, contrast, grid))
        fit = grid;
    return true;
}

float maximum_corner_movement(const Quad& a, const Quad& b) {
    float movement = 0;
    for (int i = 0; i < 4; ++i)
        movement = std::max(movement, length(a[i] - b[i]));
    return movement;
}

bool matches_diffuse_seed(const cv::Mat& gray, const Quad& fit, const Detection& tag,
                          int contrast) {
    return verify_payload(gray, fit, tag.id_, 26, contrast, std::min(1, tag.corrected_bits_))
            .has_value();
}

bool recover_diffuse_seed(const cv::Mat& gray, const Detection& tag, int contrast, float before,
                          Quad& quad) {
    // Three-point profiles have to disagree by at least 15 percent RMS.
    if (before <= .15F * .15F)
        return false;
    Quad fit;
    if (!fit_diffuse_seed(gray, quad, tag.id_, 4, contrast, fit))
        return false;
    // Displacements within a half-pixel already belong to the regular local fit.
    if (maximum_corner_movement(fit, tag.corners_px_) > 3.5F ||
        maximum_corner_movement(fit, quad) <= .5F)
        return false;
    const float after = rail_error(gray, fit, contrast);
    if (after < 0 || after >= .55F * before)
        return false;
    if (!matches_diffuse_seed(gray, fit, tag, contrast))
        return false;
    quad = fit;
    return true;
}

float smallest_cell(const Quad& quad) {
    float side = length(quad[3] - quad[0]);
    for (int i = 1; i < 4; ++i)
        side = std::min(side, length(quad[i] - quad[i - 1]));
    return side / kBorderSide;
}

std::optional<Quad> fit_sheared_seed(const cv::Mat& gray, const Detection& tag, int contrast,
                                     float max_cells, float cell) {
    const auto& quad = tag.corners_px_;
    Quad trial;
    const int radius = std::min(8, cvCeil(.60F * cell));
    if (!fit_diffuse_seed(gray, quad, tag.id_, radius, contrast, trial))
        return std::nullopt;
    const float movement = maximum_corner_movement(trial, quad);
    if (movement <= .5F || movement > std::min(8.F, max_cells * cell))
        return std::nullopt;

    return trial;
}

bool sheared_seed_eligible(int id, int code_count, float before, float max_cells) {
    return !(before <= .003F || max_cells == 0 || id < 0 || id >= code_count);
}

void recover_sheared_seed(const cv::Mat& gray, Detection& tag, int contrast, float before,
                          float max_cells) {
    const auto& table = generated::kDictApriltag36h11Table;
    if (!sheared_seed_eligible(tag.id_, table.code_count_, before, max_cells))
        return;
    const auto& quad = tag.corners_px_;
    const float cell = smallest_cell(quad);
    if (cell < 5)
        return;
    const auto proposed = fit_sheared_seed(gray, tag, contrast, max_cells, cell);
    if (!proposed)
        return;
    const float after = rail_error(gray, *proposed, contrast);
    if (after < 0 || after >= .65F * before)
        return;
    const Detection candidate{tag.id_, *proposed, tag.corrected_bits_};
    if (matches_diffuse_seed(gray, candidate.corners_px_, tag, contrast) &&
        prefers_grid_transition_fit(gray, candidate, tag))
        tag = candidate;
}

}  // namespace

void refine_diffuse_tags(const cv::Mat& gray, int minimum_contrast, std::vector<Detection>& tags,
                         float maximum_reseed_cells) {
    for (auto& tag : tags) {
        auto quad = tag.corners_px_;
        const bool fitted = propose_diffuse_grid(gray, tag.id_, minimum_contrast, quad);
        const float before = rail_error(gray, quad, minimum_contrast);
        if (recover_diffuse_seed(gray, tag, minimum_contrast, before, quad)) {
            tag.corners_px_ = quad;
            continue;
        }
        if (!fitted) {
            recover_sheared_seed(gray, tag, minimum_contrast, before, maximum_reseed_cells);
            continue;
        }
        if (verify_payload(gray, quad, tag.id_, 26, minimum_contrast, 1))
            tag.corners_px_ = quad;
    }
}

namespace {
struct FaintSearch {
    const cv::Mat& gray_;
    const VideoConfig& settings_;
    FaintGuide mode_;
    const std::vector<Detection>* explained_;
    cv::Mat &guide_, &mask_, &variation_;
    std::vector<std::uint64_t>& local_words_;
    std::vector<std::uint8_t>& obscured_columns_;
    aruco3cuda::cpu::detail::ContourScanner& guide_contours_;
    InkOutline& outline_;
    const bool sparse_ = mode_ == FaintGuide::sparse;
    const bool predetermined_ = sparse_ || explained_;
    const int side_ =
            sparse_ ? settings_.sparse_faint_.guide_side_px_ : settings_.faint_guide_side_px_;
    const double scale_ = std::min(1., double(side_) / std::min(gray_.rows, gray_.cols));
    const cv::Size target_{cvRound(gray_.cols * scale_), cvRound(gray_.rows* scale_)};
    const int window_ = std::max(3, 2 * cvRound(.5 * settings_.faint_background_window_ *
                                                settings_.faint_guide_side_px_ / 180.) +
                                            1);
    const bool full_quarter_blocks_ =
            gray_.cols == 4 * target_.width && gray_.rows == 4 * target_.height;
    std::vector<std::vector<cv::Point>> contours_{};
    bool valid_size() const {
        return this->side_ != 0 && std::min(this->target_.width, this->target_.height) >= 2;
    }
    bool use_center_average() const {
        return this->full_quarter_blocks_ &&
               this->settings_.adaptive_average_minimum_noise_per_mille_ > 0 &&
               noisy_guide(this->gray_, 4 * this->settings_.faint_background_difference_,
                           this->settings_.adaptive_average_minimum_noise_per_mille_);
    }
    bool outlines(const cv::Mat& samples) {
        const auto kernel =
                cv::getStructuringElement(cv::MORPH_RECT, {this->window_, this->window_});
        const auto limit = static_cast<std::size_t>(this->settings_.maximum_isolated_regions_);
        cv::morphologyEx(samples, this->mask_, cv::MORPH_BLACKHAT, kernel);
        cv::threshold(this->mask_, this->mask_, this->settings_.faint_background_difference_, 255,
                      cv::THRESH_BINARY);
        if (exceeds_external_limit(this->mask_, limit, this->obscured_columns_))
            return false;
        cv::findContours(this->mask_, this->contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        return this->contours_.size() <= limit;
    }
    bool sample_shared(cv::Mat* area, QuarterGuideSample mode) {
        return area && area->empty() && this->scale_ == .25 &&
               try_sample_gray4x4(this->gray_, *area, this->guide_, mode);
    }
    void sample(cv::Mat* shared_area) {
        const bool average =
                this->predetermined_ && this->mode_ != FaintGuide::exterior && use_center_average();
        if (sample_shared(shared_area,
                          average ? QuarterGuideSample::central_area : QuarterGuideSample::nearest))
            return;
        if (average)
            sample_area4(this->gray_, this->guide_);
        else
            cv::resize(this->gray_, this->guide_, {}, this->scale_, this->scale_,
                       cv::INTER_NEAREST_EXACT);
    }
    int local_difference() const {
        return this->settings_.faint_background_difference_ + (this->sparse_ ? 0 : 1);
    }
    void local_outlines() {
        // The inner edge of the rail can survive even if structured texture joins its exterior.
        const int window = this->settings_.faint_background_window_;
        const int difference = this->local_difference();
        if (try_packed_local_ink_mask(this->guide_, window, difference, this->variation_,
                                      this->local_words_)) {
            find_packed_guide_contours(this->guide_.size(), this->local_words_,
                                       this->guide_contours_, this->contours_);
            return;
        }
        local_ink_mask(this->guide_, window, difference, this->variation_, this->mask_);
        find_guide_contours(this->mask_, this->guide_contours_, this->contours_);
    }
    bool fallback(bool needs_fallback, bool local_search) {
        if (local_search) {
            if (!this->predetermined_ && use_center_average()) {
                sample_area4(this->gray_, this->guide_);
            }
            this->local_outlines();
        } else if (needs_fallback) {
            cv::medianBlur(this->guide_, this->variation_, 3);
            if (!outlines(this->variation_))
                return false;
        }
        return true;
    }
    bool is_explained(const cv::Rect& box, Point factor) const {
        if (!this->explained_)
            return false;
        const Point middle{(box.x + .5F * box.width) * factor.x,
                           (box.y + .5F * box.height) * factor.y};
        const float size = std::min(box.width * factor.x, box.height * factor.y);
        return std::any_of(
                this->explained_->begin(), this->explained_->end(), [&](const Detection& prior) {
                    const auto& q = prior.corners_px_;
                    return length(middle - center(q)) < .15F * std::min(size, length(q[2] - q[0]));
                });
    }
    bool decode(const std::vector<cv::Point>& contour, const cv::Rect& box, Point factor,
                bool local_search, Detection& tag) {
        const int radius = std::max(3, cvCeil(1.5F * std::max(factor.x, factor.y)));
        if (!read_quad(this->gray_, contour, box, this->outline_, factor, tag, 26,
                       this->settings_.faint_decode_contrast_, 1, radius, local_search) &&
            !(this->sparse_ && read_faint_rectangle(this->gray_, contour, box, factor,
                                                    this->settings_, radius, tag)))
            return false;
        return refine_faint(this->gray_, tag, radius, this->settings_.faint_decode_contrast_);
    }
    std::vector<Detection> run(bool* used_local_mean, cv::Mat* shared_area) {
        sample(shared_area);
        const bool needs_fallback = this->predetermined_ || !outlines(this->guide_);
        const bool local_search = needs_fallback && this->mode_ != FaintGuide::exterior;
        if (used_local_mean)
            *used_local_mean = local_search;
        return fallback(needs_fallback, local_search) ? read(local_search)
                                                      : std::vector<Detection>{};
    }
    std::vector<Detection> read(bool local_search) {
        std::vector<Detection> found;
        const cv::Point2f factor(float(this->gray_.cols) / this->guide_.cols,
                                 float(this->gray_.rows) / this->guide_.rows);
        for (const auto& contour : this->contours_) {
            const auto box = cv::boundingRect(contour);
            if (std::min(box.height, box.width) < kMinimumGuideContourSide)
                continue;
            if (is_explained(box, factor))
                continue;
            Detection tag;
            if (!decode(contour, box, factor, local_search, tag))
                continue;
            const auto& quad = tag.corners_px_;
            if (!local_search ||
                std::none_of(found.begin(), found.end(), [&](const Detection& prior) {
                    return length(center(prior.corners_px_) - center(quad)) <
                           .2F * length(quad[2] - quad[0]);
                }))
                found.push_back(tag);
        }
        return found;
    }
};
}  // namespace

std::vector<Detection> IsolatedInk::find_faint(const cv::Mat& gray, const VideoConfig& settings,
                                               FaintGuide mode,
                                               const std::vector<Detection>* explained,
                                               bool* used_local_mean, cv::Mat* shared_area) {
    if (used_local_mean)
        *used_local_mean = false;
    if (std::min(gray.cols, gray.rows) < 16 || !settings.maximum_isolated_regions_)
        return {};
    if (explained && !has_unexplained_ink(gray, settings.faint_background_difference_, *explained))
        return {};
    FaintSearch search{gray,
                       settings,
                       mode,
                       explained,
                       this->guide_,
                       this->mask_,
                       this->variation_,
                       this->local_words_,
                       this->obscured_columns_,
                       this->guide_contours_,
                       this->outline_};
    if (!search.valid_size())
        return {};
    return search.run(used_local_mean, shared_area);
}

bool verify_stationary_print(const cv::Mat& gray, const Quad& seed, int contrast,
                             const StationaryPrintConfig& config, Detection& tag) {
    Quad fit;
    if (!fit_faint_rails(gray, seed, config.native_radius_px_, contrast, config.samples_per_edge_,
                         fit))
        return false;
    const float residual = rail_error(gray, fit, contrast);
    return residual >= 0 && residual <= config.maximum_rail_residual_ &&
           read_source_quad(gray, fit, tag, 26, contrast, 1, 0, true, 1);
}

bool verify_faint_source(const cv::Mat& gray, const Quad& seed, Detection& tag, int contrast,
                         int radius, int expected_id, int preliminary_samples) {
    if (!read_source_quad(gray, seed, tag, 26, contrast, 1, radius, true, 1))
        return false;
    // An exact reduced word and a matching crop word allow a bounded outer-edge
    // fit before the caller checks geometry on the native-resolution frame.
    if (preliminary_samples > 0 && tag.id_ == expected_id &&
        refine_faint(gray, tag, radius, contrast, preliminary_samples, false))
        return true;
    return refine_faint(gray, tag, radius, contrast);
}

namespace {
using Span = std::pair<int, int>;
struct Footprint {
    struct Edge {
        Point first, last, delta;
    };
    std::array<Edge, 4> edges_;

    void expand(const Quad& q) {
        const Point middle = center(q);
        Quad expanded;
        for (int j = 0; j < 4; ++j) {
            const Point delta = q[j] - middle;
            expanded[j] = q[j] + delta * (9.F / std::max(1.F, length(delta)));
        }
        for (int j = 0; j < 4; ++j) {
            auto first = expanded[j], last = expanded[(j + 1) % 4];
            if (first.y > last.y)
                std::swap(first, last);
            this->edges_[j] = {first, last, last - first};
        }
    }

    Span intersection(int y, int width) const {
        float left = width, right = 0;
        for (const auto& edge : this->edges_) {
            if (y < edge.first.y || y >= edge.last.y)
                continue;
            const float x = edge.first.x + edge.delta.x * ((y - edge.first.y) / edge.delta.y);
            left = std::min(left, x);
            right = std::max(right, x);
        }
        if (right <= left)
            return {};
        return {std::max(0, cvFloor(left) - 4), std::min(width, cvCeil(right) + 4)};
    }
};

struct ContrastRow {
    const std::uint8_t *row_, *next_, *lower_;
    int maximum_step_;

    bool quiet(int x, int end, int direction = 1) const {
#if CV_SIMD128
        if (direction == 1) {
            cv::v_uint8x16 high = cv::v_setzero_u8();
            for (; x + 16 <= end; x += 16) {
                const auto v = cv::v_load(this->row_ + x);
                high = cv::v_max(high, cv::v_max(cv::v_absdiff(v, cv::v_load(this->row_ + x + 1)),
                                                 cv::v_absdiff(v, cv::v_load(this->next_ + x))));
                high = cv::v_max(high, cv::v_max(cv::v_absdiff(v, cv::v_load(this->row_ + x + 4)),
                                                 cv::v_absdiff(v, cv::v_load(this->lower_ + x))));
            }
            if (cv::v_reduce_max(high) > this->maximum_step_)
                return false;
        }
#endif
        for (; x < end; ++x) {
            const int value = this->row_[x];
            if (std::max({std::abs(value - this->row_[x + 4 * direction]),
                          std::abs(value - this->lower_[x]),
                          std::abs(value - this->row_[x + direction]),
                          std::abs(value - this->next_[x])}) > this->maximum_step_)
                return false;
        }
        return true;
    }
};
}  // namespace

bool IsolatedInk::quiet_outside(const cv::Mat& gray, const std::vector<Detection>& tags,
                                int maximum_step) {
    if (tags.size() > 3 || std::min(gray.rows, gray.cols) < 20)
        return false;
    std::array<Footprint, 3> footprints;
    for (std::size_t i = 0; i < tags.size(); ++i)
        footprints[i].expand(tags[i].corners_px_);

    // Test one- and four-pixel differences between decoded footprints.
    const int limit = gray.cols - 4;
    for (int y = 0; y < gray.rows; ++y) {
        const ContrastRow row{gray.ptr(y), gray.ptr(std::min(y + 1, gray.rows - 1)),
                              gray.ptr(std::min(y + 4, gray.rows - 1)), maximum_step};
        std::array<Span, 3> skip{};
        for (std::size_t i = 0; i < tags.size(); ++i)
            skip[i] = footprints[i].intersection(y, gray.cols);
        std::sort(skip.begin(), skip.end());
        int x = 0;
        for (const auto& span : skip) {
            if (!row.quiet(x, std::min(limit, span.first)))
                return false;
            x = std::max(x, span.second);
        }
        // The final four pixels always use the inward horizontal differences.
        if (!row.quiet(x, limit) || !row.quiet(limit, gray.cols, -1))
            return false;
    }
    return true;
}

bool valid_isolated_box(cv::Rect box, const cv::Mat& guide_) {
    return !(std::min(box.width, box.height) < 4 || box.x == 0 || box.y == 0 ||
             box.br().x >= guide_.cols || box.br().y >= guide_.rows ||
             box.width > 2.4 * box.height || box.height > 2.4 * box.width ||
             static_cast<std::size_t>(box.area()) > guide_.total() / 5);
}

bool IsolatedInk::read_isolated(const cv::Mat& gray,
                                const std::vector<std::vector<cv::Point>>& contours,
                                std::vector<Detection>& confirmed) {
    const cv::Point2f scale{float(gray.cols) / guide_.cols, float(gray.rows) / guide_.rows};
    for (const auto& contour : contours) {
        const auto box = cv::boundingRect(contour);
        if (!valid_isolated_box(box, guide_))
            return false;
        const int pad = 2 + std::max(box.width, box.height) / 5;
        variation_(square_tag::padded_region(box, pad, {{}, guide_.size()})).setTo(0);
        Detection candidate;
        if (!read_quad(gray, contour, box, this->outline_, scale, candidate))
            return false;
        refine(gray, candidate);
        confirmed.push_back(candidate);
    }
    return true;
}

bool IsolatedInk::find(const cv::Mat& gray, int low, const VideoConfig& settings,
                       std::vector<Detection>& tags) {
    if (!settings.maximum_isolated_regions_)
        return false;
    const int stride = std::max(
            3, cvRound(double(std::min(gray.rows, gray.cols)) / settings.isolated_guide_side_px_));
    const int cutoff = low - settings.isolated_luma_margin_;
    if (cutoff < 0)
        return false;
    resize_nearest_guide(gray, guide_, stride, cv::INTER_NEAREST_EXACT);
    cv::threshold(guide_, mask_, cutoff, 255, cv::THRESH_BINARY_INV);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty() ||
        contours.size() > static_cast<std::size_t>(settings.maximum_isolated_regions_))
        return false;
    // Look for a second, low-contrast target that might never cross the global dark level.
    cv::morphologyEx(guide_, variation_, cv::MORPH_GRADIENT, cv::Mat());
    std::vector<Detection> confirmed;
    if (!this->read_isolated(gray, contours, confirmed))
        return false;
    double strongest;
    cv::minMaxLoc(variation_, nullptr, &strongest);
    if (strongest >= settings.isolated_residual_contrast_)
        return false;
    tags = std::move(confirmed);
    return true;
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
