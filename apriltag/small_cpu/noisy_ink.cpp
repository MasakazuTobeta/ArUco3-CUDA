// SPDX-License-Identifier: Apache-2.0
#include "noisy_ink.hpp"
#include "ink_outline.hpp"
#include "square_tag_projective_fit.hpp"

#include "binary_median.hpp"
#include "diffuse_crop_blur.hpp"
#include "faint_guide.hpp"
#include "guide_average.hpp"
#include "guide_contours.hpp"
#include "isolated_ink.hpp"
#include "luma_distribution.hpp"
#include "tag_codebook.hpp"

#include <opencv2/imgproc.hpp>

#include <optional>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
std::size_t smallest_noisy_triangle(const std::vector<cv::Point>& polygon) {
    std::size_t smallest = 0;
    double minimum = std::numeric_limits<double>::max();
    for (std::size_t j = 0; j < polygon.size(); ++j) {
        const auto a = polygon[(j + polygon.size() - 1) % polygon.size()];
        const auto b = polygon[j], c = polygon[(j + 1) % polygon.size()];
        const double twice_area = std::abs((b - a).cross(c - a));
        if (twice_area < minimum) {
            smallest = j;
            minimum = twice_area;
        }
    }
    return smallest;
}

Decode noisy_seed(const cv::Mat& guide, const std::vector<cv::Point>& contour, cv::Rect bounds,
                  const ReadNoiseConfig& noise, Quad& seed, InkOutline& outline,
                  std::vector<cv::Point>& polygon) {
    if (contour.size() < 4 || std::min(bounds.width, bounds.height) < kMinimumGuideContourSide)
        return {};
    if (!outline.approximate<8>(contour, bounds, polygon))
        return {};
    // A binary majority filter can chamfer the original printed corner. Drop the
    // smallest convex triangles only when four vertices still explain the area.
    const double initial_area = cv::contourArea(polygon);
    while (polygon.size() > 4) {
        polygon.erase(polygon.begin() + smallest_noisy_triangle(polygon));
    }
    const double area = cv::contourArea(polygon, true);
    if (std::abs(area) < noise.minimum_hull_retention_ * initial_area)
        return {};
    if (area < 0)
        std::reverse(polygon.begin(), polygon.end());
    std::copy(polygon.begin(), polygon.end(), seed.begin());
    return decode(guide, seed, 16, noise.guide_difference_, 1);
}

bool focused_crossing(const cv::Mat& gray, Point point, Point near, Point far,
                      const cpu::CpuCurrentGuideWordOptions& options) {
    const float inside = bilinear(gray, point - near);
    const float narrow = bilinear(gray, point + near) - inside;
    if (inside < 0.F || narrow < options.minimum_edge_contrast_)
        return false;
    const float far_inside = bilinear(gray, point - far);
    const float far_outside = bilinear(gray, point + far);
    const float wide = far_outside - far_inside;
    return far_inside >= 0.F && far_outside >= 0.F && wide > 0.F &&
           narrow >= options.minimum_sharp_edge_fraction_ * wide;
}

bool focused_native_edges(const cv::Mat& gray, const Quad& corners,
                          const cpu::CpuCurrentGuideWordOptions& options) {
    // A defocused transition can have high total contrast. A focused edge contains most of
    // that contrast in the narrow interval. Require several independent crossings per edge.
    constexpr std::array<float, 6> positions{.13F, .29F, .43F, .57F, .71F, .87F};
    for (std::size_t side = 0; side < corners.size(); ++side) {
        const auto start = corners[side];
        const auto tangent = corners[(side + 1) % corners.size()] - start;
        const Point near =
                options.near_edge_sample_px_ / length(tangent) * Point(tangent.y, -tangent.x);
        const Point far = 3.F * near;
        int votes = 0;
        for (float position : positions) {
            const auto point = start + position * tangent;
            if (focused_crossing(gray, point, near, far, options) &&
                ++votes == options.required_samples_per_edge_)
                break;
        }
        if (votes < options.required_samples_per_edge_)
            return false;
    }
    return true;
}

bool read_current_guide_word(const cv::Mat& gray, const Quad& seed, Point scale,
                             const Decode& guide_code,
                             const cpu::CpuCurrentGuideWordOptions& options, Detection& tag) {
    if (guide_code.id < 0 || guide_code.distance != 0)
        return false;
    const auto original =
            square_tag::source_quad(ordered_detection(seed, guide_code).corners_px_, scale);
    auto corners = original;
    if (!refine_current_guide_quad(gray, corners, options.maximum_edge_radius_px_))
        return false;
    const float limit = options.maximum_corner_shift_px_ * options.maximum_corner_shift_px_;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto delta = corners[i] - original[i];
        if (delta.dot(delta) > limit)
            return false;
    }
    if (!focused_native_edges(gray, corners, options) ||
        !verify_payload(gray, corners, guide_code.id, 26, options.minimum_payload_contrast_, 0))
        return false;
    tag = {guide_code.id, corners, 0};
    return true;
}

bool can_fit_noisy_crop(const Quad& corners, cv::Rect roi) {
    for (int i = 0; i < 4; ++i) {
        const Point a = corners[i], b = corners[(i + 1) % 4];
        const bool horizontal = std::abs(b.x - a.x) >= std::abs(b.y - a.y);
        if (!(horizontal ? faint_line_interval(a.x, b.x, roi.width / 2)
                         : faint_line_interval(a.y, b.y, roi.height / 2)))
            return false;
    }
    return true;
}

Quad expand_noisy_seed(Quad seed) {
    // The reduced mask can place the outline inside the printed edge. Try
    // moving the seed half a guide pixel outwards using the same source crop.
    const auto centroid = center(seed);
    const float radius_samples = std::max(1.F, .5F * length(seed[2] - seed[0]));
    for (auto& corner : seed)
        corner = centroid + (1.F + .5F / radius_samples) * (corner - centroid);
    return seed;
}

// Each half-size sample covers two native pixels per axis. Transform both
// directions at pixel centers, including when the crop touches a frame edge.
Quad noisy_crop_coordinates(Quad corners, Point scale, cv::Rect roi) {
    for (auto& p : corners) {
        p.x = .5F * ((p.x + .5F) * scale.x - 1.F - roi.x);
        p.y = .5F * ((p.y + .5F) * scale.y - 1.F - roi.y);
    }
    return corners;
}

cv::Rect noisy_crop_bounds(cv::Size size, cv::Rect box, Point scale, int radius) {
    const int pad =
            2 * radius + 4 + cvCeil(.1F * std::max(box.width * scale.x, box.height * scale.y));
    cv::Rect roi =
            square_tag::padded_region({cvFloor(box.x * scale.x), cvFloor(box.y * scale.y),
                                       cvCeil(box.width * scale.x), cvCeil(box.height * scale.y)},
                                      pad, {{}, size});
    roi.width -= roi.width % 2;
    roi.height -= roi.height % 2;
    return roi;
}

bool read_noisy_crop(const cv::Mat& gray, Quad seed, cv::Rect box, Point scale, int radius,
                     const Decode& guide_code, float guide_step, const ReadNoiseConfig& noise,
                     NoisyCropFilter& crop_filter, cv::Mat& filtered, Detection& tag,
                     std::optional<Quad>& retry_guide, int preliminary_samples) {
    const cv::Rect roi = noisy_crop_bounds(gray.size(), box, scale, radius);
    if (roi.empty())
        return false;
    // Every successful seed must subsequently fit four faint edges. A cyclic rotation
    // preserves their scan intervals. Check the expanded retry separately.
    const int half_radius = std::max(3, (radius + 1) / 2);
    bool prepared = false;
    const auto verify = [&](const Quad& guide_seed) {
        const auto q = noisy_crop_coordinates(guide_seed, scale, roi);
        if (!can_fit_noisy_crop(q, roi))
            return false;
        if (!prepared) {
            crop_filter.filter(gray(roi), noise.crop_blur_sigma_, filtered);
            prepared = true;
        }
        return verify_faint_source(filtered, q, tag, noise.minimum_contrast_, half_radius,
                                   guide_code.distance == 0 ? guide_code.id : -1,
                                   preliminary_samples);
    };
    if (!verify(seed)) {
        if (guide_code.id < 0)
            return false;
        seed = expand_noisy_seed(seed);
        if (!verify(seed) || tag.id_ != guide_code.id)
            return false;
        retry_guide = square_tag::source_quad(ordered_detection(seed, guide_code).corners_px_,
                                              {guide_step, guide_step});
    }
    for (auto& p : tag.corners_px_)
        p = 2.F * p + Point(.5F + roi.x, .5F + roi.y);
    return true;
}

struct PrintedCrossing {
    float u, v;
    int axis, polarity;
};

constexpr int kMaximumCrossings = 2 * 8 * 9;

bool is_white_printed_cell(MarkerCode word, int x, int y) {
    if (x < 0 || y < 0 || x >= 8 || y >= 8)
        return true;
    if (x == 0 || y == 0 || x == 7 || y == 7)
        return false;
    return bool((word >> ((y - 1) * 6 + x - 1)) & 1);
}

std::optional<PrintedCrossing> printed_crossing(MarkerCode word, int axis, int cell, int border) {
    const int sign = axis ? int(is_white_printed_cell(word, cell, border)) -
                                     int(is_white_printed_cell(word, cell, border - 1))
                          : int(is_white_printed_cell(word, border, cell)) -
                                     int(is_white_printed_cell(word, border - 1, cell));
    if (!sign)
        return std::nullopt;
    return PrintedCrossing{.125F * (axis ? cell + .5F : border),
                           .125F * (axis ? border : cell + .5F), axis, sign};
}

int printed_crossings(int id, std::array<PrintedCrossing, kMaximumCrossings>& crossings) {
    const auto& dictionary = generated::kDictApriltag36h11Table;
    if (id < 0 || id >= dictionary.code_count_)
        return 0;
    const auto word = dictionary.codes_[id * 4];
    int count = 0;
    for (int axis = 0; axis < 2; ++axis)
        for (int cell = 0; cell < 8; ++cell)
            for (int border = 0; border <= 8; ++border) {
                if (const auto crossing = printed_crossing(word, axis, cell, border))
                    crossings[count++] = *crossing;
            }
    return count;
}

struct MidpointSample {
    cv::Vec<float, 8> jacobian;
    float residual, slope, contrast;
};

enum class CrossingSample { valid, outside, invalid };

CrossingSample sample_printed_crossing(const cv::Mat& image, const Projection& projection,
                                       PrintedCrossing site, Point center, float side,
                                       MidpointSample& sample) {
    const float z = 1 + projection.z_x * site.u + projection.z_y * site.v;
    if (!(z > 0))
        return CrossingSample::invalid;
    const Point p = (projection.initial + projection.x * site.u + projection.y * site.v) / z;
    const Point dx = (projection.x - p * projection.z_x) / z,
                dy = (projection.y - p * projection.z_y) / z;
    const Point tangent = site.axis ? dx : dy;
    const float extent = length(tangent);
    if (!(extent >= 1))
        return CrossingSample::invalid;
    Point normal{tangent.y / extent, -tangent.x / extent};
    const float pitch = .125F * normal.dot(site.axis ? dy : dx);
    if (pitch < 0)
        normal = -normal;
    // Stay inside the adjacent cells, even on an oblique projection.
    const float gap = std::min(3.F, .31F * std::abs(pitch));
    if (!(gap >= 1))
        return CrossingSample::invalid;
    const auto span = normal * gap;
    const float low = bilinear(image, p - span), high = bilinear(image, p + span);
    const float mid = bilinear(image, p), inner = bilinear(image, p - .4F * span),
                outer = bilinear(image, p + .4F * span);
    if (std::min({low, high, mid, inner, outer}) < 0)
        return CrossingSample::outside;
    const auto local = (p - center) / side;
    sample.jacobian = square_tag::projective_jacobian<float>(local, normal);
    sample.residual = (.5F * (low + high) - mid) * site.polarity;
    sample.slope = (outer - inner) * site.polarity / (.8F * gap);
    sample.contrast = (high - low) * site.polarity;
    return CrossingSample::valid;
}

bool solve_printed_midpoints(const std::array<MidpointSample, kMaximumCrossings>& samples,
                             int count, float typical_contrast, float typical_slope,
                             cv::Vec<float, 8>& update) {
    // Local reflectance and illumination cancel at a symmetric blurred print transition.
    // Limit individual slopes and offsets so a noisy cell cannot determine a corner.
    cv::Matx<float, 8, 8> system = cv::Matx<float, 8, 8>::zeros();
    cv::Vec<float, 8> rhs = cv::Vec<float, 8>::all(0);
    for (int i = 0; i < count; ++i) {
        const auto& sample = samples[i];
        const float weight = std::clamp(sample.contrast, 0.F, 1.8F * typical_contrast);
        if (!weight)
            continue;
        const float slope = std::clamp(sample.slope, .5F * typical_slope, 2 * typical_slope);
        const float offset = std::clamp(sample.residual / slope, -2.F, 2.F);
        for (int v = 0; v < 8; ++v) {
            const float weighted = weight * sample.jacobian[v];
            rhs[v] += weighted * offset;
            for (int j = 0; j <= v; ++j)
                system(v, j) += weighted * sample.jacobian[j];
        }
    }
    return square_tag::solve_symmetric(system, rhs, update);
}

bool apply_printed_update(Quad& quad, Point center, float side, const cv::Vec<float, 8>& update,
                          float& max_step) {
    max_step = 0;
    for (auto& p : quad) {
        const auto t = (p - center) / side;
        const float z = update[6] * t.x + update[7] * t.y;
        Point step{update[0] * t.x + update[1] * t.y + update[2] - t.x * z,
                   update[3] * t.x + update[4] * t.y + update[5] - t.y * z};
        if (!(std::isfinite(step.x) && std::isfinite(step.y)))
            return false;
        p += step;
        max_step = std::max(max_step, length(step));
    }
    return true;
}

bool noisy_grid_step(const cv::Mat& image,
                     const std::array<PrintedCrossing, kMaximumCrossings>& sites, int site_count,
                     int minimum_contrast, Point center, float side, Quad& quad, float& max_step) {
    Projection projection;
    if (!project(quad, projection))
        return false;
    std::array<MidpointSample, kMaximumCrossings> samples;
    std::array<float, kMaximumCrossings> contrasts, slopes;
    int count = 0;
    for (int i = 0; i < site_count; ++i) {
        const auto site = sites[i];
        const auto state =
                sample_printed_crossing(image, projection, site, center, side, samples[count]);
        if (state == CrossingSample::invalid)
            return false;
        if (state == CrossingSample::outside)
            continue;
        const auto& sample = samples[count];
        contrasts[count] = sample.contrast;
        slopes[count] = sample.slope;
        ++count;
    }
    if (count * 5 < site_count * 4)
        return false;
    const auto median = [count](auto& values) {
        const auto middle = values.begin() + count / 2;
        std::nth_element(values.begin(), middle, values.begin() + count);
        return *middle;
    };
    const float typical_contrast = median(contrasts), typical_slope = median(slopes);
    if (typical_contrast < .45F * minimum_contrast || typical_slope <= .5F)
        return false;
    cv::Vec<float, 8> update;
    if (!solve_printed_midpoints(samples, count, typical_contrast, typical_slope, update))
        return false;
    return apply_printed_update(quad, center, side, update, max_step);
}

void refine_noisy_geometry(const cv::Mat& gray, Detection& tag, const ReadNoiseConfig& noise,
                           float maximum_reseed, cv::Mat& filtered, const Quad* retry_guide) {
    const auto box = cv::boundingRect(tag.corners_px_);
    const auto roi = square_tag::padded_region(box, 12 + std::max(box.height, box.width) / 8,
                                               {{}, gray.size()});
    blur_diffuse_crop(gray(roi), filtered);
    std::vector<Detection> local{tag};
    for (auto& p : local.front().corners_px_)
        p -= Point(roi.tl());
    if (!fit_noisy_grid(filtered, noise, local.front())) {
        const auto primary = local.front().corners_px_;
        refine_diffuse_tags(filtered, noise.minimum_contrast_, local, maximum_reseed);
        if (retry_guide && local.front().corners_px_ == primary) {
            Detection alternative{tag.id_, *retry_guide, 0};
            for (auto& p : alternative.corners_px_)
                p -= Point(roi.tl());
            // The guide can still localize a print when its half-size crop fit
            // slips onto a false rail. Both ends of the native fit must read
            // the same oriented word without correcting any payload bit.
            const auto exact = [&](const Quad& corners) {
                return verify_payload(filtered, corners, tag.id_, 26, noise.minimum_contrast_, 0);
            };
            if (!exact(primary) && exact(alternative.corners_px_) &&
                fit_noisy_grid(filtered, noise, alternative))
                local.front() = alternative;
        }
    }
    tag = local.front();
    for (auto& p : tag.corners_px_)
        p += Point(roi.tl());
}

bool noisy_ink_enabled(const VideoConfig& settings, const ReadNoiseConfig& noise) {
    return noise.enabled_ && settings.maximum_isolated_regions_ && settings.faint_guide_side_px_;
}

bool valid_noise_levels(const ReadNoiseConfig& noise) {
    const auto valid_contrast = [](int value) { return value >= 1 && value <= 255; };
    return noise.minimum_residual_per_mille_ >= 1 && noise.minimum_residual_per_mille_ <= 1000 &&
           noise.extra_scene_span_ >= 0 && noise.extra_scene_span_ <= 255 &&
           valid_contrast(noise.guide_difference_) && valid_contrast(noise.minimum_contrast_);
}

bool valid_noise_geometry(const ReadNoiseConfig& noise) {
    return noise.minimum_hull_retention_ > 0 && noise.minimum_hull_retention_ <= 1 &&
           noise.maximum_grid_shift_cells_ >= 0 && noise.maximum_grid_shift_cells_ <= 1 &&
           noise.crop_blur_sigma_ > 0 && std::isfinite(noise.crop_blur_sigma_);
}

bool valid_noisy_side(float side) {
    return side >= 24 && std::isfinite(side);
}

bool within_noisy_grid_shift(const Quad& quad, const Quad& original, float limit) {
    for (int j = 0; j < 4; ++j)
        if (length(quad[j] - original[j]) > limit)
            return false;
    return true;
}

bool has_noisy_ink_distribution(const cv::Mat& gray, const VideoConfig& settings,
                                const ReadNoiseConfig& noise, int row_step, int column_step,
                                int count) {
    LumaDistribution::Bins histogram{};
    std::array<int, 4> population{}, high_pass{};
    std::int64_t residual = 0;
    for (int y = 4; y + 3 < gray.rows; y += row_step) {
        const auto* a = gray.ptr<std::uint8_t>(y - 1);
        const auto* b = gray.ptr<std::uint8_t>(y);
        const auto* c = gray.ptr<std::uint8_t>(y + 1);
        for (int x = 4; x + 3 < gray.cols; x += column_step) {
            const int mean = (a[x - 1] + a[x] + a[x + 1] + b[x - 1] + b[x] + b[x + 1] + c[x - 1] +
                              c[x] + c[x + 1] + 4) /
                             9;
            ++histogram[mean];
            residual += std::abs(b[x] - mean);
            const int quadrant = 2 * (y >= gray.rows / 2) + (x >= gray.cols / 2);
            ++population[quadrant];
            high_pass[quadrant] += std::abs(4 * b[x] - b[x - 1] - b[x + 1] - a[x] - c[x]) >=
                                   4 * settings.faint_decode_contrast_;
        }
    }
    for (int k = 0; k < 4; ++k)
        if (!population[k] ||
            std::int64_t{high_pass[k]} * 1000 <
                    std::int64_t{population[k]} * noise.minimum_residual_per_mille_)
            return false;
    // Uniform illumination with only camera noise has little span after averaging.
    const LumaDistribution luma(histogram);
    const int span = luma.percentile(90) - luma.percentile(10);
    return span >= settings.faint_decode_contrast_ &&
           span <= settings.border_surround_maximum_span_ &&
           std::int64_t{span} * count > 2 * residual;
}

bool try_refine_native_noise(const cv::Mat& gray, Detection& tag, const ReadNoiseConfig& noise,
                             float maximum_native_edge_shift_px) {
    auto corners = tag.corners_px_;
    const float limit = maximum_native_edge_shift_px * maximum_native_edge_shift_px;
    if (refine_quad(gray, corners, false, 0) &&
        std::equal(corners.begin(), corners.end(), tag.corners_px_.begin(),
                   [limit](Point a, Point b) { return (a - b).dot(a - b) <= limit; }) &&
        verify_payload(gray, corners, tag.id_, 26, noise.minimum_contrast_, 0)) {
        tag.corners_px_ = corners;
        tag.corrected_bits_ = 0;
        return true;
    }
    return false;
}

void refine_noisy_detections(const cv::Mat& gray, std::vector<Detection>& tags,
                             const std::vector<std::size_t>& verified, const ReadNoiseConfig& noise,
                             float maximum_reseed, float maximum_native_edge_shift_px,
                             cv::Mat& filtered) {
    auto next = verified.begin();
    for (std::size_t i = 0; i < tags.size(); ++i) {
        if (next != verified.end() && *next == i) {
            ++next;
            continue;
        }
        auto& tag = tags[i];
        if (maximum_native_edge_shift_px > 0.F &&
            try_refine_native_noise(gray, tag, noise, maximum_native_edge_shift_px))
            continue;
        refine_noisy_geometry(gray, tag, noise, maximum_reseed, filtered, nullptr);
    }
}

NoisyInk::UnreadRim unread_noisy_rim(cv::Rect box, const Quad& seed, Point scale) {
    return {{cvFloor(box.x * scale.x), cvFloor(box.y * scale.y), cvCeil(box.width * scale.x),
             cvCeil(box.height * scale.y)},
            square_tag::source_quad(seed, scale)};
}

void append_noisy_detection(std::vector<Detection>& tags, const Detection& tag, bool native,
                            bool refine_diffuse, std::vector<std::size_t>& verified) {
    const auto& quad = tag.corners_px_;
    const auto centroid = center(quad);
    const auto limit = .2F * length(quad[2] - quad[0]);
    if (std::any_of(tags.begin(), tags.end(), [&](const Detection& other) {
            return length(center(other.corners_px_) - centroid) < limit;
        }))
        return;
    if (native && refine_diffuse)
        verified.push_back(tags.size());
    tags.push_back(tag);
}

}  // namespace

bool fit_noisy_grid(const cv::Mat& filtered, const ReadNoiseConfig& noise, Detection& tag) {
    if (noise.maximum_grid_shift_cells_ <= 0)
        return false;
    std::array<PrintedCrossing, kMaximumCrossings> sites;
    const int count = printed_crossings(tag.id_, sites);
    if (!count)
        return false;
    auto quad = tag.corners_px_;
    const auto centroid = center(quad);
    float side = 0;
    for (int j = 0; j < 4; ++j)
        side += .25F * length(quad[j] - quad[(j + 1) % 4]);
    if (!valid_noisy_side(side))
        return false;
    for (int iteration = 0; iteration < 2; ++iteration) {
        float step;
        if (!noisy_grid_step(filtered, sites, count, noise.minimum_contrast_, centroid, side, quad,
                             step))
            return false;
        if (step < .08F)
            break;
    }
    const float limit = noise.maximum_grid_shift_cells_ * .125F * side;
    if (!within_noisy_grid_shift(quad, tag.corners_px_, limit))
        return false;
    const auto errors = verify_payload(filtered, quad, tag.id_, 26, noise.minimum_contrast_,
                                       std::min(1, tag.corrected_bits_));
    if (!errors)
        return false;
    tag.corners_px_ = quad;
    tag.corrected_bits_ = *errors;
    return true;
}

void NoisyInk::validate(const ReadNoiseConfig& noise) {
    if (!valid_noise_levels(noise) || !valid_noise_geometry(noise))
        throw std::invalid_argument("Invalid read-noise ink search settings");
}

bool NoisyInk::plausible(const cv::Mat& gray, const VideoConfig& settings,
                         const ReadNoiseConfig& noise, int row_step, int column_step, int count,
                         int rough, int raw_span) {
    if (!noisy_ink_enabled(settings, noise) || !count ||
        std::int64_t{rough} * 1000 <
                std::int64_t{count} * 3 * settings.smooth_max_rough_per_mille_ ||
        raw_span > settings.border_surround_maximum_span_ + noise.extra_scene_span_)
        return false;
    return has_noisy_ink_distribution(gray, settings, noise, row_step, column_step, count);
}

const cv::Mat& NoisyInk::prepare_guide(const cv::Mat& gray, double reduction, cv::Mat* area4) {
    if (reduction == .25 && gray.rows % 4 == 0 && gray.cols % 4 == 0) {
        if (area4 && !area4->empty())
            return *area4;
        average_gray4x4(gray, guide_);
        if (area4)
            *area4 = guide_;
    } else {
        cv::resize(gray, guide_, {}, reduction, reduction, cv::INTER_AREA);
    }
    return this->guide_;
}

void NoisyInk::trace_guide(const cv::Mat& current, const VideoConfig& settings,
                           const ReadNoiseConfig& noise,
                           std::vector<std::vector<cv::Point>>& contours) {
    if (try_packed_local_ink_mask(current, settings.faint_background_window_,
                                  noise.guide_difference_, this->local_mean_, this->mask_words_)) {
        median_packed3(current.size(), this->mask_words_, this->median_words_);
        find_packed_guide_contours(current.size(), this->median_words_, this->guide_contours_,
                                   contours);
        return;
    }
    local_ink_mask(current, settings.faint_background_window_, noise.guide_difference_,
                   this->local_mean_, this->mask_);
    if (cv::getNumThreads() > 1) {
        median_binary3(this->mask_, this->median_);
        find_guide_contours(this->median_, this->guide_contours_, contours);
        return;
    }
#if CV_SSE2
    // On x86, the byte scanner for compressed paths searches transitions
    // row by row. Supplying occupancy words lets it find those transitions in parallel.
    if (cv::useOptimized()) {
        median_binary_packed3(this->mask_, this->mask_words_, this->median_words_);
        find_packed_guide_contours(this->mask_.size(), this->median_words_, this->guide_contours_,
                                   contours);
        return;
    }
#endif
    // The median is already binary. Write all pixels into the contour workspace
    // and avoid the scanner's normalization copy.
    auto prepared = this->guide_contours_.prepare_mask(this->mask_.size());
    median_binary3(this->mask_, prepared.pixels_);
    this->guide_contours_.publish_mask(prepared.pixels_, prepared.token_);
    find_guide_contours(prepared.pixels_, this->guide_contours_, contours, &prepared.token_);
}

NoisyInk::Proposals NoisyInk::read_guide_contours(
        const cv::Mat& gray, const cv::Mat& current,
        const std::vector<std::vector<cv::Point>>& contours, const VideoConfig& settings,
        const ReadNoiseConfig& noise, float guide_step, int source_samples,
        const cpu::CpuCurrentGuideWordOptions* current_word, std::vector<UnreadRim>* unread,
        float maximum_native_edge_shift_px) {
    Proposals result;
    std::vector<std::size_t> verified;
    const Point scale{float(gray.cols) / current.cols, float(gray.rows) / current.rows};
    const int radius = std::max(3, cvCeil(1.5F * std::max(scale.x, scale.y)));
    InkOutline outline;
    std::vector<cv::Point> seed_polygon;
    for (const auto& contour : contours) {
        const auto box = cv::boundingRect(contour);
        Quad seed;
        Detection tag;
        std::optional<Quad> retry;
        const auto guide_code =
                noisy_seed(current, contour, box, noise, seed, outline, seed_polygon);
        if (!guide_code.supported)
            continue;
        const bool native = current_word && read_current_guide_word(gray, seed, scale, guide_code,
                                                                    *current_word, tag);
        if (!native &&
            !read_noisy_crop(gray, seed, box, scale, radius, guide_code, guide_step, noise,
                             this->crop_filter_, this->filtered_, tag, retry, source_samples)) {
            if (unread)
                unread->push_back(unread_noisy_rim(box, seed, scale));
            continue;
        }
        if (retry) {
            // A retry remains additive and retains the expanded guide for its native fit.
            if (settings.refine_diffuse_edges_)
                refine_noisy_geometry(gray, tag, noise, settings.maximum_diffuse_reseed_cells_,
                                      this->filtered_, &*retry);
            result.outline_retries_.push_back(tag);
        } else {
            append_noisy_detection(result.ordinary_, tag, native, settings.refine_diffuse_edges_,
                                   verified);
        }
    }
    if (settings.refine_diffuse_edges_)
        refine_noisy_detections(gray, result.ordinary_, verified, noise,
                                settings.maximum_diffuse_reseed_cells_,
                                maximum_native_edge_shift_px, this->filtered_);
    return result;
}

NoisyInk::Proposals NoisyInk::find(const cv::Mat& gray, const VideoConfig& settings,
                                   const ReadNoiseConfig& noise, cv::Mat* area4,
                                   bool supplied_current) {
    return find_with_rims(gray, settings, noise, area4, supplied_current, nullptr);
}

NoisyInk::Proposals NoisyInk::find_with_rims(const cv::Mat& gray, const VideoConfig& settings,
                                             const ReadNoiseConfig& noise, cv::Mat* area4,
                                             bool supplied_current, std::vector<UnreadRim>* unread,
                                             float maximum_native_edge_shift_px,
                                             int preliminary_samples,
                                             const cpu::CpuCurrentGuideWordOptions* current_word) {
    if (unread)
        unread->clear();
    if (area4 && !supplied_current)
        area4->release();
    if (!noisy_ink_enabled(settings, noise) || std::min(gray.cols, gray.rows) < 16)
        return {};
    const double reduction =
            std::min(1., double(settings.faint_guide_side_px_) / std::min(gray.cols, gray.rows));
    const auto& current = prepare_guide(gray, reduction, area4);
    if (std::min(current.cols, current.rows) < kMinimumGuideContourSide)
        return {};
    std::vector<std::vector<cv::Point>> contours;
    trace_guide(current, settings, noise, contours);
    const int source_samples = settings.refine_diffuse_edges_ && maximum_native_edge_shift_px > 0.F
                                       ? preliminary_samples
                                       : 0;
    return read_guide_contours(gray, current, contours, settings, noise, float(1. / reduction),
                               source_samples, current_word, unread, maximum_native_edge_shift_px);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
