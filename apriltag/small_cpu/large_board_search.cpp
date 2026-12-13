// SPDX-License-Identifier: Apache-2.0
#include "large_board_search.hpp"
#include "sampled_quad.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
Point project_point(const Projection& p, Point uv) {
    return (p.initial + uv.x * p.x + uv.y * p.y) / (1 + uv.x * p.z_x + uv.y * p.z_y);
}

Point inverse_point(const Projection& p, Point pixel) {
    const Point x = p.x - p.z_x * pixel, y = p.y - p.z_y * pixel, delta = pixel - p.initial;
    const float determinant = cross(x, y);
    if (std::abs(determinant) < 1e-6F)
        return {-100, -100};
    return {cross(delta, y) / determinant, cross(x, delta) / determinant};
}

float median(std::vector<float>& values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

float pitch_to(const Projection& a, const Projection& b, Point b_center) {
    const Point d = inverse_point(a, b_center) - Point(0.5F, 0.5F);
    const float pitch = std::max(std::abs(d.x), std::abs(d.y));
    if (std::min(std::abs(d.x), std::abs(d.y)) > 0.16F || pitch < 1.025F || pitch > 2.2F)
        return 0;
    const Point axis = inverse_point(a, project_point(b, {1, 0.5F})) -
                       inverse_point(a, project_point(b, {0, 0.5F}));
    if (std::min(std::abs(axis.x), std::abs(axis.y)) > 0.16F || length(axis) < 0.8F ||
        length(axis) > 1.2F)
        return 0;
    return pitch;
}
bool is_oblique(const Quad& corners, const ObliqueBoardConfig& config) {
    float longest_squared = 0;
    for (int k = 0; k < 4; ++k) {
        const auto edge = corners[(k + 1) % 4] - corners[k];
        longest_squared = std::max(longest_squared, edge.dot(edge));
    }
    const float double_area = std::abs(cross(corners[2] - corners[0], corners[3] - corners[1]));
    return longest_squared > config.minimum_long_edge_px_ * config.minimum_long_edge_px_ &&
           double_area < 2 * config.maximum_area_ratio_ * longest_squared;
}

// A similarly sized print on the same plane maps to a unit square centered at its own
// location in the seed's coordinates. Its four corners may be in any cyclic order.
bool same_square(const Projection& seed, const Projection& neighbor, Point local_center,
                 float tolerance) {
    int quadrants = 0;
    for (const auto vertex : {Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)}) {
        const auto delta = inverse_point(seed, project_point(neighbor, vertex)) - local_center;
        if (!(std::abs(std::abs(delta.x) - .5F) < tolerance &&
              std::abs(std::abs(delta.y) - .5F) < tolerance))
            return false;
        quadrants |= 1 << (int(delta.x > 0) + 2 * int(delta.y > 0));
    }
    return quadrants == 15;
}

// The wider decoder ring may span an appreciable native distance along a foreshortened
// edge. Check the near side of that edge separately on each of the four borders.
bool supports_oblique_edges(const cv::Mat& gray, const Quad& quad, float minimum_contrast) {
    Projection projection;
    if (!project(quad, projection))
        return false;
    std::array<int, 4> supported{};
    constexpr float kInset = .035F;
    for (int i = 0; i < kBorderSide; ++i) {
        const float t = (i + .5F) / kBorderSide;
        const std::array<std::pair<Point, Point>, 4> locations{
                {{{-kInset, t}, {kInset, t}},
                 {{1 + kInset, t}, {1 - kInset, t}},
                 {{t, -kInset}, {t, kInset}},
                 {{t, 1 + kInset}, {t, 1 - kInset}}}};
        for (std::size_t k = 0; k < locations.size(); ++k) {
            const auto [outside, inside] = locations[k];
            const float light = projection.sample(gray, outside.x, outside.y);
            const float dark = projection.sample(gray, inside.x, inside.y);
            supported[k] += dark >= 0 && light - dark >= .68F * minimum_contrast;
        }
    }
    return std::all_of(supported.begin(), supported.end(), [](int n) { return n >= 6; });
}

bool valid_oblique_seed_limits(const ObliqueBoardConfig& oblique) {
    return !(oblique.minimum_seeds_ < 3 || oblique.maximum_seeds_ < oblique.minimum_seeds_ ||
             oblique.maximum_seeds_ > 512 ||
             !(oblique.minimum_long_edge_px_ >= 6 && oblique.minimum_long_edge_px_ < 32768) ||
             !(oblique.maximum_area_ratio_ >= 0 && oblique.maximum_area_ratio_ <= 1));
}

bool valid_oblique_margins(const ObliqueBoardConfig& oblique) {
    return !(!(oblique.minimum_pitch_ > 1 && oblique.maximum_pitch_ >= oblique.minimum_pitch_ &&
               oblique.maximum_pitch_ <= 4) ||
             !(oblique.maximum_shape_error_ > 0 && oblique.maximum_shape_error_ < .5F) ||
             oblique.minimum_ring_matches_ < 24 || oblique.minimum_ring_matches_ > kRingSamples ||
             !(oblique.minimum_contrast_ > 0 && oblique.minimum_contrast_ <= 255));
}

bool valid_board_sampling(const LargeBoardConfig& config) {
    return !(config.stride_px_ < 2 || config.stride_px_ > 8 || config.adaptive_window_ < 3 ||
             config.adaptive_window_ > 127 || config.adaptive_window_ % 2 == 0 ||
             !std::isfinite(config.adaptive_offset_));
}

bool valid_board_geometry(const LargeBoardConfig& config) {
    return !(config.minimum_side_samples_ < 4 || config.minimum_side_samples_ > 1024 ||
             !(config.minimum_area_samples_ >= 1 && config.minimum_area_samples_ <= 1048576) ||
             !(config.polygon_tolerance_ratio_ > 0 && config.polygon_tolerance_ratio_ <= 0.5));
}

bool valid_board_decoding(const LargeBoardConfig& config) {
    return !(config.minimum_ring_matches_ < 1 || config.minimum_ring_matches_ > 32 ||
             !(config.minimum_contrast_ > 0 && config.minimum_contrast_ <= 255) ||
             config.maximum_neighbor_trials_ < 0 || config.maximum_neighbor_trials_ > 4096);
}

bool valid_small_thresholds(const LargeBoardConfig& config) {
    return !(config.small_dark_threshold_ < 0 ||
             config.small_dark_threshold_ >= config.small_threshold_ ||
             config.small_threshold_ >= config.small_bright_threshold_ ||
             config.small_bright_threshold_ > 255);
}

bool valid_contour_expansion(const LargeBoardConfig& config) {
    return std::all_of(config.expansion_samples_.begin(), config.expansion_samples_.end(),
                       [](float x) { return x >= -4 && x <= 4; });
}

bool inside_frame(Point p, cv::Size size, int low_margin, int high_margin) {
    return p.x >= low_margin && p.x < size.width - high_margin && p.y >= low_margin &&
           p.y < size.height - high_margin;
}

const std::array<Point, 4> kNeighborDirections{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};

bool project_print(const Projection& p, Point shift, cv::Size size, int margin, Quad& quad) {
    const Quad vertices{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    std::transform(vertices.begin(), vertices.end(), quad.begin(),
                   [&](Point uv) { return project_point(p, shift + uv); });
    return std::all_of(quad.begin(), quad.end(), [&](Point corner) {
        return inside_frame(corner, size, margin, margin + 1);
    });
}

void refine_verified_word(const cv::Mat& gray, Quad& quad, Decode& vote, bool uniform_surround,
                          int minimum_ring_matches, float minimum_contrast) {
    Quad refined = quad;
    if (!refine_quad(gray, refined, uniform_surround))
        return;
    const auto errors = verify_payload(gray, refined, vote.id, minimum_ring_matches,
                                       minimum_contrast, vote.distance, vote.rotation);
    if (errors) {
        quad = refined;
        vote.distance = *errors;
    }
}

}  // namespace

LargeBoardSearch::LargeBoardSearch(LargeBoardConfig config) : config_(config) {
    if (!valid_oblique_seed_limits(config.oblique_) || !valid_oblique_margins(config.oblique_))
        throw std::invalid_argument("Invalid oblique-board neighbor parameters");
    if (!valid_board_sampling(config) || !valid_board_geometry(config) ||
        !valid_board_decoding(config) || !valid_small_thresholds(config) ||
        !valid_contour_expansion(config))
        throw std::invalid_argument("Invalid large-board candidate parameters");
}

void LargeBoardSearch::accept_contour(const cv::Mat& gray, const Quad& quad) {
    const Point middle = center(quad);
    const float side = 0.25F * (length(quad[1] - quad[0]) + length(quad[2] - quad[1]) +
                                length(quad[3] - quad[2]) + length(quad[0] - quad[3]));
    if (side < config_.minimum_side_samples_ * config_.stride_px_ ||
        std::any_of(tags_.begin(), tags_.end(), [&](const Detection& t) {
            return length(center(t.corners_px_) - middle) < 0.15F * side;
        }))
        return;
    for (const float margin : config_.expansion_samples_) {
        Quad trial = quad;
        for (Point& p : trial)
            p = middle + (p - middle) * (1 + margin * config_.stride_px_ / side);
        auto tag = decode(gray, trial, config_.minimum_ring_matches_, config_.minimum_contrast_, 3);
        if (tag.id < 0)
            continue;
        refine_verified_word(gray, trial, tag, false, config_.minimum_ring_matches_,
                             config_.minimum_contrast_);
        tags_.push_back(ordered_detection(trial, tag));
        return;
    }
}

void LargeBoardSearch::extract(const cv::Mat& gray) {
    const int stride = config_.stride_px_;
    const int offset = stride / 2;
    sampled_.create((gray.rows + stride - 1) / stride, (gray.cols + stride - 1) / stride, CV_8U);
    for (int y = 0; y < sampled_.rows; ++y) {
        const auto* source = gray.ptr<std::uint8_t>(std::min(y * stride + offset, gray.rows - 1));
        auto* row = sampled_.ptr<std::uint8_t>(y);
        for (int x = 0; x < sampled_.cols; ++x)
            row[x] = source[std::min(stride * x + offset, gray.cols - 1)];
    }
    cv::adaptiveThreshold(sampled_, mask_, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV,
                          config_.adaptive_window_, config_.adaptive_offset_);
    cv::erode(mask_, mask_, {});
    search_mask(gray);
}

void LargeBoardSearch::search_mask(const cv::Mat& gray) {
    const int stride = config_.stride_px_;
    const SampledQuadConfig geometry{config_.minimum_side_samples_,
                                     config_.polygon_tolerance_ratio_,
                                     config_.minimum_area_samples_, QuadApproximation::kOpenCv};
    cv::findContours(mask_, contours_, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours_) {
        CandidateQuad quad;
        if (sampled_quad(contour, geometry, polygon_, quad))
            accept_contour(gray,
                           source_corners(quad, gray.size(), {}, {stride, stride}, stride / 2));
    }
}

void LargeBoardSearch::try_neighbor(const cv::Mat& gray, Quad quad, Point middle) {
    constexpr int kRingMatches = 23;
    constexpr float kContrast = 12;
    auto match = decode(gray, quad, kRingMatches, kContrast, 2);
    if (match.id >= 0) {
        refine_verified_word(gray, quad, match, false, kRingMatches, kContrast);
    } else {
        if (!match.supported || match.distance > kRadius || !refine_quad(gray, quad, false))
            return;
        match = decode(gray, quad, kRingMatches, kContrast, 2);
        if (match.id < 0)
            return;
    }
    tags_.push_back(ordered_detection(quad, match));
    centers_.push_back(middle);
}

void LargeBoardSearch::estimate_seed_pitch(Seed& a) {
    local_pitch_.clear();
    for (const auto& b : seeds_) {
        if (&a == &b || b.side < 0.55F * a.side || b.side > 1.7F * a.side ||
            length(a.center - b.center) > 2.7F * a.side)
            continue;
        const float pitch = pitch_to(a.projection, b.projection, b.center);
        if (pitch > 0) {
            local_pitch_.push_back(pitch);
            all_pitch_.push_back(pitch);
        }
    }
    if (!local_pitch_.empty())
        a.pitch = median(local_pitch_);
}

bool LargeBoardSearch::occupied_regular_seed(Point mid, float seed_side) const {
    return std::any_of(centers_.begin(), centers_.end(),
                       [&](Point p) { return length(p - mid) < .30F * seed_side; });
}

void LargeBoardSearch::collect_seeds(const std::vector<Detection>& tags, bool oblique) {
    seeds_.clear();
    centers_.clear();
    for (const auto& tag : tags) {
        const auto& quad = tag.corners_px_;
        Projection p;
        if (!project(quad, p))
            continue;
        centers_.push_back(project_point(p, {.5F, .5F}));
        if (oblique && !is_oblique(quad, config_.oblique_))
            continue;
        const float side =
                oblique ? 0.F : .5F * (length(quad[1] - quad[0]) + length(quad[2] - quad[1]));
        seeds_.push_back({p, centers_.back(), side});
    }
}

void LargeBoardSearch::recover_regular_neighbors(const cv::Mat& gray) {
    const float global = median(all_pitch_);
    int trials = 0;
    for (const auto& a : seeds_) {
        const float step = a.pitch > 0 ? a.pitch : global;
        for (const Point direction : kNeighborDirections) {
            const Point move = step * direction;
            const Point mid = project_point(a.projection, move + Point(.5F, .5F));
            if (!inside_frame(mid, gray.size(), 0, 1) || occupied_regular_seed(mid, a.side))
                continue;
            if (++trials > config_.maximum_neighbor_trials_)
                return;
            Quad trial;
            if (project_print(a.projection, move, gray.size(), 0, trial))
                try_neighbor(gray, trial, mid);
        }
    }
}

void LargeBoardSearch::supplement(const cv::Mat& gray) {
    all_pitch_.clear();
    if (tags_.size() < 2 || tags_.size() > 512)
        return;
    collect_seeds(tags_, false);
    for (auto& seed : seeds_)
        estimate_seed_pitch(seed);
    if (all_pitch_.size() < 2)
        return;
    recover_regular_neighbors(gray);
}

std::array<float, 4> LargeBoardSearch::estimate_oblique_pitches(const Seed& seed) const {
    const auto& config = this->config_.oblique_;
    std::array<float, 4> pitches{};
    for (const auto& neighbor : this->seeds_) {
        if (&seed == &neighbor)
            continue;
        const Point local = inverse_point(seed.projection, neighbor.center);
        const Point delta = local - Point(.5F, .5F);
        const int axis = std::abs(delta.x) > std::abs(delta.y) ? 0 : 2;
        const int side = axis + int((axis == 0 ? delta.x : delta.y) > 0);
        const float pitch = delta.dot(kNeighborDirections[side]);
        if (pitch < config.minimum_pitch_ || pitch > config.maximum_pitch_ ||
            std::abs(cross(delta, kNeighborDirections[side])) > config.maximum_shape_error_ ||
            !same_square(seed.projection, neighbor.projection, local, config.maximum_shape_error_))
            continue;
        // Two different prints claiming the same adjacent lattice site are ambiguous.
        pitches[side] = pitches[side] == 0 ? pitch : -1.F;
    }
    return pitches;
}

std::optional<std::pair<Quad, Point>> LargeBoardSearch::oblique_location(
        const cv::Mat& gray, const Seed& seed, const std::array<float, 4>& pitches,
        int side) const {
    const float pitch = pitches[side ^ 1];
    // Reflect the opposite neighbor through the seed only when an orthogonal
    // neighbor also agrees with the seed's pose and projected scale.
    if (pitches[side] != 0 || pitch <= 0 || (pitches[side ^ 2] <= 0 && pitches[side ^ 3] <= 0))
        return std::nullopt;
    const Point shift = pitch * kNeighborDirections[side];
    const Point local_center = shift + Point(.5F, .5F);
    if (occupied_oblique_seed(seed, local_center))
        return std::nullopt;
    Quad quad;
    if (!project_print(seed.projection, shift, gray.size(), 1, quad))
        return std::nullopt;
    return std::pair{quad, local_center};
}

bool LargeBoardSearch::occupied_oblique_seed(const Seed& seed, Point local_center) const {
    return std::any_of(this->centers_.begin(), this->centers_.end(), [&](Point center_px) {
        const Point delta = inverse_point(seed.projection, center_px) - local_center;
        return std::abs(delta.x) < .5F && std::abs(delta.y) < .5F;
    });
}

std::optional<Detection> LargeBoardSearch::read_oblique_neighbor(const cv::Mat& gray,
                                                                 Quad quad) const {
    const auto& config = this->config_.oblique_;
    auto match = decode(gray, quad, config.minimum_ring_matches_, config.minimum_contrast_, 2);
    if (match.id < 0)
        return std::nullopt;
    refine_verified_word(gray, quad, match, true, config.minimum_ring_matches_,
                         config.minimum_contrast_);
    if (!supports_oblique_edges(gray, quad, config.minimum_contrast_))
        return std::nullopt;
    return ordered_detection(quad, match);
}

void LargeBoardSearch::recover_oblique(const cv::Mat& gray, std::vector<Detection>& tags) {
    const auto& config = this->config_.oblique_;
    if (tags.size() < config.minimum_seeds_ || tags.size() > config.maximum_seeds_ ||
        config.maximum_area_ratio_ == 0)
        return;
    const auto thin = [&](const Detection& tag) { return is_oblique(tag.corners_px_, config); };
    if (static_cast<std::size_t>(std::count_if(tags.begin(), tags.end(), thin)) <
        config.minimum_seeds_)
        return;

    collect_seeds(tags, true);
    int trials = 0;
    for (const auto& seed : this->seeds_) {
        const auto pitches = estimate_oblique_pitches(seed);
        for (int side = 0; side < 4; ++side) {
            const auto location = oblique_location(gray, seed, pitches, side);
            if (!location)
                continue;
            if (++trials > this->config_.maximum_neighbor_trials_)
                return;
            const auto& [quad, local_center] = *location;
            if (const auto match = read_oblique_neighbor(gray, quad)) {
                this->centers_.push_back(project_point(seed.projection, local_center));
                tags.push_back(*match);
            }
        }
    }
}

const std::vector<Detection>& LargeBoardSearch::detect(const cv::Mat& gray) {
    tags_.clear();
    extract(gray);
    supplement(gray);
    return tags_;
}
const std::vector<Detection>& LargeBoardSearch::detect_mixed(const cv::Mat& gray,
                                                             bool retry_global_threshold) {
    detect(gray);
    if (retry_global_threshold && !has_board_pitch()) {
        // Adaptive erosion can remove thin sampled rails on a clean, sharply printed sheet.
        // Read the intact components at the guide's bimodal luminance threshold.
        cv::threshold(sampled_, mask_, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        search_mask(gray);
        supplement(gray);
    }
    if (!this->tags_.empty())
        this->small_.append_native_exposures(
                gray,
                {this->config_.small_threshold_, this->config_.small_dark_threshold_,
                 this->config_.small_bright_threshold_},
                this->tags_);
    return tags_;
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
