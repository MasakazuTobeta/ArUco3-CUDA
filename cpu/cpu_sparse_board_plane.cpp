// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <vector>
#include "cpu_periodic_field.hpp"
#include "cpu_sparse_board_search.hpp"
#include "grid_alignment.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::cpu::detail {
namespace tag = apriltag_small_cpu::detail;
namespace {
constexpr int kGuideScale = 8;

bool has_sparse_illumination(const cv::Mat& gray, const CpuSparsePlaneOptions& limits) {
    // Reject textured scenes before the larger plane survey.
    std::array<int, 16> patch_levels{};
    int gradients = 0, smooth = 0;
    for (int j = 0; j < 4; ++j) {
        const int y = (2 * j + 1) * gray.rows / 8;
        const auto* row = gray.ptr<uchar>(y);
        const auto* bottom = gray.ptr<uchar>(y + 3);
        for (int i = 0; i < 8; ++i) {
            const int x = (2 * i + 1) * gray.cols / 16;
            const int level = (row[x] + row[x + 1] + bottom[x] + bottom[x + 1] + 2) / 4;
            ++patch_levels[level / 16];
            gradients += std::abs(static_cast<int>(row[x]) - row[x + 8]) >= 10;
            smooth += std::abs(static_cast<int>(row[x]) - row[x + 1]) <= 1;
        }
    }
    int dominant_samples = 0;
    for (int k = 0; k < 14; ++k)
        dominant_samples = std::max(dominant_samples,
                                    patch_levels[k] + patch_levels[k + 1] + patch_levels[k + 2]);
    return dominant_samples >= limits.minimum_dominant_samples_ || smooth >= 20 || gradients < 5;
}

bool has_clear_rim(const cv::Mat& gray, const CpuSparsePlaneOptions& limits) {
    // The fine boundary detector can complete long runs of clipped print.
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side < 2;
        const int extent = vertical ? gray.rows : gray.cols;
        const int fixed = (side % 2 == 0) ? 8 : (vertical ? gray.cols : gray.rows) - 9;
        std::array<int, 32> values{};
        int bright = 0;
        for (int k = 0; k < 32; ++k) {
            const int along = (2 * k + 1) * extent / 64;
            const int value =
                    vertical ? gray.ptr<uchar>(along)[fixed] : gray.ptr<uchar>(fixed)[along];
            values[k] = value;
            bright = std::max(bright, value);
        }
        int dark = 0;
        for (int value : values) {
            dark = value + limits.rim_contrast_ < bright ? dark + 1 : 0;
            if (dark >= limits.minimum_rim_run_)
                return false;
        }
    }
    return true;
}

bool has_low_curvature(const cv::Mat& gray, const CpuSparsePlaneOptions& limits) {
    int nonlinear_samples = 0;
    for (int ycell = 0; ycell < 3; ++ycell) {
        const int y = (2 * ycell + 1) * gray.rows / 6;
        const auto* line = gray.ptr<uchar>(y);
        const auto* next = gray.ptr<uchar>(y + 1);
        for (int xcell = 0; xcell < 4; ++xcell) {
            const int x = (2 * xcell + 1) * gray.cols / 8;
            const int offset = gray.cols / 10;
            const int up = gray.rows / 10;
            const int horiz = std::abs(2 * line[x] - line[x - offset] - line[x + offset]);
            const int vert =
                    std::abs(2 * line[x] - gray.ptr<uchar>(y - up)[x] - gray.ptr<uchar>(y + up)[x]);
            const int rough = std::abs(line[x] - line[x + 1]) + std::abs(line[x] - next[x]);
            const int curve = std::max(horiz, vert);
            nonlinear_samples += curve > 8 + 3 * rough && curve < 65;
        }
    }
    return nonlinear_samples <= limits.maximum_nonlinear_samples_;
}
// Adjacent dark samples distinguish extended ink from isolated noise.
bool has_print_contrast(const cv::Mat& gray) {
    std::array<int, 16> coarse_histogram{};
    int darkest = 255, largest_step = 0, edges = 0, flat = 0, noisy = 0;
    std::array<std::uint8_t, 384> survey{};
    for (int j = 0; j < 16; ++j) {
        const int y = (2 * j + 1) * gray.rows / 32;
        const auto* r = gray.ptr<uchar>(y);
        const auto* n = gray.ptr<uchar>(y + 1);
        for (int i = 0; i < 24; ++i) {
            const int x = (2 * i + 1) * gray.cols / 48;
            const int mean = (r[x] + r[x + 1] + n[x] + n[x + 1] + 2) / 4;
            const int local =
                    std::max(std::abs(mean - static_cast<int>(r[x + 8])),
                             std::abs(mean - static_cast<int>(gray.ptr<uchar>(y + 8)[x])));
            edges += local >= 8;
            flat += std::abs(static_cast<int>(r[x]) - r[x + 1]) <= 1;
            noisy += std::abs(static_cast<int>(r[x]) - r[x + 1]) >= 7;
            survey[24 * j + i] = mean;
            ++coarse_histogram[mean / 16];
            darkest = std::min(darkest, mean);
            largest_step = std::max(largest_step, std::abs(mean - static_cast<int>(r[x + 4])));
        }
    }
    const auto it = std::max_element(coarse_histogram.begin(), coarse_histogram.end());
    const int mode = int(it - coarse_histogram.begin());
    const int nearby = *it + (mode ? coarse_histogram[mode - 1] : 0) +
                       (mode < 15 ? coarse_histogram[mode + 1] : 0);
    const bool distinct =
            (flat >= 290 && edges >= 3 && edges < 100) || (noisy >= 150 && nearby >= 280);
    int neighbors = 0;
    for (int j = 1; j < 16; ++j)
        for (int i = 1; i < 24; ++i) {
            const int k = 24 * j + i, cut = mode * 16 - 24;
            if (survey[k] < cut && (survey[k - 1] < cut || survey[k - 24] < cut))
                ++neighbors;
        }
    if (!neighbors && !distinct)
        return false;
    if (!distinct && (nearby < 260 || (16 * mode + 8 - darkest < 44 && largest_step < 60)))
        return false;
    return true;
}

bool has_cell_transitions(const cv::Mat& gray, const cv::Rect& crop, int cut, bool vertical) {
    for (int i = 1; i < 8; ++i) {
        auto at = [&](int j) {
            int x = vertical ? crop.x + i * crop.width / 8 : crop.x + j;
            int y = vertical ? crop.y + j : crop.y + i * crop.height / 8;
            return gray.ptr<uchar>(y)[x];
        };
        const int span = vertical ? crop.height : crop.width;
        bool dark = at(0) < cut;
        int changes = 0;
        for (int j = 1; j < span; j += std::max(1, span / 40)) {
            const auto v = at(j);
            if (dark ? v > cut + 4 : v < cut - 4) {
                dark = !dark;
                ++changes;
            }
        }
        if (changes >= 4)
            return true;
    }
    return false;
}

bool accounts_for_regions(const std::vector<cv::Rect>& unknown, const CpuResult& found) {
    for (const auto& box : unknown) {
        bool covered = false;
        auto c = (box.tl() + box.br()) * .5;
        for (const auto& q : found.corners_) {
            const auto r = cv::boundingRect(q) + cv::Size(2 * kGuideScale, 2 * kGuideScale) -
                           cv::Point(kGuideScale, kGuideScale);
            if (r.contains(c)) {
                covered = true;
                break;
            }
        }
        if (!covered)
            return false;
    }
    return true;
}

void remove_duplicate_reads(CpuResult& found) {
    for (size_t i = 0; i < found.ids_.size(); ++i)
        for (size_t j = i + 1; j < found.ids_.size();) {
            if (found.ids_[i] == found.ids_[j] &&
                cv::norm(found.corners_[i][0] - found.corners_[j][0]) <
                        .15 * cv::norm(found.corners_[i][0] - found.corners_[i][2])) {
                found.ids_.erase(found.ids_.begin() + j);
                found.corners_.erase(found.corners_.begin() + j);
            } else
                ++j;
        }
}
}  // namespace

struct CpuSparseBoardSearch::Plane {
    int origin = 0, dx = 0, dy = 0, band = 0, noise = 0, level = 0;
    double strongest = 0.;
    bool cluttered = false;
};

bool CpuSparseBoardSearch::fit_plane(const cv::Mat& gray, Plane& plane) {
    cv::resize(gray, blocks_, {}, 1. / kGuideScale, 1. / kGuideScale, cv::INTER_LINEAR);
    // Medians of 4 × 4 spatial tiles reject local ink before estimating the two slopes.
    std::array<int, 16> tile{};
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            std::array<int, 25> samples;
            int i = 0;
            for (int j = 0; j < 5; ++j)
                for (int k = 0; k < 5; ++k)
                    samples[i++] = blocks_.at<uchar>((10 * y + 2 * j + 1) * blocks_.rows / 40,
                                                     (10 * x + 2 * k + 1) * blocks_.cols / 40);
            std::nth_element(samples.begin(), samples.begin() + 12, samples.end());
            tile[4 * y + x] = samples[12];
        }
    auto median = [](auto values) {
        auto it = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), it, values.end());
        return *it;
    };
    std::array<int, 8> dxs, dys;
    for (int i = 0; i < 4; ++i)
        for (int d = 0; d < 2; ++d) {
            dxs[2 * i + d] = tile[4 * i + d + 2] - tile[4 * i + d];
            dys[2 * i + d] = tile[4 * (d + 2) + i] - tile[4 * d + i];
        }
    const int dx = median(dxs), dy = median(dys);
    std::array<int, 16> offsets;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            offsets[4 * y + x] = tile[4 * y + x] - (2 * x + 1) * dx / 4 - (2 * y + 1) * dy / 4;
    const int origin = median(offsets);
    if (origin + dx + dy < options_.fine_plane_->minimum_center_luma_ ||
        std::max(std::abs(dx), std::abs(dy)) > options_.fine_plane_->maximum_axis_gradient_)
        return false;
    column_luma_.resize(blocks_.cols);
    for (int x = 0; x < blocks_.cols; ++x)
        column_luma_[x] = origin + 2 * x * dx / blocks_.cols;
    std::array<int, 256> histogram{};
    for (int y = 0; y < blocks_.rows; y += 4) {
        const int offset = 2 * y * dy / blocks_.rows;
        const auto* row = blocks_.ptr<uchar>(y);
        for (int x = 0; x < blocks_.cols; x += 4)
            ++histogram[std::min(255, std::abs(column_luma_[x] + offset - row[x]))];
    }
    const int total = ((blocks_.rows + 3) / 4) * ((blocks_.cols + 3) / 4);
    const int band = histogram_quantile(histogram, 3 * total / 4);
    if (band > options_.fine_plane_->maximum_residual_)
        return false;
    std::array<int, 256> differences{}, residuals{};
    int pairs = 0;
    const int stride_x = std::max(7, gray.cols / 32), stride_y = std::max(7, gray.rows / 22);
    // Reserve room for the final partial interval when the image width is not divisible by 32.
    sample_luma_.resize((gray.cols + stride_x - 1) / stride_x);
    for (int x = 3, i = 0; x + 2 < gray.cols; x += stride_x, ++i)
        sample_luma_[i] = origin + 2 * x * dx / gray.cols;
    for (int y = 5; y + 2 < gray.rows; y += stride_y) {
        const auto* row = gray.ptr<uchar>(y);
        const int offset = 2 * y * dy / gray.rows;
        for (int x = 3, i = 0; x + 2 < gray.cols; x += stride_x, ++i) {
            ++differences[std::abs(static_cast<int>(row[x]) - int(row[x + 1]))];
            ++residuals[std::min(255,
                                 std::abs(static_cast<int>(row[x]) - sample_luma_[i] - offset))];
            ++pairs;
        }
    }
    const int noise = histogram_quantile(differences, pairs / 2);
    // A sloping field with significant sensor noise can hide very faint marks.
    if (noise > 4 && std::max(std::abs(dx), std::abs(dy)) > std::max(4, noise / 2))
        return false;
    if (histogram_quantile(residuals, pairs / 2) > 2 + noise ||
        histogram_quantile(residuals, 3 * pairs / 4) > 3 + 2 * noise)
        return false;

    plane.origin = origin;
    plane.dx = dx;
    plane.dy = dy;
    plane.band = band;
    plane.noise = noise;
    return true;
}

void CpuSparseBoardSearch::threshold_plane(const cv::Mat& gray, Plane& plane) {
    // A coarse plane-subtracted guide produces dark islands.
    residual_.create(blocks_.size(), CV_8U);
    if (plane.dx == 0 && plane.dy == 0) {
        cv::subtract(cv::Scalar::all(plane.origin), blocks_, residual_);
    } else {
        for (int y = 0; y < blocks_.rows; ++y) {
            const auto* src = blocks_.ptr<uchar>(y);
            auto* dst = residual_.ptr<uchar>(y);
            const int offset = 2 * y * plane.dy / blocks_.rows;
            for (int x = 0; x < blocks_.cols; ++x)
                dst[x] = cv::saturate_cast<uchar>(column_luma_[x] + offset -
                                                  static_cast<int>(src[x]));
        }
    }
    double strongest = 0;
    cv::minMaxLoc(residual_, nullptr, &strongest);
    const int level = std::max(11 + 3 * plane.band, static_cast<int>(strongest * .46));
    cv::threshold(residual_, seed_, level, 255, cv::THRESH_BINARY);
    cv::findContours(seed_, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const bool cluttered = islands_.size() > options_.fine_plane_->clutter_components_;
    if (cluttered) {
        seed_.create(blocks_.size(), CV_8U);
        for (int y = 0; y < blocks_.rows; ++y) {
            const auto* a = gray.ptr<uchar>(y * kGuideScale + 1);
            const auto* b = gray.ptr<uchar>(y * kGuideScale + 6);
            auto* dst = seed_.ptr<uchar>(y);
            const int offset = 2 * y * plane.dy / blocks_.rows;
            for (int x = 0; x < blocks_.cols; ++x) {
                const int k = x * kGuideScale;
                const auto val =
                        std::max(std::max(a[k + 1], a[k + 6]), std::max(b[k + 1], b[k + 6]));
                dst[x] = column_luma_[x] + offset - val > level ? 255 : 0;
            }
        }
    }
    plane.strongest = strongest;
    plane.level = level;
    plane.cluttered = cluttered;
}

bool CpuSparseBoardSearch::read_plane_candidate(const cv::Mat& gray,
                                                const std::vector<cv::Point>& path,
                                                const cv::Rect& bounds, const cv::Rect& crop,
                                                CpuResult& found) {
    tag::CandidateQuad candidate;
    bool accepted = false;
    if (tag::sampled_quad(path, 3, .045F, polygon_, candidate)) {
        tag::Quad corners;
        for (int i = 0; i < 4; ++i)
            corners[i] = cv::Point2f(candidate.corners_[i]) * kGuideScale + cv::Point2f(3.5F, 3.5F);
        const auto center = .25F * (corners[0] + corners[1] + corners[2] + corners[3]);
        for (auto& corner : corners) {
            auto outward = corner - center;
            corner += outward * (4.F / std::max(4.F, static_cast<float>(cv::norm(outward))));
        }
        auto decoded = tag::decode(gray, corners, 23, 9, 2);
        if (decoded.id < 0 && tag::try_fit_sharp_border(gray, corners))
            decoded = tag::decode(gray, corners, 23, 9, 2);
        if (decoded.id >= 0) {
            apriltag_small_cpu::Detection detection{decoded.id, {}, decoded.distance};
            for (int i = 0; i < 4; ++i)
                detection.corners_px_[i] = corners[(i + 4 - decoded.rotation) % 4];
            if (tag::try_fit_sharp_border(gray, detection.corners_px_) ||
                tag::align_decoded_grid(gray, detection)) {
                found.ids_.push_back(detection.id_);
                found.corners_.emplace_back(detection.corners_px_.begin(),
                                            detection.corners_px_.end());
                accepted = true;
            }
        }
    }
    if (!accepted) {
        auto tags = board_.detect(gray(crop));
        if (tags.empty() && crop.area() < 30000)
            tags = dense_.detect(gray(crop), true);
        if (tags.empty() && std::max(bounds.width, bounds.height) < 26)
            tags = small_.detect(gray(crop));
        for (auto detection : tags) {
            for (auto& corner : detection.corners_px_)
                corner += cv::Point2f(crop.tl());
            if (!tag::try_fit_sharp_border(gray, detection.corners_px_))
                tag::align_decoded_grid(gray, detection);
            found.ids_.push_back(detection.id_);
            found.corners_.emplace_back(detection.corners_px_.begin(), detection.corners_px_.end());
            accepted = true;
        }
    }
    return accepted;
}

bool CpuSparseBoardSearch::read_plane_regions(const cv::Mat& gray, const Plane& plane,
                                              CpuResult& found, std::vector<cv::Rect>& unknown) {
    for (int pass = 0; pass < 2; ++pass) {
        // The lower threshold can recover faint prints after masking strong reads.
        if (pass == 1) {
            const int low = std::max(10, 4 * plane.band + 5);
            if (low >= plane.level)
                break;
            cv::threshold(residual_, seed_, low, 255, cv::THRESH_BINARY);
            for (const auto& quad : found.corners_) {
                auto box = cv::boundingRect(quad);
                auto occupied =
                        cv::Rect(box.x / kGuideScale - 2, box.y / kGuideScale - 2,
                                 box.width / kGuideScale + 5, box.height / kGuideScale + 5) &
                        cv::Rect({}, seed_.size());
                seed_(occupied).setTo(0);
            }
            cv::morphologyEx(seed_, seed_, cv::MORPH_CLOSE, cv::Mat());
        }
        if (pass || plane.cluttered)
            cv::findContours(seed_, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (islands_.size() > options_.fine_plane_->maximum_strong_components_ && pass == 0)
            return false;
        if (pass && islands_.size() > options_.fine_plane_->maximum_weak_components_ &&
            found.ids_.size() >= 2 && unknown.empty())
            break;
        for (auto& path : islands_) {
            auto bounds = cv::boundingRect(path);
            if (std::min(bounds.width, bounds.height) < 2 ||
                std::max(bounds.width, bounds.height) > 5 * std::min(bounds.width, bounds.height))
                continue;
            if (bounds.area() < 3)
                continue;
            if (bounds.area() > 20 && cv::contourArea(path) < .30 * bounds.area())
                continue;
            auto crop = cv::Rect(kGuideScale * bounds.x - 2 * kGuideScale,
                                 kGuideScale * bounds.y - 2 * kGuideScale,
                                 kGuideScale * bounds.width + 4 * kGuideScale,
                                 kGuideScale * bounds.height + 4 * kGuideScale) &
                        cv::Rect({}, gray.size());
            if (pass != 0 && plane.cluttered) {
                if (bounds.width * kGuideScale > gray.cols / 2 ||
                    bounds.height * kGuideScale > gray.rows / 2)
                    continue;
                const int cut =
                        column_luma_[std::min(bounds.x + bounds.width / 2, blocks_.cols - 1)] +
                        2 * (bounds.y + bounds.height / 2) * plane.dy / blocks_.rows -
                        std::max(16, 4 * plane.band);
                if (!has_cell_transitions(gray, crop, cut, false) ||
                    !has_cell_transitions(gray, crop, cut, true))
                    continue;
            }
            const bool accepted = read_plane_candidate(gray, path, bounds, crop, found);
            if (!accepted && pass == 0 && bounds.area() > 9)
                unknown.push_back(crop);
        }
    }
    return true;
}

bool CpuSparseBoardSearch::read_small_regions(const cv::Mat& gray, const Plane& plane,
                                              CpuDetector* native, CpuResult& found) {
    // Preserve unresolved small prints that fall between coarse-guide samples.
    if (found.ids_.empty() || plane.noise > options_.fine_plane_->maximum_crop_noise_ ||
        plane.band > options_.fine_plane_->maximum_crop_residual_)
        return true;
    cv::Mat remaining_ink;
    cv::threshold(residual_, remaining_ink, std::max(14, 6 * plane.band + 5 * plane.noise), 255,
                  cv::THRESH_BINARY);
    for (const auto& quad : found.corners_) {
        const auto bounds = cv::boundingRect(quad);
        const auto occupied = cv::Rect(bounds.x / kGuideScale - 1, bounds.y / kGuideScale - 1,
                                       (bounds.width + kGuideScale - 1) / kGuideScale + 3,
                                       (bounds.height + kGuideScale - 1) / kGuideScale + 3) &
                              cv::Rect({}, remaining_ink.size());
        remaining_ink(occupied).setTo(0);
    }
    cv::findContours(remaining_ink, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> unresolved;
    for (const auto& path : islands_) {
        const auto bounds = cv::boundingRect(path);
        if (std::max(bounds.width, bounds.height) > 8 * std::min(bounds.width, bounds.height))
            continue;
        if (std::max(bounds.width, bounds.height) >
                    options_.fine_plane_->maximum_small_crop_side_ ||
            !native || unresolved.size() >= options_.fine_plane_->maximum_small_crops_) {
            return false;
        }
        auto crop = cv::Rect((bounds.x - 3) * kGuideScale, (bounds.y - 3) * kGuideScale,
                             (bounds.width + 6) * kGuideScale, (bounds.height + 6) * kGuideScale) &
                    cv::Rect({}, gray.size());
        for (auto it = unresolved.begin(); it != unresolved.end();) {
            if ((crop & *it).area() > 0) {
                crop |= *it;
                it = unresolved.erase(it);
            } else
                ++it;
        }
        unresolved.push_back(crop);
    }
    bool unconfirmed = false;
    for (const auto& crop : unresolved) {
        CpuResult local;
        if (native->detect(gray(crop), &local) != Status::kOk) {
            return false;
        }
        unconfirmed |= local.ids_.empty();
        for (size_t i = 0; i < local.ids_.size(); ++i) {
            auto& corners = local.corners_[i];
            for (auto& corner : corners)
                corner += cv::Point2f(crop.tl());
            bool duplicate = false;
            for (size_t j = 0; j < found.ids_.size(); ++j) {
                if (found.ids_[j] == local.ids_[i] &&
                    cv::norm(corners[0] - found.corners_[j][0]) <
                            .15 * cv::norm(corners[0] - corners[2])) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                found.ids_.push_back(local.ids_[i]);
                found.corners_.push_back(std::move(corners));
            }
        }
    }
    return !unconfirmed;
}

bool CpuSparseBoardSearch::verify_background(const cv::Mat& gray, const Plane& plane,
                                             const CpuResult& found, bool unexplained_ink) {
    if (found.ids_.empty() && plane.noise >= 6 &&
        std::max(std::abs(plane.dx), std::abs(plane.dy)) <= 3 && !unexplained_ink) {
        cv::Mat means;
        cv::blur(blocks_, means, {5, 5}, {-1, -1}, cv::BORDER_REFLECT_101);
        double lo, hi;
        cv::minMaxLoc(means, &lo, &hi);
        const double expected = cv::mean(means)[0];
        if (std::max(expected - lo, hi - expected) < 3 + 0.72 * plane.noise) {
            return true;
        }
    }
    const bool high_contrast_board = found.ids_.size() >= 2 && plane.strongest > 148 &&
                                     std::max(std::abs(plane.dx), std::abs(plane.dy)) <= 5;
    if (!high_contrast_board) {
        cv::Mat filtered, field;
        cv::medianBlur(blocks_, filtered, 3);
        cv::resize(filtered, field, {}, .25, .25, cv::INTER_AREA);
        const int tolerance = 3 + (plane.noise + 1) / 2;
        for (int y = 0; y < field.rows; ++y) {
            auto* row = field.ptr<uchar>(y);
            const int offset = plane.dy * (8 * y + 4) / blocks_.rows;
            for (int x = 0; x < field.cols; ++x) {
                int pred = plane.origin + plane.dx * (8 * x + 4) / blocks_.cols + offset;
                row[x] = std::abs(row[x] - pred) > tolerance ? 255 : 0;
            }
        }
        for (const auto& q : found.corners_) {
            const auto r = cv::boundingRect(q);
            const cv::Rect bounds = cv::Rect(r.x / 32 - 1, r.y / 32 - 1, (r.width + 31) / 32 + 3,
                                             (r.height + 31) / 32 + 3) &
                                    cv::Rect({}, field.size());
            field(bounds).setTo(0);
        }
        cv::findContours(field, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& path : islands_) {
            const auto b = cv::boundingRect(path);
            if (std::max(b.width, b.height) > 8 * std::min(b.width, b.height))
                continue;
            if (b.area() > 2 || (!plane.noise && b.area() > 1))
                return false;
        }
    }
    if (found.ids_.empty() && plane.strongest <= 12) {
        double lo, hi;
        cv::minMaxLoc(gray, &lo, &hi);
        if (hi != lo)
            return false;
    }
    if (found.ids_.empty() && plane.strongest > 12 && !plane.cluttered) {
        bool elongated = false;
        cv::threshold(residual_, seed_, plane.level, 255, cv::THRESH_BINARY);
        cv::findContours(seed_, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& path : islands_) {
            const auto b = cv::boundingRect(path);
            if (std::max(b.width, b.height) <= 8 * std::min(b.width, b.height))
                return false;
            elongated = true;
        }
        if (!elongated)
            return false;
    }
    return true;
}

bool CpuSparseBoardSearch::detect_plane(const cv::Mat& gray, CpuDetector* native,
                                        CpuResult& result) {
    if (!options_.fine_plane_ || gray.cols < 432 || gray.rows < 288 || gray.cols % kGuideScale ||
        gray.rows % kGuideScale || gray.total() < options_.fine_plane_->minimum_frame_pixels_ ||
        gray.total() > options_.fine_plane_->maximum_frame_pixels_)
        return false;
    if (!has_sparse_illumination(gray, *options_.fine_plane_) ||
        !has_clear_rim(gray, *options_.fine_plane_) ||
        !has_low_curvature(gray, *options_.fine_plane_) || !has_print_contrast(gray))
        return false;
    if (matches_periodic_background(gray, options_.minimum_periodic_contrast_))
        return true;
    Plane plane;
    if (!fit_plane(gray, plane))
        return false;
    threshold_plane(gray, plane);
    CpuResult found;
    std::vector<cv::Rect> unknown;
    if (!read_plane_regions(gray, plane, found, unknown) || !accounts_for_regions(unknown, found))
        return false;
    remove_duplicate_reads(found);
    if (!found.ids_.empty()) {
        bool large = false;
        for (const auto& quad : found.corners_) {
            const auto r = cv::boundingRect(quad);
            large |= std::min(r.width, r.height) > 5 * kGuideScale;
        }
        if (!large)
            return false;
    }

    if (!read_small_regions(gray, plane, native, found)) {
        result = std::move(found);
        return false;
    }
    if (!verify_background(gray, plane, found, !unknown.empty()))
        return false;
    result = std::move(found);
    return true;
}
}  // namespace aruco3cuda::cpu::detail
