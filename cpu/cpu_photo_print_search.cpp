// SPDX-License-Identifier: Apache-2.0
#include "cpu_photo_print_search.hpp"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "border_search.hpp"
#include "grid_alignment.hpp"
#include "guide_contours.hpp"
#include "luma_distribution.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"
namespace aruco3cuda::cpu::detail {
namespace tag = aruco3cuda::apriltag_small_cpu::detail;
using Detection = aruco3cuda::apriltag_small_cpu::Detection;
struct CpuPhotoPrintSearch::Impl {
    explicit Impl(CpuPhotoPrintOptions config) : options_(config) {}
    CpuPhotoPrintOptions options_;
    cv::Mat guide_, mask_;
    std::vector<std::vector<cv::Point>> contours_;
    ContourScanner contour_scanner_;
    std::vector<cv::Point> polygon_;
    std::vector<Detection> rim_, plausible_, previous_;
    cv::Size size_;
    tag::BorderSearch border_{[] {
                                  aruco3cuda::apriltag_small_cpu::BorderConfig c;
                                  c.packed_contours_ = true;
                                  c.luma_threshold_ = 117;
                                  return c;
                              }(),
                              3};
    enum class Field { kIneligible, kSmooth, kTextured };
    Field classify(const cv::Mat& gray) const {
        int textured = 0;
        for (int y = 4; y + 3 < gray.rows && textured < 4; y += std::max(11, gray.rows / 8))
            for (int x = 4; x + 3 < gray.cols && textured < 4; x += std::max(13, gray.cols / 12)) {
                const int sample = gray.at<uchar>(y, x);
                textured += std::max(std::abs(sample - gray.at<uchar>(y + 3, x)),
                                     std::abs(sample - gray.at<uchar>(y, x + 3))) >=
                            options_.texture_delta_;
            }
        if (textured < 4)
            return Field::kIneligible;
        tag::LumaDistribution::Bins bins{};
        int samples = 0, rough = 0, texture = 0;
        // A graded surface with sensor noise varies across just one axis. Keep its full contour
        // search.
        std::array<int, 64> column_sums{};
        int min_row = 255, max_row = 0, row_count = 0, columns = 0;
        for (int y = 5; y + 3 < gray.rows; y += std::max(11, gray.rows / 24)) {
            ++row_count;
            int row_sum = 0;
            columns = 0;
            for (int x = 5; x + 3 < gray.cols; x += std::max(13, gray.cols / 32)) {
                int a = gray.at<uchar>(y, x);
                row_sum += a;
                column_sums[columns++] += a;
                ++bins[a];
                ++samples;
                const int delta = std::max(abs(a - gray.at<uchar>(y + 3, x)),
                                           abs(a - gray.at<uchar>(y, x + 3)));
                rough += delta >= 16;
                texture += delta >= options_.texture_delta_;
            }
            if (columns > 0) {
                min_row = std::min(min_row, row_sum / columns);
                max_row = std::max(max_row, row_sum / columns);
            }
        }
        if (samples <= 40 || 100 * texture < options_.minimum_texture_percent_ * samples)
            return Field::kIneligible;
        tag::LumaDistribution levels(bins);
        const int high = levels.percentile(90);
        const bool plain = 100 * rough <= options_.maximum_rough_percent_ * samples &&
                           high <= options_.maximum_high_ &&
                           high - levels.percentile(10) >= options_.minimum_background_span_ &&
                           levels.percentile(50) >= options_.minimum_median_ &&
                           high >= options_.minimum_high_ &&
                           levels.below(100) * 100 <= options_.maximum_dark_percent_ * samples;
        const auto extrema =
                std::minmax_element(column_sums.begin(), column_sums.begin() + columns);
        const bool varied =
                max_row - min_row >= options_.minimum_axis_span_ &&
                *extrema.second - *extrema.first >= row_count * options_.minimum_axis_span_;
        const bool local =
                (!plain || (varied && 100 * texture > options_.local_texture_percent_ * samples)) &&
                levels.percentile(10) >= options_.local_minimum_low_ &&
                levels.percentile(50) >= options_.local_minimum_median_ &&
                high >= options_.local_minimum_high_ && high <= options_.maximum_high_ &&
                high - levels.percentile(10) >= options_.local_minimum_span_ &&
                levels.below(options_.local_dark_level_) * 100 <=
                        options_.local_maximum_dark_percent_ * samples;
        return local ? Field::kTextured : (plain ? Field::kSmooth : Field::kIneligible);
    }
    int nearby(const CpuResult& out, const tag::Quad& q) {
        const auto center = (q[0] + q[1] + q[2] + q[3]) * .25F;
        const auto diff = q[2] - q[0];
        for (std::size_t i = 0; i < out.corners_.size(); ++i) {
            const auto& o = out.corners_[i];
            const auto d = center - (o[0] + o[1] + o[2] + o[3]) * .25F;
            if (d.dot(d) < .03F * diff.dot(diff))
                return i;
        }
        return -1;
    }
    void publish(CpuResult& out, const Detection& t, int index) {
        if (index < 0) {
            out.ids_.push_back(t.id_);
            auto& corners = out.corners_.emplace_back();
            corners.reserve(4);
            for (const auto pt : t.corners_px_)
                corners.push_back(pt);
        } else if (out.ids_[index] == t.id_)
            std::copy_n(t.corners_px_.begin(), 4, out.corners_[index].begin());
    }
    bool differs(const tag::Quad& q, const std::vector<cv::Point2f>& o) {
        const float shift = options_.minimum_refit_shift_px_ * options_.minimum_refit_shift_px_;
        for (auto p : q) {
            bool close = false;
            for (auto a : o) {
                auto d = p - a;
                close |= d.dot(d) < shift;
            }
            if (!close)
                return true;
        }
        return false;
    }
    cv::Mat coarse_, seeds_, local_mask_;
    std::vector<std::vector<cv::Point>> islands_, local_contours_;
    std::vector<cv::Rect> windows_;
    cv::Mat half_;
    void scan_local(const cv::Mat& gray, const cv::Mat& region, cv::Point origin, int scale,
                    CpuResult& out, bool fixed_threshold = false) {
        if (fixed_threshold)
            cv::threshold(region, local_mask_, options_.core_threshold_, 255,
                          cv::THRESH_BINARY_INV);
        else
            cv::adaptiveThreshold(region, local_mask_, 255, cv::ADAPTIVE_THRESH_MEAN_C,
                                  cv::THRESH_BINARY_INV, options_.local_threshold_window_,
                                  options_.local_threshold_bias_);
        tag::find_guide_contours(local_mask_, contour_scanner_, local_contours_);
        for (const auto& part : local_contours_) {
            tag::CandidateQuad candidate;
            if (!tag::sampled_quad(part, std::max(7, 15 / scale), .035F, polygon_, candidate))
                continue;
            tag::Quad q;
            for (int j = 0; j < 4; ++j)
                q[j] = candidate.corners_[j] * scale + origin;
            if (nearby(out, q) >= 0)
                continue;
            auto m = tag::decode(gray, q, 24, 10, 2);
            if (m.id < 0 && tag::try_fit_sharp_border(gray, q))
                m = tag::decode(gray, q, 24, 10, 2);
            if (m.id < 0)
                continue;
            Detection t{m.id, {}, m.distance};
            for (int j = 0; j < 4; ++j)
                t.corners_px_[j] = q[(j + 4 - m.rotation) % 4];
            if (tag::align_decoded_grid(gray, t))
                publish(out, t, -1);
        }
    }
    void discover_dark_cores(const cv::Mat& gray, CpuResult& out) {
        // A dark core seeds a native-resolution, locally normalized search.
        if (out.ids_.size() > options_.maximum_known_prints_)
            return;
        auto area = cv::Rect({}, gray.size());
        if (out.ids_.size() >= 2U * options_.minimum_neighbor_prints_) {
            cv::Rect box;
            int side = 0;
            for (const auto& quad : out.corners_) {
                const auto bounds = cv::boundingRect(quad);
                box |= bounds;
                side = std::max(side, std::max(bounds.width, bounds.height));
            }
            const int pad = options_.neighbor_radius_sides_ * side;
            box = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & area;
            const auto origin = cv::Point(box.x & ~3, box.y & ~3);
            area = cv::Rect(origin, box.br());
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        const int threshold = options_.core_threshold_;
        if (threshold < 0)
            return;
        const auto ceiling = static_cast<uchar>(std::min(threshold, 255));
        seeds_.create(cvRound(area.height * .25), cvRound(area.width * .25), CV_8U);
        std::size_t dark_pixels = 0;
        for (int y = 0; y < seeds_.rows; ++y) {
            const auto* row = gray.ptr<uchar>(area.y + 4 * y) + area.x;
            auto* seed = seeds_.ptr<uchar>(y);
            auto counts = vdupq_n_u32(0);
            int x = 0;
            // INTER_NEAREST with scale .25 reads source (4x,4y), including on strided ROIs.
            for (; x + 16 <= seeds_.cols && area.width / 4 - x >= 16; x += 16) {
                const auto samples = vld4q_u8(row + 4 * x).val[0];
                const auto selected = vcleq_u8(samples, vdupq_n_u8(ceiling));
                vst1q_u8(seed + x, selected);
                counts = vpadalq_u16(counts, vpaddlq_u8(vshrq_n_u8(selected, 7)));
            }
            dark_pixels += vaddvq_u32(counts);
            for (; x < seeds_.cols; ++x) {
                const bool selected = row[4 * x] <= ceiling;
                seed[x] = selected ? 255 : 0;
                dark_pixels += selected;
            }
        }
        if (dark_pixels == 0)
            return;
#else
        cv::resize(gray(area), coarse_, {}, .25, .25, cv::INTER_NEAREST);
        cv::threshold(coarse_, seeds_, options_.core_threshold_, 255, cv::THRESH_BINARY_INV);
#endif
        cv::findContours(seeds_, islands_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        windows_.clear();
        // On a dark, cluttered background, only follow a similarly sized nearby verified print.
        bool busy = islands_.size() > options_.maximum_sparse_components_;
        if (busy) {
#if !defined(__aarch64__) || !defined(__ARM_NEON)
            const auto dark_pixels = cv::countNonZero(seeds_);
#endif
            busy = dark_pixels > options_.maximum_sparse_fraction_ * seeds_.total();
        }
        if (busy && out.ids_.size() < options_.minimum_neighbor_prints_)
            return;
        for (const auto& c : islands_) {
            auto b = cv::boundingRect(c);
            b.x += area.x / 4;
            b.y += area.y / 4;
            const int longest = std::max(b.width, b.height);
            if (4 * longest < options_.minimum_core_side_px_ ||
                4 * longest > options_.maximum_core_side_px_ ||
                std::min(b.width, b.height) * 4 < longest)
                continue;
            const auto center = cv::Point2f((b.x + .5F * b.width) * 4, (b.y + .5F * b.height) * 4);
            bool found = false;
            bool neighbor = false;
            for (const auto& corners : out.corners_) {
                const auto delta = center - .5F * (corners[0] + corners[2]);
                const auto diag = corners[0] - corners[2];
                if (busy &&
                    delta.dot(delta) <= static_cast<float>(options_.neighbor_radius_sides_ *
                                                           options_.neighbor_radius_sides_) *
                                                diag.dot(diag)) {
                    const auto bbox = cv::boundingRect(corners);
                    neighbor |=
                            4 * b.width >= .5F * bbox.width && 4 * b.width <= 1.8F * bbox.width &&
                            4 * b.height >= .5F * bbox.height && 4 * b.height <= 1.8F * bbox.height;
                }
                if (delta.dot(delta) < .07F * diag.dot(diag)) {
                    found = true;
                    break;
                }
            }
            if (found || (busy && !neighbor))
                continue;
            const int pad = busy ? std::max(6, longest)
                                 : std::max(options_.minimum_local_padding_px_, 6 + longest);
            // A fragmented dark border can lie to one side of the print. Search its neighborhood.
            auto rect = cv::Rect(4 * b.x - pad, 4 * b.y - pad, 4 * b.width + 2 * pad,
                                 4 * b.height + 2 * pad) &
                        cv::Rect({}, gray.size());
            bool covered = false;
            for (const auto& previous : windows_)
                if ((previous & rect).area() == rect.area()) {
                    covered = true;
                    break;
                }
            if (covered)
                continue;
            windows_.push_back(rect);
            if (!busy && 4 * longest >= options_.minimum_half_core_side_px_) {
                // Sample even source indices; the full-resolution retry includes the same window.
                const auto patch = gray(rect);
                cv::resize(patch, half_, {}, .5, .5, cv::INTER_NEAREST);
                const auto before = out.ids_.size();
                scan_local(gray, half_, rect.tl(), 2, out);
                if (out.ids_.size() > before)
                    continue;
            }
            scan_local(gray, gray(rect), rect.tl(), 1, out, busy);
        }
    }
    void detect(const cv::Mat& gray, CpuResult& out) {
        const int step = options_.guide_stride_px_;
        if (step != 1)
            cv::resize(gray, guide_, {(gray.cols + step - 1) / step, (gray.rows + step - 1) / step},
                       0, 0, cv::INTER_AREA);
        const cv::Mat& guide = step == 1 ? gray : guide_;
        cv::threshold(guide, mask_, options_.ink_threshold_, 255, cv::THRESH_BINARY_INV);
        tag::find_guide_contours(mask_, contour_scanner_, contours_);
        rim_.clear();
        plausible_.clear();
        for (const auto& c : contours_) {
            auto b = cv::boundingRect(c);
            if (std::min(b.width, b.height) < 7)
                continue;
            if (b.width < guide.cols / 2 && b.height < guide.rows / 2) {
                int side = b.y == 0                 ? 0
                           : b.br().x == guide.cols ? 1
                           : b.br().y == guide.rows ? 2
                           : b.x == 0               ? 3
                                                    : -1;
                if (side >= 0) {
                    auto r = (b + cv::Size(16, 16) - cv::Point(8, 8)) & cv::Rect({}, guide.size());
                    border_.append_window(guide, side, r, rim_);
                }
            }
            tag::CandidateQuad candidate;
            if (!tag::sampled_quad(c, 7, .035F, polygon_, candidate))
                continue;
            tag::Quad q;
            for (int j = 0; j < 4; ++j)
                q[j] = {(candidate.corners_[j].x + .5F) * gray.cols / guide.cols - .5F,
                        (candidate.corners_[j].y + .5F) * gray.rows / guide.rows - .5F};
            int idx = nearby(out, q);
            if (idx >= 0 && !differs(q, out.corners_[idx]))
                continue;
            const auto m = tag::decode(gray, q, 25, 10, 2);
            if (m.id < 0)
                continue;
            Detection t{m.id, {}, m.distance};
            for (int j = 0; j < 4; ++j)
                t.corners_px_[j] = q[(j + 4 - m.rotation) % 4];
            plausible_.push_back(t);
            if (tag::align_decoded_grid(gray, t))
                publish(out, t, idx);
        }
        for (auto& t : rim_)
            for (auto& q : t.corners_px_)
                q = {(q.x + .5F) * gray.cols / guide.cols - .5F,
                     (q.y + .5F) * gray.rows / guide.rows - .5F};
        border_.align_visible(gray, rim_, .2F, 1.65F);
        for (auto& t : rim_) {
            int idx = nearby(out, t.corners_px_);
            if (idx >= 0)
                continue;
            auto supported = [&](const auto& list) {
                return std::any_of(list.begin(), list.end(), [&](const auto& other) {
                    auto d = (t.corners_px_[0] + t.corners_px_[2] - other.corners_px_[0] -
                              other.corners_px_[2]) *
                             .5F;
                    auto diag = t.corners_px_[0] - t.corners_px_[2];
                    return other.id_ == t.id_ && d.dot(d) < .06F * diag.dot(diag);
                });
            };
            if ((supported(plausible_) || supported(previous_)) &&
                border_.verify_complete_payload(gray, t, 1.F))
                publish(out, t, idx);
        }
    }
};

CpuPhotoPrintSearch::CpuPhotoPrintSearch(CpuPhotoPrintOptions options) {
    const auto in_range = [](int value, int low, int high) {
        return value >= low && value <= high;
    };
    if (!in_range(options.texture_delta_, 1, 255) ||
        !in_range(options.minimum_texture_percent_, 0, options.local_texture_percent_) ||
        !in_range(options.local_texture_percent_, 0, 100) ||
        !in_range(options.minimum_axis_span_, 0, 255) ||
        !in_range(options.local_minimum_low_, 0, options.local_minimum_median_) ||
        !in_range(options.local_minimum_median_, 0, options.local_minimum_high_) ||
        !in_range(options.local_minimum_high_, 0, options.maximum_high_) ||
        !in_range(options.local_minimum_span_, 0, 255) ||
        !in_range(options.local_dark_level_, 0, 255) ||
        !in_range(options.local_maximum_dark_percent_, 0, 100) ||
        !in_range(options.core_threshold_, 0, 255) ||
        !in_range(options.minimum_core_side_px_, 4, options.maximum_core_side_px_) ||
        !in_range(options.maximum_core_side_px_, 4, 4096) ||
        options.minimum_neighbor_prints_ == 0 || options.minimum_neighbor_prints_ > 256 ||
        options.maximum_known_prints_ < options.minimum_neighbor_prints_ ||
        options.maximum_known_prints_ > 4096 || !in_range(options.neighbor_radius_sides_, 1, 16) ||
        options.maximum_sparse_components_ == 0 ||
        !(options.maximum_sparse_fraction_ >= 0.0 && options.maximum_sparse_fraction_ <= 1.0) ||
        !in_range(options.minimum_half_core_side_px_, 4, 4096) ||
        !in_range(options.minimum_local_padding_px_, 0, 1024) ||
        !in_range(options.local_threshold_window_, 3, 255) ||
        options.local_threshold_window_ % 2 == 0 ||
        !in_range(options.local_threshold_bias_, 0, 255) || options.guide_stride_px_ < 1 ||
        options.guide_stride_px_ > 8 || options.minimum_median_ < 0 ||
        options.minimum_median_ > options.minimum_high_ ||
        options.minimum_high_ > options.maximum_high_ || options.maximum_high_ > 255 ||
        options.minimum_background_span_ < 0 || options.minimum_background_span_ > 255 ||
        options.ink_threshold_ < 0 || options.ink_threshold_ > 255 ||
        options.maximum_dark_percent_ < 0 || options.maximum_dark_percent_ > 100 ||
        options.maximum_rough_percent_ < 0 || options.maximum_rough_percent_ > 100 ||
        !(options.minimum_refit_shift_px_ >= 0 && options.minimum_refit_shift_px_ <= 32))
        throw std::invalid_argument("invalid photographic print search options");
    impl_ = std::make_unique<Impl>(options);
}
CpuPhotoPrintSearch::~CpuPhotoPrintSearch() = default;
void CpuPhotoPrintSearch::reset() noexcept {
    impl_->size_ = {};
    impl_->previous_.clear();
}
void CpuPhotoPrintSearch::supplement(const cv::Mat& gray, CpuVideoResult& value) {
    const auto field =
            gray.total() <= impl_->options_.maximum_frame_pixels_ && gray.type() == CV_8UC1
                    ? impl_->classify(gray)
                    : Impl::Field::kIneligible;
    if (field == Impl::Field::kIneligible) {
        reset();
        return;
    }
    if (gray.size() != impl_->size_) {
        reset();
        impl_->size_ = gray.size();
    }
    auto& out = value.detections_;
    const auto count = out.ids_.size();
    if (field == Impl::Field::kTextured)
        impl_->discover_dark_cores(gray, out);
    else
        impl_->detect(gray, out);
    if (out.ids_.size() > count) {
        value.full_frame_ = true;
        value.roi_count_ = 0;
    }
    impl_->previous_.clear();
    for (std::size_t i = 0; i < out.ids_.size(); ++i) {
        Detection t{out.ids_[i], {}, 0};
        std::copy_n(out.corners_[i].begin(), 4, t.corners_px_.begin());
        impl_->previous_.push_back(t);
    }
}
}  // namespace aruco3cuda::cpu::detail
