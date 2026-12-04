// SPDX-License-Identifier: Apache-2.0
#include "returning_views.hpp"

#include "binary_median.hpp"
#include "cpu_returning_view_guard.hpp"
#include "cpu_returning_view_guide.hpp"
#include "grid_alignment.hpp"
#include "guide_average.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
class ChangedViewPrints {
public:
    void reset() noexcept { slots_ = {}; }
    void observe(const cv::Mat& gray, int slot, std::uint64_t gen, bool empty) {
        if (slot < 0)
            return;
        auto& entry = slots_[slot];
        if (entry.gen != gen || entry.image.size() != gray.size()) {
            gray.copyTo(entry.image);
            average_gray4x4(gray, entry.guide);
            entry.gen = gen;
            entry.empty = empty;
        }
    }
    std::vector<Detection> find(const cv::Mat& gray, int slot, std::uint64_t gen,
                                const std::vector<Detection>& known,
                                const ReturningViewConfig& config, bool* complete = nullptr) {
        std::vector<Detection> found;
        if (complete)
            *complete = false;
        if (slot < 0 || slots_[slot].gen != gen || slots_[slot].image.size() != gray.size())
            return found;
        const auto& entry = slots_[slot];
        if (complete && !entry.empty)
            return found;
        average_gray4x4(gray, guide_);
        cv::absdiff(guide_, entry.guide, delta_);
        cv::threshold(delta_, mask_, config.guide_change_levels_, 255, cv::THRESH_BINARY);
        median_binary3(mask_, clean_);
        if (cv::countNonZero(clean_) > .13 * clean_.total())
            return found;
        cv::findContours(clean_, guides_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (guides_.size() > static_cast<std::size_t>(config.maximum_changed_regions_))
            return found;
        for (const auto& contour : guides_) {
            const auto box = cv::boundingRect(contour);
            if (std::min(box.width, box.height) < 4 || std::max(box.width, box.height) > 36)
                continue;
            auto area = cv::Rect(box.x * 4 - 14, box.y * 4 - 14, box.width * 4 + 28,
                                 box.height * 4 + 28) &
                        cv::Rect({}, gray.size());
            if (std::any_of(known.begin(), known.end(), [&](const auto& t) {
                    auto b = cv::boundingRect(t.corners_px_);
                    return (b & area).area() > .65 * std::min(b.area(), area.area());
                }))
                continue;
            cv::absdiff(gray(area), entry.image(area), local_);
            cv::threshold(local_, local_mask_, config.native_change_levels_, 255,
                          cv::THRESH_BINARY);
            cv::morphologyEx(local_mask_, local_mask_, cv::MORPH_CLOSE, close_kernel_);
            cv::findContours(local_mask_, patches_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            if (!patches_.empty())
                cv::subtract(cv::Scalar::all(255), local_, inverse_);
            for (const auto& c : patches_) {
                const auto bounds = cv::boundingRect(c);
                if (std::min(bounds.width, bounds.height) < 16 ||
                    std::max(bounds.width, bounds.height) > 136)
                    continue;
                std::vector<cv::Point> hull;
                cv::convexHull(c, hull);
                std::vector<cv::Point> corners;
                cv::approxPolyDP(hull, corners, .038 * cv::arcLength(hull, true), true);
                if (corners.size() != 4 || cv::contourArea(corners) < .5 * bounds.area())
                    continue;
                if (cv::contourArea(corners, true) < 0)
                    std::reverse(corners.begin(), corners.end());
                Quad q;
                for (int i = 0; i < 4; ++i)
                    q[i] = corners[i];
                const auto old = q;
                if (!refine_quad(inverse_, q, true))
                    q = old;
                for (auto& t : q)
                    t += Point(area.tl());
                auto code = decode_inside(gray, q, config.minimum_payload_contrast_);
                if (code.id < 0) {
                    // The difference silhouette can include the white paper margin.
                    const auto center = (q[0] + q[1] + q[2] + q[3]) * .25F;
                    const auto initial = q;
                    for (float scale : {.83F, .9F, .75F}) {
                        q = initial;
                        for (auto& t : q)
                            t = center + (t - center) * scale;
                        const auto raw = q;
                        if (!try_fit_sharp_border(gray, q) && !refine_quad(gray, q, true))
                            q = raw;
                        code = decode_inside(gray, q, config.minimum_payload_contrast_);
                        if (code.id >= 0)
                            break;
                    }
                }
                if (code.id < 0)
                    continue;
                std::rotate(q.begin(), q.begin() + (4 - code.rotation) % 4, q.end());
                auto t = Detection{code.id, q, code.distance};
                auto fit = t;
                if (try_align_sharp_grid(gray, fit)) {
                    const auto confirm =
                            decode_inside(gray, fit.corners_px_, config.minimum_payload_contrast_);
                    if (confirm.id == t.id_ && confirm.rotation == 0) {
                        fit.corrected_bits_ = confirm.distance;
                        t = fit;
                    }
                }
                if (std::none_of(known.begin(), known.end(),
                                 [&](auto& prior) {
                                     return same_print_location(t.corners_px_, prior.corners_px_);
                                 }) &&
                    std::none_of(found.begin(), found.end(), [&](auto& prior) {
                        return same_print_location(t.corners_px_, prior.corners_px_);
                    }))
                    found.push_back(t);
            }
        }
        if (complete) {
            *complete = true;
            for (const auto& contour : guides_) {
                const auto bounds = cv::boundingRect(contour);
                if (bounds.area() <= 2)
                    continue;
                const cv::Rect source(bounds.x * 4, bounds.y * 4, bounds.width * 4,
                                      bounds.height * 4);
                const bool resolved = std::any_of(found.begin(), found.end(), [&](const auto& t) {
                    const auto edge =
                            cv::boundingRect(t.corners_px_) + cv::Size(24, 24) - cv::Point(12, 12);
                    return (source & edge).area() >= .9 * source.area();
                });
                if (!resolved) {
                    *complete = false;
                    break;
                }
            }
        }
        return found;
    }

private:
    // An entrant can brighten its background. Sample the full dark rim and
    // word in the current image rather than requiring a dark difference.
    static Decode decode_inside(const cv::Mat& gray, const Quad& q, float minimum_contrast) {
        Projection p;
        if (!project(q, p))
            return {};
        constexpr std::size_t rim_sites = 28;
        std::array<float, rim_sites> rim;
        std::array<float, 36> values;
        std::size_t j = 0, k = 0;
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) {
                auto v = p.sample(gray, (x + .5F) / 8, (y + .5F) / 8);
                if (v < 0)
                    return {};
                if (!x || !y || x == 7 || y == 7)
                    rim[j++] = v;
                else
                    values[k++] = v;
            }
        std::sort(rim.begin(), rim.end());
        auto ordered = values;
        std::sort(ordered.begin(), ordered.end());
        const auto dark = rim[14], bright = ordered[32];
        if (bright - dark < minimum_contrast || rim[23] - dark > .28F * (bright - dark))
            return {};
        const float threshold = .5F * (dark + bright);
        MarkerCode word = 0;
        int near = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            word |= MarkerCode(values[i] > threshold) << i;
            near += std::abs(values[i] - threshold) < .13F * (bright - dark);
        }
        if (near > 4)
            return {};
        const auto [idx, distance] = CodeIndex::match(word, 0);
        if (idx < 0)
            return {};
        return {idx / 4, idx % 4, distance, true};
    }
    struct View {
        cv::Mat image, guide;
        std::uint64_t gen = 0;
        bool empty = false;
    };
    std::array<View, 4> slots_;
    cv::Mat guide_, delta_, mask_, clean_, local_, local_mask_, inverse_;
    const cv::Mat close_kernel_ = cv::Mat::ones(3, 3, CV_8U);
    std::vector<std::vector<cv::Point>> guides_, patches_;
};
Config crop_config() {
    Config config;
    config.components_.emplace();
    config.components_->sample_stride_px_ = 4;
    config.components_->sharp_edge_refinement_ = true;
    config.recovery_.emplace();
    return config;
}

void append_new(std::vector<Detection>& tags, const std::vector<Detection>& reads) {
    for (const auto& read : reads) {
        if (std::none_of(tags.begin(), tags.end(), [&](const auto& known) {
                return same_print_location(known.corners_px_, read.corners_px_);
            }))
            tags.push_back(read);
    }
}
}  // namespace

class ReturningViews::Impl {
public:
    explicit Impl(const ReturningViewConfig& config)
        : options_(config),
          reader_(crop_config()),
          guide_(cpu::CpuReturningViewSearchOptions{},
                 [this](const cv::Mat& image, bool, std::vector<Detection>& result) {
                     result = this->reader_.detect(image);
                     return true;
                 }) {
        auto valid_delta = [](int n) { return n > 0 && n <= 255; };
        if (config.maximum_declines_ < 1 || config.maximum_declines_ > 32 ||
            config.retry_visits_ < 0 || config.retry_visits_ > 127 ||
            config.maximum_changed_regions_ < 1 || config.maximum_changed_regions_ > 128 ||
            !valid_delta(config.guide_change_levels_) ||
            !valid_delta(config.native_change_levels_) ||
            !(config.minimum_payload_contrast_ > 0.F && config.minimum_payload_contrast_ <= 255.F))
            throw std::invalid_argument("invalid AprilTag returning view limits");
    }

    void reset() noexcept {
        if (this->guard_.image_size().empty())
            return;
        this->guide_.reset();
        this->guard_.reset();
        this->residual_.reset();
        this->visits_ = {};
        this->early_.clear();
    }

    bool recently_recurring() const noexcept { return this->guard_.recently_recurring(); }

    std::optional<std::vector<Detection>> acquire(const cv::Mat& gray) {
        this->early_.clear();
        this->inspect_residual_ = false;
        if (!this->guide_.supports(gray)) {
            this->reset();
            return std::nullopt;
        }
        if (this->guard_.image_size() != gray.size())
            this->reset();

        using Decision = cpu::detail::CpuReturningViewGuard::Decision;
        const auto decision = this->guard_.observe(gray);
        auto& budget = this->visits_[this->guard_.slot()];
        if (budget.generation_ != this->guard_.generation())
            budget = {this->guard_.generation(), 0, 0, false, false};
        budget.certified_ |= decision != Decision::ordinary;
        this->inspect_residual_ = budget.certified_;
        if (this->inspect_residual_ &&
            (budget.skip_ > 0 || budget.failures_ > 0 || budget.quick_)) {
            bool complete = false;
            auto residual =
                    this->residual_.find(gray, this->guard_.slot(), this->guard_.generation(), {},
                                         this->options_, &complete);
            if (complete) {
                this->guard_.record(gray, residual, false);
                budget.quick_ = true;
                return residual;
            }
            budget.quick_ = false;
        }
        if (budget.skip_ > 0) {
            --budget.skip_;
            return std::nullopt;
        }
        if (decision == Decision::ordinary)
            return std::nullopt;
        const bool tentative = decision == Decision::early_view;
        std::vector<Detection> current;
        if (!this->guide_.detect(gray, decision != Decision::known_view, current,
                                 tentative ? -1 : this->guard_.slot(), this->guard_.generation())) {
            if (++budget.failures_ >= this->options_.maximum_declines_) {
                budget.failures_ = 0;
                budget.skip_ = this->options_.retry_visits_;
            }
            return std::nullopt;
        }
        budget.failures_ = 0;
        if (tentative && !current.empty()) {
            this->early_ = std::move(current);
            return std::nullopt;
        }
        this->guard_.record(gray, current, false);
        return current;
    }

    void supplement(const cv::Mat& gray, std::vector<Detection>& tags) {
        if (!this->guide_.supports(gray))
            return;
        append_new(tags, this->early_);
        const int slot = this->guard_.slot();
        const auto generation = this->guard_.generation();
        if (this->inspect_residual_) {
            for (auto& detection : tags) {
                auto aligned = detection;
                if (!try_align_sharp_grid(gray, aligned))
                    continue;
                const auto verified = verify_payload(gray, aligned.corners_px_, aligned.id_, 22, 8,
                                                     std::max(1, detection.corrected_bits_));
                if (verified) {
                    aligned.corrected_bits_ = *verified;
                    detection = aligned;
                }
            }
            append_new(tags, this->residual_.find(gray, slot, generation, tags, this->options_));
        }
        this->residual_.observe(gray, slot, generation, tags.empty());
        this->guard_.record(gray, tags, true);
    }

private:
    struct Visit {
        std::uint64_t generation_ = 0;
        int failures_ = 0;
        int skip_ = 0;
        bool certified_ = false;
        bool quick_ = false;
    };
    ReturningViewConfig options_;
    Detector reader_;
    cpu::detail::ReturningViewGuide guide_;
    cpu::detail::CpuReturningViewGuard guard_{cpu::CpuReturningViewGuardOptions{}};
    std::array<Visit, 4> visits_;
    ChangedViewPrints residual_;
    bool inspect_residual_ = false;
    std::vector<Detection> early_;
};

ReturningViews::ReturningViews(const ReturningViewConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}
ReturningViews::~ReturningViews() = default;
void ReturningViews::reset() noexcept {
    this->impl_->reset();
}
bool ReturningViews::recently_recurring() const noexcept {
    return this->impl_->recently_recurring();
}
std::optional<std::vector<Detection>> ReturningViews::acquire(const cv::Mat& gray) {
    return this->impl_->acquire(gray);
}
void ReturningViews::supplement(const cv::Mat& gray, std::vector<Detection>& tags) {
    this->impl_->supplement(gray, tags);
}
}  // namespace aruco3cuda::apriltag_small_cpu::detail
