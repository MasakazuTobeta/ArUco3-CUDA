// SPDX-License-Identifier: Apache-2.0
#include "returning_views.hpp"
#include "regional_detection.hpp"

#include "binary_median.hpp"
#include "cpu_returning_view_guard.hpp"
#include "cpu_returning_view_guide.hpp"
#include "grid_alignment.hpp"
#include "guide_average.hpp"
#include "square_tag_geometry.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <cstddef>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {
Config residual_config(const ReturningViewConfig& options) {
    Config config;
    config.minimum_contrast_ = options.minimum_payload_contrast_;
    config.maximum_corrected_bits_ = 0;
    return config;
}

class ChangedViewRegions {
public:
    explicit ChangedViewRegions(const ReturningViewConfig& options)
        : options_(options), reader_(residual_config(options)) {}

    void reset() noexcept { slots_ = {}; }
    void observe(const cv::Mat& gray, int slot, std::uint64_t gen, bool empty) {
        if (slot < 0)
            return;
        auto& entry = slots_[slot];
        if (entry.gen != gen || entry.size_ != gray.size()) {
            entry.size_ = {};
            if (!this->guide_proves_native_change())
                gray.copyTo(entry.image);
            average_gray4x4(gray, entry.guide);
            entry.gen = gen;
            entry.empty = empty;
            entry.size_ = gray.size();
        }
    }
    void append(const cv::Mat& gray, int slot, std::uint64_t gen, std::vector<Detection>& tags) {
        if (this->matches_reference(gray.size(), slot, gen))
            this->read_changed_guides(gray, this->slots_[slot], tags);
    }

    std::optional<std::vector<Detection>> resolve(const cv::Mat& gray, int slot,
                                                  std::uint64_t gen) {
        if (!this->matches_reference(gray.size(), slot, gen) || !this->slots_[slot].empty)
            return std::nullopt;
        std::vector<Detection> found;
        if (!this->read_changed_guides(gray, this->slots_[slot], found) ||
            !this->guides_resolved(found))
            return std::nullopt;
        return found;
    }

private:
    static constexpr int kGuideCellPx = 4;
    static constexpr int kRegionPaddingPx = 14;
    static_assert(kRegionPaddingPx >= kGuideCellPx);

    struct View {
        cv::Mat image, guide;
        cv::Size size_;
        std::uint64_t gen = 0;
        bool empty = false;
    };

    bool matches_reference(cv::Size size, int slot, std::uint64_t gen) const {
        return slot >= 0 && this->slots_[slot].gen == gen && this->slots_[slot].size_ == size;
    }

    bool guide_proves_native_change() const {
        // A positive median output has a threshold witness at most one guide
        // cell away. The padded crop contains that entire source block.
        // Rounding two block means can add at most one level to an integer
        // bound on their native pixel differences.
        return this->options_.guide_change_levels_ > this->options_.native_change_levels_;
    }

    bool read_changed_guides(const cv::Mat& gray, const View& reference,
                             std::vector<Detection>& tags) {
        average_gray4x4(gray, guide_);
        cv::absdiff(guide_, reference.guide, delta_);
        cv::threshold(delta_, mask_, this->options_.guide_change_levels_, 255, cv::THRESH_BINARY);
        median_binary3(mask_, clean_);
        if (cv::countNonZero(clean_) > .13 * clean_.total())
            return false;
        cv::findContours(clean_, guides_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (guides_.size() > static_cast<std::size_t>(this->options_.maximum_changed_regions_))
            return false;
        // Only detections present before the search can rule out searching a guide.
        const auto known_count = static_cast<std::ptrdiff_t>(tags.size());
        for (const auto& contour : guides_) {
            const auto box = cv::boundingRect(contour);
            if (std::min(box.width, box.height) < 4 || std::max(box.width, box.height) > 36)
                continue;
            const cv::Rect source(box.tl() * kGuideCellPx, box.size() * kGuideCellPx);
            const auto area =
                    square_tag::padded_region(source, kRegionPaddingPx, cv::Rect({}, gray.size()));
            if (std::any_of(tags.begin(), tags.begin() + known_count, [&](const auto& t) {
                    auto b = cv::boundingRect(t.corners_px_);
                    return (b & area).area() > .65 * std::min(b.area(), area.area());
                }))
                continue;
            find_in_region(gray, reference.image, area, tags);
        }
        return true;
    }

    void find_in_region(const cv::Mat& gray, const cv::Mat& reference, cv::Rect area,
                        std::vector<Detection>& tags) {
        if (this->guide_proves_native_change() ||
            cv::norm(gray(area), reference(area), cv::NORM_INF) >
                    this->options_.native_change_levels_)
            append_distinct_prints(tags, detect_region(this->reader_, gray, area));
    }

    bool guides_resolved(const std::vector<Detection>& found) const {
        for (const auto& contour : guides_) {
            const auto bounds = cv::boundingRect(contour);
            if (bounds.area() <= 2)
                continue;
            const cv::Rect source(bounds.x * 4, bounds.y * 4, bounds.width * 4, bounds.height * 4);
            const bool resolved = std::any_of(found.begin(), found.end(), [&](const auto& t) {
                const auto edge =
                        cv::boundingRect(t.corners_px_) + cv::Size(24, 24) - cv::Point(12, 12);
                return (source & edge).area() >= .9 * source.area();
            });
            if (!resolved)
                return false;
        }
        return true;
    }

    const ReturningViewConfig& options_;
    Detector reader_;
    std::array<View, 4> slots_;
    cv::Mat guide_, delta_, mask_, clean_;
    std::vector<std::vector<cv::Point>> guides_;
};
Config crop_config() {
    Config config;
    config.components_.emplace();
    config.components_->sample_stride_px_ = 4;
    config.components_->sharp_edge_refinement_ = true;
    config.recovery_.emplace();
    return config;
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
                 }),
          residual_(config) {
        if (!valid_options(config))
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

        const auto decision = this->guard_.observe(gray);
        auto& budget = this->visit_budget(decision);
        this->inspect_residual_ = budget.certified_;
        if (auto residual = this->try_residual(gray, budget))
            return residual;
        if (!budget.accept_guide(decision != Decision::ordinary))
            return std::nullopt;
        return this->acquire_guided(gray, budget, decision);
    }

    void supplement(const cv::Mat& gray, std::vector<Detection>& tags) {
        if (!this->guide_.supports(gray))
            return;
        append_distinct_prints(tags, this->early_);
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
            this->residual_.append(gray, slot, generation, tags);
        }
        this->residual_.observe(gray, slot, generation, tags.empty());
        this->guard_.record(gray, tags, true);
    }

private:
    static bool valid_options(const ReturningViewConfig& config) {
        const auto in_range = [](auto value, auto low, auto high) {
            return value >= low && value <= high;
        };
        return in_range(config.maximum_declines_, 1, 32) &&
               in_range(config.retry_visits_, 0, 127) &&
               in_range(config.maximum_changed_regions_, 1, 128) &&
               in_range(config.guide_change_levels_, 1, 255) &&
               in_range(config.native_change_levels_, 1, 255) &&
               config.minimum_payload_contrast_ > 0.F && config.minimum_payload_contrast_ <= 255.F;
    }

    struct Visit {
        std::uint64_t generation_ = 0;
        int failures_ = 0;
        int skip_ = 0;
        bool certified_ = false;
        bool quick_ = false;

        bool accept_guide(bool eligible) {
            if (this->skip_ == 0)
                return eligible;
            --this->skip_;
            return false;
        }

        bool should_try_regions() const {
            return this->skip_ > 0 || this->failures_ > 0 || this->quick_;
        }
    };
    using Decision = cpu::detail::CpuReturningViewGuard::Decision;

    Visit& visit_budget(Decision decision) {
        auto& budget = this->visits_[this->guard_.slot()];
        if (budget.generation_ != this->guard_.generation())
            budget = {this->guard_.generation(), 0, 0, false, false};
        budget.certified_ |= decision != Decision::ordinary;
        return budget;
    }

    std::optional<std::vector<Detection>> acquire_guided(const cv::Mat& gray, Visit& budget,
                                                         Decision decision) {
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

    std::optional<std::vector<Detection>> try_residual(const cv::Mat& gray, Visit& budget) {
        if (!this->inspect_residual_ || !budget.should_try_regions())
            return std::nullopt;
        auto current =
                this->residual_.resolve(gray, this->guard_.slot(), this->guard_.generation());
        budget.quick_ = current.has_value();
        if (current)
            this->guard_.record(gray, *current, false);
        return current;
    }

    ReturningViewConfig options_;
    Detector reader_;
    cpu::detail::ReturningViewGuide guide_;
    cpu::detail::CpuReturningViewGuard guard_{cpu::CpuReturningViewGuardOptions{}};
    std::array<Visit, 4> visits_;
    ChangedViewRegions residual_;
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
