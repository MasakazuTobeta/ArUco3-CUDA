// SPDX-License-Identifier: Apache-2.0
#include "cpu_returning_view_guard.hpp"
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "cpu_detector.hpp"
#include "tag_codebook.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace aruco3cuda::cpu::detail {
bool valid_returning_view_guard(const CpuReturningViewGuardOptions& o) {
    return o.match_limit_ > 0 && o.match_limit_ <= 4096 && o.match_margin_ > 0 &&
           o.match_margin_ <= o.match_limit_ && o.changed_patch_sum_ > 0 &&
           o.changed_patch_sum_ <= 4080 && o.minimum_changed_patches_ > 0 &&
           o.minimum_changed_patches_ <= 16 && o.minimum_strong_returns_ > 0 &&
           o.minimum_strong_returns_ <= 12 && o.minimum_recent_returns_ > 0 &&
           o.minimum_recent_returns_ <= 12 && o.recent_return_gap_frames_ >= 2 &&
           o.strong_return_gap_frames_ >= o.recent_return_gap_frames_ &&
           o.signature_age_frames_ >= o.strong_return_gap_frames_ && o.novel_hold_frames_ > 0 &&
           o.strong_hold_frames_ > 0 && o.small_hold_frames_ >= 0 &&
           o.minimum_certified_side_px_ >= 8 && o.minimum_certified_side_px_ <= 65536 &&
           o.ring_contrast_ > 0 && o.ring_contrast_ <= 255 && o.payload_contrast_ > 0 &&
           o.payload_contrast_ <= 255 && o.witness_minimum_contrast_ > 0 &&
           o.witness_minimum_contrast_ <= 255 && o.witness_clip_difference_ > 0 &&
           o.witness_clip_difference_ <= 255 && o.witness_close_difference_ >= 0 &&
           o.witness_close_difference_ < o.witness_clip_difference_ &&
           o.witness_minimum_close_ > 0 && o.witness_minimum_close_ <= 48 &&
           o.witness_distance_limit_ >= 0 &&
           o.witness_distance_limit_ <= 48 * o.witness_clip_difference_ &&
           o.witness_match_margin_ > 0 &&
           o.witness_match_margin_ <= 48 * o.witness_clip_difference_;
}

void CpuReturningViewGuard::reset() noexcept {
    *this = CpuReturningViewGuard(options_);
}

CpuReturningViewGuard::DistributedWitness CpuReturningViewGuard::sample_witness(
        const cv::Mat& image) {
    DistributedWitness result;
    std::size_t index = 0;
    for (int gy = 0; gy < 6; ++gy) {
        const int y = (2 * gy + 1) * image.rows / 12;
        for (int gx = 0; gx < 8; ++gx) {
            const int x = (2 * gx + 1) * image.cols / 16;
            int sum = 0;
            for (int dy = 0; dy < 8; dy += 2) {
                const auto* row = image.ptr<std::uint8_t>(y + dy) + x;
                sum += row[0] + row[2] + row[4] + row[6];
            }
            result[index++] = static_cast<std::uint8_t>((sum + 8) / 16);
        }
    }
    return result;
}

int CpuReturningViewGuard::match_witness(const DistributedWitness& witness,
                                         std::uint64_t max_age) const {
    // Uniform backgrounds may coincide even when the small prints in between samples differ.
    auto sorted = witness;
    std::sort(sorted.begin(), sorted.end());
    if (sorted[sorted.size() - 6] - sorted[5] < options_.witness_minimum_contrast_)
        return -1;
    int best = std::numeric_limits<int>::max(), second = best;
    int match = -1;
    for (int i = 0; i < static_cast<int>(views_.size()); ++i) {
        const auto& view = views_[i];
        if (!view.witness || frame_ - view.seen > max_age)
            continue;
        int distance = 0, close = 0;
        for (std::size_t j = 0; j < witness.size(); ++j) {
            const int difference = std::abs(int(witness[j]) - int((*view.witness)[j]));
            distance += std::min(difference, options_.witness_clip_difference_);
            close += difference <= options_.witness_close_difference_;
        }
        if (close < options_.witness_minimum_close_ || distance > options_.witness_distance_limit_)
            continue;
        if (distance < best) {
            second = best;
            best = distance;
            match = i;
        } else {
            second = std::min(second, distance);
        }
    }
    return match >= 0 && second - best >= options_.witness_match_margin_ ? match : -1;
}

CpuReturningViewGuard::Decision CpuReturningViewGuard::observe(const cv::Mat& image) {
    if (image.size() != shape_ ||
        frame_ >= std::numeric_limits<std::uint64_t>::max() - std::numeric_limits<int>::max()) {
        reset();
        shape_ = image.size();
    }
    ++frame_;
    const auto signature = sample_camera_view(image);
    const auto max_age = static_cast<std::uint64_t>(options_.signature_age_frames_);
    const int previous_slot = slot_;
    int best = options_.match_limit_, second = best + 256;
    int match = -1;
    for (int i = 0; i < static_cast<int>(views_.size()); ++i) {
        const auto& view = views_[i];
        if (!view.seen || frame_ - view.seen > max_age)
            continue;
        const int distance = camera_view_difference(signature, view.signature);
        if (distance < best) {
            second = best;
            best = distance;
            match = i;
        } else {
            second = std::min(second, distance);
        }
    }
    if (second - best < options_.match_margin_)
        match = -1;
    std::optional<DistributedWitness> witness;
    if (options_.use_distributed_witness_ && strong_until_ && frame_ <= strong_until_ + 1 &&
        !small_hold_ && image.rows >= 84 && image.cols >= 112) {
        witness = sample_witness(image);
        if (match < 0)
            match = match_witness(*witness, max_age);
    }
    const bool known = match >= 0;
    if (known) {
        slot_ = match;
    } else {
        const auto oldest =
                std::min_element(views_.begin(), views_.end(),
                                 [](const View& a, const View& b) { return a.seen < b.seen; });
        slot_ = static_cast<int>(oldest - views_.begin());
        *oldest = {};
        oldest->generation = frame_;
        // Prior returns to an evicted view cannot qualify its replacement.
        for (auto& event : returns_)
            if (event.slot == slot_)
                event = {};
    }
    auto& view = views_[slot_];
    const auto age = frame_ - view.seen;
    const bool returned = known && slot_ != previous_slot && age >= 2;
    auto& event = returns_[frame_ % returns_.size()];
    event.slot = returned && age <= static_cast<unsigned>(options_.recent_return_gap_frames_)
                         ? slot_
                         : -1;
    int changed = 0;
    for (std::size_t i = 0; i < signature.size(); ++i)
        changed += std::abs(int(signature[i]) - int(previous_[i])) >= options_.changed_patch_sum_;
    previous_ = signature;
    event.strong = returned && age <= static_cast<unsigned>(options_.strong_return_gap_frames_) &&
                   changed >= options_.minimum_changed_patches_;
    int strong = 0, recent = 0;
    unsigned distinct = 0;
    for (const auto& entry : returns_) {
        strong += entry.strong;
        if (entry.slot >= 0) {
            ++recent;
            distinct |= 1U << entry.slot;
        }
    }
    if (event.strong && strong >= options_.minimum_strong_returns_)
        strong_until_ = frame_ + options_.strong_hold_frames_ - 1;
    if (witness)
        view.witness = witness;
    view.signature = signature;
    view.seen = frame_;
    const auto certified = std::count_if(views_.begin(), views_.end(), [&](const View& entry) {
        return entry.certified && frame_ - entry.certified <= max_age;
    });
    // Three distinct returning views with two verified printed words also admit an
    // unrecognized view to the current-frame entrant check for a bounded interval.
    const unsigned remaining = distinct & (distinct - 1U);
    if (certified >= 2 && recent >= options_.minimum_recent_returns_ &&
        (remaining & (remaining - 1U)))
        novel_until_ = frame_ + options_.novel_hold_frames_ - 1;
    if (small_hold_ || frame_ > strong_until_)
        return Decision::ordinary;
    if (certified >= 2 && (known || frame_ <= novel_until_))
        return known ? Decision::known_view : Decision::new_view;
    if (options_.check_early_arrivals_ && certified >= 1 &&
        strong >= options_.minimum_strong_returns_ && recent >= options_.minimum_recent_returns_)
        return Decision::early_view;
    return Decision::ordinary;
}

bool CpuReturningViewGuard::confirms_payload(const cv::Mat& image,
                                             const std::vector<cv::Point2f>& corners, int id,
                                             int maximum_bit_errors) const {
    apriltag_small_cpu::detail::Quad quad;
    if (corners.size() != quad.size())
        return false;
    std::copy_n(corners.begin(), quad.size(), quad.begin());
    return apriltag_small_cpu::detail::verify_payload(image, quad, id, options_.ring_contrast_,
                                                      options_.payload_contrast_,
                                                      maximum_bit_errors)
            .has_value();
}

template <typename DetectionAt>
void CpuReturningViewGuard::record_current(const cv::Mat& image, std::size_t count, bool ordinary,
                                           DetectionAt get_detection) {
    if (slot_ < 0)
        return;
    if (ordinary && small_hold_ > 0)
        --small_hold_;
    auto& current = views_[slot_];
    const bool recheck =
            !current.certified ||
            frame_ - current.certified >= static_cast<unsigned>(options_.signature_age_frames_ / 2);
    bool verified = false;
    for (std::size_t i = 0; i < count; ++i) {
        const auto [id, corners] = get_detection(i);
        if (apriltag_small_cpu::detail::length((*corners)[0] - (*corners)[1]) <
            options_.minimum_certified_side_px_) {
            if (ordinary)
                small_hold_ = options_.small_hold_frames_;
        } else if (recheck && !verified) {
            apriltag_small_cpu::detail::Quad quad;
            std::copy_n(corners->data(), quad.size(), quad.begin());
            verified =
                    apriltag_small_cpu::detail::verify_payload(
                            image, quad, id, options_.ring_contrast_, options_.payload_contrast_, 0)
                            .has_value();
            if (verified)
                current.certified = frame_;
        }
    }
}
void CpuReturningViewGuard::record(const cv::Mat& image, const CpuResult& result, bool ordinary) {
    record_current(image, result.ids_.size(), ordinary,
                   [&](std::size_t i) { return std::pair{result.ids_[i], &result.corners_[i]}; });
}
void CpuReturningViewGuard::record(const cv::Mat& image,
                                   const std::vector<apriltag_small_cpu::Detection>& result,
                                   bool ordinary) {
    record_current(image, result.size(), ordinary,
                   [&](std::size_t i) { return std::pair{result[i].id_, &result[i].corners_px_}; });
}
}  // namespace aruco3cuda::cpu::detail
