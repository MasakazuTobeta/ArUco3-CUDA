// SPDX-License-Identifier: Apache-2.0
#include "component_candidates.hpp"
#include "bounded_quad_approximation.hpp"
#include "coarse_mask.hpp"
#include "cpu_gray_bits.hpp"
#include "square_tag_sampling.hpp"

#include <opencv2/core/hal/intrin.hpp>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace aruco3cuda::apriltag_small_cpu::detail {
namespace {

int skip_equal(const std::uint8_t* row, int position, int width, std::uint8_t value) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
        (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && (defined(__GNUC__) || defined(__clang__))
    constexpr int kWordBytes = sizeof(std::uint64_t);
    const std::uint64_t repeated = std::uint64_t{0x0101010101010101} * value;
    for (; position <= width - kWordBytes; position += kWordBytes) {
        std::uint64_t word;
        std::memcpy(&word, row + position, sizeof(word));
        const std::uint64_t differences = word ^ repeated;
        if (differences != 0U)
            return position + __builtin_ctzll(differences) / 8;
    }
#endif
    for (; position < width && row[position] == value; ++position) {
    }
    return position;
}

int first_set_bit(std::uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    int index = 0;
    for (; (bits & 1U) == 0U; bits >>= 1)
        ++index;
    return index;
#endif
}

template <typename Submit>
void emit_word(std::uint64_t dark, int offset, int& start, std::uint64_t& carry,
               const Submit& submit) {
    const auto prior = (dark << 1) | carry;
    auto starts = dark & ~prior;
    auto ends = prior & ~dark;
    carry = dark >> 63;
    if (start >= 0) {
        if (ends == 0)
            return;
        submit(start, offset + first_set_bit(ends));
        ends &= ends - 1;
    }
    // The leading open run, if any, has been emitted. Each remaining end
    // now has a start in this word, and the two masks can advance independently.
    while (ends != 0) {
        const int left = first_set_bit(starts);
        const int right = first_set_bit(ends);
        starts &= starts - 1;
        ends &= ends - 1;
        submit(offset + left, offset + right);
    }
    start = starts != 0 ? offset + first_set_bit(starts) : -1;
}

void append_extreme(std::vector<cv::Point>& chain, cv::Point point, int turn) {
    while (chain.size() >= 2) {
        const cv::Point last = chain.back();
        const cv::Point previous = chain[chain.size() - 2];
        const auto first = last - previous;
        const auto second = point - last;
        const auto cross = static_cast<std::int64_t>(first.x) * second.y -
                           static_cast<std::int64_t>(first.y) * second.x;
        if (turn * cross > 0)
            break;
        chain.pop_back();
    }
    chain.push_back(point);
}

// A shadow can cut one corner off the binary silhouette. Intersect the two
// long edges adjacent to the shortest side of that convex pentagon.
bool complete_bevel(std::vector<cv::Point>& polygon, double area) {
    int edge = 0;
    for (int j = 1; j < 5; ++j) {
        const auto a = polygon[(j + 1) % 5] - polygon[j];
        const auto b = polygon[(edge + 1) % 5] - polygon[edge];
        if (a.dot(a) < b.dot(b))
            edge = j;
    }
    const cv::Point2f a = polygon[edge], b = polygon[(edge + 1) % 5];
    const cv::Point2f u = a - cv::Point2f(polygon[(edge + 4) % 5]);
    const cv::Point2f v = cv::Point2f(polygon[(edge + 2) % 5]) - b;
    const double limit = .55 * std::sqrt(area);
    const double denominator = u.cross(v);
    if (cv::norm(b - a) >= limit || std::abs(denominator) < 1e-5)
        return false;
    const double t = (b - a).cross(v) / denominator;
    const cv::Point2f point = a + u * t;
    if (t < 0 || (point - b).dot(v) > 0 || cv::norm(point - a) >= limit ||
        cv::norm(point - b) >= limit)
        return false;
    polygon[edge] = {cvRound(point.x), cvRound(point.y)};
    polygon.erase(polygon.begin() + (edge + 1) % 5);
    return true;
}

}  // namespace

inline void ComponentCandidates::Stats::merge(const Stats& other) {
    this->left_ = std::min(this->left_, other.left_);
    this->top_ = std::min(this->top_, other.top_);
    this->right_ = std::max(this->right_, other.right_);
    this->bottom_ = std::max(this->bottom_, other.bottom_);
    this->area_ += other.area_;
}

void ComponentCandidates::Envelope::clear() {
    this->row_ = -1;
    this->left_chain_.clear();
    this->right_chain_.clear();
}

inline void ComponentCandidates::Envelope::append(const Run& run) {
    if (run.row_ != this->row_) {
        this->flush();
        this->row_ = run.row_;
        this->left_ = run.left_;
    }
    this->right_ = run.end_ - 1;
}

void ComponentCandidates::Envelope::flush() {
    if (this->row_ < 0)
        return;
    append_extreme(this->left_chain_, {this->left_, this->row_}, -1);
    append_extreme(this->right_chain_, {this->right_, this->row_}, 1);
}

inline int ComponentCandidates::root(int label) {
    while (label != this->parents_[label]) {
        this->parents_[label] = this->parents_[this->parents_[label]];
        label = this->parents_[label];
    }
    return label;
}

void ComponentCandidates::extract(const cv::Mat& mask, const ComponentConfig& config,
                                  std::vector<std::vector<cv::Point>>& candidates,
                                  SupplementalComponents* supplemental) {
    CV_Assert(mask.dims == 2 && mask.type() == CV_8UC1);
    this->extract_impl(mask.size(), mask, nullptr, config, candidates, supplemental);
}

namespace {
bool can_pack_samples([[maybe_unused]] int width) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    return true;
#elif defined(__x86_64__) && defined(__GNUC__)
    static const bool available = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2");
    return available && width >= 256;
#else
    return false;
#endif
}

#if CV_SIMD128
struct PackedSampleWord {
    std::uint64_t operator()(const std::array<cv::v_uint8x16, 4>& samples,
                             cv::v_uint8x16 limit) const {
        const auto compare = [&](int lane) { return cv::v_le(samples[lane], limit); };
#if defined(__aarch64__) && defined(__AARCH64EL__)
        return this->bits_.pack(compare(0).val, compare(1).val, compare(2).val, compare(3).val);
#else
        std::uint64_t word = 0;
        for (int lane = 0; lane < 4; ++lane)
            word |= std::uint64_t(cv::v_signmask(compare(lane))) << (16 * lane);
        return word;
#endif
    }
#if defined(__aarch64__) && defined(__AARCH64EL__)
    cpu::detail::GrayComparisonBits bits_;
#endif
};
#endif

using Words = std::vector<std::uint64_t>;

template <int Stride, std::size_t Outputs>
std::array<std::uint64_t, Outputs> pack_last_sample_word(
        const std::uint8_t* row, int cols, int offset, int count,
        const std::array<int, Outputs>& thresholds) {
    constexpr int center = (Stride - 1) / 2;
    std::array<std::uint64_t, Outputs> result{};
    for (int k = 0; k < count; ++k) {
        const auto pixel = row[std::min(Stride * (offset + k) + center, cols - 1)];
        for (std::size_t i = 0; i < Outputs; ++i)
            result[i] |= std::uint64_t(pixel <= thresholds[i]) << k;
    }
    return result;
}

template <int Stride, std::size_t Outputs>
void pack_sampled_grid(const cv::Mat& gray, const std::array<int, Outputs>& thresholds,
                       const std::array<Words*, Outputs>& destination) {
    constexpr int center = (Stride - 1) / 2;
    const int width = (gray.cols + Stride - 1) / Stride;
    const int height = (gray.rows + Stride - 1) / Stride;
    const int words = (width + 63) / 64;
    for (auto* packed : destination)
        packed->resize(static_cast<std::size_t>(words) * height);
#if CV_SIMD128
    const int complete_words = gray.cols / (64 * Stride);
    std::array<cv::v_uint8x16, Outputs> limits;
    for (std::size_t i = 0; i < Outputs; ++i)
        limits[i] = cv::v_setall_u8(static_cast<std::uint8_t>(thresholds[i]));
    const PackedSampleWord pack;
#endif
    for (int y = 0; y < height; ++y) {
        const auto* row = gray.ptr<std::uint8_t>(std::min(Stride * y + center, gray.rows - 1));
        const auto begin = static_cast<std::size_t>(words) * y;
        int w = 0;
#if CV_SIMD128
        for (; w < complete_words; ++w) {
            const auto* input = row + w * 64 * Stride;
            const std::array<cv::v_uint8x16, 4> samples{
                    square_tag::sample_center_lanes<Stride>(input),
                    square_tag::sample_center_lanes<Stride>(input + 16 * Stride),
                    square_tag::sample_center_lanes<Stride>(input + 32 * Stride),
                    square_tag::sample_center_lanes<Stride>(input + 48 * Stride)};
            for (std::size_t i = 0; i < Outputs; ++i)
                (*destination[i])[begin + w] = pack(samples, limits[i]);
        }
#endif
        for (; w < words; ++w) {
            const int offset = 64 * w;
            const auto result = pack_last_sample_word<Stride>(
                    row, gray.cols, offset, std::min(64, width - offset), thresholds);
            for (std::size_t i = 0; i < Outputs; ++i)
                (*destination[i])[begin + w] = result[i];
        }
    }
}

void pack_grid(const cv::Mat& gray, int threshold, int stride, Words& packed) {
    const std::array thresholds{threshold};
    const std::array destination{&packed};
    switch (stride) {
        case 1:
            pack_sampled_grid<1>(gray, thresholds, destination);
            break;
        case 2:
            pack_sampled_grid<2>(gray, thresholds, destination);
            break;
        case 3:
            pack_sampled_grid<3>(gray, thresholds, destination);
            break;
        case 4:
            pack_sampled_grid<4>(gray, thresholds, destination);
            break;
    }
}

}  // namespace

bool ComponentCandidates::pack_trace_samples(const cv::Mat& gray, int threshold, int stride,
                                             std::vector<std::uint64_t>& packed) {
    if (gray.dims != 2 || gray.type() != CV_8UC1 || gray.empty() || threshold < 0 ||
        threshold > 255 || !can_pack_samples(gray.cols))
        return false;
    if (stride < 1 || stride > 4)
        return false;
    pack_grid(gray, threshold, stride, packed);
    return true;
}

bool ComponentCandidates::pack_exposure_pair(const cv::Mat& gray, int low, int high, Words& first,
                                             Words& second) {
    if (gray.cols < 256 || gray.dims != 2 || gray.type() != CV_8UC1 || gray.empty() || low < 0 ||
        high > 255 || low >= high || !can_pack_samples(gray.cols))
        return false;
    pack_sampled_grid<4>(gray, std::array{low, high}, std::array{&first, &second});
    return true;
}

void ComponentCandidates::extract_sampled(const cv::Mat& gray, const ComponentConfig& config,
                                          CoarseMask& mask,
                                          std::vector<std::vector<cv::Point>>& candidates) {
    const int stride = config.sample_stride_px_;
    if (config.local_midrange_side_samples_ == 0 && stride <= 4 && can_pack_samples(gray.cols)) {
        const int threshold = CoarseMask::component_threshold(gray, config);
        const cv::Size extent((gray.cols + stride - 1) / stride, (gray.rows + stride - 1) / stride);
        pack_grid(gray, threshold, stride, this->packed_rows_);
        this->extract_packed(extent, this->packed_rows_, config, candidates, nullptr);
        return;
    }
    this->extract(mask.build_components(gray, config), config, candidates);
}

void ComponentCandidates::extract_dark_cross(const cv::Mat& gray, int threshold,
                                             const ComponentConfig& config,
                                             std::vector<std::vector<cv::Point>>& candidates) {
    CV_Assert(!gray.empty() && threshold >= 0 && threshold <= 255);
    cv::compare(gray, threshold, this->cross_mask_, cv::CMP_LE);
    static const cv::Mat cross = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
    cv::erode(this->cross_mask_, this->cross_mask_, cross);
    this->extract(this->cross_mask_, config, candidates);
}

void ComponentCandidates::extract_packed(cv::Size size, const std::vector<std::uint64_t>& bits,
                                         const ComponentConfig& config,
                                         std::vector<std::vector<cv::Point>>& candidates,
                                         SupplementalComponents* supplemental,
                                         const ComponentBounds* bounds) {
    CV_Assert(size.width > 0 && size.height > 0 &&
              bits.size() == static_cast<std::size_t>((size.width + 63) / 64) * size.height);
    this->extract_impl(size, {}, bits.data(), config, candidates, supplemental, bounds);
}

int ComponentCandidates::connect_run(int x, int end, int& previous, int previous_end) {
    // Run ends are exclusive. Equality still connects diagonal neighbors.
    while (previous < previous_end && this->runs_[previous].end_ < x)
        ++previous;
    int label = -1;
    int j = previous;
    if (j < previous_end && this->runs_[j].left_ <= end) {
        label = this->runs_[j++].label_;
        for (; j < previous_end && this->runs_[j].left_ <= end; ++j) {
            const int neighbor = this->runs_[j].label_;
            if (neighbor == label)
                continue;
            label = this->root(label);
            const int adjacent = this->root(neighbor);
            if (adjacent != label)
                this->parents_[adjacent] = label;
        }
        // Only the last overlapping run can reach the next run in this row.
        previous = j - 1;
    }
    return label;
}

void ComponentCandidates::submit_run(int x, int end, int y, int& previous, int previous_end) {
    int label = this->connect_run(x, end, previous, previous_end);
    if (label < 0) {
        label = static_cast<int>(this->parents_.size());
        this->parents_.push_back(label);
        this->stats_.push_back({x, y, end, y + 1, end - x, -1});
    } else {
        this->stats_[label].merge({x, y, end, y + 1, end - x, -1});
    }
    this->runs_.push_back({x, end, y, label});
}

template <class Submit>
void visit_packed_row(const std::uint64_t* row, int width, const Submit& submit) {
    std::uint64_t carry = 0;
    int start = -1;
    for (int i = 0; i < (width + 63) / 64; ++i)
        emit_word(row[i], 64 * i, start, carry, submit);
    if (start >= 0)
        submit(start, width);
}

template <class Submit>
void visit_binary_row(const std::uint8_t* row, int width, const Submit& submit) {
    for (int x = 0; x < width;) {
        x = skip_equal(row, x, width, 0);
        if (x == width)
            break;
        const int end = skip_equal(row, x, width, 255);
        CV_Assert(end > x);
        submit(x, end);
        x = end;
    }
}

bool ComponentCandidates::accept_stats(const Stats& stats, const ComponentConfig& config,
                                       int minimum_box_area, double minimum_fill) {
    const int minimum_side = config.minimum_quad_side_samples_;
    const int maximum_side = config.maximum_quad_side_samples_;
    const int width = stats.right_ - stats.left_;
    const int height = stats.bottom_ - stats.top_;
    const int shorter_side = std::min(width, height);
    const int longer_side = std::max(width, height);
    return stats.area_ >= minimum_side * minimum_side / 4 && shorter_side >= minimum_side &&
           static_cast<std::int64_t>(width) * height >= minimum_box_area &&
           longer_side <= maximum_side &&
           longer_side <= config.maximum_aspect_ratio_ * shorter_side &&
           stats.area_ >= minimum_fill * width * height &&
           stats.area_ <= config.maximum_fill_ratio_ * width * height;
}

void ComponentCandidates::merge_connected_stats() {
    // Runs accumulate statistics on their provisional label. Merge each label's
    // contribution once, after all connections between adjacent rows are known.
    for (int i = 0; i < static_cast<int>(this->parents_.size()); ++i) {
        if (this->parents_[i] != i) {
            const int root = this->root(i);
            this->parents_[i] = root;
            this->stats_[root].merge(this->stats_[i]);
        }
    }
}

int ComponentCandidates::select_envelopes(const ComponentConfig& config,
                                          SupplementalComponents* supplemental,
                                          const ComponentBounds* bounds) {
    this->merge_connected_stats();
    if (supplemental) {
        supplemental->polygons_.clear();
        supplemental_envelopes_.clear();
    }
    const int minimum_box_area = supplemental ? supplemental->minimum_box_area_samples_ : 0;
    const double minimum_fill =
            supplemental ? supplemental->minimum_fill_ratio_ : config.minimum_fill_ratio_;
    int count = 0;
    for (int i = 0; i < static_cast<int>(this->stats_.size()); ++i) {
        auto& stats = this->stats_[i];
        if (i != this->parents_[i])
            continue;
        if (bounds && !bounds->accept(cv::Rect(cv::Point(stats.left_, stats.top_),
                                               cv::Point(stats.right_, stats.bottom_))))
            continue;
        if (accept_stats(stats, config, minimum_box_area, minimum_fill)) {
            stats.envelope_ = count++;
            if (supplemental)
                supplemental_envelopes_.push_back(
                        stats.area_ < config.minimum_fill_ratio_ * (stats.right_ - stats.left_) *
                                              (stats.bottom_ - stats.top_));
        }
    }
    return count;
}

void ComponentCandidates::build_envelopes(int count) {
    // Connectivity is resolved. Each run now needs its selected output envelope.
    for (int& parent : this->parents_)
        parent = this->stats_[parent].envelope_;
    if (this->envelopes_.size() < static_cast<std::size_t>(count))
        this->envelopes_.resize(count);
    for (int i = 0; i < count; ++i)
        this->envelopes_[i].clear();
    for (const Run& run : this->runs_) {
        const int envelope = this->parents_[run.label_];
        if (envelope >= 0)
            this->envelopes_[envelope].append(run);
    }
}

bool ComponentCandidates::approximate_hull(double epsilon, int maximum_side, bool supplemental) {
    if (this->hull_.size() >= 4 && this->hull_.size() <= kClosedPathMaximumVertices &&
        maximum_side <= kClosedPathMaximumExtent) {
        const bool accepted =
                supplemental ? approximate_closed_bounded<4, 5>(this->hull_, epsilon, this->quad_)
                             : approximate_closed_quad(this->hull_, epsilon, this->quad_);
        if (!accepted)
            return false;
    } else {
        cv::approxPolyDP(this->hull_, this->quad_, epsilon, true);
    }
    return true;
}

void ComponentCandidates::emit_candidates(int count, const ComponentConfig& config,
                                          std::vector<std::vector<cv::Point>>& candidates,
                                          SupplementalComponents* supplemental) {
    for (int i = 0; i < count; ++i) {
        auto& envelope = this->envelopes_[i];
        envelope.flush();
        this->hull_.assign(envelope.left_chain_.begin(), envelope.left_chain_.end());
        this->hull_.insert(this->hull_.end(), envelope.right_chain_.rbegin(),
                           envelope.right_chain_.rend());
        const double area = cv::contourArea(this->hull_);
        if (area < 5)
            continue;
        const double epsilon = config.hull_tolerance_ratio_ * cv::arcLength(this->hull_, true);
        if (!this->approximate_hull(epsilon, config.maximum_quad_side_samples_,
                                    supplemental != nullptr))
            continue;
        bool extra = supplemental && supplemental_envelopes_[i];
        if (supplemental && this->quad_.size() == 5)
            extra = complete_bevel(this->quad_, area);
        if (this->quad_.size() == 4 &&
            cv::contourArea(this->quad_) > config.minimum_quad_hull_ratio_ * area) {
            auto& output = extra ? supplemental->polygons_ : candidates;
            output.push_back(this->quad_);
        }
    }
}

void ComponentCandidates::scan_runs(cv::Size size, const cv::Mat& mask, const std::uint64_t* bits) {
    this->runs_.clear();
    this->parents_.clear();
    this->stats_.clear();
    const int words = (size.width + 63) / 64;
    int previous_begin = 0;
    for (int y = 0; y < size.height; ++y) {
        int previous = previous_begin;
        previous_begin = static_cast<int>(this->runs_.size());
        const auto submit = [&](int x, int end) {
            this->submit_run(x, end, y, previous, previous_begin);
        };
        if (bits)
            visit_packed_row(bits + std::size_t(y) * words, size.width, submit);
        else
            visit_binary_row(mask.ptr<std::uint8_t>(y), size.width, submit);
    }
}

void ComponentCandidates::validate_input(cv::Size size, const ComponentConfig& config) {
    const int minimum_side = config.minimum_quad_side_samples_;
    const int maximum_side = config.maximum_quad_side_samples_;
    CV_Assert(size.width < 32768 && size.height < 32768 && minimum_side >= 3 &&
              minimum_side <= maximum_side && maximum_side < 32768);
}

void ComponentCandidates::extract_impl(cv::Size size, const cv::Mat& mask,
                                       const std::uint64_t* bits, const ComponentConfig& config,
                                       std::vector<std::vector<cv::Point>>& candidates,
                                       SupplementalComponents* supplemental,
                                       const ComponentBounds* bounds) {
    validate_input(size, config);
    this->scan_runs(size, mask, bits);
    const int count = this->select_envelopes(config, supplemental, bounds);
    candidates.clear();
    if (count == 0)
        return;
    this->build_envelopes(count);
    this->emit_candidates(count, config, candidates, supplemental);
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
