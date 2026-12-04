// SPDX-License-Identifier: Apache-2.0
#include "component_candidates.hpp"
#include "bounded_quad_approximation.hpp"

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#if defined(__aarch64__) && defined(__AARCH64EL__) && defined(__linux__) && __has_include(<arm_sve.h>)
#include <arm_sve.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#include "packed_gray_bits.hpp"

#include <opencv2/imgproc.hpp>

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

#include <array>

#include <algorithm>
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

#if defined(__aarch64__) && defined(__AARCH64EL__)
class DarkWord {
public:
    explicit DarkWord(int threshold) : limit_(vdupq_n_u8(static_cast<std::uint8_t>(threshold))) {}

    template <int kStride>
    std::uint64_t full(const std::uint8_t* row) const {
        const auto selected = [&](const std::uint8_t* source) {
            uint8x16_t intensities;
            if constexpr (kStride == 1)
                intensities = vld1q_u8(source);
            else if constexpr (kStride == 2)
                intensities = vld2q_u8(source).val[0];
            else if constexpr (kStride == 3)
                intensities = vld3q_u8(source).val[1];
            else
                intensities = vld4q_u8(source).val[1];
            return vcleq_u8(intensities, this->limit_);
        };
        return bits_.pack(selected(row), selected(row + 16 * kStride), selected(row + 32 * kStride),
                          selected(row + 48 * kStride));
    }

private:
    GrayComparisonBits bits_;
    uint8x16_t limit_;
};
#endif

#if defined(__aarch64__) && defined(__AARCH64EL__) && defined(__linux__) && __has_include(<arm_sve.h>)
// A byte predicate has one bit per native pixel. Keep its even-numbered bits
// from two consecutive vectors, yielding one packed sample per two pixels.
__attribute__((target("arch=armv8.2-a+sve"))) void pack_native_stride_two(
        const cv::Mat& gray, int threshold, std::vector<std::uint64_t>& packed) {
    constexpr int samples_per_word = 64;
    constexpr int input_per_word = 2 * samples_per_word;
    const int words = (gray.cols + input_per_word - 1) / input_per_word;
    const int height = (gray.rows + 1) / 2;
    // Keep the runtime vector length scalar for baseline-target compiler builds.
    std::uint64_t vector_bytes;
    asm("cntb %0" : "=r"(vector_bytes));
    const int lanes = static_cast<int>(vector_bytes);
    const auto active = svptrue_b8();
    const auto level = static_cast<std::uint8_t>(threshold);
    packed.resize(static_cast<std::size_t>(words) * height);
    for (int y = 0; y < height; ++y) {
        const auto* input = gray.ptr<std::uint8_t>(2 * y);
        auto* output = reinterpret_cast<std::uint8_t*>(packed.data() + std::size_t(y) * words);
        int x = 0;
#pragma GCC unroll 4
        for (; gray.cols - x >= 2 * lanes; x += 2 * lanes) {
            const auto a = svcmple_n_u8(active, svld1_u8(active, input + x), level);
            const auto b = svcmple_n_u8(active, svld1_u8(active, input + x + lanes), level);
            const auto even = svuzp1_b8(a, b);
            // ACLE has no byte-addressed store for a predicate register. The
            // architectural store writes exactly lanes/8 bytes, in sample order.
            asm volatile("str %0, [%1]" ::"Upa"(even), "r"(output + x / 16) : "memory");
        }
        // Each complete vector contains a multiple of eight samples. Clear
        // the final partial word, including unused bits on odd or strided ROIs.
        if (x / 16 < words * 8) {
            std::fill(output + x / 16, output + words * 8, 0);
            for (; x < gray.cols; x += 2)
                output[x / 16] |= static_cast<std::uint8_t>((input[x] <= level) << ((x / 2) % 8));
        }
    }
}
#endif

#if defined(__x86_64__) && defined(__GNUC__)
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__BMI2__)
#define ARUCO3_USE_AVX512_BYTE_PACK 1
template <int stride>
std::uint64_t pack_sample_word(const std::uint8_t* row, int threshold) {
    const auto level = _mm512_set1_epi8(static_cast<char>(threshold));
    if constexpr (stride == 2) {
        // One permutation takes the even pixels from two adjacent input vectors.
        alignas(64) static constexpr auto indices = [] {
            std::array<std::uint8_t, 64> lanes{};
            for (std::size_t i = 0; i < lanes.size(); ++i)
                lanes[i] = static_cast<std::uint8_t>(2 * i);
            return lanes;
        }();
        const auto samples =
                _mm512_permutex2var_epi8(_mm512_loadu_si512(row), _mm512_load_si512(indices.data()),
                                         _mm512_loadu_si512(row + 64));
        return _mm512_cmple_epu8_mask(samples, level);
    } else {
        const auto mask = [&](const std::uint8_t* p) {
            return _mm512_cmple_epu8_mask(_mm512_loadu_si512(p), level);
        };
        if constexpr (stride == 1)
            return mask(row);
        std::uint64_t word = 0;
        for (int i = 0; i < 4; ++i)
            word |= _pext_u64(mask(row + i * 64), UINT64_C(0x2222222222222222)) << (i * 16);
        return word;
    }
}
#else
// Each 16-bit lane starts with a sampled byte. Compare those bytes before
// narrowing the lanes, then put the packed 64-bit groups back in source order.
__attribute__((target("avx2,bmi2"))) std::uint32_t even_sample_mask(const std::uint8_t* row,
                                                                    __m256i exclusive_limit) {
    const auto compare = [&](const std::uint8_t* p) __attribute__((target("avx2,bmi2"))) {
        const auto pixels = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        return _mm256_cmpgt_epi16(exclusive_limit,
                                  _mm256_and_si256(pixels, _mm256_set1_epi16(255)));
    };
    const auto packed = _mm256_packs_epi16(compare(row), compare(row + 32));
    const auto ordered = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
    return static_cast<std::uint32_t>(_mm256_movemask_epi8(ordered));
}

#endif

template <int stride>
__attribute__((target("avx2,bmi2"))) void pack_stride_x86(const cv::Mat& gray, int threshold,
                                                          std::vector<std::uint64_t>& bits) {
    static_assert(stride == 1 || stride == 2 || stride == 4);
    constexpr int center = (stride - 1) / 2;
    constexpr int block = 64 * stride;
    const int height = (gray.rows + stride - 1) / stride;
    const int words = (gray.cols + block - 1) / block;
    bits.resize(std::size_t(words) * height);
#if !defined(ARUCO3_USE_AVX512_BYTE_PACK)
    constexpr std::uint64_t selected = stride == 1   ? UINT64_MAX
                                       : stride == 2 ? UINT64_C(0x5555555555555555)
                                                     : UINT64_C(0x2222222222222222);
    const auto level = _mm256_set1_epi8(static_cast<char>(threshold));
#endif
    for (int y = 0; y < height; ++y) {
        const auto* row = gray.ptr<std::uint8_t>(std::min(stride * y + center, gray.rows - 1));
        auto* output = bits.data() + std::size_t(words) * y;
#if defined(ARUCO3_USE_AVX512_BYTE_PACK)
        const auto full = [&](const std::uint8_t* first) {
            return pack_sample_word<stride>(first, threshold);
        };
#else
        const auto mask = [&](const std::uint8_t* p) __attribute__((target("avx2,bmi2"))) {
            const auto samples = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            return static_cast<std::uint32_t>(_mm256_movemask_epi8(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(samples, level), samples)));
        };
        const auto full = [&](const std::uint8_t* first) __attribute__((target("avx2,bmi2"))) {
            if constexpr (stride == 2) {
                const auto limit = _mm256_set1_epi16(static_cast<short>(threshold + 1));
                return std::uint64_t(even_sample_mask(first, limit)) |
                       (std::uint64_t(even_sample_mask(first + 64, limit)) << 32);
            }
            std::uint64_t word = 0;
            for (int i = 0; i < stride; ++i) {
                const auto* p = first + 64 * i;
                const std::uint64_t both = mask(p) | (std::uint64_t(mask(p + 32)) << 32);
                word |= _pext_u64(both, selected) << (i * (64 / stride));
            }
            return word;
        };
#endif
        int x = 0;
#if !defined(ARUCO3_USE_AVX512_BYTE_PACK)
        const auto* ahead = row;
        if constexpr (stride == 2)
            ahead = gray.ptr<std::uint8_t>(2 * std::min(y + 2, height - 1));
#endif
        for (; gray.cols - x >= block; x += block) {
#if defined(ARUCO3_USE_AVX512_BYTE_PACK)
            // Stream future sampled rows into L1. The bottom partial row may be clamped.
            constexpr int kAheadRows = 8;
            if (height - y > kAheadRows + 1) {
                const auto* future = row + gray.step[0] * (stride * kAheadRows) + x;
                for (int i = 0; i < stride; ++i)
                    _mm_prefetch(reinterpret_cast<const char*>(future + 64 * i), _MM_HINT_T0);
            }
#else
            if constexpr (stride == 2) {
                // Bring the two cache lines of the next sampled word into L2.
                _mm_prefetch(reinterpret_cast<const char*>(ahead + x), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(ahead + x + 64), _MM_HINT_T1);
            }
#endif
            *output++ = full(row + x);
        }
        if (x < gray.cols) {
            std::uint64_t tail = 0;
            // An aligned window ending inside the source row covers the last complete samples.
            // Shifting away its overlap leaves the final word zero-padded.
            const int end = gray.cols / stride * stride;
            int first = x;
            if (x >= block && end > x) {
                const int base = end - block;
                tail = full(row + base) >> ((x - base) / stride);
                first = end;
            }
            for (int i = first; i < gray.cols; i += stride) {
                const auto sample = row[std::min(i + center, gray.cols - 1)];
                tail |= std::uint64_t(sample <= threshold) << ((i - x) / stride);
            }
            *output = tail;
        }
    }
}
#endif

struct HullMeasures {
    float area_;
    double perimeter_;
};

HullMeasures hull_measures(const std::vector<cv::Point>& points, int maximum_side) {
    // A 2048 x 2048 bounding box keeps dx*dx + dy*dy exactly representable
    // in a float. Larger configured ranges keep OpenCV's native rounding.
    if (maximum_side > 2048)
        return {static_cast<float>(cv::contourArea(points)), cv::arcLength(points, true)};
    std::int64_t twice_area = 0;
    double perimeter = 0;
    auto last = points.back();
    for (const auto point : points) {
        twice_area += std::int64_t(last.x) * point.y - std::int64_t(last.y) * point.x;
        const float dx = static_cast<float>(point.x - last.x);
        const float dy = static_cast<float>(point.y - last.y);
        perimeter += static_cast<double>(std::sqrt(dx * dx + dy * dy));
        last = point;
    }
    return {static_cast<float>(0.5 * static_cast<double>(std::abs(twice_area))), perimeter};
}

double quad_area(const std::vector<cv::Point>& quad) {
    const auto a = quad[2] - quad[0], b = quad[3] - quad[1];
    return 0.5 * static_cast<double>(std::abs(std::int64_t(a.x) * b.y - std::int64_t(a.y) * b.x));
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

template <typename Submit>
void native_runs(const std::uint8_t* row, int source_width, int threshold, const Submit& submit) {
    const int width = (source_width + 1) / 2;
    int x = 0;
    int start = -1;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    const DarkWord bins(threshold);
    std::uint64_t carry = 0;
    for (; 2 * x + 128 <= source_width; x += 64)
        emit_word(bins.full<2>(row + 2 * x), x, start, carry, submit);
#endif
    for (; x < width; ++x) {
        if (row[2 * x] <= threshold) {
            if (start < 0)
                start = x;
        } else if (start >= 0) {
            submit(start, x);
            start = -1;
        }
    }
    if (start >= 0)
        submit(start, width);
}

// Only three source rows are needed by the cross. Outside neighbors are
// neutral, matching erosion of a threshold plane owned by this ROI.
class DarkCrossRows {
public:
    DarkCrossRows(const cv::Mat& gray, int threshold, std::vector<std::uint64_t>& scratch)
        : gray_(gray), threshold_(threshold), words_((gray.cols + 63) / 64), packed_(scratch) {}

    void prepare() {
        this->packed_.resize(3 * this->words_);
        this->pack(0);
    }

    template <typename Submit>
    void runs(int y, const Submit& submit) {
        const int below_y = std::min(y + 1, this->gray_.rows - 1);
        if (below_y > y)
            this->pack(below_y);
        const auto* above = this->row(std::max(y - 1, 0));
        const auto* current = this->row(y);
        const auto* below = this->row(below_y);
        const int last_word = this->words_ - 1;
        const std::uint64_t right_edge = std::uint64_t{1} << ((this->gray_.cols - 1) % 64);
        int start = -1;
        std::uint64_t carry = 0;
        for (int word = 0; word < this->words_; ++word) {
            const auto center = current[word];
            const auto left = (center << 1) | (word == 0 ? 1U : current[word - 1] >> 63);
            const auto right =
                    (center >> 1) | (word == last_word ? right_edge : current[word + 1] << 63);
            const auto dark = above[word] & below[word] & center & left & right;
            emit_word(dark, 64 * word, start, carry, submit);
        }
        if (start >= 0)
            submit(start, this->gray_.cols);
    }

private:
    void pack(int y) {
        auto* dst = this->row(y);
        const auto* src = this->gray_.ptr<std::uint8_t>(y);
        int x = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
        const DarkWord bins(this->threshold_);
        for (; x + 64 <= this->gray_.cols; x += 64)
            dst[x / 64] = bins.full<1>(src + x);
#endif
        for (; x < this->gray_.cols; x += 64) {
            const int count = std::min(64, this->gray_.cols - x);
            std::uint64_t dark = 0;
            for (int i = 0; i < count; ++i)
                dark |= std::uint64_t{src[x + i] <= this->threshold_} << i;
            dst[x / 64] = dark;
        }
    }

    std::uint64_t* row(int y) { return this->packed_.data() + (y % 3) * this->words_; }

    const cv::Mat& gray_;
    const int threshold_, words_;
    std::vector<std::uint64_t>& packed_;
};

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
    this->extract_impl<Input::binary>(mask, config, candidates, supplemental, 0);
}

bool ComponentCandidates::native_stride2_available([[maybe_unused]] int width) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    return true;
#elif defined(__x86_64__) && defined(__GNUC__)
    static const bool available = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2");
    return available && width >= 256;
#else
    return false;
#endif
}

static bool pack_accelerated(const cv::Mat& gray, int threshold,
                             std::vector<std::uint64_t>& packed) {
    if (gray.dims != 2 || gray.type() != CV_8UC1 || gray.rows <= 0 || threshold < 0 ||
        threshold > 255)
        return false;
#if defined(__aarch64__) && defined(__AARCH64EL__) && defined(__linux__) && __has_include(<arm_sve.h>)
    static const bool has_sve = (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
    if (has_sve && gray.cols >= 256) {
        pack_native_stride_two(gray, threshold, packed);
        return true;
    }
#endif
#if defined(__x86_64__) && defined(__GNUC__)
    if (ComponentCandidates::native_stride2_available(gray.cols)) {
        pack_stride_x86<2>(gray, threshold, packed);
        return true;
    }
#endif
    return false;
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
template <int stride>
static void pack_sample_grid(const cv::Mat& gray, int threshold,
                             std::vector<std::uint64_t>& packed) {
    constexpr int center = (stride - 1) / 2;
    const int width = (gray.cols + stride - 1) / stride;
    const int height = (gray.rows + stride - 1) / stride;
    const int words = (width + 63) / 64;
    packed.resize(std::size_t(words) * height);
    const DarkWord pack(threshold);
    for (int y = 0; y < height; ++y) {
        const auto* row = gray.ptr<std::uint8_t>(std::min(stride * y + center, gray.rows - 1));
        auto* bits = packed.data() + std::size_t(y) * words;
        int x = 0;
        for (; stride * (x + 64) <= gray.cols; x += 64)
            bits[x / 64] = pack.full<stride>(row + stride * x);
        if (x < width) {
            std::uint64_t end = 0;
            int first = x;
            const int aligned = gray.cols / stride;
            if (x >= 64 && aligned > x) {
                const int base = aligned - 64;
                end = pack.full<stride>(row + stride * base) >> (x - base);
                first = aligned;
            }
            for (int i = first; i < width; ++i)
                end |= std::uint64_t(row[std::min(stride * i + center, gray.cols - 1)] <= threshold)
                       << (i - x);
            bits[x / 64] = end;
        }
    }
}
#endif

bool ComponentCandidates::pack_trace_samples(const cv::Mat& gray, int threshold, int stride,
                                             std::vector<std::uint64_t>& packed) {
    if (stride == 2 && pack_accelerated(gray, threshold, packed))
        return true;
#if defined(__x86_64__) && defined(__GNUC__)
    if ((stride == 1 || stride == 4) && gray.dims == 2 && gray.type() == CV_8UC1 && gray.rows > 0 &&
        threshold >= 0 && threshold <= 255 && native_stride2_available(gray.cols)) {
        if (stride == 1)
            pack_stride_x86<1>(gray, threshold, packed);
        else
            pack_stride_x86<4>(gray, threshold, packed);
        return true;
    }
#endif
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if (gray.dims != 2 || gray.type() != CV_8UC1 || gray.rows <= 0 || gray.cols <= 0 ||
        threshold < 0 || threshold > 255)
        return false;
    switch (stride) {
        case 1:
            pack_sample_grid<1>(gray, threshold, packed);
            break;
        case 2:
            pack_sample_grid<2>(gray, threshold, packed);
            break;
        case 3:
            pack_sample_grid<3>(gray, threshold, packed);
            break;
        case 4:
            pack_sample_grid<4>(gray, threshold, packed);
            break;
        default:
            return false;
    }
    return true;
#else
    return false;
#endif
}

void ComponentCandidates::extract_native_stride2(const cv::Mat& gray, int threshold,
                                                 const ComponentConfig& config,
                                                 std::vector<std::vector<cv::Point>>& candidates) {
    if (pack_accelerated(gray, threshold, this->packed_rows_)) {
        const cv::Size extent((gray.cols + 1) / 2, (gray.rows + 1) / 2);
        this->extract_packed(extent, this->packed_rows_, config, candidates, nullptr);
        return;
    }
    this->extract_impl<Input::stride_two>(gray, config, candidates, nullptr, threshold);
}

void ComponentCandidates::extract_dark_cross(const cv::Mat& gray, int threshold,
                                             const ComponentConfig& config,
                                             std::vector<std::vector<cv::Point>>& candidates) {
    CV_Assert(!gray.empty() && threshold >= 0 && threshold <= 255);
    this->extract_impl<Input::dark_cross>(gray, config, candidates, nullptr, threshold);
}

void ComponentCandidates::extract_packed(cv::Size size, const std::vector<std::uint64_t>& bits,
                                         const ComponentConfig& config,
                                         std::vector<std::vector<cv::Point>>& candidates,
                                         SupplementalComponents* supplemental) {
    CV_Assert(size.width > 0 && size.height > 0 &&
              bits.size() == static_cast<std::size_t>((size.width + 63) / 64) * size.height);
    this->extract_impl<Input::packed>({}, config, candidates, supplemental, 0, bits.data(), size);
}

template <ComponentCandidates::Input kInput>
void ComponentCandidates::extract_impl(const cv::Mat& input, const ComponentConfig& config,
                                       std::vector<std::vector<cv::Point>>& candidates,
                                       SupplementalComponents* supplemental, int threshold,
                                       const std::uint64_t* bits, cv::Size packed_size) {
    constexpr bool kPacked = kInput == Input::packed;
    constexpr bool kNative = kInput == Input::stride_two;
    const int width = kPacked ? packed_size.width : kNative ? (input.cols + 1) / 2 : input.cols;
    const int height = kPacked ? packed_size.height : kNative ? (input.rows + 1) / 2 : input.rows;
    const int minimum_side = config.minimum_quad_side_samples_;
    const int maximum_side = config.maximum_quad_side_samples_;
    CV_Assert((kPacked || (input.dims == 2 && input.type() == CV_8UC1)) && width < 32768 &&
              height < 32768 && minimum_side >= 3 && minimum_side <= maximum_side &&
              maximum_side < 32768);
    this->runs_.clear();
    this->parents_.clear();
    this->stats_.clear();
    if constexpr (kPacked) {
        // Every preceding row ends with a run beyond the image. Reserve label zero for
        // these sentinels so the envelope pass can ignore them with its usual area check.
        this->parents_.push_back(0);
        this->stats_.push_back({0, 0, 0, 0, 0, -1});
        this->runs_.push_back({width + 1, width + 1, -1, 0});
    }
    int previous_begin = 0;
    int previous_end = 0;
    DarkCrossRows cross(input, threshold, this->packed_rows_);
    if constexpr (kInput == Input::dark_cross)
        cross.prepare();
    for (int y = 0; y < height; ++y) {
        const auto* row = kPacked ? nullptr : input.ptr<std::uint8_t>(kNative ? 2 * y : y);
        const int words = (width + 63) / 64;
        const auto* below = kInput == Input::packed && width >= 128 && y + 1 < height
                                    ? bits + std::size_t(y + 1) * words
                                    : nullptr;
        int previous = previous_begin;
        const int begin = static_cast<int>(this->runs_.size());
        const auto submit = [&](int x, int end) {
            // Run ends are exclusive. Equality still connects diagonal neighbors.
            while ((kPacked || previous < previous_end) && this->runs_[previous].end_ < x)
                ++previous;
            int label = -1;
            int j = previous;
            if ((kPacked || j < previous_end) && this->runs_[j].left_ <= end) {
                label = this->runs_[j++].label_;
                for (; (kPacked || j < previous_end) && this->runs_[j].left_ <= end; ++j) {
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
            if (label < 0) {
                if constexpr (kInput == Input::packed) {
                    constexpr int kShort = 4;
                    if (below && end - x <= kShort) {
                        const int left = std::max(0, x - 1);
                        const int right = std::min(width, end + 1);
                        const int within = left % 64;
                        const int count = right - left;
                        // No adjacent run above or below gives a one-row
                        // component, which cannot pass the configured minimum.
                        if (within + count <= 64 &&
                            ((below[left / 64] >> within) & ((std::uint64_t{1} << count) - 1)) == 0)
                            return;
                    }
                }
                label = static_cast<int>(this->parents_.size());
                this->parents_.push_back(label);
                this->stats_.push_back({x, y, end, y + 1, end - x, -1});
            } else {
                auto& stats = this->stats_[label];
                stats.left_ = std::min(stats.left_, x);
                stats.right_ = std::max(stats.right_, end);
                // Runs are visited by increasing row, including across a union.
                stats.bottom_ = y + 1;
                stats.area_ += end - x;
            }
            this->runs_.push_back({x, end, y, label});
        };
        if constexpr (kNative) {
            native_runs(row, input.cols, threshold, submit);
        } else if constexpr (kInput == Input::dark_cross) {
            cross.runs(y, submit);
        } else if constexpr (kInput == Input::packed) {
            const auto* packed_row = bits + std::size_t(y) * words;
            std::uint64_t carry = 0;
            int start = -1;
            for (int i = 0; i < words; ++i)
                emit_word(packed_row[i], 64 * i, start, carry, submit);
            if (start >= 0)
                submit(start, width);
        } else {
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
        if constexpr (kPacked)
            this->runs_.push_back({width + 1, width + 1, y, 0});
        previous_begin = begin;
        previous_end = static_cast<int>(this->runs_.size());
    }

    // Runs accumulate statistics on their provisional label. Merge each label's
    // contribution once, after all connections between adjacent rows are known.
    for (int i = 0; i < static_cast<int>(this->parents_.size()); ++i) {
        if (this->parents_[i] != i) {
            const int root = this->root(i);
            this->parents_[i] = root;
            this->stats_[root].merge(this->stats_[i]);
        }
    }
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
        if (i != this->parents_[i] || stats.area_ < minimum_side * minimum_side / 4)
            continue;
        const int width = stats.right_ - stats.left_;
        const int height = stats.bottom_ - stats.top_;
        const int shorter_side = std::min(width, height);
        const int longer_side = std::max(width, height);
        if (shorter_side >= minimum_side &&
            static_cast<std::int64_t>(width) * height >= minimum_box_area &&
            longer_side <= maximum_side &&
            longer_side <= config.maximum_aspect_ratio_ * shorter_side &&
            stats.area_ >= minimum_fill * width * height &&
            stats.area_ <= config.maximum_fill_ratio_ * width * height) {
            stats.envelope_ = count++;
            if (supplemental)
                supplemental_envelopes_.push_back(stats.area_ <
                                                  config.minimum_fill_ratio_ * width * height);
        }
    }
    candidates.clear();
    if (count == 0)
        return;
    if (this->envelopes_.size() < static_cast<std::size_t>(count))
        this->envelopes_.resize(count);
    for (int i = 0; i < count; ++i)
        this->envelopes_[i].clear();
    if (kInput == Input::packed && width >= 128) {
        // Parent links have been flattened and are no longer needed by the scan.
        for (auto& label : this->parents_)
            label = this->stats_[label].envelope_;
        for (const Run& run : this->runs_) {
            const int envelope = this->parents_[run.label_];
            if (envelope >= 0)
                this->envelopes_[envelope].append(run);
        }
    } else {
        for (const Run& run : this->runs_) {
            const int envelope = this->stats_[this->parents_[run.label_]].envelope_;
            if (envelope >= 0)
                this->envelopes_[envelope].append(run);
        }
    }

    for (int i = 0; i < count; ++i) {
        auto& envelope = this->envelopes_[i];
        envelope.flush();
        this->hull_.assign(envelope.left_chain_.begin(), envelope.left_chain_.end());
        this->hull_.insert(this->hull_.end(), envelope.right_chain_.rbegin(),
                           envelope.right_chain_.rend());
        const auto measures = hull_measures(this->hull_, maximum_side);
        const float area = measures.area_;
        if (area < 5)
            continue;
        const double epsilon = config.hull_tolerance_ratio_ * measures.perimeter_;
        if (this->hull_.size() >= 4 && this->hull_.size() <= kClosedPathMaximumVertices &&
            maximum_side <= kClosedPathMaximumExtent) {
            const bool accepted =
                    supplemental
                            ? approximate_closed_bounded<4, 5>(this->hull_, epsilon, this->quad_)
                            : approximate_closed_quad(this->hull_, epsilon, this->quad_);
            if (!accepted)
                continue;
        } else {
            cv::approxPolyDP(this->hull_, this->quad_, epsilon, true);
        }
        bool extra = supplemental && supplemental_envelopes_[i];
        if (supplemental && this->quad_.size() == 5)
            extra = complete_bevel(this->quad_, area);
        if (this->quad_.size() == 4 &&
            quad_area(this->quad_) > config.minimum_quad_hull_ratio_ * area) {
            auto& output = extra ? supplemental->polygons_ : candidates;
            output.push_back(this->quad_);
        }
    }
}

}  // namespace aruco3cuda::apriltag_small_cpu::detail
