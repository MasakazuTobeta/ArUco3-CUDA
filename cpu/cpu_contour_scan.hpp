// SPDX-License-Identifier: Apache-2.0
// Tracing and vectorized scan adapted from OpenCV contours_truco.cpp at
// 0654a42e19215ef25b1d367d822f3c630447e7c7, under Apache-2.0; see NOTICE.
// This version uses one sequential scan per independent threshold window,
// reusable storage, and a callback before output materialization.
#pragma once
#include "cpu_prepared_mask.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include "cpu_gray_bits.hpp"
#endif

namespace aruco3cuda::cpu::detail {

template <bool kAnchoredRuns>
/// Trace an isolated binary image and visit its paths in discovery order.
/// Reverse the collected paths for OpenCV RETR_LIST order.
/// @tparam kAnchoredRuns Preserve the discovery pixel when compressing straight runs.
/// Ownership applies to all public member functions. Callers own the source and any saved paths.
/// Synchronization applies to all public member functions. Calls run on the caller's thread and
/// each concurrent caller needs its own scanner.
/// Example input is a threshold image containing separated printed borders.
/// Example output is the sequence of outer and inner paths passed to a callback.
class BasicContourScanner {
public:
    /// Unit-step perimeter of the anchored run path in the current callback.
    /// @return One for an isolated foreground pixel, or the number of steps to closure.
    /// Example input is the outline of a solid 5 by 5 square. Example output is 16.
    std::size_t run_perimeter() const { return this->run_perimeter_; }

    template <cv::ContourApproximationModes approximation, bool packed_scan = false,
              bool skip_single_pixel_holes = false, int kMinimumPackedColumns = 640, class Consumer>
    /// Scan the image with full points or with straight runs compressed to their ends.
    /// With skip_single_pixel_holes, omit 3x3 diamond outlines around a single background pixel.
    /// @param binary Current CV_8UC1 threshold image. Nonzero values indicate foreground.
    /// @param skip_isolated Skip visits for one-pixel foreground components when true.
    /// @param accept Receives a temporary path reference valid only during this call to the
    /// callback. A multi-point full path includes its repeated start at closure.
    /// @return No value. OpenCV reports invalid inputs with cv::Exception.
    /// Example input is a mask containing a single closed outline.
    /// Example output is an ordered contour passed to the caller's callback.
    void for_each(const cv::Mat& binary, bool skip_isolated, Consumer&& accept) {
        this->invalidate_prepared();
        static_assert(approximation == cv::CHAIN_APPROX_NONE ||
                      approximation == cv::CHAIN_APPROX_SIMPLE);
        validate_binary(binary);
        [[maybe_unused]] const cv::Mat keepalive = this->detach_borrowed(binary);
        const auto stride = this->prepare(binary.size());
        cv::Mat center = this->center();
        cv::threshold(binary, center, 0.0, 255.0, cv::THRESH_BINARY);
        this->scan_current<approximation, packed_scan, skip_single_pixel_holes,
                           kMinimumPackedColumns>(binary.cols, skip_isolated, stride, accept);
    }

    /// Prepare a producer-owned center; all pixels must be overwritten before publish_mask.
    /// Ownership: borrowed center; synchronization: caller joins every writer before publishing.
    /// Example input: {640,480}. Example output: 640x480 strided center and one-shot token.
    /// @param size Positive image dimensions.
    /// @return Writable center and one-shot capability.
    PreparedMaskWrite prepare_mask(cv::Size size) {
        this->invalidate_prepared();
        validate_size(size);
        this->prepare(size);
        PreparedMaskWrite write;
        write.pixels_ = this->center();
        write.token_.owner_ = this;
        write.token_.generation_ = this->prepared_generation_;
        this->prepared_writable_ = true;
        return write;
    }

    /// Publish only after a successful complete 0/255 write to the returned center.
    /// Ownership: borrows pixels; synchronization: no writers may remain or write after
    /// publication. Example input: current write.pixels_/token_. Example output: one ready scan, or
    /// cv::Exception.
    /// @param pixels Completely written current 0/255 center.
    /// @param token Capability returned with that center.
    /// Synchronization: all producer writes must be joined before publication.
    void publish_mask(const cv::Mat& pixels, const PreparedMaskToken& token) {
        const bool valid = this->prepared_writable_ && this->token_matches(token) &&
                           this->center_matches(pixels);
        if (!valid) {
            this->invalidate_prepared();
            CV_Error(cv::Error::StsBadArg, "invalid prepared mask publication");
        }
        this->prepared_writable_ = false;
        this->prepared_ready_ = true;
    }

    /// Invalidate every outstanding capability without reading or freeing the center.
    /// Ownership: retains owned pixels. Synchronization: no concurrent scan or producer.
    /// Example input: frame exit. Example output: all older tokens rejected.
    void invalidate_prepared() noexcept {
        this->prepared_ready_ = false;
        this->prepared_writable_ = false;
        ++this->prepared_generation_;
        if (this->prepared_generation_ == 0)
            ++this->prepared_generation_;
    }

    /// Report overlap with the owned allocation, including shallow ROI headers.
    /// Ownership: read-only metadata. Synchronization: caller-thread only.
    /// Example input: a Gray ROI. Example output: true if writing the center could mutate Gray.
    /// @param image Borrowed image metadata.
    /// @return Whether the image overlaps owned storage.
    /// Ownership: borrows metadata only. Synchronization: caller thread only.
    bool overlaps_owned(const cv::Mat& image) const {
        if (image.empty() || this->padded_.empty())
            return false;
        const auto first = reinterpret_cast<std::uintptr_t>(image.datastart);
        const auto last = reinterpret_cast<std::uintptr_t>(image.dataend);
        return first < reinterpret_cast<std::uintptr_t>(this->padded_.dataend) &&
               reinterpret_cast<std::uintptr_t>(this->padded_.datastart) < last;
    }

    /// Detach storage overlapping borrowed input without changing any borrowed pixel.
    /// Ownership: result keeps old storage alive; scanner later allocates another center.
    /// Synchronization: caller-thread outside production/scanning.
    /// Example input: old center ROI. Example output: allocation lifetime owner, or empty.
    /// @param image Borrowed image to preserve.
    /// @return Previous allocation owner, or empty when there is no overlap.
    /// Ownership: returns shared allocation lifetime. Synchronization: caller thread only.
    cv::Mat detach_borrowed(const cv::Mat& image) {
        if (!this->overlaps_owned(image))
            return {};
        this->invalidate_prepared();
        cv::Mat keepalive = this->padded_;
        this->padded_.release();
        return keepalive;
    }

    /// Check publication metadata before any contour-side pixel sampling.
    /// Ownership: reads no pixels. A failed check invalidates every outstanding capability.
    /// Synchronization: no concurrent writer/scan. Example input: prepared center/token.
    /// Example output: success, or cv::Exception before reading a foreign/stale mask.
    /// @param binary Published center header, validated before pixel reads.
    /// @param token Current owner/generation capability.
    void require_prepared(const cv::Mat& binary, const PreparedMaskToken& token) {
        const bool valid =
                this->prepared_ready_ && this->token_matches(token) && this->center_matches(binary);
        if (!valid) {
            this->invalidate_prepared();
            CV_Error(cv::Error::StsBadArg, "prepared mask is not current published storage");
        }
    }

    /// Consume an explicitly published mask exactly once; invalid input also invalidates it.
    /// Ownership: producer-owned pixels become mutable visited storage; callback paths are
    /// borrowed. Synchronization: synchronous calling-thread scan after producer completion.
    /// Example input: published center/token. Example output: identical ordered paths to for_each.
    template <cv::ContourApproximationModes approximation, bool packed_scan = false,
              bool skip_single_pixel_holes = false, int kMinimumPackedColumns = 640, class Consumer>
    void for_each_prepared(const cv::Mat& binary, const PreparedMaskToken& token,
                           bool skip_isolated, Consumer&& accept) {
        static_assert(approximation == cv::CHAIN_APPROX_NONE ||
                      approximation == cv::CHAIN_APPROX_SIMPLE);
        const bool valid =
                this->prepared_ready_ && this->token_matches(token) && this->center_matches(binary);
        this->invalidate_prepared();
        CV_Assert(valid);
        validate_binary(binary);
        const auto stride = this->prepare(binary.size());
        this->scan_current<approximation, packed_scan, skip_single_pixel_holes,
                           kMinimumPackedColumns>(binary.cols, skip_isolated, stride, accept);
    }

    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    /// Trace an isolated, packed foreground mask in discovery order.
    /// @tparam skip_single_pixel_holes Omit outlines whose box is exactly 3 by 3.
    /// @param size Extent in sampled pixels.
    /// @param input Foreground words in row order with the leftmost pixel in bit zero.
    /// Unused high bits are zero.
    /// @param accept Receives a temporary path reference, valid until the callback returns.
    /// @param seed_rows Maximum number of leading rows to scan for new contour seeds. The
    /// complete mask remains visible to every trace.
    /// @return No value. OpenCV reports invalid extents with cv::Exception.
    /// Example input is one row with its first eight bits set. Example output is its path.
    void for_each_packed(cv::Size size, const std::vector<std::uint64_t>& input, Consumer&& accept,
                         int seed_rows = std::numeric_limits<int>::max()) {
        this->invalidate_prepared();
        static_assert(approximation == cv::CHAIN_APPROX_NONE ||
                      approximation == cv::CHAIN_APPROX_SIMPLE);
        validate_packed(size, input, seed_rows);
        const int words = (size.width + 63) / 64;
        const auto stride = this->prepare(size);
        this->expand_packed_rows(size, input, words);
        const int scan_rows = std::min(size.height, seed_rows);
        for (int y = 0; y < scan_rows; ++y)
            this->scan_packed_input_row<approximation, skip_single_pixel_holes>(size, input, words,
                                                                                y, stride, accept);
    }

private:
    static void validate_size(cv::Size size) {
        CV_Assert(size.width > 0 && size.height > 0 && size.width <= 65536 &&
                  size.height <= 65536 &&
                  std::size_t(size.width) * size.height <=
                          static_cast<std::size_t>(std::numeric_limits<int>::max()));
    }
    static void validate_binary(const cv::Mat& binary) {
        CV_Assert(!binary.empty() && binary.dims == 2 && binary.type() == CV_8UC1 &&
                  binary.cols <= 65536 && binary.rows <= 65536 &&
                  binary.total() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    }
    static void validate_packed(cv::Size size, const std::vector<std::uint64_t>& input,
                                int seed_rows) {
        validate_size(size);
        const int words = (size.width + 63) / 64;
        CV_Assert(seed_rows >= 0 && input.size() == std::size_t(words) * size.height);
    }
    cv::Mat center() {
        return this->padded_(cv::Rect(1, 1, this->padded_.cols - 2, this->padded_.rows - 2));
    }
    bool token_matches(const PreparedMaskToken& token) const {
        return token.owner_ == this && token.generation_ == this->prepared_generation_;
    }
    bool center_matches(const cv::Mat& pixels) const {
        if (this->padded_.empty())
            return false;
        return pixels.dims == 2 && pixels.type() == CV_8UC1 &&
               pixels.size() == cv::Size(this->padded_.cols - 2, this->padded_.rows - 2) &&
               pixels.data == this->padded_.ptr(1) + 1 && pixels.step[0] == this->padded_.step[0] &&
               pixels.datastart == this->padded_.datastart;
    }
    template <cv::ContourApproximationModes approximation, bool packed_scan,
              bool skip_single_pixel_holes, int kMinimumPackedColumns, class Consumer>
    void scan_current(int width, bool skip_isolated, std::ptrdiff_t stride, Consumer& accept) {
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || CV_SSE2
        if constexpr (packed_scan && (approximation == cv::CHAIN_APPROX_NONE || !CV_SSE2)) {
            if (width >= kMinimumPackedColumns) {
                this->trace_packed_rows<approximation, skip_single_pixel_holes>(skip_isolated,
                                                                                stride, accept);
                return;
            }
        }
#endif
        this->scan_rows<approximation, skip_single_pixel_holes>(skip_isolated, stride, accept);
    }
    template <cv::ContourApproximationModes approximation, class Consumer>
    void visit_external(int row, int column, std::uint8_t* pixels, bool skip_isolated,
                        std::ptrdiff_t stride, Consumer& accept) {
        if (pixels[column] == kForeground) {
            if (skip_isolated && isolated(pixels + column, stride))
                pixels[column] = kVisitedRight;
            else if (this->trace_one<approximation>(row, column, true))
                accept(this->trace_);
        }
    }
    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    void visit_hole(int row, int column, std::uint8_t* pixels, std::ptrdiff_t stride,
                    Consumer& accept) {
        if (pixels[column - 1] > kVisitedRight && row > 1 &&
            !(skip_single_pixel_holes && mark_single_pixel_hole(pixels + column, stride)) &&
            this->trace_one<approximation>(row, column - 1, false))
            accept(this->trace_);
    }
    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    void scan_rows(bool skip_isolated, std::ptrdiff_t stride, Consumer& accept) {
        for (int row = 1; row < this->padded_.rows - 1; ++row) {
            auto* pixels = this->padded_.template ptr<std::uint8_t>(row);
            for (int column = 1; column < this->padded_.cols - 1;) {
                column = find_transition(pixels, this->padded_.cols, column, true);
                if (column >= this->padded_.cols)
                    break;
                this->visit_external<approximation>(row, column, pixels, skip_isolated, stride,
                                                    accept);
                column = find_transition(pixels, this->padded_.cols, column + 1, false);
                if (column >= this->padded_.cols)
                    break;
                this->visit_hole<approximation, skip_single_pixel_holes>(row, column, pixels,
                                                                         stride, accept);
            }
        }
    }
    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    void scan_packed_input_row(cv::Size size, const std::vector<std::uint64_t>& input, int words,
                               int y, std::ptrdiff_t stride, Consumer& accept) {
        auto* pixels = this->padded_.template ptr<std::uint8_t>(y + 1);
        const auto* row = input.data() + std::size_t(y) * words;
        std::uint64_t carry = 0;
        for (int j = 0; j < words; ++j) {
            const auto bits = row[j];
            const auto crossings = bits ^ ((bits << 1) | carry);
            this->visit_word<approximation, skip_single_pixel_holes>(
                    y + 1, 1 + 64 * j, pixels, bits, crossings, true, stride, accept);
            carry = bits >> 63;
        }
        if (carry)
            this->visit_word<approximation, skip_single_pixel_holes>(y + 1, size.width + 1, pixels,
                                                                     0, 1, true, stride, accept);
    }

    // Materialize occupancy as bytes for neighbor visits during contour tracing.
    // Mask the final store so the zero border remains intact on ragged rows.
#if defined(__GNUC__) && defined(__x86_64__)
    __attribute__((target("avx512bw"))) void expand_avx512(cv::Size size,
                                                           const std::vector<std::uint64_t>& input,
                                                           int words) {
        const int full = size.width / 64;
        const int tail = size.width % 64;
        for (int y = 0; y < size.height; ++y) {
            auto* output = padded_.ptr<std::uint8_t>(y + 1) + 1;
            const auto* row = input.data() + std::size_t(y) * words;
            for (int j = 0; j < full; ++j)
                _mm512_storeu_si512(output + 64 * j, _mm512_movm_epi8(row[j]));
            if (tail)
                _mm512_mask_storeu_epi8(output + 64 * full, (std::uint64_t{1} << tail) - 1,
                                        _mm512_movm_epi8(row[full]));
        }
    }

    __attribute__((target("avx2"))) void expand_avx2(cv::Size size,
                                                     const std::vector<std::uint64_t>& input,
                                                     int words) {
        // Broadcast each of the four input bytes to eight output lanes, then
        // select the corresponding bit in each lane.
        const auto select_bytes = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                                    0x0101010101010101LL, 0);
        const auto select_bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        for (int y = 0; y < size.height; ++y) {
            auto* output = padded_.ptr<std::uint8_t>(y + 1) + 1;
            const auto* row = input.data() + std::size_t(y) * words;
            int x = 0;
            for (; x + 32 <= size.width; x += 32) {
                const auto bits = static_cast<std::uint32_t>(row[x / 64] >> (x % 64));
                const auto spread = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)),
                                                        select_bytes);
                const auto selected =
                        _mm256_cmpeq_epi8(_mm256_and_si256(spread, select_bits), select_bits);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + x), selected);
            }
            for (; x < size.width; ++x)
                output[x] = ((row[x / 64] >> (x % 64)) & 1) ? 255 : 0;
        }
    }
#endif
    void expand_packed_rows(cv::Size size, const std::vector<std::uint64_t>& input, int words) {
#if defined(__GNUC__) && defined(__x86_64__)
        if (__builtin_cpu_supports("avx512bw"))
            return expand_avx512(size, input, words);
        if (__builtin_cpu_supports("avx2"))
            return expand_avx2(size, input, words);
#endif
        static constexpr auto expanded = [] {
            std::array<std::array<std::uint8_t, 8>, 256> bytes{};
            for (int value = 0; value < 256; ++value)
                for (int i = 0; i < 8; ++i)
                    bytes[value][i] = (value & (1U << i)) ? 255 : 0;
            return bytes;
        }();
        for (int y = 0; y < size.height; ++y) {
            auto* dst = padded_.ptr<std::uint8_t>(y + 1) + 1;
            const auto* row = input.data() + std::size_t(y) * words;
            for (int j = 0; j < words; ++j) {
                const int x = 64 * j;
                const int count = std::min(64, size.width - x);
                const auto bits = row[j];
                if (count == 64) {
                    if (!bits || bits == ~std::uint64_t{0})
                        std::memset(dst + x, bits ? 255 : 0, 64);
                    else
                        for (int i = 0; i < 8; ++i)
                            std::memcpy(dst + x + 8 * i, expanded[(bits >> (8 * i)) & 255].data(),
                                        8);
                } else {
                    for (int i = 0; i < count; ++i)
                        dst[x + i] = ((bits >> i) & 1) ? 255 : 0;
                }
            }
        }
    }
    std::ptrdiff_t prepare(cv::Size size) {
        const cv::Size padded_size(size.width + 2, size.height + 2);
        if (this->padded_.size() != padded_size) {
            this->invalidate_prepared();
            // Construct before replacing the old owner so failed allocation cannot retain an
            // uninitialized border with the requested shape.
            this->padded_ = cv::Mat(padded_size, CV_8UC1, cv::Scalar(0));
        }
        const std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(this->padded_.step[0]);
        for (std::size_t direction = 0; direction < 8U; ++direction) {
            this->offsets_[direction] = kDy[direction] * stride + kDx[direction];
            this->offsets_[direction + 8U] = this->offsets_[direction];
        }
        return stride;
    }

    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    void visit_word(int row, int x, std::uint8_t* pixels, std::uint64_t occupancy,
                    std::uint64_t transitions, bool skip_isolated, std::ptrdiff_t stride,
                    Consumer& accept) {
        while (transitions != 0) {
#if defined(__GNUC__) || defined(__clang__)
            const int bit = __builtin_ctzll(transitions);
#else
            int bit = 0;
            while (((transitions >> bit) & 1U) == 0U)
                ++bit;
#endif
            transitions &= transitions - 1;
            const int column = x + bit;
            if ((occupancy >> bit) & 1U) {
                if (pixels[column] != kForeground)
                    continue;
                if (skip_isolated && isolated(pixels + column, stride))
                    pixels[column] = kVisitedRight;
                else if (this->trace_one<approximation>(row, column, true))
                    accept(this->trace_);
            } else if (pixels[column - 1] > kVisitedRight && row > 1 &&
                       !(skip_single_pixel_holes &&
                         mark_single_pixel_hole(pixels + column, stride)) &&
                       this->trace_one<approximation>(row, column - 1, false)) {
                accept(this->trace_);
            }
        }
    }
#if (defined(__aarch64__) && defined(__AARCH64EL__)) || CV_SSE2
    template <cv::ContourApproximationModes approximation, bool skip_single_pixel_holes,
              class Consumer>
    void trace_packed_rows(bool skip_isolated, std::ptrdiff_t stride, Consumer& accept) {
#if CV_SSE2
#if !CV_SSE2
        const GrayComparisonBits pack;
        const auto state_bit = vdupq_n_u8(64);
#endif
        const int width = this->padded_.cols;
        for (int row = 1; row < this->padded_.rows - 1; ++row) {
            auto* pixels = this->padded_.template ptr<std::uint8_t>(row);
            std::uint64_t carry = 0;
            // Tracing marks foreground bytes without changing their occupancy.
            // The transition positions stay valid while each trace updates its visited state.
            const auto visit = [&](int x, std::uint64_t occupancy) {
                std::uint64_t transitions = occupancy ^ ((occupancy << 1) | carry);
                carry = occupancy >> 63;
                this->visit_word<approximation, skip_single_pixel_holes>(
                        row, x, pixels, occupancy, transitions, skip_isolated, stride, accept);
            };
            int x = 0;
            for (; x + 64 <= width; x += 64) {
                const auto* current = pixels + x;
#if CV_SSE2
                const auto mask = [](const std::uint8_t* p) {
                    return static_cast<std::uint64_t>(
                            cv::v_signmask(cv::v_ne(cv::v_load(p), cv::v_setzero_u8())));
                };
                visit(x, mask(current) | (mask(current + 16) << 16U) | (mask(current + 32) << 32U) |
                                 (mask(current + 48) << 48U));
#else
                visit(x, pack.pack(vtstq_u8(vld1q_u8(current), state_bit),
                                   vtstq_u8(vld1q_u8(current + 16), state_bit),
                                   vtstq_u8(vld1q_u8(current + 32), state_bit),
                                   vtstq_u8(vld1q_u8(current + 48), state_bit)));
#endif
            }
            if (x < width) {
                std::uint64_t occupancy = 0;
                for (int i = 0; i < width - x; ++i)
                    occupancy |= std::uint64_t{pixels[x + i] != 0U} << i;
                visit(x, occupancy);
            }
        }
#else
        const GrayComparisonBits pack;
        const auto zero = vdupq_n_u8(0);
        const auto white = vdupq_n_u8(kForeground);
        const auto visited_right = vdupq_n_u8(kVisitedRight);
        const int width = this->padded_.cols;
        for (int row = 1; row < this->padded_.rows - 1; ++row) {
            auto* pixels = this->padded_.template ptr<std::uint8_t>(row);
            // Visitation changes 255 to 200 or 100, and 200 to 100.
            // Eligibility can only disappear after this word is loaded.
            const auto visit = [&](int x, std::uint64_t starts) {
                while (starts != 0) {
                    const int column = x + __builtin_ctzll(starts);
                    starts &= starts - 1;
                    if (pixels[column] != 0U) {
                        if (pixels[column] != kForeground)
                            continue;
                        if (skip_isolated && isolated(pixels + column, stride))
                            pixels[column] = kVisitedRight;
                        else if (this->trace_one<approximation>(row, column, true))
                            accept(this->trace_);
                    } else if (pixels[column - 1] > kVisitedRight && row > 1 &&
                               !(skip_single_pixel_holes &&
                                 mark_single_pixel_hole(pixels + column, stride)) &&
                               this->trace_one<approximation>(row, column - 1, false)) {
                        accept(this->trace_);
                    }
                }
            };
            const auto possible = [&](const std::uint8_t* p) {
                const auto current = vld1q_u8(p), left = vld1q_u8(p - 1);
                return vorrq_u8(vandq_u8(vceqq_u8(current, white), vceqq_u8(left, zero)),
                                vandq_u8(vceqq_u8(current, zero), vcgtq_u8(left, visited_right)));
            };
            int x = 1;
            for (; x + 64 <= width; x += 64) {
                const auto* p = pixels + x;
                visit(x,
                      pack.pack(possible(p), possible(p + 16), possible(p + 32), possible(p + 48)));
            }
            // Process the complete 16-lane spans before the scalar tail.
            for (; x + 16 <= width; x += 16) {
                const auto none = vdupq_n_u8(0);
                visit(x, pack.pack(possible(pixels + x), none, none, none));
            }
            std::uint64_t tail = 0;
            for (int i = x; i < width; ++i) {
                const auto current = pixels[i], left = pixels[i - 1];
                const bool eligible = (current == kForeground && left == 0U) ||
                                      (current == 0U && left > kVisitedRight);
                tail |= std::uint64_t{eligible} << (i - x);
            }
            visit(x, tail);
        }
#endif
    }
#endif

    static constexpr std::uint8_t kForeground = 255U;
    static constexpr std::uint8_t kVisitedRight = 100U;
    static constexpr std::uint8_t kVisited = 200U;
    static constexpr std::array<int, 8> kDx = {1, 1, 0, -1, -1, -1, 0, 1};
    static constexpr std::array<int, 8> kDy = {0, -1, -1, -1, 0, 1, 1, 1};

    static int find_transition(const std::uint8_t* row, int width, int column, bool foreground) {
#if defined(__aarch64__) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
        (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        // All nonzero states (foreground and both visited states) have bit 6 set.
        static_assert((kForeground & kVisited & kVisitedRight & 64U) != 0);
        constexpr std::uint64_t kStateBit = 0x4040404040404040ULL;
        constexpr int kWordBytes = sizeof(std::uint64_t);
        for (; column <= width - kWordBytes; column += kWordBytes) {
            std::uint64_t word;
            std::memcpy(&word, row + column, sizeof(word));
            const std::uint64_t match = (foreground ? word : ~word) & kStateBit;
            if (match != 0U)
                return column + __builtin_ctzll(match) / 8;
        }
#elif (CV_SIMD || CV_SIMD_SCALABLE)
        const cv::v_uint8 zero = cv::vx_setzero_u8();
        const int lanes = cv::VTraits<cv::v_uint8>::vlanes();
        for (; column <= width - lanes; column += lanes) {
            const cv::v_uint8 pixels = cv::vx_load(row + column);
            const cv::v_uint8 mask = foreground ? cv::v_ne(pixels, zero) : cv::v_eq(pixels, zero);
            if (cv::v_check_any(mask)) {
                return column + cv::v_scan_forward(mask);
            }
        }
#endif
        for (; column < width && ((row[column] != 0U) != foreground); ++column) {
        }
        return column;
    }
    // The padded image always supplies all eight neighbors of a foreground pixel.
    static bool isolated(const std::uint8_t* p, std::ptrdiff_t stride) {
        const auto* upper = p - stride;
        const auto* lower = p + stride;
        std::uint16_t upper_left, lower_left;
        std::memcpy(&upper_left, upper - 1, sizeof(upper_left));
        std::memcpy(&lower_left, lower - 1, sizeof(lower_left));
        return (upper_left | lower_left | upper[1] | lower[1] | p[-1] | p[1]) == 0U;
    }

    // The left sample is an eligible hole start. For an isolated background
    // pixel, the trace visits west, north, east and south, then closes at west.
    // Preserve the exact marks that the tracer leaves for subsequent outlines.
    static bool mark_single_pixel_hole(std::uint8_t* zero, std::ptrdiff_t stride) {
        auto* north = zero - stride;
        auto* south = zero + stride;
        auto* east = zero + 1;
        if (*north == 0U || *east == 0U || *south == 0U)
            return false;
        zero[-1] = kVisitedRight;
        for (auto* sample : {north, east, south})
            if (*sample == kForeground)
                *sample = kVisited;
        return true;
    }

    // Inspect neighbors in the same cyclic order as the contour follower. Each
    // direction names a fixed address relative to the current pixel.
    static int next_direction(const std::uint8_t* p, std::ptrdiff_t stride, int from) {
        for (int pass = 0; pass < 2; ++pass) {
            switch (from) {
                case 0:
                    if (p[1] != 0U)
                        return 0;
                    [[fallthrough]];
                case 1:
                    if (p[1 - stride] != 0U)
                        return 1;
                    [[fallthrough]];
                case 2:
                    if (p[-stride] != 0U)
                        return 2;
                    [[fallthrough]];
                case 3:
                    if (p[-stride - 1] != 0U)
                        return 3;
                    [[fallthrough]];
                case 4:
                    if (p[-1] != 0U)
                        return 4;
                    [[fallthrough]];
                case 5:
                    if (p[stride - 1] != 0U)
                        return 5;
                    [[fallthrough]];
                case 6:
                    if (p[stride] != 0U)
                        return 6;
                    [[fallthrough]];
                case 7:
                    if (p[stride + 1] != 0U)
                        return 7;
                    break;
            }
            from = 0;
        }
        return -1;
    }

    static bool right_mark(int search, int direction) {
        return search <= 1 || direction + 2 <= search;
    }

    static void mark_pixel(std::uint8_t* pixel, bool right) {
        *pixel = right ? kVisitedRight : std::min(*pixel, kVisited);
    }

    // Preserve the discovery pixel even when it lies on a straight edge. It
    // fixes the order of tied vertices during the closed polygon approximation.
    std::size_t trace_runs(std::uint8_t* current, std::ptrdiff_t stride, cv::Point point,
                           int start_direction) {
        const auto* start = current;
        int direction = start_direction;
        std::size_t perimeter = 0;
        for (;;) {
            const int previous = direction;
            const int search = (previous + 6) & 7;
            const auto first = this->offsets_[search], second = this->offsets_[search + 1];
            const auto forward = this->offsets_[previous];
            const bool straight_mark = right_mark(search, previous);
            int steps = 0;
            for (;;) {
                current += forward;
                ++steps;
                // The current leg continues if the two neighbors preceding
                // its forward neighbor in cyclic search order are empty.
                if (current[first])
                    direction = search;
                else if (current[second])
                    direction = (search + 1) & 7;
                else if (current[forward]) {
                    mark_pixel(current, straight_mark);
                    if (current == start && previous == start_direction)
                        return perimeter + steps;
                    continue;
                } else
                    direction = next_direction(current, stride, (previous + 1) & 7);
                break;
            }
            perimeter += steps;
            mark_pixel(current, right_mark(search, direction));
            if (current == start && direction == start_direction)
                return perimeter;
            point.x += steps * kDx[previous];
            point.y += steps * kDy[previous];
            this->trace_.push_back(point);
        }
    }

    template <cv::ContourApproximationModes approximation>
    bool trace_one(int row, int column, bool external) {
        this->trace_.clear();
        int x = column, y = row;
        auto* current = this->padded_.template ptr<std::uint8_t>(row) + column;
        const auto* start = current;
        const auto stride = static_cast<std::ptrdiff_t>(this->padded_.step[0]);
        // A hole trace starts only when its first neighbor is northeast.
        if (!external && current[1 - stride] == 0U)
            return false;

        int search = external ? 5 : 1;
        int direction = next_direction(current, stride, search);
        this->trace_.emplace_back(x - 1, y - 1);
        if (direction < 0) {
            if constexpr (kAnchoredRuns && approximation == cv::CHAIN_APPROX_SIMPLE)
                this->run_perimeter_ = 1;
            *current = kVisitedRight;
            return true;
        }
        const int start_direction = direction;
        const auto mark = [&] { mark_pixel(current, right_mark(search, direction)); };
        mark();
        if constexpr (kAnchoredRuns && approximation == cv::CHAIN_APPROX_SIMPLE) {
            this->run_perimeter_ =
                    this->trace_runs(current, stride, this->trace_.front(), direction);
            return true;
        }
        for (;;) {
            current += this->offsets_[direction];
            x += kDx[direction];
            y += kDy[direction];
            const int previous = direction;
            search = (previous + 6) & 7;
            // The previous foreground pixel remains a neighbor after marking.
            direction = next_direction(current, stride, search);
            mark();
            if constexpr (approximation == cv::CHAIN_APPROX_NONE)
                this->trace_.emplace_back(x - 1, y - 1);
            if (current == start && direction == start_direction) {
                if constexpr (approximation == cv::CHAIN_APPROX_SIMPLE) {
                    if (previous == direction)
                        this->trace_.erase(this->trace_.begin());
                }
                return true;
            }
            if constexpr (approximation == cv::CHAIN_APPROX_SIMPLE) {
                if (previous != direction)
                    this->trace_.emplace_back(x - 1, y - 1);
            }
        }
    }

    std::uint64_t prepared_generation_ = 0;
    bool prepared_writable_ = false;
    bool prepared_ready_ = false;
    std::size_t run_perimeter_ = 0;
    cv::Mat padded_;
    std::array<std::ptrdiff_t, 16> offsets_{};
    std::vector<cv::Point> trace_;
};

using ContourScanner = BasicContourScanner<false>;

}  // namespace aruco3cuda::cpu::detail
