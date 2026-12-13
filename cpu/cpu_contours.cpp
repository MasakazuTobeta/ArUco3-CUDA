// SPDX-License-Identifier: Apache-2.0
// Tracing and vectorized scan adapted from OpenCV contours_truco.cpp at
// 0654a42e19215ef25b1d367d822f3c630447e7c7, under Apache-2.0; see NOTICE.
// This version uses one sequential scan per independent threshold window,
// reusable storage, and quadrilateral filtering before output materialization.
#include "cpu_contours.hpp"
#include "square_tag_contour.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace aruco3cuda::cpu::detail {
namespace {

#if defined(__aarch64__) && defined(__ARM_NEON)
constexpr auto kPathMode = cv::CHAIN_APPROX_SIMPLE;
#else
constexpr auto kPathMode = cv::CHAIN_APPROX_NONE;
#endif

// Short runs benefit from visiting transitions in bit order; the byte scanner
// skips long quiet stretches cheaply. Sample the current mask to choose between
// equivalent scans without keeping any state from another frame.
bool has_short_runs(const cv::Mat& binary, double fraction) {
    if (fraction == 0.0 || binary.cols < 64)
        return false;
    int changes = 0;
    int samples = 0;
    for (int y = binary.rows / 8; y < binary.rows; y += std::max(1, binary.rows / 4)) {
        const auto* row = binary.ptr<std::uint8_t>(y);
        for (int x = 1; x < binary.cols; x += 11) {
            changes += (row[x] != 0U) != (row[x - 1] != 0U);
            ++samples;
        }
    }
    return changes >= fraction * samples;
}

// The unit-step perimeter bounds every coordinate difference in the approximation.
constexpr int maximum_fast_chain = 2048;
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__AVX2__)
bool use_bounded_approximation(std::size_t vertices, std::size_t length) {
    return vertices >= 4 && length <= static_cast<std::size_t>(maximum_fast_chain);
}
#else
constexpr bool use_bounded_approximation(std::size_t, std::size_t) {
    return false;
}
#endif

}  // namespace

void ContourWorkspace::append_quad(std::vector<cv::Point>& trace, const DetectorConfig& config,
                                   int longest, std::size_t minimum, std::size_t maximum,
                                   std::vector<std::vector<cv::Point2f>>& candidates,
                                   std::vector<std::vector<cv::Point>>& contours) {
    std::size_t length;
    if constexpr (kPathMode == cv::CHAIN_APPROX_SIMPLE) {
        length = this->scanner_.run_perimeter();
    } else {
        if (trace.size() > 1U && trace.back() == trace.front())
            trace.pop_back();
        length = trace.size();
    }
    if (length < minimum || length > maximum) {
        return;
    }
    if (!square_tag::fit_aruco_quad<maximum_fast_chain>(
                trace, length, config, longest, use_bounded_approximation(trace.size(), length),
                this->approximation_))
        return;
    candidates.emplace_back(this->approximation_.begin(), this->approximation_.end());
    if constexpr (kPathMode == cv::CHAIN_APPROX_SIMPLE)
        square_tag::expand_contour_runs(trace, length, contours.emplace_back());
    else
        contours.push_back(trace);
}

namespace {
void validate_contour_image(const cv::Mat& binary) {
    CV_Assert(!binary.empty() && binary.dims == 2 && binary.type() == CV_8UC1 &&
              binary.cols <= 65536 && binary.rows <= 65536 &&
              binary.total() <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
}
template <bool packed, bool skip_holes, int minimum_columns, class Consumer>
void dispatch_scan(BasicContourScanner<true>& scanner, const cv::Mat& binary,
                   const PreparedMaskToken* token, bool skip_isolated, Consumer& accept) {
    if (token)
        scanner.for_each_prepared<kPathMode, packed, skip_holes, minimum_columns>(
                binary, *token, skip_isolated, accept);
    else
        scanner.for_each<kPathMode, packed, skip_holes, minimum_columns>(binary, skip_isolated,
                                                                         accept);
}
template <class Consumer>
void scan_paths(BasicContourScanner<true>& scanner, const cv::Mat& binary,
                const PreparedMaskToken* token, std::size_t minimum, double fraction,
                Consumer& accept) {
    if (minimum > 4U && has_short_runs(binary, fraction))
        dispatch_scan<true, true, 0>(scanner, binary, token, true, accept);
    else
        dispatch_scan<false, false, 640>(scanner, binary, token, minimum > 1U, accept);
}
class PreparedScanExit {
public:
    explicit PreparedScanExit(BasicContourScanner<true>& scanner) : scanner_(scanner) {}
    ~PreparedScanExit() { this->scanner_.invalidate_prepared(); }

private:
    BasicContourScanner<true>& scanner_;
};
}  // namespace

void ContourWorkspace::append(const cv::Mat& binary, const DetectorConfig& config,
                              std::vector<std::vector<cv::Point2f>>& candidates,
                              std::vector<std::vector<cv::Point>>& contours,
                              double packed_transition_fraction) {
    this->scanner_.invalidate_prepared();
    this->append_impl(binary, nullptr, config, candidates, contours, packed_transition_fraction);
}
void ContourWorkspace::append_prepared(const cv::Mat& binary, const PreparedMaskToken& token,
                                       const DetectorConfig& config,
                                       std::vector<std::vector<cv::Point2f>>& candidates,
                                       std::vector<std::vector<cv::Point>>& contours,
                                       double packed_transition_fraction) {
    PreparedScanExit cleanup(this->scanner_);
    this->scanner_.require_prepared(binary, token);
    this->append_impl(binary, &token, config, candidates, contours, packed_transition_fraction);
}
void ContourWorkspace::append_impl(const cv::Mat& binary, const PreparedMaskToken* token,
                                   const DetectorConfig& config,
                                   std::vector<std::vector<cv::Point2f>>& candidates,
                                   std::vector<std::vector<cv::Point>>& contours,
                                   double packed_transition_fraction) {
    validate_contour_image(binary);
    const int longest = std::max(binary.cols, binary.rows);
    const auto limits = square_tag::marker_perimeter_limits(config, longest);
    const std::size_t start_candidates = candidates.size();
    const std::size_t start_contours = contours.size();
    const auto accept = [&](std::vector<cv::Point>& trace) {
        this->append_quad(trace, config, longest, limits.first, limits.second, candidates,
                          contours);
    };
    scan_paths(this->scanner_, binary, token, limits.first, packed_transition_fraction, accept);
    std::reverse(candidates.begin() + static_cast<std::ptrdiff_t>(start_candidates),
                 candidates.end());
    std::reverse(contours.begin() + static_cast<std::ptrdiff_t>(start_contours), contours.end());
}

}  // namespace aruco3cuda::cpu::detail
