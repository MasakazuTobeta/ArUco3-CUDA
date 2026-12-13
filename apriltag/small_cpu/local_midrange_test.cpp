// SPDX-License-Identifier: Apache-2.0
#include "coarse_mask.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <stdexcept>

namespace {
using aruco3cuda::apriltag_small_cpu::ComponentConfig;
using aruco3cuda::apriltag_small_cpu::detail::CoarseMask;

class RoundingGuard {
public:
    RoundingGuard() : previous_(std::fegetround()) {}
    ~RoundingGuard() { std::fesetround(this->previous_); }

private:
    int previous_;
};

cv::Mat sampled_oracle(const cv::Mat& gray, int stride) {
    cv::Mat sampled((gray.rows + stride - 1) / stride, (gray.cols + stride - 1) / stride, CV_8U);
    const int center = (stride - 1) / 2;
    for (int y = 0; y < sampled.rows; ++y) {
        const auto* input = gray.ptr<std::uint8_t>(std::min(gray.rows - 1, y * stride + center));
        auto* output = sampled.ptr<std::uint8_t>(y);
        for (int x = 0; x < sampled.cols; ++x)
            output[x] = input[std::min(gray.cols - 1, x * stride + center)];
    }
    return sampled;
}

cv::Mat threshold_oracle(const cv::Mat& gray, const ComponentConfig& config) {
    const cv::Mat sampled = sampled_oracle(gray, config.sample_stride_px_);
    const int side = config.local_midrange_side_samples_;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {side, side});
    cv::Mat low, high, binary;
    cv::erode(sampled, low, kernel);
    cv::dilate(sampled, high, kernel);
    cv::addWeighted(low, 0.5, high, 0.5, -config.local_midrange_offset_, low);
    cv::compare(sampled, low, binary, cv::CMP_LT);
    return binary;
}

void check_mask(CoarseMask& workspace, const cv::Mat& gray, const ComponentConfig& config) {
    const cv::Mat expected = threshold_oracle(gray, config);
    const cv::Mat actual = workspace.build_components(gray, config);
    if (actual.size() != expected.size() || cv::countNonZero(actual != expected) != 0)
        throw std::runtime_error("Fused local-midrange mask differs from OpenCV oracle");
}

void check_dimensions_and_rounding() {
    constexpr std::array<int, 20> kWidths{1,  2,  3,  5,  7,  15, 16, 17, 31, 32,
                                          33, 34, 47, 48, 49, 63, 64, 65, 67, 131};
    CoarseMask workspace;
    cv::RNG random(0x634232U);
    ComponentConfig config;
    config.local_midrange_side_samples_ = 3;
    for (int rounding : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(rounding) != 0)
            throw std::runtime_error("Cannot set requested rounding mode");
        for (int stride : {2, 3, 4}) {
            config.sample_stride_px_ = stride;
            for (int width : kWidths) {
                cv::Mat storage(19, width + 11, CV_8U);
                random.fill(storage, cv::RNG::UNIFORM, 0, 256);
                const cv::Mat gray = storage(cv::Rect(3, 2, width, 15));
                for (int offset = 0; offset <= 127; ++offset) {
                    config.local_midrange_offset_ = offset;
                    check_mask(workspace, gray, config);
                }
            }
        }
    }
}

void check_short_images() {
    CoarseMask workspace;
    ComponentConfig config;
    config.local_midrange_side_samples_ = 3;
    cv::RNG random(0x173341U);
    for (int height : {1, 2, 3, 4, 5}) {
        cv::Mat storage(height + 4, 149, CV_8U);
        random.fill(storage, cv::RNG::UNIFORM, 0, 256);
        const cv::Mat gray = storage(cv::Rect(5, 1, 137, height));
        for (int stride : {2, 3, 4}) {
            config.sample_stride_px_ = stride;
            for (int offset : {0, 1, 5, 126, 127}) {
                config.local_midrange_offset_ = offset;
                check_mask(workspace, gray, config);
            }
        }
    }
}

void check_all_extrema() {
    CoarseMask workspace;
    ComponentConfig config;
    config.local_midrange_side_samples_ = 3;
    // Every ordered byte-extrema pair appears in a three-column neighbourhood.
    // A middle byte at the floored threshold distinguishes the tie-rounding cases.
    for (int low = 0; low <= 255; ++low) {
        cv::Mat sampled(3, 3 * (256 - low), CV_8U);
        for (int offset : {0, 1, 5, 126, 127}) {
            for (int high = low; high <= 255; ++high) {
                const int x = 3 * (high - low);
                sampled.col(x).setTo(low);
                sampled.col(x + 1).setTo(std::max(low, (low + high) / 2 - offset));
                sampled.col(x + 2).setTo(high);
            }
            cv::Mat gray;
            cv::resize(sampled, gray, {}, 2, 2, cv::INTER_NEAREST);
            config.local_midrange_offset_ = offset;
            check_mask(workspace, gray, config);
        }
    }
}

void check_fixed_sampled_masks() {
    CoarseMask workspace;
    ComponentConfig config;
    cv::RNG random(0x76328U);
    for (const int stride : {2, 3}) {
        config.sample_stride_px_ = stride;
        for (const int width : {31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 129}) {
            cv::Mat storage(21, width + 7, CV_8U);
            random.fill(storage, cv::RNG::UNIFORM, 0, 256);
            const cv::Mat gray = storage(cv::Rect(3, 2, width, 16));
            const auto samples = sampled_oracle(gray, stride);
            for (const int level : {0, 1, 127, 128, 254, 255}) {
                config.threshold_ = level;
                cv::Mat expected;
                cv::compare(samples, level, expected, cv::CMP_LE);
                if (cv::countNonZero(expected != workspace.build_components(gray, config)))
                    throw std::runtime_error("Fixed sampled mask differs at a pitched boundary");
            }
        }
    }
}

void check_isolated_extrema() {
    const cv::Mat storage(23, 71, CV_8U, cv::Scalar(0));
    const cv::Mat crop = storage(cv::Rect(8, 5, 49, 13));
    cv::RNG random(0x573e2eU);
    random.fill(crop, cv::RNG::UNIFORM, 30, 225);
    const cv::Mat expected_input = storage.clone();
    const cv::Mat isolated = crop.clone();
    for (int side : {3, 12}) {
        const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {side, side});
        const cv::Point anchor(side == 3 ? -1 : 4, side == 3 ? -1 : 4);
        cv::Mat low, high, expected_low, expected_high;
        cv::erode(isolated, expected_low, kernel, anchor);
        cv::dilate(isolated, expected_high, kernel, anchor);
        aruco3cuda::square_tag::local_gray_extrema(crop, kernel, anchor, low, high);
        if (cv::countNonZero(low != expected_low) || cv::countNonZero(high != expected_high))
            throw std::runtime_error("ROI extrema differ from the isolated input");
    }
    if (cv::countNonZero(storage != expected_input))
        throw std::runtime_error("ROI extrema changed the input storage");
}

void check_other_windows() {
    CoarseMask workspace;
    ComponentConfig config;
    cv::Mat gray(27, 139, CV_8U);
    cv::RNG random(0x199411U);
    random.fill(gray, cv::RNG::UNIFORM, 0, 256);
    for (int side : {5, 7, 31}) {
        config.local_midrange_side_samples_ = side;
        check_mask(workspace, gray, config);
    }
}
}  // namespace

int main() {
    RoundingGuard rounding;
    cv::setNumThreads(1);
    check_dimensions_and_rounding();
    std::fesetround(FE_TONEAREST);
    check_short_images();
    check_all_extrema();
    check_other_windows();
    check_isolated_extrema();
    check_fixed_sampled_masks();
}
