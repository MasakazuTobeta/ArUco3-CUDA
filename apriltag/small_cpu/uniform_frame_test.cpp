// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "aruco3cuda/dictionary.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

namespace aruco3cuda::generated {
extern const DictionaryTable kDictApriltag36h11Table;
}

namespace {
using aruco3cuda::apriltag_small_cpu::Config;
using aruco3cuda::apriltag_small_cpu::Detection;
using aruco3cuda::apriltag_small_cpu::Detector;

cv::Mat printed_tag() {
    cv::Mat image(128, 128, CV_8UC1, cv::Scalar(255));
    image(cv::Rect(24, 24, 80, 80)).setTo(0);
    const auto code = aruco3cuda::generated::kDictApriltag36h11Table.codes_[4 * 17];
    for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 6; ++x) {
            if ((code >> (6 * y + x)) & 1U)
                image(cv::Rect(34 + 10 * x, 34 + 10 * y, 10, 10)).setTo(255);
        }
    }
    return image;
}

void require_same(const std::vector<Detection>& actual, const std::vector<Detection>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("Uniform-frame transition changed the detection count");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].id_ != expected[i].id_ ||
            actual[i].corrected_bits_ != expected[i].corrected_bits_ ||
            actual[i].corners_px_ != expected[i].corners_px_)
            throw std::runtime_error("Uniform-frame transition changed a detection");
    }
}

void check_strided_levels(const Config& config) {
    Detector detector(config);
    const std::array<cv::Size, 8> sizes{
            {{1, 1}, {1, 17}, {17, 1}, {2, 2}, {5, 7}, {63, 5}, {65, 7}, {129, 17}}};
    for (const auto size : sizes) {
        cv::Mat parent(size.height + 6, size.width + 9, CV_8UC1);
        cv::Mat roi = parent(cv::Rect(3, 2, size.width, size.height));
        for (int gray = 0; gray <= 255; ++gray) {
            parent.setTo(255 - gray);
            roi.setTo(gray);
            if (!detector.detect(roi).empty())
                throw std::runtime_error("A uniform strided image produced a tag");
        }
    }
}

void check_transitions(const Config& config) {
    Detector detector(config);
    const auto positive = printed_tag();
    const auto expected = detector.detect(positive);
    if (expected.size() != 1 || expected.front().id_ != 17)
        throw std::runtime_error("The transition fixture did not identify tag 17");
    for (int gray : {0, 100, 180, 255}) {
        cv::Mat uniform(37, 65, CV_8UC1, cv::Scalar(gray));
        if (!detector.detect(uniform).empty())
            throw std::runtime_error("A uniform image reused an earlier detection");
        uniform.at<unsigned char>(18, 32) = gray == 255 ? 254 : gray + 1;
        if (!detector.detect(uniform).empty())
            throw std::runtime_error("A one-pixel perturbation produced a tag");
        require_same(detector.detect(positive), expected);
    }
}

void check_configs() {
    for (int threads : {1, 4}) {
        cv::setNumThreads(threads);
        for (int offset : {0, 5, 127}) {
            Config config;
            config.native_local_offset_ = offset;
            check_strided_levels(config);
        }
        Config wide;
        wide.native_local_window_samples_ = 31;
        check_strided_levels(wide);
        Config untrimmed;
        untrimmed.trim_uniform_surround_ = false;
        check_strided_levels(untrimmed);
        check_transitions(Config{});
        check_transitions(untrimmed);
    }
}
}  // namespace

int main() {
    try {
        check_configs();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Uniform frames, isolated ROIs and changing-frame checks passed\n";
}
