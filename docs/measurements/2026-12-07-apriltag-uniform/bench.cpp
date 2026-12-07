// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"

using namespace aruco3cuda::apriltag_small_cpu;

void bench(const cv::Mat& image, int index, const Config& config) {
    for (int iteration = 0; iteration < 20; ++iteration) {
        Detector detector(config);
        const auto begin = std::chrono::steady_clock::now();
        const auto tags = detector.detect(image);
        const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                        .count();
        std::cout << "ms " << index << ' ' << iteration << ' ' << ms << ' ' << tags.size() << '\n';
        for (const auto& tag : tags) {
            std::cout << "tag " << index << ' ' << iteration << ' ' << tag.id_;
            for (const auto point : tag.corners_px_)
                std::cout << ' ' << point.x << ' ' << point.y;
            std::cout << '\n';
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 2;
    cv::setNumThreads(1);
    std::cout << std::setprecision(17);
    Config config;
    config.trim_uniform_surround_ = std::string(argv[1]) == "trim";
    std::vector<cv::Mat> images;
    for (int i = 2; i < argc; ++i) {
        images.push_back(cv::imread(argv[i], cv::IMREAD_GRAYSCALE));
        if (images.back().empty())
            return 2;
    }
    for (std::size_t i = 0; i < images.size(); ++i)
        bench(images[i], static_cast<int>(i), config);
}
