// SPDX-License-Identifier: Apache-2.0
// Reproduce the still-image coverage table from the 16 ordered industrial photographs.
#include "aruco3cuda/util/sha256.hpp"
#include "cpu_detector.hpp"
#include "cpu_dictionary_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace {
using Quad = std::array<cv::Point2f, 4>;
constexpr std::array<int, 4> sides{56, 64, 72, 100};
const Quad source{{{59.5F, 59.5F}, {539.5F, 59.5F}, {539.5F, 539.5F}, {59.5F, 539.5F}}};

Quad place(cv::Mat& frame, const cv::Mat& paper, int side, cv::RNG& rng,
           aruco3cuda::util::Sha256& digest) {
    const int cx = rng.uniform(220, 1060), cy = rng.uniform(209, 511);
    const double angle = rng.uniform(0., 6.2831853), tilt = rng.uniform(0., 1.04719755);
    const double sigma = rng.uniform(0.35, 2.);
    cv::Rect box(cx - 208, cy - 208, 416, 416);
    Quad truth, local;
    for (std::size_t k = 0; k < source.size(); ++k) {
        double x = (source[k].x - 299.5) * side / 480;
        const double y = (source[k].y - 299.5) * side / 480;
        const double depth = 1 + x * std::sin(tilt) / 1000;
        x *= std::cos(tilt);
        truth[k] = {static_cast<float>(cx + (x * std::cos(angle) - y * std::sin(angle)) / depth),
                    static_cast<float>(cy + (y * std::cos(angle) + x * std::sin(angle)) / depth)};
        local[k] = truth[k] - cv::Point2f(box.tl());
    }
    auto roi = frame(box);
    cv::warpPerspective(paper, roi, cv::getPerspectiveTransform(source.data(), local.data()),
                        roi.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
    cv::GaussianBlur(roi, roi, {}, sigma);
    const auto pixels = roi.clone();
    digest.update(pixels.data, pixels.total());
    return truth;
}

bool matched(const aruco3cuda::cpu::CpuResult& result, int id, const Quad& truth, int side) {
    for (std::size_t i = 0; i < result.ids_.size(); ++i) {
        const auto& corners = result.corners_.at(i);
        if (result.ids_[i] == id && corners.size() == truth.size() &&
            std::equal(corners.begin(), corners.end(), truth.begin(),
                       [side](auto a, auto b) { return cv::norm(a - b) < side * 0.1; }))
            return true;
    }
    return false;
}

void evaluate(const std::string& name, const std::vector<cv::Mat>& backgrounds) {
    aruco3cuda::cpu::CpuDetector detector;
    aruco3cuda::cpu::CpuOptions options;
    options.sampled_square_stride_px_ = 3;
    std::string error;
    if (detector.initialize(name, {}, &error, options) != aruco3cuda::Status::kOk)
        throw std::runtime_error(error);
    const auto dictionary = aruco3cuda::cpu::detail::resolve_dictionary(name).value();
    cv::RNG rng(7824221);
    aruco3cuda::util::Sha256 digest;
    std::array<int, 4> correct{}, extra{};
    for (int n = 0; n < 512; ++n) {
        const int id = n % dictionary.bytesList.rows;
        cv::Mat paper(600, 600, CV_8UC1, cv::Scalar(255)), marker;
        if (name == aruco3cuda::triorb::kName)
            marker = aruco3cuda::triorb::render(id, 480);
        else
            dictionary.generateImageMarker(id, 480, marker);
        marker.copyTo(paper(cv::Rect(60, 60, 480, 480)));
        for (std::size_t i = 0; i < sides.size(); ++i) {
            auto frame = backgrounds[(n + 3 * i) % backgrounds.size()].clone();
            const auto truth = place(frame, paper, sides[i], rng, digest);
            aruco3cuda::cpu::CpuResult result;
            if (detector.detect(frame, &result, &error) != aruco3cuda::Status::kOk)
                throw std::runtime_error(error);
            const bool hit = matched(result, id, truth, sides[i]);
            correct[i] += hit;
            extra[i] += static_cast<int>(result.ids_.size()) - hit;
        }
    }
    std::cerr << name << " " << digest.finalize() << '\n';
    for (std::size_t i = 0; i < sides.size(); ++i)
        std::cout << name << ',' << sides[i] << ',' << correct[i] << ',' << extra[i] << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 17) {
        std::cerr << "Pass the 16 industrial PNGs in filename order.\n";
        return 1;
    }
    cv::setNumThreads(1);
    std::vector<cv::Mat> backgrounds(16);
    for (int i = 0; i < 16; ++i) {
        const auto image = cv::imread(argv[i + 1], cv::IMREAD_GRAYSCALE);
        if (image.empty())
            return 1;
        cv::resize(image, backgrounds[i], {1280, 720}, 0, 0, cv::INTER_AREA);
    }
    std::cout << "dictionary,side_px,correct,extra\n";
    for (const auto* name : {"DICT_TRIORB_512", "DICT_ARUCO_MIP_36h12", "DICT_APRILTAG_36h11"})
        evaluate(name, backgrounds);
}
