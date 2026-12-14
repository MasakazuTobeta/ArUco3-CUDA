// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <charconv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include "aruco3cuda/apriltag/gpu/detector.hpp"
#include "aruco3cuda/apriltag_dictionary.hpp"
#include "pgm.hpp"

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

int parse_integer(std::string_view option, int& index, int argc, char** argv) {
    if (++index == argc)
        throw std::invalid_argument("expected a number after " + std::string(option));
    const char* start = argv[index++];
    const char* end = start + std::strlen(start);
    int value = 0;
    const auto parsed = std::from_chars(start, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid number after " + std::string(option));
    return value;
}

double parse_fraction(std::string_view option, int& index, int argc, char** argv) {
    if (++index == argc)
        throw std::invalid_argument("expected a number after " + std::string(option));
    std::istringstream input(argv[index++]);
    input.imbue(std::locale::classic());
    double value = 0;
    if (!(input >> std::noskipws >> value) || !input.eof())
        throw std::invalid_argument("invalid number after " + std::string(option));
    return value;
}

std::string_view path_name(aruco3cuda::apriltag_gpu::SearchPath path) {
    using aruco3cuda::apriltag_gpu::SearchPath;
    switch (path) {
        case SearchPath::kFull:
            return "full";
        case SearchPath::kStationary:
            return "stationary";
        case SearchPath::kChangedRegion:
            return "region";
        case SearchPath::kMotionRegion:
            return "motion_region";
    }
    return {};
}

struct DeviceFrame {
    std::uint8_t* data_ = nullptr;
    std::size_t pitch_ = 0;
    DeviceFrame(int width, int height) {
        check(cudaMallocPitch(reinterpret_cast<void**>(&this->data_), &this->pitch_, width,
                              height));
    }
    ~DeviceFrame() { cudaFree(this->data_); }
};
}  // namespace
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr
                << "usage: aruco3cuda_apriltag_gpu_detect DICT_APRILTAG_36h11 [--decimate N] "
                   "[--shared-square-payload] [--supplemental-candidates] [--video-reacquisition] "
                   "[--video-full-search-interval N] [--video-max-pixel-delta N] "
                   "[--video-region-max-area-fraction F] [--video-region-padding N] "
                   "[--video-motion-search-radius N] "
                   "[--trace-search] "
                   "frame.pgm [frame.pgm ...]\n";
        return 2;
    }
    try {
        const auto* family = aruco3cuda::find_apriltag_dictionary(argv[1]);
        if (!family)
            throw std::invalid_argument("unknown AprilTag family");
        int width = 0, height = 0;
        std::unique_ptr<DeviceFrame> frame;
        std::unique_ptr<aruco3cuda::apriltag_gpu::Detector> detector;
        int first_image = 2;
        bool trace_search = false;
        aruco3cuda::apriltag_gpu::Config cfg;
        while (first_image < argc) {
            const std::string_view option(argv[first_image]);
            if (option == "--shared-square-payload") {
                cfg.shared_square_payload_ = true;
                ++first_image;
            } else if (option == "--supplemental-candidates") {
                cfg.supplemental_candidates_ = true;
                ++first_image;
            } else if (option == "--video-reacquisition") {
                cfg.video_reacquisition_ = true;
                ++first_image;
            } else if (option == "--decimate") {
                cfg.decimate_ = parse_integer(option, first_image, argc, argv);
            } else if (option == "--video-full-search-interval") {
                cfg.video_full_search_interval_ = parse_integer(option, first_image, argc, argv);
            } else if (option == "--video-max-pixel-delta") {
                cfg.video_max_pixel_delta_ = parse_integer(option, first_image, argc, argv);
            } else if (option == "--video-region-max-area-fraction") {
                cfg.video_region_max_area_fraction_ =
                        parse_fraction(option, first_image, argc, argv);
            } else if (option == "--video-region-padding") {
                cfg.video_region_padding_px_ = parse_integer(option, first_image, argc, argv);
            } else if (option == "--video-motion-search-radius") {
                cfg.video_motion_search_radius_px_ = parse_integer(option, first_image, argc, argv);
            } else if (option == "--trace-search") {
                trace_search = true;
                ++first_image;
            } else {
                break;
            }
        }
        if (first_image == argc)
            throw std::invalid_argument("expected an image");
        for (int i = first_image; i < argc; ++i) {
            aruco3cuda_examples::GrayImage image;
            std::string error;
            if (!aruco3cuda_examples::read_pgm(argv[i], &image, &error))
                throw std::runtime_error(error);
            if (width != image.width_px_ || height != image.height_px_) {
                width = image.width_px_;
                height = image.height_px_;
                // Layout changes discard the old image and workspace before allocating either.
                detector.reset();
                frame.reset();
                frame = std::make_unique<DeviceFrame>(width, height);
                detector = std::make_unique<aruco3cuda::apriltag_gpu::Detector>(*family, width,
                                                                                height, cfg);
            }
            check(cudaMemcpy2D(frame->data_, frame->pitch_, image.pixels_.data(), width, width,
                               height, cudaMemcpyHostToDevice));
            aruco3cuda::apriltag_gpu::SearchPath search_path;
            const auto tags = detector->detect(frame->data_, frame->pitch_, nullptr,
                                               trace_search ? &search_path : nullptr);
            const std::string_view path(argv[i]);
            std::cout << "image,";
            if (path.find_first_of(",\"\r\n") == std::string_view::npos)
                std::cout << path;
            else
                std::cout << std::quoted(path, '"', '"');
            std::cout << '\n';
            if (trace_search)
                std::cout << "search_path," << path_name(search_path) << '\n';
            for (const auto& tag : tags) {
                std::cout << "gpu_detection," << tag.id_;
                for (float value : tag.corners_)
                    std::cout << ',' << std::setprecision(9) << value;
                std::cout << '\n';
            }
        }
        if (!std::cout.flush())
            throw std::runtime_error("failed to write AprilTag detection output");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
