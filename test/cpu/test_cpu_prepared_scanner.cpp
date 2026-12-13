// SPDX-License-Identifier: Apache-2.0
#include <sys/mman.h>
#include <unistd.h>
#include <opencv2/imgproc.hpp>
#include "cpu_contour_scan.hpp"
#include "cpu_contours.hpp"
#include "cpu_prepared_test_support.hpp"
using Scanner = aruco3cuda::cpu::detail::BasicContourScanner<true>;
using GenericScanner = Scanner;
namespace prepared_test = aruco3cuda::cpu::prepared_test;
using Write = aruco3cuda::cpu::detail::PreparedMaskWrite;
namespace {
template <bool packed, class Type>
prepared_test::Paths generic(Type& scanner, const cv::Mat& binary) {
    prepared_test::Paths result;
    const auto accept = [&](std::vector<cv::Point>& points) {
        result.points_.push_back(points);
        result.perimeters_.push_back(scanner.run_perimeter());
    };
    scanner.template for_each<cv::CHAIN_APPROX_SIMPLE, packed, packed, 0>(binary, true, accept);
    return result;
}
template <bool packed>
prepared_test::Paths prepared(Scanner& scanner, const Write& write) {
    prepared_test::Paths result;
    const auto accept = [&](std::vector<cv::Point>& points) {
        result.points_.push_back(points);
        result.perimeters_.push_back(scanner.run_perimeter());
    };
    scanner.for_each_prepared<cv::CHAIN_APPROX_SIMPLE, packed, packed, 0>(
            write.pixels_, write.token_, true, accept);
    return result;
}
Write publish(Scanner& scanner, const cv::Mat& source) {
    Write write = scanner.prepare_mask(source.size());
    cv::threshold(source, write.pixels_, 0, 255, cv::THRESH_BINARY);
    prepared_test::zero_guard(write.pixels_);
    scanner.publish_mask(write.pixels_, write.token_);
    return write;
}
void compare_one(const cv::Mat& source) {
    const cv::Mat before = source.clone();
    GenericScanner control;
    Scanner scanner;
    const auto expected = generic<false>(control, source);
    prepared_test::same_paths(expected, generic<false>(scanner, source),
                              "generic normalized control");
    const Write write = publish(scanner, source);
    prepared_test::same_paths(expected, prepared<false>(scanner, write),
                              "prepared normalized control");
    prepared_test::zero_guard(write.pixels_);
    const auto expected_packed = generic<true>(control, source);
    prepared_test::same_paths(expected_packed, generic<true>(scanner, source),
                              "generic packed control");
    const Write packed_write = publish(scanner, source);
    prepared_test::same_paths(expected_packed, prepared<true>(scanner, packed_write),
                              "prepared packed control");
    prepared_test::zero_guard(packed_write.pixels_);
    prepared_test::same_image(source, before, "borrowed nonzero source unchanged");
}
void token_tests() {
    Scanner scanner, foreign;
    cv::Mat source(41, 65, CV_8UC1, cv::Scalar(255));
    Write write = publish(scanner, source);
    prepared_test::expect_cv_error([&] { prepared<false>(foreign, write); },
                                   "foreign scanner rejected");
    prepared<false>(scanner, write);
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); }, "one-shot consumed");
    write = scanner.prepare_mask(source.size());
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "unpublished center rejected");
    prepared_test::expect_cv_error([&] { scanner.publish_mask(write.pixels_, write.token_); },
                                   "unpublished error invalidates token");
    write = publish(scanner, source);
    generic<false>(scanner, source);
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "generic scan invalidates readiness");
}
void invalidation_tests() {
    Scanner scanner;
    cv::Mat source(41, 65, CV_8UC1, cv::Scalar(255));
    Write write = publish(scanner, source);
    prepared_test::expect_cv_error([&] { scanner.publish_mask(write.pixels_, write.token_); },
                                   "double publication rejected");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "publication error invalidates readiness");
    write = publish(scanner, source);
    const Write newer = scanner.prepare_mask({67, 43});
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "size switch invalidates old token");
    prepared_test::expect_cv_error([&] { scanner.publish_mask(newer.pixels_, newer.token_); },
                                   "failed old scan invalidates newer token");
    write = publish(scanner, source);
    const cv::Mat clone = write.pixels_.clone();
    prepared_test::expect_cv_error([&] { scanner.publish_mask(clone, write.token_); },
                                   "foreign header rejected");
    write = publish(scanner, source);
    prepared<true>(scanner, write);
    prepared_test::zero_guard(write.pixels_);
}
std::vector<std::uint64_t> pack(const cv::Mat& source) {
    const int words = (source.cols + 63) / 64;
    std::vector<std::uint64_t> result(std::size_t(words) * source.rows, 0);
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x)
            if (source.at<std::uint8_t>(y, x))
                result[std::size_t(y) * words + x / 64] |= std::uint64_t{1} << (x % 64);
    return result;
}
template <class Type>
prepared_test::Paths packed_input(Type& scanner, const cv::Mat& source, int rows) {
    prepared_test::Paths result;
    const auto words = pack(source);
    const auto accept = [&](std::vector<cv::Point>& points) {
        result.points_.push_back(points);
        result.perimeters_.push_back(scanner.run_perimeter());
    };
    scanner.template for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(source.size(), words, accept,
                                                                    rows);
    return result;
}
void packed_input_tests() {
    const cv::Mat source = prepared_test::random_roi({129, 73}, 1901);
    GenericScanner control;
    Scanner scanner;
    for (const int rows : {0, 1, 37, 73}) {
        const Write write = publish(scanner, source);
        prepared_test::same_paths(packed_input(control, source, rows),
                                  packed_input(scanner, source, rows),
                                  "packed input normalized control");
        prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                       "packed input invalidates producer token");
    }
}
void alias_tests() {
    Scanner scanner;
    const cv::Mat source = prepared_test::random_roi({97, 53}, 918);
    Write write = publish(scanner, source);
    const cv::Mat before = write.pixels_.clone();
    GenericScanner control;
    const auto expected = generic<false>(control, write.pixels_);
    prepared_test::same_paths(expected, generic<false>(scanner, write.pixels_),
                              "generic borrowed center normalized control");
    prepared_test::same_image(write.pixels_, before, "generic borrowed center preserved");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "detached alias token rejected");
    Write moved = publish(scanner, source);
    Scanner destination = std::move(scanner);
    prepared_test::expect_cv_error([&] { prepared<false>(destination, moved); },
                                   "move invalidates owner identity");
    Write fresh = publish(destination, source);
    prepared<false>(destination, fresh);
}
std::size_t full_perimeter(const std::vector<cv::Point>& points) {
    return points.size() - (points.size() > 1 && points.front() == points.back());
}
template <bool packed, class Type>
prepared_test::Paths full_points(Type& scanner, const cv::Mat& source) {
    prepared_test::Paths result;
    const auto accept = [&](std::vector<cv::Point>& points) {
        result.points_.push_back(points);
        result.perimeters_.push_back(full_perimeter(points));
    };
    scanner.template for_each<cv::CHAIN_APPROX_NONE, packed, packed, 0>(source, true, accept);
    return result;
}
template <bool packed>
prepared_test::Paths prepared_full(Scanner& scanner, const Write& write) {
    prepared_test::Paths result;
    const auto accept = [&](std::vector<cv::Point>& points) {
        result.points_.push_back(points);
        result.perimeters_.push_back(full_perimeter(points));
    };
    scanner.for_each_prepared<cv::CHAIN_APPROX_NONE, packed, packed, 0>(write.pixels_, write.token_,
                                                                        true, accept);
    return result;
}
void full_path_tests(const cv::Mat& source) {
    GenericScanner control;
    Scanner scanner;
    const auto byte = full_points<false>(control, source);
    prepared_test::same_paths(byte, full_points<false>(scanner, source),
                              "full point normalized control");
    Write write = publish(scanner, source);
    prepared_test::same_paths(byte, prepared_full<false>(scanner, write),
                              "prepared full point normalized control");
    const auto bits = full_points<true>(control, source);
    prepared_test::same_paths(bits, full_points<true>(scanner, source),
                              "full point packed control");
    write = publish(scanner, source);
    prepared_test::same_paths(bits, prepared_full<true>(scanner, write),
                              "prepared full point packed control");
}
void pattern_tests() {
    cv::Mat mask = prepared_test::random_roi({129, 95}, 12345);
    cv::threshold(mask, mask, 127, 173, cv::THRESH_BINARY);
    compare_one(mask);
    full_path_tests(mask);
    compare_one(cv::Mat(65, 97, CV_8UC1, cv::Scalar(0)));
    compare_one(cv::Mat(65, 97, CV_8UC1, cv::Scalar(1)));
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            mask.at<std::uint8_t>(y, x) = ((x + y) % 2) ? 200 : 0;
    compare_one(mask);
    full_path_tests(mask);
}
void capability_tests() {
    Scanner scanner, other;
    const cv::Mat source = prepared_test::random_roi({97, 61}, 822);
    Write own = publish(scanner, source);
    Write foreign = publish(other, source);
    Write swapped = own;
    swapped.token_ = foreign.token_;
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, swapped); },
                                   "ready scanner rejects foreign owner token");
    prepared<false>(other, foreign);
    own = publish(scanner, source);
    Write fresh = publish(scanner, source);
    prepared_test::check(own.pixels_.data == fresh.pixels_.data,
                         "stale-generation test retains identical owner/header");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, own); },
                                   "generation rejects stale token despite identical header");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, fresh); },
                                   "failed consume invalidates current token too");
    own = publish(scanner, source);
    Write cloned = own;
    cloned.pixels_ = own.pixels_.clone();
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, cloned); },
                                   "ready token rejects foreign pixel header");
    Write pending = scanner.prepare_mask(source.size());
    source.copyTo(pending.pixels_);
    const cv::Mat clone = pending.pixels_.clone();
    prepared_test::expect_cv_error([&] { scanner.publish_mask(clone, pending.token_); },
                                   "writable token rejects foreign publication header");
    prepared_test::expect_cv_error([&] { scanner.publish_mask(pending.pixels_, pending.token_); },
                                   "failed publication invalidates generation");
    own = publish(scanner, source);
    prepared<true>(scanner, own);
}
void invalid_entry_tests() {
    Scanner scanner;
    const cv::Mat source = prepared_test::random_roi({31, 23}, 1900);
    Write write = publish(scanner, source);
    prepared_test::expect_cv_error([&] { generic<false>(scanner, cv::Mat(9, 11, CV_16UC1)); },
                                   "generic invalid type rejected");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "generic validation failure invalidates readiness");
    write = publish(scanner, source);
    const std::vector<std::uint64_t> invalid;
    const auto accept = [](std::vector<cv::Point>&) {};
    prepared_test::expect_cv_error(
            [&] {
                scanner.for_each_packed<cv::CHAIN_APPROX_SIMPLE, true>(source.size(), invalid,
                                                                       accept);
            },
            "packed invalid input rejected");
    prepared_test::expect_cv_error([&] { prepared<false>(scanner, write); },
                                   "packed validation failure invalidates readiness");
    prepared_test::expect_cv_error([&] { scanner.prepare_mask({0, 17}); },
                                   "invalid prepare size rejected");
    write = publish(scanner, source);
    prepared<false>(scanner, write);
}
class NoReadStorage {
public:
    explicit NoReadStorage(std::size_t bytes) {
        const long page = sysconf(_SC_PAGESIZE);
        prepared_test::check(page > 0, "page size available");
        this->bytes_ = (bytes + std::size_t(page) - 1) / std::size_t(page) * std::size_t(page);
        this->data_ = mmap(nullptr, this->bytes_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        prepared_test::check(this->data_ != MAP_FAILED, "private PROT_NONE fixture allocated");
    }
    ~NoReadStorage() {
        if (this->data_ != MAP_FAILED)
            munmap(this->data_, this->bytes_);
    }
    void* data() const { return this->data_; }

private:
    void* data_ = MAP_FAILED;
    std::size_t bytes_ = 0;
};
void metadata_before_read() {
    aruco3cuda::cpu::detail::ContourWorkspace workspace;
    const cv::Size size{257, 65};
    auto write = workspace.prepare_mask(size);
    write.pixels_.setTo(255);
    workspace.publish_mask(write.pixels_, write.token_);
    NoReadStorage storage(std::size_t(size.width) * size.height);
    cv::Mat foreign(size, CV_8UC1, storage.data());
    std::vector<std::vector<cv::Point2f>> quads;
    std::vector<std::vector<cv::Point>> contours;
    const auto config = aruco3cuda::DetectorConfig::opencv_defaults();
    prepared_test::expect_cv_error(
            [&] { workspace.append_prepared(foreign, write.token_, config, quads, contours); },
            "foreign protected mask rejected before run-density sampling");
    prepared_test::expect_cv_error(
            [&] {
                workspace.append_prepared(write.pixels_, write.token_, config, quads, contours);
            },
            "metadata failure invalidates ready capability");
    write = workspace.prepare_mask(size);
    write.pixels_.setTo(255);
    workspace.publish_mask(write.pixels_, write.token_);
    workspace.append_prepared(write.pixels_, write.token_, config, quads, contours);
    prepared_test::zero_guard(write.pixels_);
}
}  // namespace
std::vector<std::vector<cv::Point>> opencv_full_paths(const cv::Mat& source) {
    cv::Mat isolated;
    cv::threshold(source, isolated, 0, 255, cv::THRESH_BINARY);
    std::vector<std::vector<cv::Point>> paths;
    cv::findContours(isolated, paths, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    paths.erase(std::remove_if(paths.begin(), paths.end(),
                               [](const auto& path) { return path.size() == 1; }),
                paths.end());
    std::reverse(paths.begin(), paths.end());
    for (auto& path : paths)
        path.push_back(path.front());
    return paths;
}
void independent_paths() {
    Scanner scanner;
    for (const cv::Size size : {cv::Size(7, 3), cv::Size(65, 35), cv::Size(129, 95)}) {
        const cv::Mat source = prepared_test::random_roi(size, 1907);
        const auto expected = opencv_full_paths(source);
        const auto actual = full_points<false>(scanner, source);
        prepared_test::check(expected == actual.points_, "full path order matches isolated OpenCV");
    }
}
void boundary_sizes() {
    for (const cv::Size size : std::vector<cv::Size>{{1, 1},
                                                     {2, 2},
                                                     {7, 3},
                                                     {15, 9},
                                                     {16, 16},
                                                     {63, 31},
                                                     {64, 33},
                                                     {65, 35},
                                                     {127, 93},
                                                     {640, 240},
                                                     {641, 241}})
        compare_one(prepared_test::random_roi(size, 101 + size.width));
}

namespace {
using aruco3cuda::cpu::prepared_test::PreparedMaskTest;
TEST_F(PreparedMaskTest, boundary_sizes) {
    boundary_sizes();
}
TEST_F(PreparedMaskTest, token_tests) {
    token_tests();
}
TEST_F(PreparedMaskTest, invalidation_tests) {
    invalidation_tests();
}
TEST_F(PreparedMaskTest, packed_input_tests) {
    packed_input_tests();
}
TEST_F(PreparedMaskTest, alias_tests) {
    alias_tests();
}
TEST_F(PreparedMaskTest, pattern_tests) {
    pattern_tests();
}
TEST_F(PreparedMaskTest, capability_tests) {
    capability_tests();
}
TEST_F(PreparedMaskTest, invalid_entry_tests) {
    invalid_entry_tests();
}
TEST_F(PreparedMaskTest, metadata_before_read) {
    metadata_before_read();
}
TEST_F(PreparedMaskTest, independent_paths) {
    independent_paths();
}
}  // namespace
