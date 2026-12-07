// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "aruco3cuda/dictionary.hpp"
namespace aruco3cuda::generated {
extern const DictionaryTable kDictApriltag36h11Table;
}
namespace {
using aruco3cuda::apriltag_small_cpu::Config;
using aruco3cuda::apriltag_small_cpu::Detection;
using aruco3cuda::apriltag_small_cpu::Detector;
// A 2.75 px/module oblique print gives the stride-2 contour less than two samples
// per cell. The fixture derives its payload from the repository's pinned codebook.
cv::Mat fixture(int id, int rotation) {
    constexpr int side = 22, angle = 55;
    cv::Mat marker(96, 96, CV_8U, cv::Scalar(130));
    auto code = aruco3cuda::generated::kDictApriltag36h11Table.codes_[4 * id + rotation];
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x) {
            bool white = (code >> (6 * y + x)) & 1;
            if ((x == 2 && y == 4) || (x == 3 && y == 3))
                white = !white;
            marker(cv::Rect((x + 1) * 12, (y + 1) * 12, 12, 12)).setTo(white ? 200 : 130);
        }
    float a = angle * 3.14159265F / 180;
    cv::Point2f u(std::cos(a), std::sin(a)), v(-std::sin(a), std::cos(a));
    cv::Point2f c(70.3F, 69.7F);
    std::vector<cv::Point2f> from{{0, 0}, {96, 0}, {96, 96}, {0, 96}}, to;
    for (auto p : from)
        to.push_back(c + ((p.x / 96 - .5F) * side) * u + ((p.y / 96 - .5F) * side * .7F) * v);
    cv::Mat gray(144, 144, CV_8U);
    cv::warpPerspective(marker, gray, cv::getPerspectiveTransform(from, to), gray.size(),
                        cv::INTER_LINEAR, cv::BORDER_CONSTANT, 200);
    cv::GaussianBlur(gray, gray, {5, 5}, .65);
    return gray;
}
bool has(const std::vector<Detection>& tags, int id) {
    return tags.size() == 1 && tags[0].id_ == id;
}
void check_orientation(const Detection& tag, int rotation) {
    const float angle_rad = 55 * 3.14159265F / 180;
    const cv::Point2f u(std::cos(angle_rad), std::sin(angle_rad));
    const cv::Point2f v(-std::sin(angle_rad), std::cos(angle_rad));
    const std::array<cv::Point2f, 4> square{{{-.5F, -.5F}, {.5F, -.5F}, {.5F, .5F}, {-.5F, .5F}}};
    for (int corner = 0; corner < 4; ++corner) {
        const auto point = square[(corner + 4 - rotation) % 4];
        const auto expected = cv::Point2f(70.3F, 69.7F) + 22 * point.x * u + 15.4F * point.y * v;
        if (cv::norm(tag.corners_px_[corner] - expected) > 1.5)
            throw std::runtime_error("Retry changed canonical orientation or border position");
    }
}

void check_rescue() {
    Config base;
    base.native_edge_retry_radius_samples_ = 0;
    Config enabled;
    enabled.native_edge_retry_radius_samples_ = 2;
    Detector fixed(base), retry(enabled);
    for (int id : {17, 42, 73})
        for (int rotation = 0; rotation < 4; ++rotation) {
            const auto gray = fixture(id, rotation);
            const auto a = fixed.detect(gray), b = retry.detect(gray);
            if (has(a, id) || !has(b, id) || b[0].corrected_bits_ != 2)
                throw std::runtime_error("Under-sampled contour retry regression");
            check_orientation(b[0], rotation);
        }
    Config capped = enabled;
    capped.native_edge_retry_maximum_cell_samples_ = 0;
    if (!Detector(capped).detect(fixture(17, 0)).empty())
        throw std::runtime_error("Zero maximum cell pitch did not disable retry");
}
void check_invalid_config() {
    for (int radius : {-1, 5}) {
        Config config;
        config.native_edge_retry_radius_samples_ = radius;
        bool rejected = false;
        try {
            Detector detector(config);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Invalid retry radius accepted");
    }
    for (int size : {-1, 9}) {
        Config config;
        config.native_edge_retry_maximum_cell_samples_ = size;
        bool rejected = false;
        try {
            Detector detector(config);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Invalid retry size accepted");
    }
}
void check_valid_config() {
    for (int radius : {0, 4})
        for (int size : {0, 8}) {
            Config config;
            config.native_edge_retry_radius_samples_ = radius;
            config.native_edge_retry_maximum_cell_samples_ = size;
            if (!Detector(config).detect(cv::Mat(31, 37, CV_8U, cv::Scalar(200))).empty())
                throw std::runtime_error("Uniform image accepted");
        }
}
}  // namespace

int main() {
    cv::setNumThreads(1);
    check_rescue();
    check_invalid_config();
    check_valid_config();
}
