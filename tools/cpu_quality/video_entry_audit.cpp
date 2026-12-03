// SPDX-License-Identifier: Apache-2.0
// First-appearance accuracy of the CPU video detector on rendered Gray8 inputs.
#include "cpu_video_detector.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using aruco3cuda::Status;
using aruco3cuda::cpu::CpuDetector;
using aruco3cuda::cpu::CpuResult;
using aruco3cuda::cpu::CpuVideoDetector;
using aruco3cuda::cpu::CpuVideoOptions;
using aruco3cuda::cpu::CpuVideoResult;

constexpr char kDictionary[] = "DICT_ARUCO_MIP_36h12";
constexpr int kBackground = 220;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

struct Marker {
    int id_;
    int side_px_;
    std::vector<cv::Point2f> corners_;
};

Marker draw(cv::Mat& frame, int id, int side_px, int contrast, cv::Point origin, int angle = 0) {
    cv::Mat marker;
    cv::aruco::generateImageMarker(
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12), id, side_px,
            marker);
    marker.convertTo(marker, CV_8U, contrast / 255.0, kBackground - contrast);
    const float end = static_cast<float>(side_px - 1);
    Marker label{id, side_px, {{0, 0}, {end, 0}, {end, end}, {0, end}}};
    if (angle != 0) {
        // The margin keeps all four corners inside the affine destination.
        cv::Mat tile(side_px * 2, side_px * 2, CV_8UC1, cv::Scalar(kBackground));
        const cv::Point margin(side_px / 2, side_px / 2);
        marker.copyTo(tile(cv::Rect(margin, marker.size())));
        const auto center = static_cast<float>(side_px);
        const cv::Mat transform = cv::getRotationMatrix2D({center, center}, angle, 1.0);
        cv::warpAffine(tile, marker, transform, tile.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                       cv::Scalar(kBackground));
        for (auto& corner : label.corners_)
            corner += cv::Point2f(margin);
        cv::transform(label.corners_, label.corners_, transform);
        origin -= margin;
    }
    marker.copyTo(frame(cv::Rect(origin, marker.size())));
    for (auto& corner : label.corners_)
        corner += cv::Point2f(origin);
    return label;
}

// Report the worst ordered corner for each matched label. The dictionary has six
// payload cells and one border cell per side. Half a cell separates a location
// error from the tolerance for low-contrast corner refinement on this corpus.
std::vector<double> score(const CpuResult& result, const std::vector<Marker>& truth) {
    std::vector<double> errors(truth.size(), -1.0);
    check(result.ids_.size() == result.corners_.size(), "inconsistent output arrays");
    for (std::size_t i = 0; i < result.ids_.size(); ++i) {
        const auto& quad = result.corners_[i];
        check(quad.size() == 4U, "missing ordered corner");
        for (const auto& point : quad)
            check(std::isfinite(point.x) && std::isfinite(point.y), "non-finite ordered corner");
        bool matched = false;
        for (std::size_t j = 0; j < truth.size(); ++j) {
            if (result.ids_[i] != truth[j].id_ || errors[j] >= 0.0)
                continue;
            double error = 0.0;
            for (std::size_t k = 0; k < quad.size(); ++k)
                error = std::max(error, cv::norm(quad[k] - truth[j].corners_[k]));
            if (error <= truth[j].side_px_ / 16.0) {
                errors[j] = error;
                matched = true;
                break;
            }
        }
        check(matched, "unlabelled ID, repeated instance, or incorrect ordered corners");
    }
    return errors;
}

struct Summary {
    int cases_ = 0;
    int full_entries_ = 0;
    int video_entries_ = 0;
    double full_max_px_ = 0.0;
    double video_max_px_ = 0.0;
    double additional_max_px_ = 0.0;
};

void entry(CpuDetector& full, CpuVideoDetector& video, Summary& summary, int scale, int id,
           int side_px, int contrast, cv::Point location, int angle = 0, bool neighbor = false) {
    cv::Mat frame(720 * scale, 1280 * scale, CV_8UC1, cv::Scalar(kBackground));
    std::vector<Marker> labels;
    if (neighbor)
        labels.push_back(draw(frame, 51, 160 * scale, 220, cv::Point(320, 280) * scale));
    video.reset();
    CpuVideoResult output;
    check(video.detect(frame, &output) == Status::kOk && output.full_frame_,
          "initial search failed");
    score(output.detections_, labels);
    check(output.detections_.ids_.size() == labels.size(), "missing prior marker");

    labels.push_back(draw(frame, id, side_px, contrast, location, angle));
    CpuResult control;
    check(full.detect(frame, &control) == Status::kOk, "full detector failed");
    check(video.detect(frame, &output) == Status::kOk, "video detector failed");
    try {
        const auto reference = score(control, labels);
        const auto current = score(output.detections_, labels);
        if (neighbor)
            check(reference.front() >= 0.0 && current.front() >= 0.0, "lost bright neighbor");
        check(reference.back() < 0.0 || current.back() >= 0.0, "missed full-visible entry");
        ++summary.cases_;
        summary.full_entries_ += reference.back() >= 0.0;
        summary.video_entries_ += current.back() >= 0.0;
        summary.full_max_px_ = std::max(summary.full_max_px_,
                                        *std::max_element(reference.begin(), reference.end()));
        summary.video_max_px_ =
                std::max(summary.video_max_px_, *std::max_element(current.begin(), current.end()));
        if (reference.back() < 0.0)
            summary.additional_max_px_ = std::max(summary.additional_max_px_, current.back());
    } catch (const std::exception&) {
        std::cerr << "height=" << frame.rows << " id=" << id << " side=" << side_px
                  << " contrast=" << contrast << " origin=" << location << " angle=" << angle
                  << " neighbor=" << neighbor << '\n';
        throw;
    }
}

void phases(CpuDetector& full, CpuVideoDetector& video, Summary& summary, int scale, int side_px) {
    const cv::Point origin = cv::Point(580, 240) * scale + cv::Point(side_px / 2, side_px / 2);
    for (const int angle : {0, 15, 38})
        for (int x = 0; x < 32; x += 4)
            for (int y = 0; y < 32; y += 8)
                entry(full, video, summary, scale, 51, side_px, 15, origin + cv::Point(x, y),
                      angle);
}

bool report(const char* name, const Summary& s, int cases, int full_floor, int video_floor) {
    std::cout << name << " cases=" << s.cases_ << " full_entries=" << s.full_entries_
              << " video_entries=" << s.video_entries_
              << " additional=" << s.video_entries_ - s.full_entries_
              << " full_missed_labels=" << s.cases_ - s.full_entries_
              << " video_missed_labels=" << s.cases_ - s.video_entries_
              << " full_max_px=" << s.full_max_px_ << " video_max_px=" << s.video_max_px_
              << " additional_max_px=" << s.additional_max_px_ << '\n';
    return s.cases_ == cases && s.full_entries_ >= full_floor && s.video_entries_ >= video_floor;
}

void film_grain(int amplitude, bool blocks, bool enable_weak, bool localized = false) {
    CpuVideoOptions options;
    options.refresh_interval_ = 12;
    if (!enable_weak)
        options.weak_change_threshold_ = 0;
    CpuVideoDetector video;
    check(video.initialize(kDictionary, {}, nullptr, options) == Status::kOk, "noise setup failed");
    for (int height : {720, 2160}) {
        video.reset();
        cv::RNG rng(20261202);
        int full_calls = 0;
        std::size_t roi_calls = 0;
        for (int i = 0; i < 24; ++i) {
            cv::Mat image(height, height * 16 / 9, CV_8UC1, cv::Scalar(kBackground));
            const cv::Rect area = localized ? cv::Rect(320, 224, 128, 128)
                                            : cv::Rect(0, 0, image.cols, image.rows);
            cv::Mat noise(area.size(), CV_8UC1);
            if (blocks) {
                cv::Mat grid(noise.rows / 8, noise.cols / 8, CV_8UC1);
                rng.fill(grid, cv::RNG::UNIFORM, kBackground - amplitude,
                         kBackground + amplitude + 1);
                cv::resize(grid, noise, noise.size(), 0.0, 0.0, cv::INTER_NEAREST);
            } else {
                rng.fill(noise, cv::RNG::UNIFORM, kBackground - amplitude,
                         kBackground + amplitude + 1);
            }
            noise.copyTo(image(area));
            CpuVideoResult out;
            check(video.detect(image, &out) == Status::kOk, "grain detector failed");
            score(out.detections_, {});
            full_calls += out.full_frame_;
            roi_calls += out.roi_count_;
        }
        check(full_calls == (amplitude == 10 ? 24 : 2) && roi_calls == 0U,
              "unexpected search work on deterministic grain");
        std::cout << "grain height=" << height << " amplitude=" << amplitude
                  << " block_side=" << (blocks ? 8 : 1) << " localized=" << localized
                  << " weak_threshold=" << options.weak_change_threshold_
                  << " full_calls=" << full_calls << " regional_searches=" << roi_calls << '\n';
    }
}

}  // namespace

int main() {
    try {
        cv::setNumThreads(1);
        std::cout << "OpenCV=" << cv::getVersionString() << " threads=" << cv::getNumThreads()
                  << '\n';
        CpuDetector full;
        CpuVideoDetector video;
        check(full.initialize(kDictionary, {}) == Status::kOk &&
                      video.initialize(kDictionary, {}) == Status::kOk,
              "failed to initialize detectors");
        Summary contrast, phase, near;
        for (const int scale : {1, 3}) {
            for (const int id : {17, 51, 63})
                for (const int delta : {7, 8, 10, 12, 14, 15, 16, 20, 32, 40, 80, 120})
                    entry(full, video, contrast, scale, id, 128 * scale, delta,
                          cv::Point(873, 543) * scale);
            for (const int side : {96, 128, 160})
                phases(full, video, phase, scale, side * scale);
            for (const int gap : {12, 20, 40, 80, 160})
                for (const int delta : {12, 14, 15})
                    for (const int id : {51, 17})
                        entry(full, video, near, scale, id, 128 * scale, delta,
                              cv::Point(480 + gap, 282) * scale, 0, true);
        }
        // Native-resolution candidate extraction can detect 64-pixel tags on both frame sizes.
        aruco3cuda::DetectorConfig config;
        config.use_aruco3_detection_ = false;
        check(full.initialize(kDictionary, config) == Status::kOk &&
                      video.initialize(kDictionary, config) == Status::kOk,
              "failed to initialize native-resolution detectors");
        Summary small;
        for (const int scale : {1, 3})
            phases(full, video, small, scale, 64);
        const bool small_ok = report("fixed_64px_aruco3_off", small, 192, 192, 192);
        const bool contrast_ok = report("contrast", contrast, 72, 48, 48);
        const bool phase_ok = report("phase", phase, 576, 457, 490);
        const bool near_ok = report("near", near, 60, 24, 30);
        for (const bool enable_weak : {false, true}) {
            for (int amplitude : {5, 7, 10})
                film_grain(amplitude, false, enable_weak);
            film_grain(7, true, enable_weak);
            film_grain(7, false, enable_weak, true);
            film_grain(7, true, enable_weak, true);
        }
        check(contrast_ok && phase_ok && near_ok && small_ok,
              "coverage or recall below recorded acceptance floor");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
