// SPDX-License-Identifier: Apache-2.0
// First-appearance accuracy of the CPU video detector on rendered Gray8 inputs.
#include "cpu_dictionary_table.hpp"
#include "cpu_video_detector.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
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

Marker draw(const cv::aruco::Dictionary& dictionary, cv::Mat& frame, int id, int side_px,
            int contrast, cv::Point origin, int angle = 0) {
    cv::Mat marker;
    id %= dictionary.bytesList.rows;
    dictionary.generateImageMarker(id, side_px, marker);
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

struct CornerError {
    double worst_px_ = -1.0;
    double squared_px_ = 0.0;

    bool found() const { return this->worst_px_ >= 0.0; }
};

// Half a cell is the maximum accepted error on any of the four ordered corners.
std::vector<CornerError> score(const CpuResult& result, const std::vector<Marker>& truth,
                               int marker_size, std::vector<std::size_t>* unmatched = nullptr) {
    std::vector<CornerError> errors(truth.size());
    check(result.ids_.size() == result.corners_.size(), "inconsistent output arrays");
    for (std::size_t i = 0; i < result.ids_.size(); ++i) {
        const auto& quad = result.corners_[i];
        check(quad.size() == 4U, "missing ordered corner");
        for (const auto& point : quad)
            check(std::isfinite(point.x) && std::isfinite(point.y), "non-finite ordered corner");
        bool matched = false;
        for (std::size_t j = 0; j < truth.size(); ++j) {
            if (result.ids_[i] != truth[j].id_ || errors[j].found())
                continue;
            CornerError error;
            for (std::size_t k = 0; k < quad.size(); ++k) {
                const double distance = cv::norm(quad[k] - truth[j].corners_[k]);
                error.worst_px_ = std::max(error.worst_px_, distance);
                error.squared_px_ += distance * distance;
            }
            if (error.worst_px_ <= truth[j].side_px_ / (2.0 * (marker_size + 2))) {
                errors[j] = error;
                matched = true;
                break;
            }
        }
        if (!matched) {
            check(unmatched != nullptr,
                  "unlabelled ID, repeated instance, or incorrect ordered corners");
            unmatched->push_back(i);
        }
    }
    return errors;
}

cv::aruco::ArucoDetector make_opencv(const cv::aruco::Dictionary& dictionary,
                                     const aruco3cuda::DetectorConfig& config) {
    cv::aruco::DetectorParameters params;
    params.useAruco3Detection = config.use_aruco3_detection_;
    params.minSideLengthCanonicalImg = config.min_side_length_canonical_img_px_;
    params.minMarkerLengthRatioOriginalImg = config.min_marker_length_ratio_original_img_;
    params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    return cv::aruco::ArucoDetector(dictionary, params);
}

struct EntryDetectors {
    EntryDetectors(const std::string& name, const cv::aruco::Dictionary& dictionary,
                   const aruco3cuda::DetectorConfig& config, bool observations)
        : opencv_(make_opencv(dictionary, config)),
          dictionary_(dictionary),
          observations_(observations),
          conventional_(name != kDictionary) {
        check(this->full_.initialize(name, config) == Status::kOk &&
                      this->video_.initialize(name, config) == Status::kOk,
              "failed to initialize detectors");
    }
    CpuDetector full_;
    CpuVideoDetector video_;
    cv::aruco::ArucoDetector opencv_;
    const cv::aruco::Dictionary& dictionary_;
    bool observations_;
    bool conventional_;
};

struct Summary {
    int opencv_entries_ = 0;
    int opencv_neighbor_misses_ = 0;
    int shared_entries_ = 0;
    int opencv_unmatched_ = 0;
    int video_unmatched_ = 0;
    int shared_unmatched_ = 0;
    int full_only_entries_ = 0;
    int exact_full_frames_ = 0;
    double opencv_squared_px_ = 0.0;
    double video_squared_px_ = 0.0;
    int cases_ = 0;
    int full_entries_ = 0;
    int video_entries_ = 0;
    double full_max_px_ = 0.0;
    double video_max_px_ = 0.0;
    double additional_max_px_ = 0.0;
};

void write_quad(const char* route, int id, const std::vector<cv::Point2f>& corners) {
    std::cout << route << ' ' << id;
    for (const auto& point : corners)
        std::cout << ' ' << point.x << ' ' << point.y;
    std::cout << '\n';
}

void entry(EntryDetectors& detectors, Summary& summary, int scale, int id, int side_px,
           int contrast, cv::Point location, int angle = 0, bool neighbor = false) {
    cv::Mat frame(720 * scale, 1280 * scale, CV_8UC1, cv::Scalar(kBackground));
    std::vector<Marker> labels;
    if (neighbor)
        labels.push_back(draw(detectors.dictionary_, frame, 51, 160 * scale, 220,
                              cv::Point(320, 280) * scale));
    detectors.video_.reset();
    CpuVideoResult output;
    check(detectors.video_.detect(frame, &output) == Status::kOk && output.full_frame_,
          "initial search failed");
    score(output.detections_, labels, detectors.dictionary_.markerSize);
    check(output.detections_.ids_.size() == labels.size(), "missing prior marker");

    labels.push_back(draw(detectors.dictionary_, frame, id, side_px, contrast, location, angle));
    CpuResult control;
    check(detectors.full_.detect(frame, &control) == Status::kOk, "full detector failed");
    check(detectors.video_.detect(frame, &output) == Status::kOk, "video detector failed");
    CpuResult opencv;
    detectors.opencv_.detectMarkers(frame, opencv.corners_, opencv.ids_);
    if (detectors.observations_) {
        std::cout << "entry height=" << frame.rows << " id=" << labels.back().id_
                  << " side=" << side_px << " contrast=" << contrast << " angle=" << angle
                  << " x=" << location.x << " y=" << location.y << " neighbor=" << neighbor << '\n';
        for (const auto& label : labels)
            write_quad("truth", label.id_, label.corners_);
        const auto write_result = [](const char* route, const CpuResult& result) {
            for (std::size_t i = 0; i < result.ids_.size(); ++i)
                write_quad(route, result.ids_[i], result.corners_.at(i));
        };
        write_result("opencv", opencv);
        write_result("full", control);
        write_result("video", output.detections_);
    }
    try {
        std::vector<std::size_t> oracle_unmatched, video_unmatched;
        const int cells = detectors.dictionary_.markerSize;
        const auto oracle =
                score(opencv, labels, cells, detectors.conventional_ ? &oracle_unmatched : nullptr);
        std::vector<std::size_t> full_unmatched;
        const auto reference =
                score(control, labels, cells, detectors.conventional_ ? &full_unmatched : nullptr);
        const auto& video = output.detections_;
        const auto current =
                score(video, labels, cells, detectors.conventional_ ? &video_unmatched : nullptr);
        if (detectors.conventional_) {
            // Only an identical ID and ordered quad can explain an outlier shared with OpenCV.
            const auto shared = [&](const CpuResult& result,
                                    const std::vector<std::size_t>& unmatched) {
                auto remaining = oracle_unmatched;
                for (auto i : unmatched) {
                    auto match = std::find_if(remaining.begin(), remaining.end(), [&](auto j) {
                        return result.ids_[i] == opencv.ids_[j] &&
                               result.corners_[i] == opencv.corners_[j];
                    });
                    if (match != remaining.end())
                        remaining.erase(match);
                }
                return oracle_unmatched.size() - remaining.size();
            };
            check(shared(control, full_unmatched) == full_unmatched.size(),
                  "project-only unmatched full-frame detection");
            summary.opencv_unmatched_ += static_cast<int>(oracle_unmatched.size());
            summary.video_unmatched_ += static_cast<int>(video_unmatched.size());
            summary.shared_unmatched_ += static_cast<int>(shared(video, video_unmatched));
            if (detectors.observations_)
                for (std::size_t i = 0; i < current.size(); ++i)
                    if (current[i].found())
                        std::cout << "confirmed " << i << ' ' << labels[i].id_ << '\n';
        }
        if (neighbor)
            check(reference.front().found() && current.front().found(), "lost bright neighbor");
        summary.opencv_neighbor_misses_ += neighbor && !oracle.front().found();
        const auto& full_entry = reference.back();
        const auto& video_entry = current.back();
        const auto& opencv_entry = oracle.back();
        if (full_entry.found() && !video_entry.found()) {
            check(detectors.conventional_, "missed full-visible entry");
            ++summary.full_only_entries_;
        }
        ++summary.cases_;
        summary.full_entries_ += full_entry.found();
        summary.video_entries_ += video_entry.found();
        summary.opencv_entries_ += opencv_entry.found();
        summary.exact_full_frames_ +=
                opencv.ids_ == control.ids_ && opencv.corners_ == control.corners_;
        for (const auto& match : reference)
            summary.full_max_px_ = std::max(summary.full_max_px_, match.worst_px_);
        for (const auto& match : current)
            summary.video_max_px_ = std::max(summary.video_max_px_, match.worst_px_);
        if (!full_entry.found())
            summary.additional_max_px_ =
                    std::max(summary.additional_max_px_, video_entry.worst_px_);
        if (opencv_entry.found() && video_entry.found()) {
            ++summary.shared_entries_;
            summary.opencv_squared_px_ += opencv_entry.squared_px_;
            summary.video_squared_px_ += video_entry.squared_px_;
        }
    } catch (const std::exception&) {
        std::cerr << "height=" << frame.rows << " id=" << labels.back().id_ << " side=" << side_px
                  << " contrast=" << contrast << " origin=" << location << " angle=" << angle
                  << " neighbor=" << neighbor << '\n';
        throw;
    }
}

void phases(EntryDetectors& detectors, Summary& summary, int scale, int side_px) {
    const cv::Point origin = cv::Point(580, 240) * scale + cv::Point(side_px / 2, side_px / 2);
    for (const int angle : {0, 15, 38})
        for (int x = 0; x < 32; x += 4)
            for (int y = 0; y < 32; y += 8)
                entry(detectors, summary, scale, 51, side_px, 15, origin + cv::Point(x, y), angle);
}

bool report(const char* name, const Summary& s, int cases, int full_floor, int video_floor,
            bool conventional) {
    std::cout << name << " cases=" << s.cases_ << " full_entries=" << s.full_entries_
              << " video_entries=" << s.video_entries_
              << " additional=" << s.video_entries_ - s.full_entries_
              << " full_missed_labels=" << s.cases_ - s.full_entries_
              << " video_missed_labels=" << s.cases_ - s.video_entries_
              << " full_max_px=" << s.full_max_px_ << " video_max_px=" << s.video_max_px_
              << " additional_max_px=" << s.additional_max_px_ << '\n';
    const double shared_corners = 4.0 * s.shared_entries_;
    std::cout << name << " opencv_entries=" << s.opencv_entries_
              << " opencv_missed_labels=" << s.cases_ - s.opencv_entries_
              << " opencv_only=" << s.opencv_entries_ - s.shared_entries_
              << " video_only_vs_opencv=" << s.video_entries_ - s.shared_entries_
              << " opencv_neighbor_misses=" << s.opencv_neighbor_misses_
              << " exact_full_frames=" << s.exact_full_frames_
              << " shared_entries=" << s.shared_entries_;
    if (s.shared_entries_ > 0)
        std::cout << " opencv_shared_rmse_px=" << std::sqrt(s.opencv_squared_px_ / shared_corners)
                  << " video_shared_rmse_px=" << std::sqrt(s.video_squared_px_ / shared_corners);
    std::cout << '\n';
    // Both sums use the same rendered corners, so comparing them also compares RMSE.
    if (conventional)
        std::cout << name << " opencv_unmatched=" << s.opencv_unmatched_
                  << " video_unmatched=" << s.video_unmatched_
                  << " shared_unmatched=" << s.shared_unmatched_
                  << " full_only_entries=" << s.full_only_entries_ << '\n';
    const bool retains_opencv = s.shared_entries_ > 0 && s.shared_entries_ == s.opencv_entries_;
    return s.cases_ == cases &&
           (conventional || (s.full_entries_ >= full_floor && s.video_entries_ >= video_floor)) &&
           s.full_only_entries_ == 0 && s.video_unmatched_ == s.shared_unmatched_ &&
           retains_opencv && s.video_squared_px_ <= s.opencv_squared_px_;
}

void film_grain(const std::string& dictionary_name, int amplitude, bool blocks, bool enable_weak,
                bool localized = false) {
    CpuVideoOptions options;
    options.refresh_interval_ = 12;
    if (!enable_weak)
        options.weak_change_threshold_ = 0;
    CpuVideoDetector video;
    check(video.initialize(dictionary_name, {}, nullptr, options) == Status::kOk,
          "noise setup failed");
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
            check(out.detections_.ids_.empty() && out.detections_.corners_.empty(),
                  "spurious detection on grain");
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

int main(int argc, char** argv) {
    try {
        bool observations = false;
        std::string dictionary_name = kDictionary;
        for (int i = 1; i < argc; ++i) {
            const std::string_view argument(argv[i]);
            if (argument == "--observations")
                observations = true;
            else if (argument == "--dictionary" && i + 1 < argc)
                dictionary_name = argv[++i];
            else
                throw std::invalid_argument(
                        "usage: aruco3cuda_cpu_video_entry_audit [--dictionary NAME] "
                        "[--observations]");
        }
        const auto& dictionaries = aruco3cuda::cpu::detail::dictionary_table();
        const auto found = dictionaries.find(dictionary_name);
        check(found != dictionaries.end(), "unsupported CPU dictionary");
        const auto dictionary = cv::aruco::getPredefinedDictionary(found->second);
        const bool conventional = dictionary_name != kDictionary;
        if (observations)
            std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        cv::setNumThreads(1);
        std::cout << "OpenCV=" << cv::getVersionString() << " threads=" << cv::getNumThreads()
                  << '\n';
        if (conventional)
            std::cout << "dictionary=" << dictionary_name << '\n';
        EntryDetectors detectors(dictionary_name, dictionary, {}, observations);
        Summary contrast, phase, near;
        for (const int scale : {1, 3}) {
            for (const int id : {17, 51, 63})
                for (const int delta : {7, 8, 10, 12, 14, 15, 16, 20, 32, 40, 80, 120})
                    entry(detectors, contrast, scale, id, 128 * scale, delta,
                          cv::Point(873, 543) * scale);
            for (const int side : {96, 128, 160})
                phases(detectors, phase, scale, side * scale);
            for (const int gap : {12, 20, 40, 80, 160})
                for (const int delta : {12, 14, 15})
                    for (const int id : {51, 17})
                        entry(detectors, near, scale, id, 128 * scale, delta,
                              cv::Point(480 + gap, 282) * scale, 0, true);
        }
        // Native-resolution candidate extraction can detect 64-pixel tags on both frame sizes.
        aruco3cuda::DetectorConfig config;
        config.use_aruco3_detection_ = false;
        EntryDetectors native(dictionary_name, dictionary, config, observations);
        Summary small;
        for (const int scale : {1, 3})
            phases(native, small, scale, 64);
        const bool small_ok = report("fixed_64px_aruco3_off", small, 192, 192, 192, conventional);
        const bool contrast_ok = report("contrast", contrast, 72, 48, 56, conventional);
        const bool phase_ok = report("phase", phase, 576, 457, 576, conventional);
        const bool near_ok = report("near", near, 60, 24, 30, conventional);
        for (const bool enable_weak : {false, true}) {
            for (int amplitude : {5, 7, 10})
                film_grain(dictionary_name, amplitude, false, enable_weak);
            film_grain(dictionary_name, 7, true, enable_weak);
            film_grain(dictionary_name, 7, false, enable_weak, true);
            film_grain(dictionary_name, 7, true, enable_weak, true);
        }
        check(contrast_ok && phase_ok && near_ok && small_ok,
              "entry coverage or shared corner accuracy failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
