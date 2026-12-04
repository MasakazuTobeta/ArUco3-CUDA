// SPDX-License-Identifier: Apache-2.0
// First appearance, translation and removal against the locked photographic corpus.
#include "cpu_detector.hpp"
#include "cpu_dictionary_table.hpp"
#include "cpu_video_detector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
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
using aruco3cuda::cpu::CpuVideoResult;
using Quad = std::array<cv::Point2f, 4>;

std::vector<cv::Mat> load_backgrounds(const char* manifest,
                                      const std::filesystem::path& directory) {
    cv::FileStorage metadata(manifest, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    const auto files = metadata["files"];
    if (!metadata.isOpened() || !files.isSeq() || files.size() != 16)
        throw std::runtime_error("expected the 16 photographs in real_background_manifest.json");
    std::vector<cv::Mat> photos;
    for (const auto& entry : files) {
        const auto path = directory / static_cast<std::string>(entry["name"]);
        const auto gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
        if (gray.empty())
            throw std::runtime_error("cannot read " + path.string());
        photos.emplace_back();
        cv::resize(gray, photos.back(), {960, 540}, 0, 0, cv::INTER_AREA);
    }
    return photos;
}

struct SceneParameters {
    std::array<int, 3> sides;
    int strong_contrast, weak_base, weak_step;
    int id_photo, id_condition, id_offset;
    cv::Point photo_spacing, condition_spacing;
    std::array<float, 4> corner_y;
    cv::Point2f translation_px;
    double blur_sigma;
};

const SceneParameters kHorizontal{
        {48, 84, 144}, 140, 16, 4, 13, 7, 1, {67, 47}, {211, 109}, {.04F, .13F, .97F, .90F},
        {4.F, 0.F},    .55};
const SceneParameters kDiagonal{
        {56, 96, 132}, 125, 14, 5, 17, 11, 3, {79, 37}, {157, 97}, {.12F, .03F, .91F, .98F},
        {6.25F, 2.5F}, .7};

struct Placement {
    int id, side, white;
    cv::Point origin;
    cv::Mat background, marker;
};

Placement place(const cv::Mat& photo, const cv::aruco::Dictionary& dictionary, int index,
                int condition, const SceneParameters& scene) {
    const int side = scene.sides[condition % 3], white = 140 + index;
    const int contrast =
            condition < 3 ? scene.strong_contrast : scene.weak_base + scene.weak_step * (index % 6);
    const int x = 48 + (scene.photo_spacing.x * index + scene.condition_spacing.x * condition) %
                               (photo.cols - side - 120);
    const int y = 48 + (scene.photo_spacing.y * index + scene.condition_spacing.y * condition) %
                               (photo.rows - side - 120);
    Placement result{(scene.id_photo * index + scene.id_condition * condition + scene.id_offset) %
                             dictionary.bytesList.rows,
                     side,
                     white,
                     {x, y},
                     photo.clone(),
                     {}};
    dictionary.generateImageMarker(result.id, side, result.marker);
    result.marker.convertTo(result.marker, CV_8U, contrast / 255.0, white - contrast);
    result.background(cv::Rect(x - 12, y - 12, side + 26, side + 26)).setTo(white);
    return result;
}

cv::Mat render(const Placement& placement, int frame, const SceneParameters& scene, Quad& truth) {
    cv::Mat image = placement.background.clone();
    if (frame == 0 || frame == 3)
        return image;
    const float x = static_cast<float>(placement.origin.x),
                y = static_cast<float>(placement.origin.y);
    const float side = static_cast<float>(placement.side - 1);
    const cv::Point2f shift = frame == 2 ? scene.translation_px : cv::Point2f{};
    const Quad square = {{{0, 0}, {side, 0}, {side, side}, {0, side}}};
    truth = {{{x + .07F * side + shift.x, y + scene.corner_y[0] * side + shift.y},
              {x + .98F * side + shift.x, y + scene.corner_y[1] * side + shift.y},
              {x + .92F * side + shift.x, y + scene.corner_y[2] * side + shift.y},
              {x + .02F * side + shift.x, y + scene.corner_y[3] * side + shift.y}}};
    const cv::Rect patch(placement.origin - cv::Point(8, 8),
                         cv::Size(placement.side + 22, placement.side + 20));
    auto local = truth;
    for (auto& corner : local)
        corner -= cv::Point2f(patch.tl());
    cv::Mat roi = image(patch);
    cv::warpPerspective(placement.marker, roi, cv::getPerspectiveTransform(square, local),
                        roi.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                        cv::Scalar(placement.white));
    cv::GaussianBlur(roi, roi, {3, 3}, scene.blur_sigma);
    return image;
}

struct Score {
    int found = 0;
    std::size_t unmatched = 0;
    double corner_mse = 0;
};

Score score(const CpuResult& detections, const Placement& placement, const Quad* truth) {
    Score result{0, detections.ids_.size(), 0};
    if (detections.ids_.size() != detections.corners_.size())
        throw std::runtime_error("inconsistent detector output");
    if (!truth)
        return result;
    for (std::size_t i = 0; i < detections.ids_.size(); ++i) {
        if (detections.ids_[i] != placement.id)
            continue;
        const auto& quad = detections.corners_[i];
        if (quad.size() != 4)
            throw std::runtime_error("detection is missing a corner");
        double squared = 0, largest = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const double error = cv::norm(quad[k] - (*truth)[k]);
            if (!std::isfinite(error))
                throw std::runtime_error("non-finite detector corner");
            largest = std::max(largest, error);
            squared += error * error;
        }
        if (largest < .12 * placement.side && (!result.found || squared / 4 < result.corner_mse))
            result = {1, detections.ids_.size() - 1, squared / 4};
    }
    return result;
}

struct Totals {
    std::array<int, 3> matched{};
    std::array<std::size_t, 3> unmatched{};
    std::array<double, 3> shared_corner_mse{};
    int labels = 0, shared = 0, missed_opencv = 0, missed_single = 0;

    void add(const std::array<Score, 3>& scores, bool present) {
        labels += present;
        const bool common = scores[0].found && scores[1].found && scores[2].found;
        shared += common;
        for (std::size_t i = 0; i < scores.size(); ++i) {
            matched[i] += scores[i].found;
            unmatched[i] += scores[i].unmatched;
            if (common)
                shared_corner_mse[i] += scores[i].corner_mse;
        }
        missed_opencv += scores[0].found && !scores[2].found;
        missed_single += scores[1].found && !scores[2].found;
    }

    void print(const std::string& name) const {
        std::cout << "summary " << name << " labels=" << labels << " shared=" << shared
                  << " missed_opencv=" << missed_opencv << " missed_single=" << missed_single;
        constexpr std::array<const char*, 3> kRoutes{"opencv", "single", "ordered"};
        for (std::size_t i = 0; i < kRoutes.size(); ++i) {
            std::cout << ' ' << kRoutes[i] << "_found=" << matched[i] << ' ' << kRoutes[i]
                      << "_unmatched=" << unmatched[i];
            if (shared)
                std::cout << ' ' << kRoutes[i]
                          << "_shared_rmse=" << std::sqrt(shared_corner_mse[i] / shared);
        }
        std::cout << '\n';
    }
};

void audit(const std::string& name, int code, const std::vector<cv::Mat>& photos, bool observations,
           const SceneParameters& scene, Totals& all) {
    const auto dictionary = cv::aruco::getPredefinedDictionary(code);
    const aruco3cuda::DetectorConfig config;
    cv::aruco::DetectorParameters settings;
    settings.useAruco3Detection = config.use_aruco3_detection_;
    settings.minSideLengthCanonicalImg = config.min_side_length_canonical_img_px_;
    settings.minMarkerLengthRatioOriginalImg = config.min_marker_length_ratio_original_img_;
    settings.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    cv::aruco::ArucoDetector opencv(dictionary, settings);
    CpuDetector single;
    CpuVideoDetector ordered;
    std::string message;
    if (single.initialize(name, config, &message) != Status::kOk ||
        ordered.initialize(name, config, &message) != Status::kOk)
        throw std::runtime_error(message);
    Totals family;
    for (int photo = 0; photo < static_cast<int>(photos.size()); ++photo) {
        for (int condition = 0; condition < 6; ++condition) {
            const auto placement = place(photos[photo], dictionary, photo, condition, scene);
            ordered.reset();
            for (int frame = 0; frame < 4; ++frame) {
                Quad corners{};
                const auto image = render(placement, frame, scene, corners);
                const bool present = frame == 1 || frame == 2;
                const auto* truth = present ? &corners : nullptr;
                CpuResult oracle, independent;
                CpuVideoResult video;
                opencv.detectMarkers(image, oracle.corners_, oracle.ids_);
                if (single.detect(image, &independent, &message) != Status::kOk ||
                    ordered.detect(image, &video, &message) != Status::kOk)
                    throw std::runtime_error(message);
                const std::array<Score, 3> scores{score(oracle, placement, truth),
                                                  score(independent, placement, truth),
                                                  score(video.detections_, placement, truth)};
                family.add(scores, present);
                all.add(scores, present);
                if (observations) {
                    std::cout << "frame " << name << ' ' << photo << ' ' << condition << ' '
                              << frame;
                    for (const auto& route : scores)
                        std::cout << ' ' << route.found << ' ' << route.unmatched << ' '
                                  << route.corner_mse;
                    std::cout << '\n';
                }
            }
        }
    }
    family.print(name);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        bool observations = false, diagonal = false;
        if (argc < 3 || argc > 5)
            throw std::invalid_argument(
                    "usage: aruco3cuda_cpu_photo_entry_audit MANIFEST.json PREPARED_DIR "
                    "[--observations] [--diagonal]");
        for (int i = 3; i < argc; ++i) {
            const std::string_view flag(argv[i]);
            if (flag == "--observations" && !observations)
                observations = true;
            else if (flag == "--diagonal" && !diagonal)
                diagonal = true;
            else
                throw std::invalid_argument("unknown or duplicate audit option");
        }
        cv::setNumThreads(1);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto photos = load_backgrounds(argv[1], argv[2]);
        Totals all;
        for (const auto& [name, code] : aruco3cuda::cpu::detail::dictionary_table()) {
            if ((code >= cv::aruco::DICT_4X4_50 && code <= cv::aruco::DICT_ARUCO_ORIGINAL) ||
                code == cv::aruco::DICT_ARUCO_MIP_36h12)
                audit(name, code, photos, observations, diagonal ? kDiagonal : kHorizontal, all);
        }
        all.print("all");
        return all.missed_opencv || all.missed_single || all.unmatched[2] ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
