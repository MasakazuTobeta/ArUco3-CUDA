// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "aruco3cuda/apriltag/small_cpu/detector.hpp"
#include "geometry.hpp"
#include "guide_contours.hpp"
#include "sampled_quad.hpp"
#include "tag_codebook.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {

class NativeCropReader {
public:
    std::optional<Detection> find(const cv::Mat& gray, cv::Point2f center, int side,
                                  int min_contrast, int fallback_cut, int maximum_tiny_side,
                                  int primary) {
        constexpr int max_corrected = 2;
        const auto padded_side = std::clamp(side, 12, 40);
        const int radius = (padded_side + 1) / 2 + std::max(5, padded_side / 6);
        const cv::Rect crop = cv::Rect(cvRound(center.x) - radius, cvRound(center.y) - radius,
                                       2 * radius + 1, 2 * radius + 1) &
                              cv::Rect({}, gray.size());
        if (std::min(crop.width, crop.height) < 11)
            return std::nullopt;
        const cv::Mat roi = gray(crop);
        int previous_cut = -16;
        std::optional<Detection> near_primary;
        for (int cut : {-1, fallback_cut}) {
            if (cut >= 0 && std::abs(cut - previous_cut) <= 2)
                continue;
            const int flags = cv::THRESH_BINARY_INV | (cut < 0 ? cv::THRESH_OTSU : 0);
            previous_cut = cvRound(cv::threshold(roi, mask_, std::max(0, cut), 255, flags));
            find_guide_contours(mask_, scanner_, contours_);
            for (const auto& contour : contours_) {
                CandidateQuad candidate;
                if (!sampled_quad(contour, 7, .05F, polygon_, candidate))
                    continue;
                Quad q;
                for (int k = 0; k < 4; ++k)
                    q[k] = cv::Point2f(candidate.corners_[k] + crop.tl());
                const auto centroid = .25F * (q[0] + q[1] + q[2] + q[3]);
                const cv::Point2f shift = centroid - center;
                if (shift.dot(shift) > 49)
                    continue;
                if (cut < 0 && primary >= 0 && side <= maximum_tiny_side && !near_primary) {
                    Quad narrow = q;
                    for (auto& point : narrow)
                        point = centroid + .90F * (point - centroid);
                    if (refine_quad(gray, narrow, true)) {
                        const auto word = decode<true>(gray, narrow, 16, 5, 0);
                        if (word.id == primary) {
                            std::rotate(narrow.begin(), narrow.begin() + (4 - word.rotation) % 4,
                                        narrow.end());
                            if (verify_payload<true>(gray, narrow, primary, 16, 5, 0))
                                near_primary = Detection{primary, narrow, 0};
                        }
                    }
                }
                refine_quad(gray, q, false, 1);
                const auto word = decode(gray, q, 22, min_contrast, max_corrected);
                if (word.id < 0)
                    continue;
                std::rotate(q.begin(), q.begin() + (4 - word.rotation) % 4, q.end());
                const auto errors =
                        verify_payload(gray, q, word.id, 22, min_contrast, max_corrected);
                if (!errors)
                    continue;
                if (side <= maximum_tiny_side && *errors > 0)
                    if (auto exact = try_exact_word(gray, q, word.id, min_contrast))
                        return Detection{word.id, *exact, 0};
                return Detection{word.id, q, *errors};
            }
        }
        return near_primary;
    }

private:
    // A small border fit can leave a payload centre next to a transition.
    // Keep the known rotation and accept only a native, exact-word reread.
    static std::optional<Quad> try_exact_word(const cv::Mat& gray, const Quad& q, int id,
                                              int min_contrast) {
        const auto center = .25F * (q[0] + q[1] + q[2] + q[3]);
        constexpr std::array<float, 5> offsets{0.F, -.35F, .35F, -.7F, .7F};
        for (const float scale : {1.F, .94F, 1.06F}) {
            for (const float dx : offsets) {
                for (const float dy : offsets) {
                    if (scale == 1.F && dx == 0.F && dy == 0.F)
                        continue;
                    auto adjusted = q;
                    for (auto& point : adjusted)
                        point = center + scale * (point - center) + cv::Point2f(dx, dy);
                    if (verify_payload(gray, adjusted, id, 22, min_contrast, 0))
                        return adjusted;
                }
            }
        }
        return std::nullopt;
    }

    cv::Mat mask_;
    cpu::detail::ContourScanner scanner_;
    std::vector<std::vector<cv::Point>> contours_;
    std::vector<cv::Point> polygon_;
};

}  // namespace aruco3cuda::apriltag_small_cpu::detail
