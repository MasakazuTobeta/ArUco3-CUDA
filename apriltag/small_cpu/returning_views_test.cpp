// SPDX-License-Identifier: Apache-2.0
#include "returning_views.hpp"

#include "tag_codebook.hpp"

#include <algorithm>
#include <stdexcept>

namespace family = aruco3cuda::apriltag_small_cpu;
using aruco3cuda::generated::kDictApriltag36h11Table;

namespace {
family::Detection draw_print(cv::Mat& frame, int id, cv::Point origin, int cell, int dark,
                             int light) {
    const int side = 8 * cell;
    const cv::Rect bounds(origin, cv::Size(side, side));
    const auto code = kDictApriltag36h11Table.codes_[4 * id];
    const auto paper = bounds + cv::Size(2 * cell, 2 * cell) - cv::Point(cell, cell);
    frame(paper).setTo(light);
    frame(bounds).setTo(dark);
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x)
            if ((code >> (y * 6 + x)) & 1)
                frame(cv::Rect(origin.x + cell * (x + 1), origin.y + cell * (y + 1), cell, cell))
                        .setTo(light);
    const cv::Point2f first = cv::Point2f(origin) - cv::Point2f(.5F, .5F);
    const auto size = static_cast<float>(side);
    return {id,
            {first, first + cv::Point2f(size, 0), first + cv::Point2f(size, size),
             first + cv::Point2f(0, size)},
            0};
}

void test_returning_view(cv::Size size, const family::ReturningViewConfig& config = {}) {
    family::detail::ReturningViews reader(config);
    cv::Mat storage(size.height + 5, size.width + 20, CV_8U);
    auto frame = storage(cv::Rect(cv::Point(7, 3), size));
    const auto position = [&](int x, int y) {
        return cv::Point(x * size.width / 1280, y * size.height / 720);
    };
    int published = 0;
    for (int step = 0; step < 36; ++step) {
        const int scene = step % 3;
        const int cycle = step / 3;
        frame.setTo(53 + 61 * scene);
        std::vector<family::Detection> ordinary;
        if (cycle > 0 && cycle < 10)
            ordinary.push_back(draw_print(frame, (cycle <= 4 ? 27 : 72) + scene,
                                          position(214 + 160 * scene, 326), 8, 23, 226));
        if (scene == 2 && cycle >= 5 && cycle < 9)
            draw_print(frame, 144, position(894, 198 + 35 * scene), 5, 119, 177);
        auto resolved = reader.acquire(frame);
        if (!resolved) {
            reader.supplement(frame, ordinary);
            resolved = std::move(ordinary);
        }
        auto contains = [&](int id) {
            return std::any_of(resolved->begin(), resolved->end(), [&](const auto& tag) {
                return tag.id_ == id && tag.corrected_bits_ == 0;
            });
        };
        if (cycle >= 6 && cycle < 9)
            published += contains(144);
        if (cycle >= 10 && !resolved->empty())
            throw std::runtime_error("retained an absent or stale tag");
    }
    reader.reset();
    frame.setTo(175);
    if (reader.acquire(frame) || reader.acquire(frame(cv::Rect(0, 0, size.width - 1, size.height))))
        throw std::runtime_error("used history after a reset or on an unsupported shape");
    if (published != 3)
        throw std::runtime_error("missed a current brightening print on a returning view");
}

}  // namespace

int main() {
    auto invalid_config = family::ReturningViewConfig{};
    invalid_config.guide_change_levels_ = -1;
    try {
        family::detail::ReturningViews invalid(invalid_config);
        return 1;
    } catch (const std::invalid_argument&) {
    }

    const cv::Size sizes[] = {{1152, 640}, {1280, 720}, {1408, 800}, {640, 1152}};
    for (const auto size : sizes)
        test_returning_view(size);

    family::ReturningViewConfig equal_limits;
    equal_limits.native_change_levels_ = equal_limits.guide_change_levels_;
    test_returning_view(sizes[1], equal_limits);
    return 0;
}
