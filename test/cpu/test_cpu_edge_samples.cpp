// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include "geometry.hpp"

namespace aruco3cuda::apriltag_small_cpu::detail {
bool scalar_reference_refine_quad(const cv::Mat&, Quad&, bool, int);
bool scalar_reference_refine_current_guide_quad(const cv::Mat&, Quad&, int);
namespace {
TEST(CpuEdgeSamples, RejectsOutOfRangeCurrentGuideRadius) {
    const cv::Mat image(30, 30, CV_8U, cv::Scalar(128));
    Quad quad = {Point(3.F, 3.F), {23.F, 3.F}, {23.F, 23.F}, {3.F, 23.F}};
    EXPECT_FALSE(refine_current_guide_quad(image, quad, 1));
    EXPECT_FALSE(refine_current_guide_quad(image, quad, 33));
}

TEST(CpuEdgeSamples, MatchesScalarRefinementOnVisiblePitchedPixelsAndNearBorders) {
    cv::RNG random(61121);
    cv::Mat storage(359, 705, CV_8U);
    random.fill(storage, cv::RNG::UNIFORM, 0, 256);
    auto pitched = storage(cv::Rect(3, 7, 688, 341));
    for (int i = 0; i < 2000; ++i) {
        const float x = random.uniform(-8.F, 675.F), y = random.uniform(-8.F, 335.F);
        const float w = random.uniform(6.F, 140.F), h = random.uniform(6.F, 140.F);
        Quad actual = {Point(x, y),
                       {x + w, y + random.uniform(-5.F, 5.F)},
                       {x + w + random.uniform(-5.F, 5.F), y + h},
                       {x, y + h + random.uniform(-5.F, 5.F)}};
        std::rotate(actual.begin(), actual.begin() + i % 4, actual.end());
        auto native_guide = actual;
        auto expected_guide = actual;
        auto expected = actual;
        if (i == 1600)
            pitched.setTo(127);
        const bool reference = scalar_reference_refine_quad(pitched, expected, false, i % 5);
        ASSERT_EQ(refine_quad(pitched, actual, false, i % 5), reference) << i;
        const int max_radius_px = 2 + i % 15;
        ASSERT_EQ(
                refine_current_guide_quad(pitched, native_guide, max_radius_px),
                scalar_reference_refine_current_guide_quad(pitched, expected_guide, max_radius_px))
                << i;
        for (int k = 0; k < 4; ++k) {
            EXPECT_NEAR(native_guide[k].x, expected_guide[k].x, .001F) << i;
            EXPECT_NEAR(native_guide[k].y, expected_guide[k].y, .001F) << i;
            EXPECT_NEAR(actual[k].x, expected[k].x, .001F) << i;
            EXPECT_NEAR(actual[k].y, expected[k].y, .001F) << i;
        }
    }
}
}  // namespace
}  // namespace aruco3cuda::apriltag_small_cpu::detail
